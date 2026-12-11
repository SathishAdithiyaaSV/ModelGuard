"""Follow a release from this machine for the demo console.

Prints, as they happen, the Jenkins console of the release build, the Argo
rollout's progress, each analysis run with its judge verdict and, for drift,
every drift check. Used by `python -m app.scenario bad|drift --follow`.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

NAMESPACE = "modelguard"
JENKINS_JOB = "ModelGuard"
DRIFT_COOLDOWN_SECONDS = 3600
# Jenkins stores console notes inline as hidden ANSI-wrapped blobs.
CONSOLE_NOTE = re.compile(r"\x1b\[8mha:.*?\x1b\[0m")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
FINISHED = re.compile(r"^Finished: (SUCCESS|FAILURE|ABORTED|UNSTABLE|NOT_BUILT)$")
PIPELINE_STAGE = re.compile(r"^\[Pipeline\] \{ \((.+)\)$")


def say(prefix: str, message: str) -> None:
    print(f"[{prefix}] {message}" if prefix else message, flush=True)


def kubectl_json(context: str, *args: str) -> dict:
    output = subprocess.run(["kubectl", "--context", context, "-n", NAMESPACE, *args, "-o", "json"],
                            text=True, capture_output=True, check=True).stdout
    return json.loads(output)


def kubectl_logs(context: str, job: str) -> str:
    return subprocess.run(["kubectl", "--context", context, "-n", NAMESPACE, "logs", f"job/{job}"],
                          text=True, capture_output=True, check=False).stdout


def last_json_line(text: str) -> dict | None:
    """Return the last JSON object in a log, single-line or indented."""
    lines = text.splitlines()
    for start in range(len(lines) - 1, -1, -1):
        if lines[start].lstrip().startswith("{"):
            try:
                return json.loads("\n".join(lines[start:]))
            except json.JSONDecodeError:
                continue
    return None


def created(item: dict) -> float:
    stamp = item["metadata"]["creationTimestamp"]
    return datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def clock(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).strftime("%H:%M:%S")


def clean_console_line(line: str) -> str:
    """Strip console notes; keep stage headings and drop other pipeline bookkeeping."""
    line = ANSI.sub("", CONSOLE_NOTE.sub("", line)).rstrip()
    stage = PIPELINE_STAGE.match(line)
    if stage:
        return f"=== stage: {stage.group(1)} ==="
    return "" if line.startswith("[Pipeline]") else line


def jenkins_builds(home: Path, job: str = JENKINS_JOB) -> list[int]:
    builds = home / "jobs" / job / "builds"
    return sorted(int(entry.name) for entry in builds.iterdir() if entry.name.isdigit()) if builds.is_dir() else []


class JenkinsTail:
    """Stream the console of the first build numbered above `after`."""

    def __init__(self, home: Path, after: int, job: str = JENKINS_JOB):
        self.home, self.after, self.job = home, after, job
        self.build: int | None = None
        self.result: str | None = None
        self.offset = 0
        self.partial = ""

    def poll(self) -> list[str]:
        lines = []
        if self.build is None:
            newer = [number for number in jenkins_builds(self.home, self.job) if number > self.after]
            if not newer:
                return lines
            self.build = newer[0]
            lines.append(f"Jenkins build #{self.build} started: http://localhost:8080/job/{self.job}/{self.build}/console")
        log = self.home / "jobs" / self.job / "builds" / str(self.build) / "log"
        if not log.exists():
            return lines
        with log.open("rb") as source:
            source.seek(self.offset)
            data = source.read()
        self.offset += len(data)
        pieces = (self.partial + data.decode("utf-8", "replace")).split("\n")
        self.partial = pieces.pop()
        for piece in pieces:
            line = clean_console_line(piece)
            if not line:
                continue
            lines.append(line)
            finished = FINISHED.match(line)
            if finished:
                self.result = finished.group(1)
        return lines


def describe_step(step: dict) -> str:
    if "setWeight" in step:
        return f"send {step['setWeight']}% of traffic to the canary"
    if "pause" in step:
        duration = step["pause"].get("duration")
        return f"pause {duration}" if duration else "pause until promoted"
    if "analysis" in step:
        names = ", ".join(t.get("templateName", "?") for t in step["analysis"].get("templates", []))
        return f"live analysis ({names})"
    return next(iter(step), "step")


def rollout_summary(rollout: dict) -> str:
    status, steps = rollout.get("status", {}), rollout["spec"].get("strategy", {}).get("canary", {}).get("steps", [])
    index = status.get("currentStepIndex")
    if index is None or index >= len(steps):
        step = "all steps complete"
    else:
        step = f"step {index + 1}/{len(steps)}: {describe_step(steps[index])}"
    parts = [f"phase={status.get('phase', '?')}", step,
             f"stable={status.get('stableRS', '?')}", f"candidate={status.get('currentPodHash', '?')}",
             f"pods updated {status.get('updatedReplicas', 0)}/{status.get('replicas', 0)}"]
    if status.get("abort"):
        parts.append("ABORTED")
    if status.get("message"):
        parts.append(status["message"])
    return " | ".join(parts)


def judge_verdict(context: str, run: dict) -> str | None:
    jobs = kubectl_json(context, "get", "jobs")["items"]
    owned = [job for job in jobs if any(ref.get("uid") == run["metadata"]["uid"]
                                        for ref in job["metadata"].get("ownerReferences", []))]
    for job in owned:
        verdict = last_json_line(kubectl_logs(context, job["metadata"]["name"]))
        if verdict:
            return json.dumps(verdict)
    return None


def describe_drift_check(result: dict) -> str:
    features = result.get("features") or {}
    if features:
        name, worst = max(features.items(), key=lambda item: item[1].get("statistic", 0))
        detail = f"largest KS {name}={worst['statistic']:.3f} (p={worst['pvalue']:.2g})"
        drifted = [feature for feature, value in features.items() if value.get("drifted")]
        if drifted:
            detail += f", drifted: {', '.join(drifted)}"
    else:
        detail = result.get("reason", "")
    if result.get("result") == "triggered":
        detail += f", retraining queued with amount multiplier {result.get('amount_multiplier')}"
    return f"result={result.get('result')} {detail}".strip()


class ReleaseWatch:
    def __init__(self, context: str, started: float, after_build: int, jenkins_home: Path):
        self.context, self.started = context, started
        self.jenkins = JenkinsTail(jenkins_home, after_build)
        self.last_rollout = None
        self.runs: dict[str, str] = {}
        self.drift_jobs: set[str] = set()

    def rollout(self) -> dict:
        rollout = kubectl_json(self.context, "get", "rollout", "modelguard")
        summary = rollout_summary(rollout)
        if summary != self.last_rollout:
            say("argo", summary)
            self.last_rollout = summary
        return rollout

    def analysis(self) -> None:
        for run in sorted(kubectl_json(self.context, "get", "analysisrun")["items"], key=created):
            if created(run) < self.started - 5:
                continue
            name, phase = run["metadata"]["name"], run.get("status", {}).get("phase", "Pending")
            if self.runs.get(name) == phase:
                continue
            self.runs[name] = phase
            message = run.get("status", {}).get("message")
            say("analysis", f"{name}: {phase}" + (f" ({message})" if message else ""))
            if phase in ("Successful", "Failed", "Error", "Inconclusive"):
                verdict = judge_verdict(self.context, run)
                if verdict:
                    say("judge", verdict)

    def drift_checks(self, since: float | None = None) -> dict | None:
        """Print results of drift jobs created after `since`; return the newest one."""
        since = self.started - 5 if since is None else since
        newest = None
        jobs = kubectl_json(self.context, "get", "jobs")["items"]
        for job in sorted(jobs, key=created):
            name = job["metadata"]["name"]
            owners = {ref.get("name") for ref in job["metadata"].get("ownerReferences", [])}
            if "modelguard-drift" not in owners or name in self.drift_jobs or created(job) < since:
                continue
            if not job.get("status", {}).get("succeeded") and not job.get("status", {}).get("failed"):
                continue
            self.drift_jobs.add(name)
            result = last_json_line(kubectl_logs(self.context, name))
            if result is None:
                say("drift-check", f"{name}: no result (job failed)")
                continue
            say("drift-check", f"{clock(created(job))} {describe_drift_check(result)}")
            newest = result
        return newest

    def jenkins_lines(self) -> None:
        for line in self.jenkins.poll():
            say(f"jenkins #{self.jenkins.build}", line)


def follow(context: str, expect: str, started: float, after_build: int, timeout: int,
           drift: bool = False, jenkins_home: Path | None = None, interval: float = 3.0) -> int:
    """Follow one release to its end. Exit status: 0 expected outcome, 1 other outcome, 2 timeout, 3 drift cooldown."""
    home = jenkins_home or Path(os.getenv("JENKINS_HOME", "/var/lib/jenkins"))
    watch = ReleaseWatch(context, started, after_build, home)
    initial_stable = watch.rollout()["status"].get("stableRS")
    if drift:
        say("", "# Waiting for the drift CronJob (every 5 minutes) to compare live requests with the training baseline")
    else:
        say("", "# Waiting for Jenkins to pick up the queued build")
    deadline = started + timeout
    while time.time() < deadline:
        watch.jenkins_lines()
        if drift and watch.jenkins.build is None:
            result = watch.drift_checks()
            if result and result.get("result") == "cooldown":
                ready = clock(float(result["last_trigger"]) + DRIFT_COOLDOWN_SECONDS)
                say("", f"# Drift is detected, but a retrain was already triggered less than an hour ago. "
                        f"The drift job will retrain again after {ready}.")
                return 3
        rollout = watch.rollout()
        watch.analysis()
        if watch.jenkins.result:
            return finish(watch, rollout, expect, initial_stable, drift, deadline, interval)
        time.sleep(interval)
    say("", f"# Timed out after {timeout} s")
    return 2


def finish(watch: ReleaseWatch, rollout: dict, expect: str, initial_stable: str | None,
           drift: bool, deadline: float, interval: float) -> int:
    status = rollout.get("status", {})
    promoted = status.get("stableRS") != initial_stable and status.get("phase") == "Healthy"
    rolled_back = bool(status.get("abort")) or status.get("phase") == "Degraded"
    build = f"Jenkins build #{watch.jenkins.build} finished: {watch.jenkins.result}"
    if expect == "rollback":
        if rolled_back and not promoted:
            say("", f"# PASS: {build}. The canary was rolled back and stable revision {initial_stable} kept serving.")
            return 0
        if promoted:
            say("", f"# UNEXPECTED: {build}. The candidate was promoted to revision {status.get('stableRS')}.")
        else:
            say("", f"# UNEXPECTED: {build}. No canary was rolled back (the build stopped before deploying).")
        return 1
    if not promoted:
        say("", f"# UNEXPECTED: {build}. The retrained model was not promoted.")
        return 1
    say("", f"# PASS: {build}. Revision {status.get('stableRS')} now serves 100% of traffic.")
    if drift:
        promoted_at = time.time()
        say("", "# Waiting for the next drift check against the retrained model's baseline")
        # Jenkins points the drift CronJob at the new image before it finishes,
        # so only jobs created from now on compare against the new baseline.
        while time.time() < min(deadline, promoted_at + 420):
            result = watch.drift_checks(since=promoted_at)
            if result:
                if result.get("result") == "stable":
                    say("", "# The drift alert clears: live data matches the retrained model.")
                break
            time.sleep(interval)
    return 0
