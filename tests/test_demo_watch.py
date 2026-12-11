from app.demo_watch import JenkinsTail, clean_console_line, describe_drift_check, last_json_line, rollout_summary


def test_console_notes_are_removed():
    line = "\x1b[8mha:////4BM2WGAZ0FManR0NYVxvSXUCD=\x1b[0m[Pipeline] stage"
    assert clean_console_line(line) == ""
    assert clean_console_line("[Pipeline] { (Canary release)") == "=== stage: Canary release ==="
    assert clean_console_line("\x1b[8mha:////x=\x1b[0m+ docker push image") == "+ docker push image"


def test_tails_first_new_build_until_finished(tmp_path):
    builds = tmp_path / "jobs" / "ModelGuard" / "builds"
    (builds / "24").mkdir(parents=True)
    tail = JenkinsTail(tmp_path, after=24)
    assert tail.poll() == []
    (builds / "25").mkdir()
    log = builds / "25" / "log"
    log.write_text("Started by remote host\n+ docker build -t modelguard:25 .\npartial")
    lines = tail.poll()
    assert lines[0].startswith("Jenkins build #25 started")
    assert lines[1:] == ["Started by remote host", "+ docker build -t modelguard:25 ."]
    with log.open("a") as out:
        out.write(" line\nFinished: FAILURE\n")
    assert tail.poll() == ["partial line", "Finished: FAILURE"]
    assert tail.result == "FAILURE"


def test_rollout_summary_names_the_current_step():
    rollout = {"spec": {"strategy": {"canary": {"steps": [{"setWeight": 10}, {"pause": {"duration": "30s"}},
                                                          {"analysis": {"templates": [{"templateName": "judge"}]}}]}}},
               "status": {"phase": "Paused", "currentStepIndex": 2, "stableRS": "a", "currentPodHash": "b",
                          "updatedReplicas": 1, "replicas": 10}}
    assert "step 3/3: live analysis (judge)" in rollout_summary(rollout)
    rollout["status"].update(abort=True, phase="Degraded", message="RolloutAborted")
    assert rollout_summary(rollout).endswith("ABORTED | RolloutAborted")


def test_drift_check_summary():
    result = {"result": "triggered", "amount_multiplier": 4.0, "features": {
        "TX_AMOUNT": {"statistic": 0.52, "pvalue": 1e-40, "drifted": True},
        "TX_TYPE_CNP": {"statistic": 0.02, "pvalue": 0.9, "drifted": False}}}
    text = describe_drift_check(result)
    assert "largest KS TX_AMOUNT=0.520" in text and "drifted: TX_AMOUNT" in text and "multiplier 4.0" in text
    assert describe_drift_check({"result": "wait", "reason": "insufficient samples"}) == "result=wait insufficient samples"


def test_last_json_object_single_line_or_indented():
    assert last_json_line('INFO start\n{"result": "stable"}\n') == {"result": "stable"}
    judge = 'collecting\n{\n  "result": "fail",\n  "reasons": ["errors"]\n}\n'
    assert last_json_line(judge) == {"result": "fail", "reasons": ["errors"]}
    assert last_json_line("no json here") is None
