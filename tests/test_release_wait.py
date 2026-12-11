from app.release_wait import classify, waiting_pods


def rollout(phase="Healthy", generation="2", abort=False):
    return {"metadata": {"generation": 2}, "spec": {"template": {"spec": {"containers": [{"image": "example:v1"}]}}},
            "status": {"observedGeneration": generation, "phase": phase, "abort": abort, "stableRS": "a", "currentPodHash": "a"}}


def test_release_wait_requires_observed_healthy_revision():
    assert classify(rollout(generation="1"), "example:v1") == "wait"
    assert classify(rollout(phase="Paused"), "example:v1") == "wait"
    assert classify(rollout(abort=True), "example:v1") == "failed"
    assert classify(rollout(), "other:v2") == "superseded"
    assert classify(rollout(), "example:v1") == "healthy"


def test_waiting_pods_reports_pull_failures_for_the_candidate_only():
    def pod(name, image, reason=None):
        state = {"waiting": {"reason": reason}} if reason else {"running": {}}
        return {"metadata": {"name": name}, "spec": {"containers": [{"image": image}]},
                "status": {"containerStatuses": [{"state": state}]}}
    pods = {"items": [pod("canary", "repo:new", "ImagePullBackOff"), pod("stable", "repo:old"),
                      pod("other", "repo:old", "CrashLoopBackOff"), pod("ready", "repo:new")]}
    assert waiting_pods(pods, "repo:new") == {"canary": "ImagePullBackOff"}
