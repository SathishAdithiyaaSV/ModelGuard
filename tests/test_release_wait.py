from app.release_wait import classify


def rollout(phase="Healthy", generation="2", abort=False):
    return {"metadata": {"generation": 2}, "spec": {"template": {"spec": {"containers": [{"image": "example:v1"}]}}},
            "status": {"observedGeneration": generation, "phase": phase, "abort": abort, "stableRS": "a", "currentPodHash": "a"}}


def test_release_wait_requires_observed_healthy_revision():
    assert classify(rollout(generation="1"), "example:v1") == "wait"
    assert classify(rollout(phase="Paused"), "example:v1") == "wait"
    assert classify(rollout(abort=True), "example:v1") == "failed"
    assert classify(rollout(), "other:v2") == "superseded"
    assert classify(rollout(), "example:v1") == "healthy"
