import random

from app.traffic import UNSEEN_CHANNEL, apply_scenario

PAYLOAD = {"tx_amount": 10.0, "tx_type": "CP", "shipp_lat": 1.0, "shipp_long": 2.0}


def test_amount_drift_scales_amounts_only():
    shifted = apply_scenario(PAYLOAD, 8.0, 0.0, random.Random(0))
    assert shifted["tx_amount"] == 80.0 and shifted["tx_type"] == "CP"
    assert PAYLOAD["tx_amount"] == 10.0


def test_new_patterns_mix_missing_fields_and_unseen_channels():
    rng = random.Random(1)
    results = [apply_scenario(PAYLOAD, 1.0, 1.0, rng) for _ in range(200)]
    missing = sum("shipp_lat" not in r for r in results)
    unseen = sum(r["tx_type"] == UNSEEN_CHANNEL for r in results)
    assert missing + unseen == 200 and 60 < missing < 140
