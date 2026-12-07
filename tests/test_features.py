import pandas as pd

from app.features import FEATURE_COLUMNS, dataframe_to_features, transaction_to_features


def test_transaction_features_include_only_observable_values():
    features = transaction_to_features({
        "tx_amount": 42.0, "tx_type": "CNP", "tx_datetime": "2025-01-01T13:00:00",
        "terminal_id": 3, "merchant_id": 8, "bill_lat": -23.5, "bill_long": -46.6,
        "term_lat": -23.6, "term_long": -46.7, "shipp_lat": -23.5, "shipp_long": -46.6,
    })
    assert list(features) == FEATURE_COLUMNS
    assert features["TX_TYPE_CNP"] == 1.0
    assert features["BILL_TERM_DISTANCE_KM"] > 0


def test_dataframe_conversion_does_not_leak_ground_truth():
    frame = pd.DataFrame([{
        "TX_AMOUNT": 12, "TX_TYPE": "CP", "TX_DATETIME": "2025-01-01T00:00:00",
        "TERMINAL_ID": 1, "MERCHANT_ID": 2, "TX_BILL_LAT": 0, "TX_BILL_LONG": 0,
        "TX_TERM_LAT": 0, "TX_TERM_LONG": 0, "TX_SHIPP_LAT": 0, "TX_SHIPP_LONG": 0,
        "GT_FRAUDSTER_ID": 99, "TX_FRAUD_SCENARIO": 5,
    }])
    features = dataframe_to_features(frame)
    assert list(features.columns) == FEATURE_COLUMNS
