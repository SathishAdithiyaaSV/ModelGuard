"""Feature preparation shared by training and online inference."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

FEATURE_COLUMNS = [
    "TX_AMOUNT",
    "TX_TYPE_CNP",
    "HOUR",
    "DAY_OF_WEEK",
    "TERMINAL_ID",
    "MERCHANT_ID",
    "BILL_TERM_DISTANCE_KM",
    "BILL_SHIPP_DISTANCE_KM",
]


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return the great-circle distance between two latitude/longitude pairs."""
    radius_km = 6371.0
    d_lat, d_lon = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(d_lat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(d_lon / 2) ** 2
    return 2 * radius_km * math.asin(math.sqrt(a))


def transaction_to_features(transaction: dict[str, Any]) -> dict[str, float]:
    """Convert one API transaction into the model's observable numeric features."""
    timestamp = pd.Timestamp(transaction["tx_datetime"])
    bill_lat, bill_lon = float(transaction["bill_lat"]), float(transaction["bill_long"])
    term_lat, term_lon = float(transaction["term_lat"]), float(transaction["term_long"])
    shipp_lat, shipp_lon = float(transaction["shipp_lat"]), float(transaction["shipp_long"])
    return {
        "TX_AMOUNT": float(transaction["tx_amount"]),
        "TX_TYPE_CNP": float(transaction["tx_type"] == "CNP"),
        "HOUR": float(timestamp.hour),
        "DAY_OF_WEEK": float(timestamp.dayofweek),
        "TERMINAL_ID": float(transaction["terminal_id"]),
        "MERCHANT_ID": float(transaction["merchant_id"]),
        "BILL_TERM_DISTANCE_KM": _haversine_km(bill_lat, bill_lon, term_lat, term_lon),
        "BILL_SHIPP_DISTANCE_KM": _haversine_km(bill_lat, bill_lon, shipp_lat, shipp_lon),
    }


def dataframe_to_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Create a feature frame from SynCCFD output without leaking ground truth."""
    required = {"TX_AMOUNT", "TX_TYPE", "TX_DATETIME", "TERMINAL_ID", "MERCHANT_ID", "TX_BILL_LAT", "TX_BILL_LONG", "TX_TERM_LAT", "TX_TERM_LONG", "TX_SHIPP_LAT", "TX_SHIPP_LONG"}
    missing = required.difference(transactions.columns)
    if missing:
        raise ValueError(f"Simulator data is missing columns: {sorted(missing)}")
    feature_rows = [
        transaction_to_features({
            "tx_amount": row.TX_AMOUNT, "tx_type": row.TX_TYPE,
            "tx_datetime": row.TX_DATETIME, "terminal_id": row.TERMINAL_ID,
            "merchant_id": row.MERCHANT_ID, "bill_lat": row.TX_BILL_LAT,
            "bill_long": row.TX_BILL_LONG, "term_lat": row.TX_TERM_LAT,
            "term_long": row.TX_TERM_LONG, "shipp_lat": row.TX_SHIPP_LAT,
            "shipp_long": row.TX_SHIPP_LONG,
        })
        for row in transactions.itertuples(index=False)
    ]
    features = pd.DataFrame(feature_rows, columns=FEATURE_COLUMNS)
    # Kept as an explicit safeguard: no TX_FRAUD_SCENARIO or GT_* value is ever a feature.
    assert not any(column.startswith("GT_") or "FRAUD_SCENARIO" in column for column in features.columns)
    return features
