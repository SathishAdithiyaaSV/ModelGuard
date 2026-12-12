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


KNOWN_TX_TYPES = {"CP", "CNP"}
# "robust": unseen channels and missing shipping coordinates become NaN, which
# XGBoost routes along branches learned from training rows with missing values.
# "brittle": the simulated bad release; it was never trained on such inputs,
# fills missing coordinates with zero and cannot score unseen channels.
INPUT_POLICIES = {"robust", "brittle"}


class UnsupportedInputError(ValueError):
    """Raised when a brittle model cannot score a live input pattern."""


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def transaction_to_features(transaction: dict[str, Any], policy: str = "robust") -> dict[str, float]:
    """Convert one API transaction into the model's observable numeric features."""
    if policy not in INPUT_POLICIES:
        raise ValueError(f"Unknown input policy: {policy}")
    timestamp = pd.Timestamp(transaction["tx_datetime"])
    bill_lat, bill_lon = float(transaction["bill_lat"]), float(transaction["bill_long"])
    term_lat, term_lon = float(transaction["term_lat"]), float(transaction["term_long"])
    tx_type = str(transaction["tx_type"]).upper()
    if tx_type in KNOWN_TX_TYPES:
        cnp = float(tx_type == "CNP")
    elif policy == "brittle":
        raise UnsupportedInputError(f"Unsupported transaction type: {tx_type}")
    else:
        cnp = math.nan
    shipp_lat, shipp_lon = transaction.get("shipp_lat"), transaction.get("shipp_long")
    if _missing(shipp_lat) or _missing(shipp_lon):
        if policy == "brittle":
            shipping_distance = _haversine_km(bill_lat, bill_lon, 0.0, 0.0)
        else:
            shipping_distance = math.nan
    else:
        shipping_distance = _haversine_km(bill_lat, bill_lon, float(shipp_lat), float(shipp_lon))
    return {
        "TX_AMOUNT": float(transaction["tx_amount"]),
        "TX_TYPE_CNP": cnp,
        "HOUR": float(timestamp.hour),
        "DAY_OF_WEEK": float(timestamp.day_of_week),
        "TERMINAL_ID": float(transaction["terminal_id"]),
        "MERCHANT_ID": float(transaction["merchant_id"]),
        "BILL_TERM_DISTANCE_KM": _haversine_km(bill_lat, bill_lon, term_lat, term_lon),
        "BILL_SHIPP_DISTANCE_KM": shipping_distance,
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
