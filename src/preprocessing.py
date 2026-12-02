"""Data loading, cleaning, validation, and feature encoding utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    CATEGORICAL_COLUMNS,
    CATEGORICAL_OPTIONS,
    DROP_COLUMNS,
    FEATURE_COLUMNS,
    NUMERIC_BOUNDS,
    RATING_COLUMNS,
    SATISFACTION_MAP,
    TARGET_COLUMN,
)


@dataclass
class PreprocessingStats:
    """Summary statistics produced while cleaning a dataset."""

    initial_rows: int
    final_rows: int
    arrival_delay_mean: float
    missing_before: dict[str, int]


def load_raw_dataset(filepath: Path | str) -> pd.DataFrame:
    """Load raw passenger CSV data and verify the file exists."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at '{path}'. "
            "Place train.csv/test.csv in data/raw/ or pass --train-path."
        )
    return pd.read_csv(path)


def preprocess_dataframe(
    df: pd.DataFrame,
    arrival_delay_mean: float | None = None,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series | None, PreprocessingStats]:
    """Clean passenger records, impute missing values, filter invalid entries, and one-hot encode.

    Args:
        df: Raw dataframe loaded from CSV.
        arrival_delay_mean: Optional pre-computed mean from training data to prevent leakage.
        feature_columns: Optional exact list of feature columns to align output columns.

    Returns:
        Tuple of (X_features, y_target_or_None, PreprocessingStats).
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)
    missing_before = {k: int(v) for k, v in cleaned.isnull().sum().to_dict().items() if v > 0}

    cols_to_drop = [col for col in DROP_COLUMNS if col in cleaned.columns]
    if cols_to_drop:
        cleaned = cleaned.drop(columns=cols_to_drop)

    if TARGET_COLUMN in cleaned.columns:
        if cleaned[TARGET_COLUMN].dtype == object:
            cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].map(SATISFACTION_MAP)

    if "Arrival Delay in Minutes" in cleaned.columns:
        if arrival_delay_mean is None:
            arrival_delay_mean = float(cleaned["Arrival Delay in Minutes"].mean())
        cleaned["Arrival Delay in Minutes"] = cleaned["Arrival Delay in Minutes"].fillna(
            arrival_delay_mean
        )
    else:
        arrival_delay_mean = 0.0

    if "Age" in cleaned.columns:
        cleaned = cleaned[cleaned["Age"] >= 0]

    for col in RATING_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].fillna(0)
            cleaned = cleaned[(cleaned[col] >= 0) & (cleaned[col] <= 5)]

    cleaned = cleaned.dropna()

    cat_cols = [col for col in CATEGORICAL_COLUMNS if col in cleaned.columns]
    if cat_cols:
        cleaned = pd.get_dummies(cleaned, columns=cat_cols, drop_first=True, dtype=int)

    y: pd.Series | None = None
    if TARGET_COLUMN in cleaned.columns:
        y = cleaned[TARGET_COLUMN].astype(int)
        X = cleaned.drop(columns=[TARGET_COLUMN])
    else:
        X = cleaned

    target_features = feature_columns if feature_columns is not None else FEATURE_COLUMNS
    X = X.reindex(columns=target_features, fill_value=0)

    stats = PreprocessingStats(
        initial_rows=initial_rows,
        final_rows=len(X),
        arrival_delay_mean=float(arrival_delay_mean),
        missing_before=missing_before,
    )
    return X, y, stats


def validate_passenger_input(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate raw passenger survey inputs and coerce numeric fields.

    Supports human-readable categorical values (Gender, Customer Type, Type of Travel, Class).
    Raises ValueError with descriptive field-level messages on invalid input.
    """
    validated: dict[str, Any] = {}

    for field, (low, high) in NUMERIC_BOUNDS.items():
        if field not in payload or str(payload[field]).strip() == "":
            raise ValueError(f"Missing required numeric field: '{field}'.")
        try:
            value = float(payload[field])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Field '{field}' must be a valid number.") from exc

        if value < low or value > high:
            raise ValueError(f"Field '{field}' must be between {low} and {high} (got {value}).")
        validated[field] = int(value) if field == "Age" else value

    for col in RATING_COLUMNS:
        if col not in payload or str(payload[col]).strip() == "":
            raise ValueError(f"Missing required rating field: '{col}'.")
        try:
            rating = int(float(payload[col]))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Rating '{col}' must be an integer between 0 and 5.") from exc
        if rating < 0 or rating > 5:
            raise ValueError(f"Rating '{col}' must be between 0 and 5 (got {rating}).")
        validated[col] = rating

    for cat_col, allowed in CATEGORICAL_OPTIONS.items():
        if cat_col not in payload or str(payload[cat_col]).strip() == "":
            raise ValueError(f"Missing required categorical field: '{cat_col}'.")
        choice = str(payload[cat_col]).strip()
        if choice not in allowed:
            raise ValueError(
                f"Invalid value '{choice}' for '{cat_col}'. Allowed: {', '.join(allowed)}."
            )
        validated[cat_col] = choice

    return validated


def encode_passenger_features(raw_input: dict[str, Any]) -> pd.DataFrame:
    """Validate a single passenger dictionary and encode it to the canonical 23-feature row."""
    clean = validate_passenger_input(raw_input)

    row: dict[str, float | int] = {
        "Age": clean["Age"],
        "Flight Distance": clean["Flight Distance"],
        **{col: clean[col] for col in RATING_COLUMNS},
        "Departure Delay in Minutes": clean["Departure Delay in Minutes"],
        "Arrival Delay in Minutes": clean["Arrival Delay in Minutes"],
        "Gender_Male": 1 if clean["Gender"] == "Male" else 0,
        "Customer Type_disloyal Customer": (
            1 if clean["Customer Type"] == "disloyal Customer" else 0
        ),
        "Type of Travel_Personal Travel": (
            1 if clean["Type of Travel"] == "Personal Travel" else 0
        ),
        "Class_Eco": 1 if clean["Class"] == "Eco" else 0,
        "Class_Eco Plus": 1 if clean["Class"] == "Eco Plus" else 0,
    }

    return pd.DataFrame([row], columns=FEATURE_COLUMNS)
