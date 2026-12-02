"""Unit tests for data cleaning, imputation, validation, and 23-feature encoding."""

import unittest

import pandas as pd

from src.config import FEATURE_COLUMNS
from src.preprocessing import (
    encode_passenger_features,
    preprocess_dataframe,
    validate_passenger_input,
)


def _make_sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Unnamed: 0": 0,
                "id": 70172,
                "Gender": "Male",
                "Customer Type": "Loyal Customer",
                "Age": 35,
                "Type of Travel": "Business travel",
                "Class": "Business",
                "Flight Distance": 1200,
                "Inflight wifi service": 5,
                "Departure/Arrival time convenient": 4,
                "Ease of Online booking": 4,
                "Gate location": 4,
                "Food and drink": 5,
                "Online boarding": 5,
                "Seat comfort": 5,
                "Inflight entertainment": 5,
                "On-board service": 5,
                "Leg room service": 4,
                "Baggage handling": 5,
                "Checkin service": 4,
                "Inflight service": 5,
                "Cleanliness": 5,
                "Departure Delay in Minutes": 0,
                "Arrival Delay in Minutes": None,
                "satisfaction": "satisfied",
            },
            {
                "Unnamed: 0": 1,
                "id": 5047,
                "Gender": "Female",
                "Customer Type": "disloyal Customer",
                "Age": 22,
                "Type of Travel": "Personal Travel",
                "Class": "Eco",
                "Flight Distance": 400,
                "Inflight wifi service": 1,
                "Departure/Arrival time convenient": 2,
                "Ease of Online booking": 1,
                "Gate location": 2,
                "Food and drink": 2,
                "Online boarding": 1,
                "Seat comfort": 2,
                "Inflight entertainment": 1,
                "On-board service": 2,
                "Leg room service": 2,
                "Baggage handling": 2,
                "Checkin service": 2,
                "Inflight service": 2,
                "Cleanliness": 2,
                "Departure Delay in Minutes": 30,
                "Arrival Delay in Minutes": 20.0,
                "satisfaction": "neutral or dissatisfied",
            },
            {
                # Invalid negative age row -> must be filtered out
                "Unnamed: 0": 2,
                "id": 99999,
                "Gender": "Male",
                "Customer Type": "Loyal Customer",
                "Age": -5,
                "Type of Travel": "Business travel",
                "Class": "Eco Plus",
                "Flight Distance": 500,
                "Inflight wifi service": 3,
                "Departure/Arrival time convenient": 3,
                "Ease of Online booking": 3,
                "Gate location": 3,
                "Food and drink": 3,
                "Online boarding": 3,
                "Seat comfort": 3,
                "Inflight entertainment": 3,
                "On-board service": 3,
                "Leg room service": 3,
                "Baggage handling": 3,
                "Checkin service": 3,
                "Inflight service": 3,
                "Cleanliness": 3,
                "Departure Delay in Minutes": 0,
                "Arrival Delay in Minutes": 0.0,
                "satisfaction": "satisfied",
            },
        ]
    )


class TestPreprocessing(unittest.TestCase):
    def test_preprocess_dataframe_cleans_and_aligns_23_features(self) -> None:
        raw_df = _make_sample_raw_df()
        X, y, stats = preprocess_dataframe(raw_df)

        self.assertEqual(stats.initial_rows, 3)
        self.assertEqual(stats.final_rows, 2)
        self.assertEqual(list(X.columns), FEATURE_COLUMNS)
        self.assertEqual(X.shape, (2, 23))
        self.assertEqual(int(X.isnull().sum().sum()), 0)
        self.assertEqual(list(y), [1, 0])
        # Missing Arrival Delay in row 0 imputed with mean of (20.0, 0.0) = 10.0
        self.assertAlmostEqual(float(X.iloc[0]["Arrival Delay in Minutes"]), 10.0)

    def test_encode_passenger_features_produces_exact_one_hot_schema(self) -> None:
        payload = {
            "Age": "40",
            "Flight Distance": "900",
            "Departure Delay in Minutes": "5",
            "Arrival Delay in Minutes": "10",
            "Gender": "Male",
            "Customer Type": "disloyal Customer",
            "Type of Travel": "Personal Travel",
            "Class": "Eco Plus",
            "Inflight wifi service": "4",
            "Departure/Arrival time convenient": "3",
            "Ease of Online booking": "4",
            "Gate location": "3",
            "Food and drink": "4",
            "Online boarding": "4",
            "Seat comfort": "4",
            "Inflight entertainment": "4",
            "On-board service": "4",
            "Leg room service": "4",
            "Baggage handling": "4",
            "Checkin service": "4",
            "Inflight service": "4",
            "Cleanliness": "4",
        }
        df = encode_passenger_features(payload)
        self.assertEqual(list(df.columns), FEATURE_COLUMNS)
        self.assertEqual(int(df.iloc[0]["Gender_Male"]), 1)
        self.assertEqual(int(df.iloc[0]["Customer Type_disloyal Customer"]), 1)
        self.assertEqual(int(df.iloc[0]["Type of Travel_Personal Travel"]), 1)
        self.assertEqual(int(df.iloc[0]["Class_Eco"]), 0)
        self.assertEqual(int(df.iloc[0]["Class_Eco Plus"]), 1)

    def test_validate_passenger_input_rejects_out_of_range_rating(self) -> None:
        bad_payload = {
            "Age": "30",
            "Flight Distance": "500",
            "Departure Delay in Minutes": "0",
            "Arrival Delay in Minutes": "0",
            "Gender": "Female",
            "Customer Type": "Loyal Customer",
            "Type of Travel": "Business travel",
            "Class": "Business",
            "Inflight wifi service": "9",  # invalid > 5
            "Departure/Arrival time convenient": "3",
            "Ease of Online booking": "3",
            "Gate location": "3",
            "Food and drink": "3",
            "Online boarding": "3",
            "Seat comfort": "3",
            "Inflight entertainment": "3",
            "On-board service": "3",
            "Leg room service": "3",
            "Baggage handling": "3",
            "Checkin service": "3",
            "Inflight service": "3",
            "Cleanliness": "3",
        }
        with self.assertRaises(ValueError):
            validate_passenger_input(bad_payload)


if __name__ == "__main__":
    unittest.main()
