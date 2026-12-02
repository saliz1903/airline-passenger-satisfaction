"""Project configuration, paths, and canonical 23-feature schema."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
TRAIN_CSV_PATH = DATA_RAW_DIR / "train.csv"
TEST_CSV_PATH = DATA_RAW_DIR / "test.csv"
SAMPLE_CSV_PATH = PROJECT_ROOT / "data" / "sample_passengers.csv"

MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model_xgboost.pkl"
METRICS_JSON_PATH = MODELS_DIR / "model_metrics.json"
PREPROCESSOR_META_PATH = MODELS_DIR / "preprocessing_metadata.json"

FIGURES_DIR = PROJECT_ROOT / "assets" / "figures"

TARGET_COLUMN = "satisfaction"
SATISFACTION_MAP = {"satisfied": 1, "neutral or dissatisfied": 0}
SATISFACTION_LABELS = {0: "Neutral or Dissatisfied", 1: "Satisfied"}

DROP_COLUMNS = ["Unnamed: 0", "id"]

RATING_COLUMNS = [
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Food and drink",
    "Online boarding",
    "Seat comfort",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Inflight service",
    "Cleanliness",
]

CATEGORICAL_COLUMNS = [
    "Gender",
    "Customer Type",
    "Type of Travel",
    "Class",
]

CATEGORICAL_OPTIONS = {
    "Gender": ["Female", "Male"],
    "Customer Type": ["Loyal Customer", "disloyal Customer"],
    "Type of Travel": ["Business travel", "Personal Travel"],
    "Class": ["Business", "Eco", "Eco Plus"],
}

# Exact 23 feature names expected by the trained XGBoost model (pd.get_dummies(..., drop_first=True))
FEATURE_COLUMNS = [
    "Age",
    "Flight Distance",
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Food and drink",
    "Online boarding",
    "Seat comfort",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Inflight service",
    "Cleanliness",
    "Departure Delay in Minutes",
    "Arrival Delay in Minutes",
    "Gender_Male",
    "Customer Type_disloyal Customer",
    "Type of Travel_Personal Travel",
    "Class_Eco",
    "Class_Eco Plus",
]

NUMERIC_BOUNDS = {
    "Age": (1, 120),
    "Flight Distance": (0, 20000),
    "Departure Delay in Minutes": (0, 5000),
    "Arrival Delay in Minutes": (0, 5000),
}

RANDOM_STATE = 42
TEST_SPLIT_SIZE = 0.2
CV_FOLDS = 5
