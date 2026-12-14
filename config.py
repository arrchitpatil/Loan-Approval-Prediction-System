"""Central configuration: paths, feature lists and training settings."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "loan_approval.csv"
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
COMPARISON_CSV = BASE_DIR / "reports" / "model_comparison.csv"
METRICS_JSON = BASE_DIR / "reports" / "evaluation_metrics.json"
CSS_PATH = BASE_DIR / "assets" / "styles.css"

TARGET = "loan_approved"

# Features used for training (all numeric, all available in the form).
FEATURES = ["income", "credit_score", "loan_amount", "years_employed"]

# Columns deliberately excluded, with the reason (shown in the app and README).
EXCLUDED_COLUMNS = {
    "name": "Identifier only - no predictive meaning, and a privacy concern.",
    "city": "Almost every city is unique (1882 values in 2000 rows), so it carries no "
            "learnable pattern and could introduce location bias.",
    "points": "Target leakage: every row with points >= 60 is approved and every row "
              "below 60 is rejected, so it simply encodes the answer.",
}

FEATURE_LABELS = {
    "income": "Annual income",
    "credit_score": "Credit score",
    "loan_amount": "Loan amount",
    "years_employed": "Years employed",
}

# Valid input ranges (taken from the dataset when it was inspected).
INPUT_LIMITS = {
    "income": (0, 1_000_000),
    "credit_score": (300, 850),
    "loan_amount": (500, 500_000),
    "years_employed": (0, 50),
}

TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5
