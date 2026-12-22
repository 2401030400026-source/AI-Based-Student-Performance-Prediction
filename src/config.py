"""Central configuration for paths, feature definitions, and constants."""

from pathlib import Path

# Base project directory (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data paths
RAW_DATA_PATH = PROJECT_ROOT / "archive" / "StudentPerformanceFactors.csv"

# Output directories
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"
MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
MODEL_RESULTS_PATH = METRICS_DIR / "model_comparison.csv"
MODEL_METADATA_PATH = METRICS_DIR / "model_metadata.json"
EDA_SUMMARY_PATH = METRICS_DIR / "eda_summary.json"

# Reproducibility settings
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Target column and approved valid ceiling
TARGET_COL = "Exam_Score"
MAX_EXAM_SCORE = 100

# Actual numeric input features from StudentPerformanceFactors.csv
NUMERIC_FEATURES = [
    "Hours_Studied",
    "Attendance",
    "Sleep_Hours",
    "Previous_Scores",
    "Tutoring_Sessions",
    "Physical_Activity",
]

# Actual ordinal categorical features with meaningful natural order
ORDINAL_FEATURES = [
    "Parental_Involvement",
    "Access_to_Resources",
    "Motivation_Level",
    "Family_Income",
    "Teacher_Quality",
    "Peer_Influence",
    "Parental_Education_Level",
    "Distance_from_Home",
]

# Category ordering matching the exact order of ORDINAL_FEATURES
ORDINAL_CATEGORIES = [
    ["Low", "Medium", "High"],                         # Parental_Involvement
    ["Low", "Medium", "High"],                         # Access_to_Resources
    ["Low", "Medium", "High"],                         # Motivation_Level
    ["Low", "Medium", "High"],                         # Family_Income
    ["Low", "Medium", "High"],                         # Teacher_Quality
    ["Negative", "Neutral", "Positive"],               # Peer_Influence
    ["High School", "College", "Postgraduate"],        # Parental_Education_Level
    ["Near", "Moderate", "Far"],                       # Distance_from_Home
]

# Actual binary / nominal categorical features
BINARY_FEATURES = [
    "Extracurricular_Activities",
    "Internet_Access",
    "School_Type",
    "Learning_Disabilities",
    "Gender",
]

# Combined categorical features list (for EDA and validation)
CATEGORICAL_FEATURES = ORDINAL_FEATURES + BINARY_FEATURES
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Fixed dropdown options for Streamlit UI (derived from dataset categories)
FEATURE_OPTIONS = {
    "Parental_Involvement": ["Low", "Medium", "High"],
    "Access_to_Resources": ["Low", "Medium", "High"],
    "Motivation_Level": ["Low", "Medium", "High"],
    "Family_Income": ["Low", "Medium", "High"],
    "Teacher_Quality": ["Low", "Medium", "High"],
    "Peer_Influence": ["Negative", "Neutral", "Positive"],
    "Parental_Education_Level": ["High School", "College", "Postgraduate"],
    "Distance_from_Home": ["Near", "Moderate", "Far"],
    "Extracurricular_Activities": ["No", "Yes"],
    "Internet_Access": ["Yes", "No"],
    "School_Type": ["Public", "Private"],
    "Learning_Disabilities": ["No", "Yes"],
    "Gender": ["Male", "Female"],
}


def ensure_directories() -> None:
    """Create output and model directories if they do not exist."""
    for directory in (FIGURES_DIR, METRICS_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
