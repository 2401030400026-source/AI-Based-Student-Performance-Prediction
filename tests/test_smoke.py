"""Smoke tests verifying dataset integrity, preprocessing, model artifact, and prediction."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ALL_FEATURES,
    BEST_MODEL_PATH,
    EDA_SUMMARY_PATH,
    FIGURES_DIR,
    MAX_EXAM_SCORE,
    MODEL_METADATA_PATH,
    MODEL_RESULTS_PATH,
    TARGET_COL,
)
from src.preprocess import get_clean_dataset, load_raw_data, split_data


def test_raw_and_clean_dataset():
    raw_df = load_raw_data()
    assert raw_df.shape == (6607, 20), f"Unexpected raw shape: {raw_df.shape}"
    assert int(raw_df.duplicated().sum()) == 0, "Unexpected duplicate rows"

    clean_df, capped = get_clean_dataset()
    assert capped == 1, f"Expected 1 capped row, got {capped}"
    assert clean_df[TARGET_COL].max() <= MAX_EXAM_SCORE, "Exam_Score exceeded cap"
    assert clean_df.shape == (6607, 20)
    print("[PASS] Dataset loading and target capping")


def test_split_and_no_missing_after_pipeline():
    clean_df, _ = get_clean_dataset()
    X_train, X_test, y_train, y_test = split_data(clean_df)
    assert len(X_train) + len(X_test) == len(clean_df)
    assert BEST_MODEL_PATH.exists(), "best_model.joblib missing"

    model = joblib.load(BEST_MODEL_PATH)
    preds = model.predict(X_test)
    assert len(preds) == len(X_test)
    assert not np.isnan(preds).any(), "NaN found in predictions"
    print("[PASS] Split, saved model loading, and batch prediction")


def test_single_student_with_missing_values():
    """Ensure mode imputation inside the pipeline safely handles missing inputs at inference time."""
    model = joblib.load(BEST_MODEL_PATH)
    sample = pd.DataFrame(
        [
            {
                "Hours_Studied": 20,
                "Attendance": 85,
                "Sleep_Hours": 7,
                "Previous_Scores": 78,
                "Tutoring_Sessions": 2,
                "Physical_Activity": 3,
                "Parental_Involvement": "Medium",
                "Access_to_Resources": "High",
                "Motivation_Level": "Medium",
                "Family_Income": "Medium",
                "Teacher_Quality": np.nan,  # Missing value test
                "Peer_Influence": "Positive",
                "Parental_Education_Level": np.nan,  # Missing value test
                "Distance_from_Home": np.nan,  # Missing value test
                "Extracurricular_Activities": "Yes",
                "Internet_Access": "Yes",
                "School_Type": "Public",
                "Learning_Disabilities": "No",
                "Gender": "Female",
            }
        ]
    )[ALL_FEATURES]
    pred = float(model.predict(sample)[0])
    assert np.isfinite(pred), f"Non-finite prediction: {pred}"
    print(f"[PASS] Single-student prediction with missing categorical inputs -> {pred:.2f}")


def test_outputs_exist():
    assert EDA_SUMMARY_PATH.exists(), "eda_summary.json missing"
    assert MODEL_RESULTS_PATH.exists(), "model_comparison.csv missing"
    assert MODEL_METADATA_PATH.exists(), "model_metadata.json missing"

    with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert "best_model" in meta and "best_metrics" in meta

    pngs = list(FIGURES_DIR.glob("*.png"))
    assert len(pngs) == 11, f"Expected 11 saved figures, found {len(pngs)}"
    print(f"[PASS] Outputs verified ({len(pngs)} figures, metrics CSV/JSON)")


if __name__ == "__main__":
    test_raw_and_clean_dataset()
    test_split_and_no_missing_after_pipeline()
    test_single_student_with_missing_values()
    test_outputs_exist()
    print("\nAll smoke tests passed!")
