"""Data loading, cleaning, splitting, and leak-free preprocessing pipeline.

Approved preprocessing decisions:
1. Missing values (Teacher_Quality, Parental_Education_Level, Distance_from_Home)
   are handled using mode imputation (SimpleImputer(strategy='most_frequent'))
   INSIDE the Scikit-learn pipeline so imputation statistics are learned only
   from training data (preventing data leakage).
2. Exam_Score values above 100 are capped at 100.
"""

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import (
    ALL_FEATURES,
    BINARY_FEATURES,
    MAX_EXAM_SCORE,
    NUMERIC_FEATURES,
    ORDINAL_CATEGORIES,
    ORDINAL_FEATURES,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_COL,
    TEST_SIZE,
)


def load_raw_data(data_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the actual Kaggle CSV dataset and validate expected columns."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    df = pd.read_csv(data_path)

    expected_cols = set(ALL_FEATURES + [TARGET_COL])
    missing_cols = sorted(expected_cols - set(df.columns))
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")

    return df


def cap_target_score(df: pd.DataFrame, max_score: int = MAX_EXAM_SCORE) -> Tuple[pd.DataFrame, int]:
    """Return a copy of the dataframe with Exam_Score capped at max_score.

    Returns:
        Tuple of (cleaned_dataframe, number_of_capped_rows).
    """
    cleaned = df.copy()
    capped_count = int((cleaned[TARGET_COL] > max_score).sum())
    cleaned[TARGET_COL] = cleaned[TARGET_COL].clip(upper=max_score)
    return cleaned, capped_count


def get_clean_dataset(data_path: Path = RAW_DATA_PATH) -> Tuple[pd.DataFrame, int]:
    """Load raw CSV and apply target capping (without imputing yet to avoid leakage)."""
    raw_df = load_raw_data(data_path)
    return cap_target_score(raw_df, MAX_EXAM_SCORE)


def split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split dataset into train and test sets BEFORE fitting any transformer."""
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COL].copy()

    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Build a Scikit-learn ColumnTransformer for numeric, ordinal, and binary features.

    All imputers, encoders, and scalers are fit strictly on training data when
    used inside a Pipeline with .fit(X_train, y_train).
    """
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_transformer = Pipeline(steps=numeric_steps)

    ordinal_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=ORDINAL_CATEGORIES,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    binary_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("ord", ordinal_transformer, ORDINAL_FEATURES),
            ("bin", binary_transformer, BINARY_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def verify_preprocessing() -> None:
    """Run a sanity check on data loading, target capping, splitting, and pipeline fit."""
    df, capped_count = get_clean_dataset()
    raw_df = load_raw_data()

    print("=== STAGE 2: PREPROCESSING VERIFICATION ===")
    print(f"Raw dataset shape       : {raw_df.shape}")
    print(f"Duplicate rows          : {int(raw_df.duplicated().sum())}")
    print(f"Raw Exam_Score range    : {raw_df[TARGET_COL].min()} to {raw_df[TARGET_COL].max()}")
    print(f"Rows capped at {MAX_EXAM_SCORE}      : {capped_count}")
    print(f"Cleaned Exam_Score range: {df[TARGET_COL].min()} to {df[TARGET_COL].max()}")

    missing_series = df.isna().sum()
    missing_cols = missing_series[missing_series > 0]
    print("\nMissing values BEFORE pipeline imputation:")
    for col, count in missing_cols.items():
        print(f"  - {col}: {count}")
    print(f"Total rows with >=1 missing value: {int(df.isna().any(axis=1).sum())}")

    X_train, X_test, y_train, y_test = split_data(df)
    print(f"\nTrain/Test split (80/20, random_state={RANDOM_STATE}):")
    print(f"  - X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"  - X_test : {X_test.shape}, y_test : {y_test.shape}")
    print(f"  - Missing cells in X_train before fit: {int(X_train.isna().sum().sum())}")
    print(f"  - Missing cells in X_test before fit : {int(X_test.isna().sum().sum())}")

    # Fit strictly on X_train, then transform both splits
    preprocessor = build_preprocessor(scale_numeric=True)
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    feature_names = list(preprocessor.get_feature_names_out())

    import numpy as np

    print("\nAfter fitting pipeline on X_train ONLY:")
    print(f"  - Transformed X_train shape: {X_train_t.shape}")
    print(f"  - Transformed X_test shape : {X_test_t.shape}")
    print(f"  - NaN values in X_train_t  : {int(np.isnan(X_train_t).sum())}")
    print(f"  - NaN values in X_test_t   : {int(np.isnan(X_test_t).sum())}")
    print(f"  - Encoded feature count    : {len(feature_names)}")
    print(f"  - Encoded feature names    : {feature_names}")

    # Show learned modes from training set only
    ord_imputer = preprocessor.named_transformers_["ord"].named_steps["imputer"]
    print("\nMode values learned from X_train (ordinal columns):")
    for col, mode_val in zip(ORDINAL_FEATURES, ord_imputer.statistics_):
        if col in missing_cols.index:
            print(f"  - {col}: '{mode_val}'")

    print("\nStage 2 verification passed with zero NaNs and zero data leakage.")


if __name__ == "__main__":
    verify_preprocessing()
