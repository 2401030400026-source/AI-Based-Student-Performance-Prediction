"""Stage 5: Interactive Streamlit Dashboard — AI-Based Student Performance Prediction System.

Uses ONLY real outputs generated from the actual Kaggle dataset
(archive/StudentPerformanceFactors.csv), the saved Scikit-learn pipeline
(models/best_model.joblib), and verified evaluation metrics
(outputs/metrics/).
"""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.config import (
    BEST_MODEL_PATH,
    BINARY_FEATURES,
    EDA_SUMMARY_PATH,
    FEATURE_OPTIONS,
    FIGURES_DIR,
    MAX_EXAM_SCORE,
    MODEL_METADATA_PATH,
    MODEL_RESULTS_PATH,
    NUMERIC_FEATURES,
    ORDINAL_CATEGORIES,
    ORDINAL_FEATURES,
    TARGET_COL,
)
from src.preprocess import get_clean_dataset

st.set_page_config(
    page_title="AI Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle professional styling
st.markdown(
    """
    <style>
        .main-title {
            font-size: 2.0rem;
            font-weight: 700;
            color: #1E3A8A;
            margin-bottom: 0.2rem;
        }
        .subtitle {
            color: #475569;
            font-size: 1.02rem;
            margin-bottom: 1.2rem;
        }
        .kpi-note {
            font-size: 0.85rem;
            color: #64748B;
        }
        .prediction-card {
            background: linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 100%);
            border: 1px solid #93C5FD;
            border-radius: 12px;
            padding: 1.5rem;
            text-align: center;
        }
        .prediction-score {
            font-size: 3.1rem;
            font-weight: 800;
            color: #1E3A8A;
            line-height: 1.1;
        }
        .band-badge {
            display: inline-block;
            padding: 0.3rem 0.9rem;
            border-radius: 999px;
            font-weight: 600;
            margin-top: 0.6rem;
            font-size: 0.95rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dataset():
    """Load the actual dataset with Exam_Score capped at 100."""
    df, capped = get_clean_dataset()
    return df, capped


@st.cache_data
def load_json(path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_model_results():
    if not MODEL_RESULTS_PATH.exists():
        return None
    return pd.read_csv(MODEL_RESULTS_PATH)


@st.cache_resource
def load_best_model():
    if not BEST_MODEL_PATH.exists():
        return None
    return joblib.load(BEST_MODEL_PATH)


def get_performance_band(score: float, q1: float, median: float, q3: float) -> tuple[str, str, str]:
    """Return a heuristic performance label relative to the dataset quartiles."""
    if score < 60:
        return "Needs Support", "#FEE2E2", "#991B1B"
    if score < q1:
        return "Below Typical Range", "#FFEDD5", "#9A3412"
    if score < median:
        return "Developing (Lower-Middle)", "#FEF9C3", "#854D0E"
    if score < q3:
        return "Solid (Upper-Middle)", "#DCFCE7", "#166534"
    return "High Performing (Top Quartile)", "#DBEAFE", "#1E40AF"


def show_figure(filename: str, caption: str) -> None:
    path = FIGURES_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.warning(f"Chart `{filename}` not found. Run `python -m src.eda` or `python -m src.train`.")


def main():
    df, capped_count = load_dataset()
    eda_summary = load_json(EDA_SUMMARY_PATH)
    model_meta = load_json(MODEL_METADATA_PATH)
    results_df = load_model_results()
    best_model = load_best_model()

    # Sidebar navigation
    st.sidebar.title("🎓 Navigation")
    page = st.sidebar.radio(
        "Go to section:",
        [
            "Overview",
            "Dataset & EDA",
            "Model Evaluation",
            "Predict Student Score",
            "Key Insights & Methodology",
        ],
    )
    st.sidebar.markdown("---")
    st.sidebar.caption(
        "**Project:** AI-Based Student Performance Prediction System\n\n"
        f"**Dataset:** `StudentPerformanceFactors.csv` ({len(df):,} rows × {len(df.columns)} cols)"
    )
    if model_meta:
        st.sidebar.success(
            f"**Best Model:** {model_meta['best_model']}\n\n"
            f"**Test R²:** {model_meta['best_metrics']['Test_R2']:.4f}  \n"
            f"**Test RMSE:** {model_meta['best_metrics']['Test_RMSE']:.4f}"
        )

    # ------------------------------------------------------------------
    # PAGE 1: OVERVIEW
    # ------------------------------------------------------------------
    if page == "Overview":
        st.markdown('<div class="main-title">🎓 AI-Based Student Performance Prediction System</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="subtitle">An end-to-end, leak-free machine learning application trained on real Kaggle data '
            '(<code>StudentPerformanceFactors.csv</code>) to analyze academic factors and predict student exam scores.</div>',
            unsafe_allow_html=True,
        )

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Students", f"{len(df):,}")
        col2.metric("Input Features", f"{len(df.columns) - 1}")
        if model_meta:
            col3.metric("Best Model Test R²", f"{model_meta['best_metrics']['Test_R2']:.4f}")
            col4.metric("Best Model Test RMSE", f"{model_meta['best_metrics']['Test_RMSE']:.3f} pts")
        else:
            col3.metric("Best Model Test R²", "Run train.py")
            col4.metric("Best Model Test RMSE", "Run train.py")

        st.markdown("---")
        left, right = st.columns([1.2, 1])
        with left:
            st.subheader("Project Workflow")
            st.markdown(
                """
                1. **Dataset Inspection:** Verified 6,607 rows, 20 columns, 0 duplicates, and 3 columns with missing values.
                2. **Preprocessing (Leak-Free):** Capped `Exam_Score` at 100 (1 row affected), split 80/20 *before* fitting any transformer, and applied mode imputation inside the Scikit-learn `Pipeline`.
                3. **Exploratory Data Analysis:** Generated distributions, correlation heatmaps, and feature-vs-score plots saved in `outputs/figures/`.
                4. **Model Training & Comparison:** Compared 7 regression models with 5-fold cross-validation; selected the winner strictly by lowest `CV_RMSE_Mean`.
                5. **Interactive Prediction:** Predict any student's expected `Exam_Score` using the saved best model pipeline.
                """
            )
        with right:
            st.subheader("Target Variable (`Exam_Score`) Snapshot")
            show_figure("01_exam_score_distribution.png", "Distribution of Exam_Score (capped at 100)")

        st.subheader("Dataset Preview (First 10 Rows)")
        st.dataframe(df.head(10), width="stretch")
        st.caption(
            f"Note: Raw dataset contained {capped_count} row(s) with Exam_Score > {MAX_EXAM_SCORE}, capped at {MAX_EXAM_SCORE}. "
            f"Total rows with missing values before pipeline mode imputation: {int(df.isna().any(axis=1).sum())}."
        )

    # ------------------------------------------------------------------
    # PAGE 2: DATASET & EDA
    # ------------------------------------------------------------------
    elif page == "Dataset & EDA":
        st.title("📊 Dataset & Exploratory Data Analysis")

        tab1, tab2, tab3, tab4 = st.tabs(
            ["Summary & Missing Values", "Saved EDA Charts", "Interactive Explorer", "Raw Data Filter"]
        )

        with tab1:
            st.subheader("Numeric Summary Statistics")
            st.dataframe(df[NUMERIC_FEATURES + [TARGET_COL]].describe().T.round(2), width="stretch")

            st.subheader("Missing Values (Before Pipeline Imputation)")
            missing = df.isna().sum()
            missing_df = pd.DataFrame(
                {
                    "Column": missing[missing > 0].index,
                    "Missing Count": missing[missing > 0].values,
                    "Missing (%)": (missing[missing > 0].values / len(df) * 100).round(2),
                }
            )
            st.dataframe(missing_df, width="stretch", hide_index=True)
            show_figure("02_missing_values.png", "Missing value counts across affected columns")

        with tab2:
            show_figure("03_correlation_heatmap.png", "Pearson correlation heatmap for numeric features and Exam_Score")
            st.markdown("---")
            show_figure("04_numeric_vs_score.png", "Numeric features vs Exam_Score with linear trend lines")
            st.markdown("---")
            show_figure("05_ordinal_features_vs_score.png", "Mean Exam_Score by ordinal features (natural ordering)")
            st.markdown("---")
            show_figure("06_binary_features_vs_score.png", "Exam_Score distribution by binary features")
            st.markdown("---")
            show_figure("07_numeric_distributions.png", "Distributions of numeric input features")

        with tab3:
            st.subheader("Explore Any Feature Against Exam_Score")
            selected_col = st.selectbox("Select a feature:", NUMERIC_FEATURES + ORDINAL_FEATURES + BINARY_FEATURES)
            fig, ax = plt.subplots(figsize=(9, 4.5))
            if selected_col in NUMERIC_FEATURES:
                corr = df[selected_col].corr(df[TARGET_COL])
                sns.regplot(
                    data=df,
                    x=selected_col,
                    y=TARGET_COL,
                    ax=ax,
                    scatter_kws={"alpha": 0.2, "s": 16, "color": "#2563EB"},
                    line_kws={"color": "#DC2626", "linewidth": 2},
                )
                ax.set_title(f"{selected_col} vs Exam_Score (r = {corr:.3f})", fontweight="bold")
            else:
                order = (
                    ORDINAL_CATEGORIES[ORDINAL_FEATURES.index(selected_col)]
                    if selected_col in ORDINAL_FEATURES
                    else FEATURE_OPTIONS[selected_col]
                )
                sns.boxplot(data=df, x=selected_col, y=TARGET_COL, order=order, hue=selected_col, palette="Blues", legend=False, ax=ax)
                ax.set_title(f"Exam_Score by {selected_col}", fontweight="bold")
            ax.set_xlabel(selected_col.replace("_", " "))
            ax.set_ylabel("Exam Score")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            if selected_col not in NUMERIC_FEATURES:
                summary_tbl = (
                    df.groupby(selected_col, observed=True)[TARGET_COL]
                    .agg(["count", "mean", "median", "std"])
                    .round(2)
                )
                st.dataframe(summary_tbl, width="stretch")

        with tab4:
            st.subheader("Filter Dataset Rows")
            min_s, max_s = int(df[TARGET_COL].min()), int(df[TARGET_COL].max())
            score_range = st.slider("Filter by Exam_Score range:", min_s, max_s, (min_s, max_s))
            gender_filter = st.multiselect("Gender:", FEATURE_OPTIONS["Gender"], default=FEATURE_OPTIONS["Gender"])
            school_filter = st.multiselect("School Type:", FEATURE_OPTIONS["School_Type"], default=FEATURE_OPTIONS["School_Type"])

            filtered = df[
                (df[TARGET_COL].between(score_range[0], score_range[1]))
                & (df["Gender"].isin(gender_filter))
                & (df["School_Type"].isin(school_filter))
            ]
            st.write(f"Showing **{len(filtered):,}** of **{len(df):,}** rows.")
            st.dataframe(filtered.head(100), width="stretch")

    # ------------------------------------------------------------------
    # PAGE 3: MODEL EVALUATION
    # ------------------------------------------------------------------
    elif page == "Model Evaluation":
        st.title("📈 Model Training & Evaluation")
        if model_meta is None or results_df is None:
            st.error("Model outputs not found. Please run `python -m src.train` first.")
            return

        bm = model_meta["best_metrics"]
        rs = model_meta["residual_stats"]

        st.info(
            f"**Selected Best Model:** `{model_meta['best_model']}`  \n"
            f"**Selection Rule:** {model_meta['selection_criterion']}  \n"
            f"**Train / Test Split:** {model_meta['train_rows']:,} train / {model_meta['test_rows']:,} test "
            f"(80/20, `random_state={model_meta['random_state']}`)"
        )

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("CV RMSE (5-fold)", f"{bm['CV_RMSE_Mean']:.4f}")
        c2.metric("Test MAE", f"{bm['Test_MAE']:.4f}")
        c3.metric("Test RMSE", f"{bm['Test_RMSE']:.4f}")
        c4.metric("Test R²", f"{bm['Test_R2']:.4f}")
        c5.metric("Within ±2 pts", f"{rs['within_2_points_pct']}%")

        st.subheader("All Regression Models Compared (Real Metrics)")
        st.dataframe(results_df, width="stretch", hide_index=True)

        st.caption(
            "Compare `Train_R2` and `Test_R2` to check for overfitting: a small gap indicates good generalization, "
            "whereas a large gap (e.g., Train R² ≫ Test R²) indicates overfitting."
        )

        show_figure("08_model_comparison.png", "Comparison of Test RMSE and Test R² across all 7 models")
        col_a, col_b = st.columns(2)
        with col_a:
            show_figure("09_actual_vs_predicted.png", "Actual vs Predicted Exam_Score on held-out test set")
        with col_b:
            show_figure("10_residual_analysis.png", "Residual diagnostics on held-out test set")

        st.subheader("Feature Importance (Permutation on Test Set)")
        show_figure("11_feature_importance.png", "Top 15 features by permutation importance (decrease in R²)")

        if model_meta.get("linear_coefficients"):
            with st.expander("View Linear Model Coefficients (Encoded Features)"):
                coef_df = pd.DataFrame(model_meta["linear_coefficients"])
                st.dataframe(coef_df, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # PAGE 4: PREDICT STUDENT SCORE
    # ------------------------------------------------------------------
    elif page == "Predict Student Score":
        st.title("🔮 Predict Student Exam Score")
        if best_model is None or model_meta is None:
            st.error("Saved model not found. Please run `python -m src.train` first.")
            return

        st.write(
            "Enter a student's actual profile across all **19 dataset features** below. "
            f"Predictions are generated live using the saved **{model_meta['best_model']}** pipeline."
        )

        with st.form("prediction_form"):
            c1, c2, c3 = st.columns(3)

            with c1:
                st.markdown("##### Study & Academic Habits")
                hours_studied = st.slider("Hours Studied (per week)", 1, 44, int(df["Hours_Studied"].median()))
                attendance = st.slider("Attendance (%)", 60, 100, int(df["Attendance"].median()))
                previous_scores = st.slider("Previous Scores", 50, 100, int(df["Previous_Scores"].median()))
                tutoring_sessions = st.slider("Tutoring Sessions (per month)", 0, 8, int(df["Tutoring_Sessions"].median()))
                sleep_hours = st.slider("Sleep Hours (per night)", 4, 10, int(df["Sleep_Hours"].median()))
                physical_activity = st.slider("Physical Activity (hrs/week)", 0, 6, int(df["Physical_Activity"].median()))

            with c2:
                st.markdown("##### Support & Environment")
                parental_involvement = st.selectbox("Parental Involvement", FEATURE_OPTIONS["Parental_Involvement"], index=1)
                access_to_resources = st.selectbox("Access to Resources", FEATURE_OPTIONS["Access_to_Resources"], index=1)
                motivation_level = st.selectbox("Motivation Level", FEATURE_OPTIONS["Motivation_Level"], index=1)
                family_income = st.selectbox("Family Income", FEATURE_OPTIONS["Family_Income"], index=1)
                teacher_quality = st.selectbox("Teacher Quality", FEATURE_OPTIONS["Teacher_Quality"], index=1)
                peer_influence = st.selectbox("Peer Influence", FEATURE_OPTIONS["Peer_Influence"], index=1)
                parental_edu = st.selectbox("Parental Education Level", FEATURE_OPTIONS["Parental_Education_Level"], index=0)

            with c3:
                st.markdown("##### Student & School Profile")
                distance_home = st.selectbox("Distance from Home", FEATURE_OPTIONS["Distance_from_Home"], index=0)
                extracurricular = st.selectbox("Extracurricular Activities", FEATURE_OPTIONS["Extracurricular_Activities"], index=1)
                internet_access = st.selectbox("Internet Access", FEATURE_OPTIONS["Internet_Access"], index=0)
                school_type = st.selectbox("School Type", FEATURE_OPTIONS["School_Type"], index=0)
                learning_disabilities = st.selectbox("Learning Disabilities", FEATURE_OPTIONS["Learning_Disabilities"], index=0)
                gender = st.selectbox("Gender", FEATURE_OPTIONS["Gender"], index=0)

            submitted = st.form_submit_button("Predict Exam Score", type="primary", width="stretch")

        if submitted:
            input_data = pd.DataFrame(
                [
                    {
                        "Hours_Studied": hours_studied,
                        "Attendance": attendance,
                        "Sleep_Hours": sleep_hours,
                        "Previous_Scores": previous_scores,
                        "Tutoring_Sessions": tutoring_sessions,
                        "Physical_Activity": physical_activity,
                        "Parental_Involvement": parental_involvement,
                        "Access_to_Resources": access_to_resources,
                        "Motivation_Level": motivation_level,
                        "Family_Income": family_income,
                        "Teacher_Quality": teacher_quality,
                        "Peer_Influence": peer_influence,
                        "Parental_Education_Level": parental_edu,
                        "Distance_from_Home": distance_home,
                        "Extracurricular_Activities": extracurricular,
                        "Internet_Access": internet_access,
                        "School_Type": school_type,
                        "Learning_Disabilities": learning_disabilities,
                        "Gender": gender,
                    }
                ]
            )

            raw_pred = float(best_model.predict(input_data)[0])
            clipped_pred = float(np.clip(raw_pred, 0.0, float(MAX_EXAM_SCORE)))

            q1 = float(df[TARGET_COL].quantile(0.25))
            median = float(df[TARGET_COL].median())
            q3 = float(df[TARGET_COL].quantile(0.75))
            band_label, bg_color, fg_color = get_performance_band(clipped_pred, q1, median, q3)
            percentile = float((df[TARGET_COL] <= clipped_pred).mean() * 100)

            st.markdown("---")
            res_left, res_right = st.columns([1, 1.4])

            with res_left:
                st.markdown(
                    f"""
                    <div class="prediction-card">
                        <div style="font-size:1.0rem;color:#334155;font-weight:600;">Predicted Exam Score</div>
                        <div class="prediction-score">{clipped_pred:.1f} / 100</div>
                        <span class="band-badge" style="background:{bg_color};color:{fg_color};">{band_label}</span>
                        <p style="margin-top:0.8rem;color:#475569;font-size:0.9rem;">
                            Higher than roughly <b>{percentile:.1f}%</b> of students in the dataset.<br>
                            Model typical error (Test RMSE): <b>±{model_meta['best_metrics']['Test_RMSE']:.2f} pts</b>
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if raw_pred != clipped_pred:
                    st.caption(f"Raw model prediction ({raw_pred:.2f}) was clipped to valid [0, 100] range.")

            with res_right:
                fig, ax = plt.subplots(figsize=(7.5, 3.6))
                sns.histplot(df[TARGET_COL], bins=30, color="#CBD5E1", edgecolor="white", ax=ax)
                ax.axvline(clipped_pred, color="#1D4ED8", linewidth=2.6, label=f"Predicted: {clipped_pred:.1f}")
                ax.axvline(median, color="#059669", linestyle="--", linewidth=1.6, label=f"Dataset Median: {median:.1f}")
                ax.set_title("Where This Prediction Sits in the Dataset", fontweight="bold")
                ax.set_xlabel("Exam Score")
                ax.set_ylabel("Number of Students")
                ax.legend()
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            # Personalized suggestions grounded in actual dataset medians
            st.subheader("Data-Grounded Study Recommendations")
            tips = []
            if attendance < df["Attendance"].median():
                tips.append(
                    f"**Attendance ({attendance}%)** is below the dataset median ({df['Attendance'].median():.0f}%). "
                    "Improving attendance is one of the strongest positive drivers of Exam_Score."
                )
            if hours_studied < df["Hours_Studied"].median():
                tips.append(
                    f"**Hours Studied ({hours_studied} hrs/week)** is below the dataset median ({df['Hours_Studied'].median():.0f} hrs/week). "
                    "Consistent weekly study hours strongly correlate with higher predicted scores."
                )
            if previous_scores < df["Previous_Scores"].median():
                tips.append(
                    f"**Previous Scores ({previous_scores})** are below the median ({df['Previous_Scores'].median():.0f}). "
                    "Reviewing foundational topics or adding structured practice can help bridge the gap."
                )
            if tutoring_sessions == 0 and clipped_pred < median:
                tips.append(
                    "**Tutoring Sessions (0)** — students with moderate tutoring often show higher exam scores in this dataset."
                )
            if sleep_hours < 6:
                tips.append(
                    f"**Sleep Hours ({sleep_hours} hrs)** is low compared to the dataset median ({df['Sleep_Hours'].median():.0f} hrs)."
                )
            if not tips:
                tips.append(
                    "Your numeric study indicators are at or above the dataset medians! Maintaining steady attendance and study hours supports strong performance."
                )
            for tip in tips:
                st.markdown(f"- {tip}")

    # ------------------------------------------------------------------
    # PAGE 5: KEY INSIGHTS & METHODOLOGY
    # ------------------------------------------------------------------
    elif page == "Key Insights & Methodology":
        st.title("💡 Key Insights & Methodology")

        if eda_summary:
            st.subheader("Key Data-Driven Insights")
            for item in eda_summary["key_insights"]:
                st.markdown(f"- {item}")

        st.subheader("Preprocessing & Anti-Leakage Design")
        st.markdown(
            """
            - **Target Variable Capping:** 1 record in `StudentPerformanceFactors.csv` had `Exam_Score = 101`. It was capped at `100` to keep scores within a valid 0–100 exam scale.
            - **Train/Test Split First:** Data is split **80% train / 20% test** (`random_state=42`) *before* fitting any imputer, scaler, or encoder.
            - **Mode Imputation Inside Pipeline:** Missing values in `Teacher_Quality`, `Parental_Education_Level`, and `Distance_from_Home` (229 rows total) are imputed using `SimpleImputer(strategy='most_frequent')` strictly inside the Scikit-learn `Pipeline`.
            - **Encoding Strategy:**
              - *Ordinal features (8):* `OrdinalEncoder` with explicit natural ordering (e.g., `Low < Medium < High`).
              - *Binary features (5):* `OneHotEncoder(drop='if_binary')`.
              - *Numeric features (6):* Median imputer + `StandardScaler` (enabled for linear/kernel models, omitted for tree-based models).
            - **Model Selection:** Selected by lowest **5-fold cross-validation RMSE** on the training set only; test metrics are reported once for unbiased evaluation.
            """
        )

        st.subheader("Limitations to Mention in Your Report/Viva")
        st.markdown(
            """
            - The dataset represents observational relationships — correlation does not prove causation.
            - Most `Exam_Score` values cluster tightly between 65 and 69 (IQR = 4 points), while a small tail of outliers reaches 90–100; extreme scores are harder to predict accurately and increase RMSE/residual tails.
            - Predictions are estimates with measurable uncertainty (reported via Test RMSE and Test MAE), not guarantees.
            - Performance bands shown in the dashboard are heuristic quartile labels derived from this dataset, not official grading rubrics.
            """
        )


if __name__ == "__main__":
    main()
