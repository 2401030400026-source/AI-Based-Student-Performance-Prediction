# Project Documentation: AI-Based Student Performance Prediction System

## 1. Abstract

Academic performance is influenced by a combination of study habits, attendance, prior preparation, family support, and school environment. This college project develops an end-to-end, leak-free **AI-Based Student Performance Prediction System** using the real Kaggle dataset `StudentPerformanceFactors.csv` (**6,607 student records, 20 columns**). Following a structured machine learning workflow—inspection, preprocessing, Exploratory Data Analysis (EDA), cross-validated multi-model training, evaluation, and interactive deployment via Streamlit—the system predicts a student's expected `Exam_Score` and surfaces data-grounded factors linked to stronger performance.

---

## 2. Problem Statement & Objectives

**Problem Statement:** Educators and students often rely on intuition or delayed exam results to identify academic risk. A transparent, data-driven regression system can estimate likely exam scores early and highlight actionable areas such as attendance and study consistency.

**Objectives:**
1. Inspect and validate a real-world educational dataset without inventing columns or synthetic data.
2. Design a leak-free Scikit-learn preprocessing pipeline handling missing values and mixed data types.
3. Perform Exploratory Data Analysis (EDA) and generate clear statistical visualizations.
4. Train, cross-validate, and fairly compare multiple regression algorithms using `MAE`, `RMSE`, and `R²`.
5. Deploy the best-performing pipeline in an interactive, beginner-friendly Streamlit web dashboard.
6. Document limitations, methodology, and real measured outcomes honestly.

---

## 3. Dataset Description

- **File:** `archive/StudentPerformanceFactors.csv`
- **Rows:** `6,607` (0 duplicate rows)
- **Columns:** `20` (`19` input features + `1` target variable `Exam_Score`)
- **Problem Type:** Supervised Regression (continuous target)

### 3.1 Numeric Features (6) + Target (1)

| Column | Min | Q1 | Median | Mean | Q3 | Max | Std | Missing |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Hours_Studied` | 1 | 16 | 20 | 19.98 | 24 | 44 | 5.99 | 0 |
| `Attendance` | 60 | 70 | 80 | 79.98 | 90 | 100 | 11.55 | 0 |
| `Sleep_Hours` | 4 | 6 | 7 | 7.03 | 8 | 10 | 1.47 | 0 |
| `Previous_Scores` | 50 | 63 | 75 | 75.07 | 88 | 100 | 14.40 | 0 |
| `Tutoring_Sessions` | 0 | 1 | 1 | 1.49 | 2 | 8 | 1.23 | 0 |
| `Physical_Activity` | 0 | 2 | 3 | 2.97 | 4 | 6 | 1.03 | 0 |
| **`Exam_Score`** *(Target, capped)* | 55 | 65 | 67 | 67.24 | 69 | 100 | 3.89 | 0 |

### 3.2 Categorical Features (13)

- **Ordinal (8):**
  - `Parental_Involvement` (`Low < Medium < High`) — 0 missing
  - `Access_to_Resources` (`Low < Medium < High`) — 0 missing
  - `Motivation_Level` (`Low < Medium < High`) — 0 missing
  - `Family_Income` (`Low < Medium < High`) — 0 missing
  - `Teacher_Quality` (`Low < Medium < High`) — **78 missing (1.18%)**
  - `Peer_Influence` (`Negative < Neutral < Positive`) — 0 missing
  - `Parental_Education_Level` (`High School < College < Postgraduate`) — **90 missing (1.36%)**
  - `Distance_from_Home` (`Near < Moderate < Far`) — **67 missing (1.01%)**
- **Binary (5):**
  - `Extracurricular_Activities` (`No`, `Yes`) — 0 missing
  - `Internet_Access` (`Yes`, `No`) — 0 missing
  - `School_Type` (`Public`, `Private`) — 0 missing
  - `Learning_Disabilities` (`No`, `Yes`) — 0 missing
  - `Gender` (`Male`, `Female`) — 0 missing

Total rows containing at least one missing value: **229 / 6,607 (3.47%)** across **235 missing cells**.

---

## 4. System Architecture

```mermaid
flowchart LR
    A["Raw CSV Dataset\n(6,607 × 20)"] --> B["Target Capping\n(Exam_Score ≤ 100)"]
    B --> C["Train / Test Split\n(80% / 20%, seed=42)"]
    C --> D["Scikit-learn Pipeline\n(ColumnTransformer)"]
    D --> E["5-Fold Cross-Validation\n(7 Regression Models)"]
    E --> F["Best Model Selection\n(Lowest CV RMSE)"]
    F --> G["Held-Out Test Evaluation\n& best_model.joblib"]
    G --> H["Interactive Streamlit\nDashboard (app.py)"]
```

---

## 5. Data Preprocessing & Data Leakage Prevention

Implemented in `src/preprocess.py`:

1. **Target Anomaly Handling:** 1 row in the raw dataset had `Exam_Score = 101`. Following the approved decision, `Exam_Score` values above 100 are clipped to `100` (`raw range: 55–101 → cleaned range: 55–100`).
2. **Train/Test Split Before Fitting:** The dataset is split into `X_train` (`5,285` rows) and `X_test` (`1,322` rows) using `random_state=42` *before* fitting any imputer, encoder, or scaler.
3. **Pipeline-Encapsulated `ColumnTransformer`:**
   - **Numeric features (6):** `SimpleImputer(strategy="median")` + `StandardScaler()` (scaling enabled for linear/kernel models, skipped for tree-based models).
   - **Ordinal features (8):** `SimpleImputer(strategy="most_frequent")` (mode imputation) + `OrdinalEncoder` with explicit natural ordering.
   - **Binary features (5):** `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(drop="if_binary", handle_unknown="ignore")`.
4. **Modes Learned Strictly From `X_train`:**
   - `Teacher_Quality`: `'Medium'`
   - `Parental_Education_Level`: `'High School'`
   - `Distance_from_Home`: `'Near'`
5. **Post-Transform Integrity Check:** `0` NaN values in both transformed `X_train` (`5,285 × 19`) and `X_test` (`1,322 × 19`).

---

## 6. Exploratory Data Analysis (EDA) Findings

All 7 EDA visualizations are saved in `outputs/figures/` and structured numbers in `outputs/metrics/eda_summary.json`.

### 6.1 Numeric Correlations with `Exam_Score`

| Feature | Pearson Correlation (`r`) |
| :--- | :---: |
| `Attendance` | `+0.5812` |
| `Hours_Studied` | `+0.4456` |
| `Previous_Scores` | `+0.1751` |
| `Tutoring_Sessions` | `+0.1565` |
| `Physical_Activity` | `+0.0278` |
| `Sleep_Hours` | `-0.0170` |

### 6.2 Notable Categorical Patterns (Mean `Exam_Score`)

- `Access_to_Resources`: Low `66.20` → Medium `67.13` → High `68.09` (**+1.89 pts**)
- `Parental_Involvement`: Low `66.36` → Medium `67.10` → High `68.09` (**+1.73 pts**)
- `Parental_Education_Level`: High School `66.89` → College `67.32` → Postgraduate `67.97` (**+1.08 pts**)
- `Learning_Disabilities`: No `67.35` vs Yes `66.27` (**-1.08 pts**)
- `Peer_Influence`: Negative `66.56` → Neutral `67.20` → Positive `67.62` (**+1.06 pts**)
- `Distance_from_Home`: Near `67.51` → Moderate `66.98` → Far `66.46` (**-1.05 pts**)
- `Family_Income`: Low `66.85` → Medium `67.33` → High `67.84` (**+0.99 pts**)
- `Motivation_Level`: Low `66.75` → Medium `67.33` → High `67.70` (**+0.95 pts**)
- `Teacher_Quality`: Low `66.75` → Medium `67.11` → High `67.68` (**+0.93 pts**)
- `Internet_Access`: No `66.53` vs Yes `67.29` (**+0.76 pts**)
- `Extracurricular_Activities`: No `66.93` vs Yes `67.44` (**+0.51 pts**)
- `School_Type`: Public `67.21` vs Private `67.29` (**+0.08 pts**, negligible difference)
- `Gender`: Male `67.23` vs Female `67.24` (**+0.01 pts**, virtually identical)

### 6.3 Saved Figures (`outputs/figures/`)

1. `01_exam_score_distribution.png` — Histogram, KDE, and boxplot of `Exam_Score`
2. `02_missing_values.png` — Missing values by column before imputation
3. `03_correlation_heatmap.png` — Annotated lower-triangle correlation heatmap
4. `04_numeric_vs_score.png` — Scatter & trend plots for all 6 numeric features
5. `05_ordinal_features_vs_score.png` — Mean `Exam_Score` by all 8 ordinal features
6. `06_binary_features_vs_score.png` — Boxplots across all 5 binary features
7. `07_numeric_distributions.png` — Histograms for all 6 numeric input features
8. `08_model_comparison.png` — Test RMSE & Test R² across all 7 models
9. `09_actual_vs_predicted.png` — Best model Actual vs Predicted scatter plot
10. `10_residual_analysis.png` — Residuals vs Predicted & error distribution
11. `11_feature_importance.png` — Top 15 permutation feature importances

---

## 7. Model Training, Selection & Evaluation

Implemented in `src/train.py`. Every candidate estimator is wrapped inside a full `Pipeline` and evaluated with **5-fold cross-validation (`KFold(n_splits=5, shuffle=True, random_state=42)`)** on the training split. The winning model is selected strictly by **lowest `CV_RMSE_Mean`** to avoid test-set peeking.

| Model | CV RMSE Mean ± Std | CV R² Mean | Train R² | Test MAE | Test RMSE | Test R² | Fit Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression** *(Selected)* | **2.0846 ± 0.1839** | **0.7167** | 0.7173 | **0.4442** | **1.7994** | **0.7709** | 0.57 |
| Ridge Regression | 2.0846 ± 0.1839 | 0.7167 | 0.7173 | 0.4442 | 1.7994 | 0.7709 | 0.55 |
| SVR (RBF Kernel) | 2.1074 ± 0.1847 | 0.7104 | 0.7264 | 0.4621 | 1.8166 | 0.7665 | 13.92 |
| Lasso Regression | 2.1153 ± 0.1769 | 0.7084 | 0.7091 | 0.5246 | 1.8188 | 0.7660 | 0.51 |
| Gradient Boosting | 2.2119 ± 0.1768 | 0.6812 | 0.7991 | 0.7657 | 1.9516 | 0.7305 | 11.23 |
| Random Forest | 2.3818 ± 0.1663 | 0.6305 | 0.8787 | 1.0387 | 2.1101 | 0.6850 | 3.65 |
| Decision Tree | 2.7553 ± 0.1301 | 0.5054 | 0.6626 | 1.5148 | 2.4951 | 0.5596 | 0.60 |

### 7.1 Best Model Residual Diagnostics (`Linear Regression`)

- **Mean residual:** `-0.0472` (essentially unbiased)
- **Residual std dev:** `1.7995`
- **Maximum absolute error:** `27.8508` (single outlier student)
- **Predictions within ±2 points:** **`99.47%`**
- **Predictions within ±5 points:** **`99.47%`**

### 7.2 Why Did Linear Regression Beat Random Forest?

- Across the 8 ordinal features and numeric inputs, `Exam_Score` follows a remarkably smooth, additive linear relationship.
- **Random Forest** shows noticeable overfitting (`Train R² = 0.8787` vs `Test R² = 0.6850`).
- **Linear Regression** (virtually tied with Ridge Regression) generalizes cleanly with no overfitting (`Train R² = 0.7173`, `CV R² = 0.7167`, `Test R² = 0.7709`).
- *Note on `Test R² > Train R²`:* A small number of extreme high-score outliers (scores 80–100) are unevenly distributed between the random 80/20 splits; the 5-fold `CV R²` (`0.7167`) is the more conservative estimate of expected out-of-sample R².

### 7.3 Top Permutation Feature Importances (Test Set)

1. `Attendance` (`0.7456 ± 0.0157`)
2. `Hours_Studied` (`0.4526 ± 0.0221`)
3. `Access_to_Resources` (`0.0675 ± 0.0060`)
4. `Previous_Scores` (`0.0666 ± 0.0045`)
5. `Parental_Involvement` (`0.0664 ± 0.0051`)
6. `Tutoring_Sessions` (`0.0501 ± 0.0039`)

---

## 8. Interactive Streamlit Dashboard (`app.py`)

Five user-friendly pages:
1. **Overview:** KPI summary cards, workflow outline, target distribution chart, and dataset preview.
2. **Dataset & EDA:** Summary statistics, missing values table/chart, all 7 saved EDA figures, interactive single-feature explorer, and row filtering.
3. **Model Evaluation:** Real comparison table across all 7 models, residual diagnostics, Actual vs Predicted plot, permutation feature importance, and linear model coefficients.
4. **Predict Student Score:** Form accepting all 19 actual features, live prediction via `models/best_model.joblib`, safe `[0, 100]` output clipping, dataset percentile badge, distribution placement chart, and data-grounded study recommendations.
5. **Key Insights & Methodology:** Auto-loaded insights, anti-leakage pipeline explanation, and project limitations.

---

## 9. Testing & Verification

- `python -m src.preprocess`: Confirmed dataset shape, 1 capped row, 229 missing rows, train-only mode learning, and 0 NaNs after transform.
- `python -m src.eda`: Generated 7 PNG charts and `eda_summary.json` with exit code 0.
- `python -m src.train`: Trained 7 models with 5-fold CV, saved `models/best_model.joblib`, metrics CSV/JSON, and 4 evaluation charts with exit code 0.
- `python tests/test_smoke.py`: Verified dataset integrity, target capping, batch inference, single-student inference with missing categorical values, and presence of all 11 figures and metric files (all 4 tests passed).
- Streamlit `AppTest`: Executed all 5 pages and clicked the Predict button with **0 exceptions**; updated deprecated `use_container_width=True` calls to `width="stretch"` for clean execution on Streamlit 1.68.

---

## 10. Limitations & Future Scope

**Limitations:**
- Observational data captures correlation, not causation.
- Most `Exam_Score` values lie tightly in `65–69` (IQR = 4); rare extreme high-score outliers (80–100) are poorly explained by the available features and dominate RMSE.
- Performance labels shown in the app (e.g., *Solid*, *High Performing*) are heuristic quartile bands relative to this dataset, not official university grading scales.

**Future Scope:**
- Add **batch CSV upload** in Streamlit so teachers can score an entire classroom at once.
- Add **SHAP / local explanation plots** explaining each individual prediction.
- Explore **outlier-robust regression** (e.g., Huber Regressor) and collect additional academic features (assessment type, attendance trends over time) to reduce extreme residual tails.

---

## 11. Viva Quick-Reference Questions

- **Q: Why did you choose Regression instead of Classification?**  
  A: Because `Exam_Score` is a continuous numeric variable (55–100), not discrete class labels.
- **Q: How did you prevent data leakage?**  
  A: By splitting 80/20 *before* fitting any transformer and placing `SimpleImputer`, `StandardScaler`, `OrdinalEncoder`, and `OneHotEncoder` inside a Scikit-learn `Pipeline` / `ColumnTransformer`.
- **Q: How did you select the best model?**  
  A: Using the lowest **5-fold cross-validation RMSE (`2.0846`)** on the training set rather than peeking at the held-out test set.
- **Q: Why is `Test RMSE` (1.7994) much larger than `Test MAE` (0.4442)?**  
  A: RMSE squares large errors heavily; 99.47% of predictions are within ±2 points, while 7 outlier test students (actual 80–98) drive almost the entire RMSE.
- **Q: Why did Linear Regression outperform Random Forest?**  
  A: The relationship between features and `Exam_Score` in this dataset is strongly additive and linear; Random Forest overfit (`Train R² = 0.8787` vs `Test R² = 0.6850`), whereas Linear Regression generalized cleanly.
