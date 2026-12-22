# AI-Based Student Performance Prediction System

An end-to-end, leak-free machine learning project built for predicting student exam scores (`Exam_Score`) from real academic, behavioral, and environmental factors using the Kaggle dataset `StudentPerformanceFactors.csv`.

---

## Project Highlights

- **Real dataset:** `archive/StudentPerformanceFactors.csv` (**6,607 rows × 20 columns**, 0 duplicates)
- **Leak-free preprocessing:** 80/20 train/test split happens *before* fitting any imputer, scaler, or encoder; missing categorical values (229 rows total across 3 columns) are imputed with **mode imputation inside the Scikit-learn `Pipeline`**
- **Target data cleaning:** **1 row** with `Exam_Score = 101` is capped at `100`
- **Multi-model comparison:** 7 regression models compared via **5-fold cross-validation** on the training set + unbiased held-out test evaluation
- **Best model (by lowest 5-fold CV RMSE):** **Linear Regression** (`Test MAE = 0.4442`, `Test RMSE = 1.7994`, `Test R² = 0.7709`, **99.47%** of test predictions within ±2 points)
- **Interactive dashboard:** Multi-page Streamlit web app with overview KPIs, interactive EDA explorer, model diagnostics, live student score prediction, and methodology

---

## Folder Structure

```text
AI-Based Student Performance Prediction System/
├── archive/
│   └── StudentPerformanceFactors.csv   # Raw Kaggle dataset (untouched)
├── src/
│   ├── __init__.py
│   ├── config.py                       # Paths, column lists, ordinal orders, constants
│   ├── preprocess.py                   # Loading, capping at 100, split, ColumnTransformer
│   ├── eda.py                          # EDA stats + 7 saved figures
│   └── train.py                        # 7-model CV training, evaluation, saving best pipeline
├── models/
│   └── best_model.joblib               # Saved full Scikit-learn Pipeline
├── outputs/
│   ├── figures/                        # 11 PNG charts (EDA + model evaluation)
│   └── metrics/
│       ├── eda_summary.json            # Real EDA statistics & insights
│       ├── model_comparison.csv        # All 7 models' CV & test metrics
│       └── model_metadata.json         # Best model details, residual stats, importances
├── tests/
│   └── test_smoke.py                   # Automated smoke tests
├── docs/
│   └── PROJECT_DOCUMENTATION.md        # College-ready project report & viva guide
├── app.py                              # Interactive Streamlit dashboard
├── requirements.txt
└── README.md
```

---

## Dataset Summary

| Attribute | Value |
| :--- | :--- |
| Source File | `archive/StudentPerformanceFactors.csv` |
| Total Records | 6,607 |
| Input Features | 19 (6 numeric, 8 ordinal, 5 binary) |
| Target Variable | `Exam_Score` (numeric regression) |
| Raw Target Range | 55 to 101 (1 row capped at 100) |
| Duplicate Rows | 0 |
| Missing Values | 229 rows total (`Teacher_Quality`: 78, `Parental_Education_Level`: 90, `Distance_from_Home`: 67) |

---

## Model Evaluation Results (Actual Run)

All models were trained using `train_test_split(..., test_size=0.2, random_state=42)` (**5,285 train / 1,322 test**). Best model selection used lowest **5-fold CV RMSE** on the training set.

| Model | CV RMSE Mean ± Std | CV R² Mean | Train R² | Test MAE | Test RMSE | Test R² | Fit Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression** *(Best)* | **2.0846 ± 0.1839** | **0.7167** | 0.7173 | **0.4442** | **1.7994** | **0.7709** | 0.57 |
| Ridge Regression | 2.0846 ± 0.1839 | 0.7167 | 0.7173 | 0.4442 | 1.7994 | 0.7709 | 0.55 |
| SVR (RBF Kernel) | 2.1074 ± 0.1847 | 0.7104 | 0.7264 | 0.4621 | 1.8166 | 0.7665 | 13.92 |
| Lasso Regression | 2.1153 ± 0.1769 | 0.7084 | 0.7091 | 0.5246 | 1.8188 | 0.7660 | 0.51 |
| Gradient Boosting | 2.2119 ± 0.1768 | 0.6812 | 0.7991 | 0.7657 | 1.9516 | 0.7305 | 11.23 |
| Random Forest | 2.3818 ± 0.1663 | 0.6305 | 0.8787 | 1.0387 | 2.1101 | 0.6850 | 3.65 |
| Decision Tree | 2.7553 ± 0.1301 | 0.5054 | 0.6626 | 1.5148 | 2.4951 | 0.5596 | 0.60 |

---

## How to Run Locally (Windows PowerShell)

```powershell
# 1. Navigate to the project folder
cd "C:\Users\Krishna\OneDrive\Documents\AI-Based Student Performance Prediction System"

# 2. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 3. (If setting up fresh) Install dependencies
pip install -r requirements.txt

# 4. Run preprocessing verification (Stage 2)
python -m src.preprocess

# 5. Run Exploratory Data Analysis & save charts (Stage 3)
python -m src.eda

# 6. Train models, evaluate & save best pipeline (Stage 4)
python -m src.train

# 7. Run automated smoke tests (Stage 6)
python tests/test_smoke.py

# 8. Launch the interactive Streamlit dashboard (Stage 5)
streamlit run app.py
```

The dashboard opens in your browser at `http://localhost:8501`.

---

## Key Insights

- **Attendance** (`r = +0.5812`) and **Hours_Studied** (`r = +0.4456`) are the strongest numeric predictors of `Exam_Score`.
- **Access_to_Resources**, **Previous_Scores**, **Parental_Involvement**, and **Tutoring_Sessions** also show meaningful positive impact.
- **99.47%** of held-out test predictions from Linear Regression fall within **±2 exam score points** of the actual score; the small gap between `Test MAE` (`0.4442`) and `Test RMSE` (`1.7994`) is caused by a tiny tail of extreme outlier scores (80–98) where input features look typical.
- Tree-based models such as Random Forest (`Train R² = 0.8787`, `Test R² = 0.6850`) overfit compared to Linear/Ridge Regression because the underlying target relationship is largely additive/linear.

---

## Tech Stack

- **Language:** Python 3.14
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, Joblib
- **Visualization:** Matplotlib, Seaborn
- **Web Dashboard:** Streamlit
