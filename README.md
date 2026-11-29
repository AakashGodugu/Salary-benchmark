# Salary Benchmarking and Statistical Analysis

An end-to-end Data Science and Machine Learning project that standardizes job titles, cleans education and experience records, performs rigorous statistical hypothesis testing (One-Way ANOVA, Welch ANOVA, Games-Howell, Kruskal-Wallis), fits multiple regression curves, and deploys an interactive Streamlit benchmarking dashboard.

---

## 📌 Project Overview

- **Title:** Salary Benchmarking and Statistical Analysis Using Education, Job Titles, and Years of Experience
- **Dataset:** 375 records across 6 features (`Age`, `Gender`, `Education Level`, `Job Title`, `Years of Experience`, `Salary`).
- **Primary Cleaned Dataset:** 324 high-integrity records (after handling 2 blank rows, 48 exact non-null duplicates, and correcting a suspected data-entry error of \$350 to \$35,000).
- **Best Model:** Gradient Boosting Regressor ($R^2 = 0.954$, 5-Fold CV $R^2 = 0.915$, Test $\text{RMSE} = \$10,421$).
- **Deployment:** Multi-page interactive Streamlit dashboard with salary benchmark curve visualization and profile percentiles.

---

## 🏗 Project Directory Structure

```text
salary-benchmarking-project/
│
├── .streamlit/
│   └── config.toml               # Streamlit theme & toolbar configuration
│
├── app/
│   └── streamlit_app.py          # Interactive Streamlit salary benchmarking dashboard
│
├── data/
│   ├── raw/
│   │   └── Salary Data.csv       # Original dataset (preserved untouched)
│   └── processed/
│       └── cleaned_salary_data.csv # Cleaned primary dataset (324 rows × 7 columns)
│
├── models/
│   ├── best_salary_model.joblib  # Trained end-to-end scikit-learn Pipeline
│   └── model_metadata.json       # Candidate models, hyperparameters, and test metrics
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning_eda.ipynb
│   ├── 03_statistical_analysis.ipynb
│   ├── 04_feature_engineering.ipynb
│   └── 05_regression_modeling.ipynb
│
├── reports/
│   ├── figures/                  # 19 generated figures (univariate, ANOVA, regressions)
│   ├── tables/                   # 18 generated summary and diagnostic CSV tables
│   └── data_quality_report.md    # Structured data cleaning and audit log
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py     # Data validation, cleaning, and standardization
│   ├── exploratory_analysis.py   # Statistical summaries and visualization generation
│   ├── statistical_analysis.py   # ANOVA, Welch ANOVA, Games-Howell, Kruskal-Wallis
│   ├── feature_engineering.py    # Seniority extraction, VIF analysis, feature pipelines
│   ├── model_training.py         # Model evaluation, cross-validation, and pipeline persistence
│   └── salary_prediction.py      # Validation helpers and inference functions
│
├── tests/
│   ├── test_data_cleaning.py     # Data cleaning and standardization tests
│   ├── test_statistical_analysis.py # Hypothesis testing and effect size tests
│   ├── test_feature_engineering.py  # Seniority, VIF, leakage, and OHE tests
│   ├── test_model_training.py    # Pipeline leak-free training tests
│   └── test_salary_prediction.py # AppTest UI render and prediction tests
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🔬 Data Science Lifecycle & Methodology

### 1. Data Understanding & Quality Audit
- Identified 2 completely empty rows (indices 172 and 260) and removed them.
- Identified 48 exact duplicate rows; removed them for the primary analysis ($n = 324$) while preserving them for sensitivity checks ($n = 373$).
- Corrected a suspected data-entry typo where a Bachelor's Sales Associate with 3 years of experience had salary `350` instead of `35000` (supported by matching baseline records).
- Standardized 174 raw job titles down to 170 consistent titles while expanding abbreviations (`Rep` $\to$ `Representative`, `VP` $\to$ `Vice President`).

### 2. Exploratory Data Analysis (EDA)
- **Salary Distribution:** Bimodal distribution ranging from \$30,000 to \$250,000 with a median of \$95,000.
- **Key Predictors:** Years of Experience ($r = 0.925$) and Age ($r = 0.917$) show the strongest linear correlation with salary.
- **Multicollinearity:** Age and Years of Experience are strongly collinear ($r = 0.979$, $\text{VIF} \approx 24$).

### 3. Statistical Analysis: One-Way ANOVA Across Education
- **Groups:** Bachelor's ($n = 191$, Mean = \$74,372), Master's ($n = 91$, Mean = \$127,912), PhD ($n = 42$, Mean = \$158,095).
- **Assumptions:**
  - Normality (Shapiro-Wilk): $p < 0.001$ (violated due to discrete salary brackets).
  - Homoscedasticity (Levene's test): $p = 6.56 \times 10^{-5}$ (heteroscedasticity present).
- **Statistical Tests:**
  - Standard ANOVA: $F(2, 321) = 130.24, p = 3.86 \times 10^{-42}, \eta^2 = 0.448$.
  - Welch ANOVA (robust to unequal variances): $F_w(2, 119.05) = 177.10, p = 2.11 \times 10^{-36}$.
  - Kruskal-Wallis (non-parametric rank comparison): $H(2) = 141.81, p = 1.61 \times 10^{-31}, \varepsilon^2 = 0.436$.
  - Games-Howell Post-Hoc: All pairwise differences statistically significant at $p < 0.001$.

### 4. Feature Engineering
- **Seniority Extraction:** Parsed keywords from job titles (`Junior`, `Senior`, `Manager`, `Director`, `Executive`) into an ordered rank scale (1 to 6).
- **Polynomial & Interaction Terms:** Added $\text{Years of Experience}^2$ to capture diminishing career returns, and $\text{Years of Experience} \times \text{Education Rank}$ interaction.
- **Target Leakage Prevention:** Built leak-free `ColumnTransformer` pipelines where salary is strictly isolated from input matrices.
- **Unknown Category Handling:** Top-20 job titles one-hot encoded with `handle_unknown='ignore'` so unseen titles gracefully fallback without crashing.

### 5. Regression Modeling & Evaluation
Evaluated candidate models across stratified 80/20 train/test splits and 5-fold cross-validation:

| Model | 5-Fold CV $R^2$ | Test $R^2$ | Test RMSE | Test MAE | Overfit Gap |
|---|---|---|---|---|---|
| **Gradient Boosting (Selected)** | **0.9153** | **0.9541** | **\$10,421.46** | **\$6,834.85** | 0.0190 |
| Random Forest | 0.9110 | 0.9602 | \$9,703.28 | \$6,590.02 | 0.0094 |
| Ridge Regression | 0.8998 | 0.9251 | \$13,314.18 | \$9,922.46 | -0.0061 |
| Linear Regression | 0.8921 | 0.9268 | \$13,159.89 | \$9,925.28 | -0.0039 |

---

## 🚀 Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/AakashGodugu/Salary-benchmark.git
cd Salary-benchmark
```

### 2. Create and Activate Virtual Environment
```bash
# Windows
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 💻 Running the Application

Launch the Streamlit interactive dashboard:
```bash
streamlit run app/streamlit_app.py
```
Open your browser at `http://localhost:8501`.

### Dashboard Features:
1. **Salary Predictor:** Interactive inputs for Age, Gender, Education Level, Job Title, and Experience with live benchmark curve and percentile ranking.
2. **Dataset & EDA Explorer:** Dynamic filters, histograms, and boxplots across demographic slices.
3. **ANOVA & Education Insights:** Summary tables of descriptive statistics, Welch ANOVA, and Games-Howell pairwise tests.
4. **Model Performance:** Real-time diagnostics, CV metrics, and regression comparisons.

---

## 🧪 Running Automated Tests

Run the full pytest test suite (44 tests covering data cleaning, statistical tests, feature engineering, pipeline leakage, and Streamlit UI rendering):
```bash
pytest tests/ -v
```

---

## 📈 Git Branching Workflow

This project followed a strict feature-branch workflow:
- `main`: Clean initial setup and final unified release.
- `eda-and-cleaning`: Data quality audit, cleaning pipeline, and EDA charts.
- `statistical-analysis`: ANOVA, Welch ANOVA, and post-hoc tests.
- `feature-engineering`: Multicollinearity, VIF, seniority extraction, and feature pipelines.
- `modeling-evaluation`: Regression pipelines, cross-validation, and model selection.
- `dashboard-app`: Streamlit dashboard and UI integration.
