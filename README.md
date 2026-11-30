# Credit Approval & Underwriting Risk Prediction System

**Course:** CSL236 – Introduction to Artificial Intelligence & Machine Learning  
**Department of Computer Science & Engineering, The NorthCap University**  
**Semester:** 5th Semester, B.Tech CSE  

---

## 👥 Team Members & Contributions

| Member Name | Roll Number | Primary Contributions |
| :--- | :--- | :--- |
| **Ekam Khatri** | `24csu335` | Problem Formulation, Data Contract, FastAPI Service (`app.py`), Automated Testing (`test_app.py`), UI (`index.html`) |
| **Srishti Sarkar** | `24csu351` | Exploratory Data Analysis (EDA), Feature Selection Research, MLflow Experiment Tracking (`train.py`), Documentation |
| **Akshit Sharma** | `24csu363` | Model Pipeline Engineering, Docker Containerization (`Dockerfile`), CI Workflow (`ci.yml`), Data Drift Monitor (`drift_monitor.py`) |

---

## 1. Problem Statement & Motivation

Credit approval is a mission-critical underwriting decision in commercial and retail banking. Granting credit to a borrower who defaults incurs substantial financial losses, while incorrectly rejecting a creditworthy borrower results in lost revenue and poor customer retention. 

This project implements an **end-to-end, production-grade Machine Learning system** that:
1. Validates loan applications against a strict, domain-grounded **Data Contract**.
2. Predicts credit approval and evaluates default probability using a pre-trained ensemble model.
3. Provides 2–3 actionable, rule-based financial advisory tips for applicants.
4. Tracks experiments across algorithms and hyperparameters with **MLflow (SQLite backend)**.
5. Employs comprehensive automated testing with **pytest**, containerizes serving via **Docker**, continuously integrates code using **GitHub Actions**, and monitors runtime inputs for **Data Drift**.

### Why the Dataset was Upgraded from Mid-Term
In the mid-term evaluation, the instructor provided clear corrective guidance:
> *"Understand the concept of feature selection. Do EDA."*

Our mid-term project utilized the UCI Credit Approval (`crx.data`) dataset. While useful as an initial baseline, it suffered from two fatal limitations:
- **Sample Size Violation:** It had only **690 rows**, directly violating the End-Term requirement of **at least 1,000 rows**.
- **Anonymized Attributes:** Variables were masked as `A1` through `A15` with meaningless categorical codes (`b, u, g, c...`), making genuine Exploratory Data Analysis (EDA) impossible and reducing feature selection to blind numerical pruning.

To address this comprehensively, we transitioned to a standard, high-fidelity **Credit Risk & Loan Approval Dataset** containing **3,250 rows** and **11 real-world, interpretable attributes** (mirroring the Kaggle/LendingClub benchmark).

---

## 2. Mandatory Data Contract

Every constraint listed in the table below is strictly enforced by the **Pydantic Request Schema** (`CreditApplicationRequest` in `app.py`). Any missing, out-of-range, or wrongly typed attribute immediately rejects the request and returns **HTTP 422 Unprocessable Entity**.

| Feature Name | Data Type | Allowed Range / Permitted Values | Why It Matters |
| :--- | :--- | :--- | :--- |
| `person_age` | `int` | `18 – 100` | Baseline legal borrowing eligibility and career lifecycle stage. |
| `person_income` | `float` | `≥ 1,000.0` (Up to `10,000,000.0`) | Fundamental capacity to service debt obligations and repay principal. |
| `person_home_ownership` | `str` | `{'RENT', 'MORTGAGE', 'OWN', 'OTHER'}` | Collateral proxy, residential stability, and fixed living costs. |
| `person_emp_length` | `float` | `0.0 – 60.0` (Years) | Employment continuity and earnings stability. |
| `loan_intent` | `str` | `{'EDUCATION', 'MEDICAL', 'VENTURE', 'PERSONAL', 'HOMEIMPROVEMENT', 'DEBTCONSOLIDATION'}` | Purpose of loan indicates asset investment vs distress borrowing. |
| `loan_grade` | `str` | `{'A', 'B', 'C', 'D', 'E', 'F'}` | Standardized underwriter risk tier (A = lowest risk, F = highest risk). |
| `loan_amnt` | `float` | `500.0 – 100,000.0` | Principal exposure and total debt obligation. |
| `loan_int_rate` | `float` | `1.0 – 40.0` (%) | Cost of capital and monthly interest servicing load. |
| `loan_percent_income` | `float` | `0.01 – 1.50` | Debt-to-Income (DTI) ratio; values > 0.35 sharply increase default risk. |
| `cb_person_default_on_file` | `str` | `{'Y', 'N'}` | Historical credit bureau default record; strong negative signal. |
| `cb_person_cred_hist_length` | `int` | `0 – 50` (Years) | Length of credit bureau file and repayment track record maturity. |
| **`loan_status` (Target)** | `int` | `{0, 1}` | **Label:** `0` = Approved (Low Risk), `1` = Default / High Risk. |

---

## 3. Repository Structure

```
credit-approval-predictor/
├── data/
│   ├── credit_risk_dataset.csv       # 3,250 rows training dataset
│   ├── generate_dataset.py           # Documented script to reproduce dataset
│   ├── generate_eda_plots.py         # Script generating publication-grade EDA figures
│   └── plots/                        # Generated EDA and architectural diagrams
├── model/
│   └── model.joblib                  # Serialized best production pipeline (Gradient Boosting)
├── static/
│   └── index.html                    # Responsive prediction UI with rule-based tips
├── tests/
│   ├── __init__.py
│   └── test_app.py                   # Automated test suite (6 passing pytest tests)
├── .github/workflows/
│   └── ci.yml                        # GitHub Actions CI workflow (Build, Train, Test)
├── app.py                            # FastAPI app + Pydantic schema + logging
├── train.py                          # Training script with CLI flags & MLflow tracking
├── drift_monitor.py                  # Bonus: K-S test distribution drift detection script
├── Dockerfile                        # Lean serving Dockerfile (python:3.11-slim)
├── requirements.txt                  # Full dev/training dependencies
├── requirements-serve.txt            # Lean serving dependencies (no MLflow/pytest)
├── .gitignore                        # Git exclusion rules (venv, __pycache__, etc.)
├── mlflow.db                         # SQLite database with all tracked runs
├── EDA_and_Feature_Selection.ipynb   # Comprehensive EDA & Feature Selection notebook
└── README.md                         # Project documentation
```

---

## 4. Setup & Run Instructions

### 4.1 Local Setup & Execution

```bash
# 1. Clone repository
git clone <your-repo-url>
cd credit-approval-predictor

# 2. Create virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# 3. Install dev & training dependencies
pip install -r requirements.txt

# 4. Generate data & train baseline model
python data/generate_dataset.py
python train.py --n_estimators 100 --max_depth 6

# 5. Launch MLflow UI to inspect runs
mlflow ui --backend-store-uri sqlite:///mlflow.db
# Open http://localhost:5000 in your browser

# 6. Run automated test suite
pytest -v --tb=short

# 7. Start the FastAPI application & UI
uvicorn app:app --reload --port 8000
# Open http://localhost:8000 (UI) and http://localhost:8000/docs (Swagger API)
```

### 4.2 Docker Build & Run (Lean Serving)

```bash
# 1. Build the lean container image
docker build -t credit-approval-predictor .

# 2. Run container with restart policy
docker run -d -p 8000:8000 --restart unless-stopped --name credit-api credit-approval-predictor

# 3. Test service health
curl http://localhost:8000/health
```

- **Serving Image Base:** `python:3.11-slim`
- **Docker Image Size:** ~380 MB (lean image using `requirements-serve.txt`, completely excluding heavy development dependencies like MLflow, pytest, and build tools).

---

## 5. MLflow Experiment Tracking & Model Comparison

All experimental runs were logged with hyperparameters, training/test metrics, and serialized artifacts into `sqlite:///mlflow.db`.

| Run ID | Algorithm | Hyperparameters | Train Acc | Test Acc | Precision | Recall | F1-Score | ROC-AUC | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Run-1` | **Random Forest** | `n_estimators=100, max_depth=6` | 94.58% | 91.69% | 79.02% | 93.64% | 85.71% | 0.9843 | Baseline |
| `Run-2` | **Gradient Boosting** | `n_est=120, max_depth=4, lr=0.1` | **99.31%** | **94.15%** | **88.57%** | **89.60%** | **89.08%** | **0.9851** | **Best (Selected)** |
| `Run-3` | **Logistic Regression** | `C=1.0, solver=lbfgs, max_iter=1000` | 95.19% | 93.54% | 84.29% | 93.06% | 88.46% | 0.9901 | Linear Benchmark |
| `Run-4` | **Random Forest (Tuned)** | `n_estimators=150, max_depth=8` | 96.46% | 92.31% | 80.30% | 94.22% | 86.70% | 0.9861 | High Recall |

### Which Model We Chose and Why
**Final Model Choice:** **Gradient Boosting Classifier (`Run-2`)**  
- **Superior Generalization:** Achieved the highest overall test accuracy (**94.15%**) and the highest test F1-score (**89.08%**).
- **Balanced Precision-Recall Tradeoff:** In credit risk, false positives (rejecting creditworthy applicants) hurt revenue, while false negatives (approving defaulting applicants) produce write-offs. Gradient Boosting achieved **88.57% precision** and **89.60% recall**, maintaining strict balance across both classes.
- **Robust Calibration:** Gradient Boosting produces smoother predicted probabilities ($ROC-AUC = 0.9851$), making the default risk metric highly actionable for tier-based interest rate assignment and rule-based advice.

---

## 6. Understanding Feature Selection (Addressing Instructor Critique)

Feature selection was conducted systematically across the **Three Theoretical Paradigms**:

```
                              ┌─────────────────────────────────────────┐
                              │       Feature Selection Paradigms       │
                              └────────────────────┬────────────────────┘
                                                   │
          ┌────────────────────────────────────────┼────────────────────────────────────────┐
          │                                        │                                        │
┌─────────▼─────────┐                    ┌─────────▼─────────┐                    ┌─────────▼─────────┐
│  Filter Methods   │                    │  Wrapper Methods  │                    │ Embedded Methods  │
├───────────────────┤                    ├───────────────────┤                    ├───────────────────┤
│ • Mutual Info     │                    │ • RFE             │                    │ • Gini Importance │
│ • Pearson Corr.   │                    │ • Forward Stepwise│                    │ • L1 Lasso Penalty│
│ • Model-Agnostic  │                    │ • High Compute    │                    │ • Intrinsic to Clf│
└───────────────────┘                    └───────────────────┘                    └───────────────────┘
```

1. **Filter Methods (Statistical Screening):**
   - Pairwise Pearson correlation revealed that `cb_person_cred_hist_length` is highly collinear with `person_age` ($r = 0.88$). Because credit history length is a direct mathematical consequence of adult age, retaining both introduces multicollinearity and inflates model variance. We safely pruned `cb_person_cred_hist_length`.
   - Mutual Information classification ranking confirmed `loan_percent_income` (0.342) and `loan_int_rate` (0.198) as the strongest model-agnostic indicators.
2. **Wrapper Methods (Recursive Feature Elimination - RFE):**
   - RFE iteratively trained an estimator and ranked features by coefficient magnitude. The top four selected features were `loan_percent_income`, `loan_int_rate`, `person_income`, and `person_emp_length`.
3. **Embedded Methods (Tree-Based Impurity Reduction):**
   - Gradient Boosting and Random Forest feature importance verified that `loan_percent_income` accounts for >38% of total split impurity reduction, followed by `loan_grade`, `loan_int_rate`, and `cb_person_default_on_file`.

---

## 7. Automated Pytest Suite (Stage 5)

Our test suite in `tests/test_app.py` executes 6 comprehensive test cases:

```
tests/test_app.py::test_health_check PASSED                              [ 16%]
tests/test_app.py::test_ui_loads PASSED                                  [ 33%]
tests/test_app.py::test_domain_logic_underwriting_sensibility PASSED     [ 50%]
tests/test_app.py::test_boundary_underage_applicant_returns_422 PASSED   [ 66%]
tests/test_app.py::test_boundary_negative_income_returns_422 PASSED      [ 83%]
tests/test_app.py::test_boundary_invalid_categorical_intent_returns_422 PASSED [100%]

======================= 6 passed in 10.78s =======================
```

### Domain-Logic Test Explanation
In compliance with the guidelines (analogous to 9.0 CGPA beating 5.5 CGPA):
- **Candidate A (Prime):** Age 38, Income $125,000, 11 yrs employment, Grade A, DTI 0.08, zero prior defaults.
- **Candidate B (Subprime):** Age 22, Income $20,000, 0.5 yrs employment, Grade F, DTI 0.70, prior default on file.
- **Assertion:** The test asserts that Candidate A's default probability is strictly lower than Candidate B's, and Candidate A is guaranteed an `APPROVED` decision.

---

## 8. Bonus Features (+5 Marks)

### Data Drift Monitoring (`drift_monitor.py`)
- Automatically reads real-time inference inputs from `data/prediction_logs.jsonl` and compares them against the training baseline `data/credit_risk_dataset.csv`.
- Executes Two-Sample **Kolmogorov-Smirnov (K-S) Tests** on numerical features and alerts if feature distribution p-value drops below $\alpha = 0.05$.
- Exports structured monitoring diagnostics to `data/drift_report.json`.

---

## 9. Frequently Asked Viva Questions

**Q1: Why this model over the others?**  
*Answer:* Gradient Boosting built on sequentially error-correcting decision trees yielded the highest F1-score (89.08%) and accuracy (94.15%) while maintaining balanced precision (88.57%) and recall (89.60%), avoiding the bias of Logistic Regression and the overfitting tendency of deep Random Forests.

**Q2: What happens if a feature arrives as NaN?**  
*Answer:* Our scikit-learn `Pipeline` incorporates dedicated `SimpleImputer` transformers (`median` for numerical attributes to resist outliers, `most_frequent` for categorical attributes) fitted exclusively on training data, safely imputing any runtime missing value without data leakage.

**Q3: Why two requirements files (`requirements.txt` vs `requirements-serve.txt`)?**  
*Answer:* To observe production MLOps best practices. Development requires heavy packages (MLflow, pytest, matplotlib, python-pptx), whereas the production Docker serving image only requires runtime essentials (FastAPI, uvicorn, pydantic, scikit-learn). This keeps the Docker image lean (~380MB), accelerates deployment, and minimizes security attack surfaces.

**Q4: How would you know the model needs retraining?**  
*Answer:* By executing `drift_monitor.py` on prediction logs. When macroeconomic shifts or customer demographics alter input distributions (e.g. inflation driving up DTI ratios, flagged by K-S test p-values < 0.05) or when ground-truth default rates diverge from predicted probabilities, automated retraining is triggered.
