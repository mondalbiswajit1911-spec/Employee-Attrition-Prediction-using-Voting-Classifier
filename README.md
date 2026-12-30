# Employee Attrition Prediction using Voting Classifier

An end-to-end, beginner-friendly machine learning project that predicts whether an employee is likely to leave an organization (`Attrition = Yes`) or stay (`Attrition = No`) using Scikit-learn's **Voting Classifier** ensemble learning approach.

All Python implementation, exploratory data analysis (EDA), preprocessing pipelines, model training, evaluation , visualizations, and inference demonstrations are contained in  a single executable Jupyter Notebook: **[Employee_Attrition_Prediction.ipynb](Employee_Attrition_Prediction.ipynb)**.

---

## 1. Project Overview

Employee attrition creates significant financial and operational costs through recruitment, onboarding, training, and lost institutional knowledge. This project implements a supervised binary classification pipeline to identify turnover patterns and compare multiple machine learning algorithms combined through **Hard Voting** and **Soft Voting** ensembles.

## 2. Problem Statement

Given historical HR attributes (demographics, compensation, tenure, job satisfaction, work-life balance, overtime, travel frequency, and role details), accurately predict whether an employee will leave (`Yes`) or remain with the organization (`No`). Because attrition is an imbalanced classification problem, relying on accuracy alone can hide missed leavers (**false negatives**).

## 3. Project Objectives

- Thoroughly explore and visualize employee attrition patterns using Pandas, Matplotlib, and Seaborn.
- Build a leak-free Scikit-learn preprocessing pipeline (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `ColumnTransformer`, `Pipeline`).
- Train and evaluate five individual classification algorithms.
- Combine diverse algorithms using **Hard Voting**, **Equal-Weight Soft Voting**, and **Weighted Soft Voting** Classifiers.
- Compare models using balanced metrics (`Precision`, `Recall`, `F1-score`, `ROC-AUC`, `False Negatives`, and 5-fold Stratified Cross-Validation F1).
- Interpret key predictive features using Random Forest importances, Logistic Regression coefficients, and Permutation Importance.
- Demonstrate inference on clearly labeled hypothetical employee profiles.

## 4. Dataset Overview

- **File:** `HR_Employee_Attrition.csv`
- **Dimensions:** `1,470` rows × `35` columns
- **Missing Values:** `0`
- **Duplicate Records:** `0`
- **Target Variable:** `Attrition`
  - `No` (Stay): `1,233` employees (**83.88%**)
  - `Yes` (Leave): `237` employees (**16.12%**)
- **Encoding Note:** Loaded with `encoding="utf-8-sig"` to cleanly handle the UTF-8 BOM on the `Age` column.
- **Uninformative Columns Removed:**
  - Constant (zero-variance) columns: `EmployeeCount` (always `1`), `Over18` (always `Y`), `StandardHours` (always `80`)
  - Unique identifier column: `EmployeeNumber` (`1,470` unique IDs)
- **Retained Features:** `30` features (`23` numerical, `7` categorical).

## 5. Technologies Used

- **Python** (3.14)
- **NumPy** & **Pandas** — Data loading, cleaning, and analysis
- **Matplotlib** & **Seaborn** — Exploratory and evaluation visualizations
- **Scikit-learn** — Preprocessing pipelines, individual classifiers, `VotingClassifier`, cross-validation, metrics, and permutation importance
- **Jupyter Notebook** — Interactive documentation and execution

## 6. Machine Learning Workflow

1. Project Introduction & Problem Framing
2. Library Imports
3. Dataset Loading & Structural Inspection
4. Exploratory Data Analysis (13 visual & statistical analyses)
5. Leak-Free Data Preprocessing (`ColumnTransformer` + `Pipeline`)
6. Feature Selection & Stratified 80/20 Train-Test Split (`random_state=42`)
7. Individual ML Models (5 algorithms)
8. Voting Classifier Development (`Hard`, `Soft - Equal`, `Soft - Weighted [2,1,2]`)
9. Detailed Evaluation (Confusion Matrices, Classification Reports, ROC Curves)
10. Model Comparison & Selection
11. Feature Importance & Model Interpretation
12. Prediction Demo on Hypothetical Employee Profiles
13. Final Conclusion & Responsible Use Note

## 7. Exploratory Data Analysis (EDA)

The notebook includes visualizations and observations covering:
- Attrition count and percentage distribution (donut chart)
- Distributions of key numerical and categorical features
- Age distribution and Monthly Income comparison by attrition
- Attrition rates by Job Satisfaction and Work-Life Balance
- OverTime and Department-wise attrition stacked bar charts
- Job Role-wise attrition rate horizontal bar chart
- Numerical feature correlation heatmap (including binary attrition)
- Comparisons across Business Travel, Marital Status, Environment Satisfaction, and Years at Company

## 8. Data Preprocessing

All transformations are encapsulated inside Scikit-learn `Pipeline` objects fitted **strictly on training data** to prevent data leakage:
- **Numerical features (`23`):** `SimpleImputer(strategy="median")` → `StandardScaler()`
- **Categorical features (`7`):** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
- **Transformed training matrix shape:** `(1176, 51)`
- **Class imbalance handling:** `class_weight="balanced"` for estimators supporting class weights (Logistic Regression, Decision Tree, Random Forest, SVC).

## 9. Individual Machine Learning Algorithms

1. **Logistic Regression** (`max_iter=1000`, `class_weight="balanced"`)
2. **Decision Tree Classifier** (`max_depth=6`, `min_samples_leaf=5`, `class_weight="balanced"`)
3. **Random Forest Classifier** (`n_estimators=200`, `min_samples_leaf=2`, `class_weight="balanced"`)
4. **Support Vector Classifier (SVC)** (`kernel="rbf"`, `class_weight="balanced"`, `probability=True`)
5. **K-Nearest Neighbors (KNN)** (`n_neighbors=7`)

## 10. Voting Classifier Explanation

Scikit-learn's `VotingClassifier` combines predictions from three **diverse base estimators** (each wrapped inside its own preprocessing pipeline):
- **Logistic Regression** (linear boundary)
- **Random Forest Classifier** (tree-based bagging ensemble)
- **Support Vector Classifier** (RBF kernel margin classifier)

### Hard Voting vs. Soft Voting

| Feature | Hard Voting (`voting="hard"`) | Soft Voting (`voting="soft"`) |
| --- | --- | --- |
| How predictions combine | Majority vote of predicted class labels (`0`/`1`) | (Weighted) average of predicted probabilities (`predict_proba`) |
| Uses model confidence? | No | Yes |
| Supports `predict_proba` / ROC-AUC? | No | Yes |
| Supports estimator weights? | Yes | Yes (tested `[2, 1, 2]` vs. equal weights) |

## 11. Model Evaluation Metrics

Because `Attrition = Yes` represents only **16.12%** of employees, accuracy alone is insufficient. Models are evaluated using:
- **Accuracy**
- **Precision** (`Attrition = Yes`)
- **Recall** (`Attrition = Yes`) — critical because missing an employee likely to leave (**False Negative**) forfeits the chance for proactive retention support
- **F1-score** (`Attrition = Yes`) — primary ranking metric balancing Precision and Recall
- **ROC-AUC** — threshold-independent ranking metric (for probability-capable models)
- **5-fold Stratified Cross-Validation F1-score** & **Train vs. Test F1** (to inspect overfitting)

## 12. Actual Model Comparison Results

Test set size: `294` employees (`47` actual `Attrition = Yes` cases, `247` actual `Attrition = No` cases).

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Voting Classifier (Soft - Equal)** | **0.8673** | **0.6000** | 0.5106 | **0.5517** | **0.8212** |
| Voting Classifier (Hard) | 0.8367 | 0.4915 | 0.6170 | 0.5472 | N/A |
| SVC (RBF) | 0.8333 | 0.4833 | 0.6170 | 0.5421 | 0.8160 |
| Voting Classifier (Soft - Weighted [2,1,2]) | 0.8571 | 0.5581 | 0.5106 | 0.5333 | 0.8209 |
| Logistic Regression | 0.7517 | 0.3488 | **0.6383** | 0.4511 | 0.8032 |
| Random Forest | 0.8265 | 0.4524 | 0.4043 | 0.4270 | 0.7931 |
| Decision Tree | 0.7381 | 0.2973 | 0.4681 | 0.3636 | 0.6178 |
| KNN (k=7) | 0.8401 | 0.5000 | 0.1064 | 0.1754 | 0.6144 |

### Overfitting & Business Impact Diagnostics

| Model | Train F1 | 5-Fold CV F1 (Mean ± Std) | Test F1 | False Negatives (out of 47) |
| --- | :---: | :---: | :---: | :---: |
| Voting Classifier (Soft - Equal) | 0.8832 | 0.5886 ± 0.0552 | 0.5517 | 23 |
| Voting Classifier (Hard) | 0.8431 | 0.5814 ± 0.0369 | 0.5472 | 18 |
| SVC (RBF) | 0.8276 | 0.5680 ± 0.0427 | 0.5421 | 18 |
| Voting Classifier (Soft - Weighted [2,1,2]) | 0.8543 | **0.6014 ± 0.0562** | 0.5333 | 23 |
| Logistic Regression | 0.5419 | 0.4925 ± 0.0337 | 0.4511 | **17** |
| Random Forest | 0.9794 | 0.4841 ± 0.0835 | 0.4270 | 28 |
| Decision Tree | 0.6263 | 0.3916 ± 0.0377 | 0.3636 | 25 |
| KNN (k=7) | 0.3419 | 0.1474 ± 0.0950 | 0.1754 | 42 |

**Best-Performing Model:** `Voting Classifier (Soft - Equal)` achieved the highest **Test F1-score (`0.5517`)**, **ROC-AUC (`0.8212`)**, **Accuracy (`0.8673`)**, and **Precision (`0.6000`)** across all evaluated models. When minimizing missed leavers is prioritized over precision, **Hard Voting** (`Recall = 0.6170`, `18` false negatives) or **Logistic Regression** (`Recall = 0.6383`, `17` false negatives) offers stronger recall.

## 13. Key Findings

- **Overtime** (`OverTime = Yes`) is consistently one of the strongest predictors associated with higher attrition.
- **Role, Travel & Demographics:** Sales Representatives, Laboratory Technicians, frequent travelers (`Travel_Frequently`), and single employees show higher observed turnover rates.
- **Compensation & Tenure:** `TotalWorkingYears` (`r = -0.171`), `JobLevel` (`r = -0.169`), `YearsInCurrentRole` (`r = -0.161`), `MonthlyIncome` (`r = -0.160`), `Age` (`r = -0.159`), and `YearsWithCurrManager` (`r = -0.156`) are negatively correlated with binary attrition.
- **Satisfaction & Balance:** Employees with low `JobSatisfaction`, low `EnvironmentSatisfaction`, or poor `WorkLifeBalance` show noticeably higher attrition rates.
- *Note: Predictive associations do not prove causation.*

## 14. How to Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

## 15. How to Run the Notebook

1. Ensure `HR_Employee_Attrition.csv` is in the same directory as `Employee_Attrition_Prediction.ipynb`.
2. Launch Jupyter:
   ```bash
   jupyter notebook Employee_Attrition_Prediction.ipynb
   ```
3. Click **Kernel → Restart & Run All** to execute every cell sequentially.

## 16. Repository Structure

```text
.
├── Employee_Attrition_Prediction.ipynb   # Complete executable ML notebook
├── README.md                             # Project documentation & results
└── HR_Employee_Attrition.csv             # Original dataset (kept intact)
```

## 17. Limitations

- **Single snapshot:** The dataset captures one point in time rather than longitudinal trends.
- **Small positive test sample:** Only `47` positive (`Attrition = Yes`) cases appear in the 20% test split, so individual metric values carry natural variance.
- **Default probability threshold (`0.50`):** Threshold tuning was not performed in this baseline notebook.
- **Missing external factors:** External job market demand, manager-specific dynamics, and market salary benchmarks are not present.

## 18. Future Improvements

- Hyperparameter tuning via nested `GridSearchCV` / `RandomizedSearchCV`.
- Decision threshold optimization using Precision-Recall curves aligned with HR retention budget.
- Evaluating gradient boosting models (e.g., `HistGradientBoostingClassifier`, XGBoost, LightGBM).
- Exploring SMOTE strictly inside training folds using `imblearn.pipeline.Pipeline`.
- Adding SHAP local explanations for individual employee predictions.

---

> **Responsible Use Notice:** Attrition predictions are intended solely to support **human-reviewed retention initiatives** (such as workload reviews, career coaching, or compensation benchmarking), never to automatically determine employment decisions. Employee data must be handled confidentially, and models should be audited for potential bias across demographic groups before any real-world use.
Co-Authored-By: Claude Code <noreply@anthropic.com>
