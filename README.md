# DSA-capstone-project-Financial-Stress-Analysis-
A data science and machine learning project focused on exploring financial stress patterns, identifying key contributing factors, and developing predictive models to understand financial stress using Python.

# Predicting Financial Stress from Mobile Money Transactions

Capstone project for the DSA Data Science & Machine Learning programme.
A machine learning model that predicts which mobile money customers are likely to experience
liquidity stress in the next 30 days, using six months of transaction history.

## Problem and Data
- **Goal:** predict `liquidity_stress_next_30d` (1 = stressed, 0 = not stressed).
- **Data:** 40,000 customers, 184 columns (customer profile, monthly activity across 7 transaction
  categories, and monthly average balances). About 15% of customers are stressed.
- **Evaluation:** Log Loss (60%) and ROC-AUC (40%).
  

## Approach
1. **Data cleaning:** checked for negative and unrealistic values, missing values and duplicates.
2. **EDA:** five business questions on stress rates, activity, balances and cash flow.
3. **Feature engineering:** 19 new features (balance trends, inflow/outflow pressure, liquidity cover,
   activity trend, spending mix), built inside a reusable function.
4. **Preparation:** one-hot encoding, stratified 80/20 split, log transform and standardisation
   (fitted on training data only) for Logistic Regression.
5. **Modelling:** Logistic Regression, Random Forest and Gradient Boosting, with class-weight
   testing for imbalance and 5-fold cross-validation.
6. **Evaluation:** test-set metrics, permutation importance and a risk-group probability check.

## Results

| Model | Test Log Loss | Test ROC-AUC |
|---|---|---|
| Baseline (15% for everyone) | 0.4227 | 0.500 |
| Logistic Regression | 0.3004 | 0.855 |
| Random Forest | 0.2926 | 0.883 |
| **Gradient Boosting** | **0.2558** | **0.903** |

Cross-validation confirmed the ranking (Gradient Boosting: Log Loss 0.2498 ± 0.0047, ROC-AUC 0.9062 ± 0.0044).

## Key Findings
- The *direction* of behaviour matters more than its level. The strongest predictors were the
  balance trend (recent three months vs previous three), the shift in outflow-to-inflow ratio,
  and the recent outflow-to-inflow ratio.
- Class weights did not improve ranking and distorted predicted probabilities, which hurts Log Loss.
- The top 20% of customers by predicted risk contain roughly 72% of stressed customers,
  and the predicted probabilities closely match actual stress rates.

## Repository Structure
```
├── Financial_Stress_Project.ipynb   # full analysis: cleaning, EDA, features, models
├── figures/                         # charts used in the notebook
├── requirements.txt
└── README.md
```


## Tools
Python, Jupyter Notebook, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Git/GitHub.

