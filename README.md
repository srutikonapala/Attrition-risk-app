# Employee Attrition Prediction and Risk Scoring System

A machine learning project that predicts which employees are most likely to leave and gives each one a risk score from 0 to 100.

**Live app:** https://attrition-risk-app-g8ybhfjayduuxcuvq6v4yd.streamlit.app/

## Business problem
HR teams can see how many people leave, but not which specific employees are most likely to leave next. This project scores every employee so HR can act early.

## Data
- 1,470 employees, 31 columns (IBM HR Analytics style data)
- 16% of employees left (237), so the classes are imbalanced

## Method
1. Cleaned and encoded the data (one-hot encoding for categories, scaling for numbers)
2. Trained Logistic Regression and Random Forest, with class weights to handle imbalance
3. Compared models on recall, precision, F1 and ROC-AUC (not accuracy alone)
4. Chose the model with the best ROC-AUC and recall, and converted its predicted probability into a risk score
5. Scored every employee with cross-validation, so no one is scored by a model that saw their own record
6. Grouped scores into Low (0-30), Medium (31-60) and High (61-100)

## Results
| Model | ROC-AUC | Recall |
|---|---|---|
| Logistic Regression | 0.80 | 64% |
| Random Forest | 0.79 | 51% |

| Risk band | Employees | Actually left |
|---|---|---|
| Low | 750 | 4% |
| Medium | 367 | 16% |
| High | 353 | 43% |

Top drivers: monthly income, age, overtime, total working years, years at company.

## App
The Streamlit app has two tabs:
- Predict one employee: enter details and get a risk score and band with a suggested action
- Company dashboard: attrition by department, overtime and job role, plus a list of high-risk employees

## Tools
Python, pandas, scikit-learn, Streamlit, Excel, Power BI

## Limitations
Scores show who is at higher risk, not who will definitely leave. The model should support HR conversations, not replace judgment.
