# customer-churn-prediction
# Customer Churn Prediction

An end-to-end machine learning project that predicts whether a telecom customer is likely to cancel their subscription (churn) and identifies the key behavioral and contract factors driving attrition.

## Problem Statement
Acquiring a new customer is significantly more expensive than retaining an existing one. The goal of this project is to build a classification pipeline that flags high-risk customers before they leave, enabling retention teams to intervene with targeted offers. Because churned customers represent a minority of the customer base (~26.5%), the focus is on maximizing **Recall** and **ROC-AUC / PR-AUC** rather than relying on accuracy alone.

## Dataset
- **Source:** [IBM Telco Customer Churn Dataset (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size:** 7,043 customer records, 21 features (demographics, account tenure, contract type, payment method, subscribed services, monthly/total charges, and `Churn` target).

## Technologies Used
- **Language:** Python
- **Data Manipulation & Visualization:** Pandas, NumPy, Matplotlib, Seaborn
- **Machine Learning & Explainability:** Scikit-learn, XGBoost, SHAP
- **Model Serialization:** Joblib
- **Environment:** Google Colab

## Workflow & Data Preprocessing
1. **Data Cleaning:** Removed the non-predictive `customerID` column, converted `TotalCharges` from string to numeric, and imputed blank entries (new customers with `tenure == 0`) with `0`.
2. **Exploratory Data Analysis (EDA):** Analyzed churn distribution across contract types, monthly charges, and customer tenure.
3. **Leakage-Free Pipeline:** Performed an 80/20 stratified train-test split *before* fitting any transformers. Used `ColumnTransformer` to apply `StandardScaler` to numerical features (`tenure`, `MonthlyCharges`, `TotalCharges`) and `OneHotEncoder(handle_unknown="ignore")` to categorical features.
4. **Class Imbalance Handling:** Applied `class_weight="balanced"` (for Scikit-learn models) and `scale_pos_weight` (for XGBoost) to penalize missed churn cases.

## Model Comparison
Four classification algorithms were trained and evaluated on the held-out test set:

 Model               |   Precision |   Recall |   F1 Score |   ROC-AUC |   PR-AUC |
|:--------------------|------------:|---------:|-----------:|----------:|---------:|
| XGBoost             |      0.5255 |   0.7995 |     0.6341 |    0.843  |   0.6607 |
| Logistic Regression |      0.5043 |   0.7834 |     0.6136 |    0.8415 |   0.6325 |
| Random Forest       |      0.5471 |   0.7139 |     0.6195 |    0.84   |   0.6516 |
| Decision Tree       |      0.5069 |   0.7888 |     0.6172 |    0.8284 |   0.6157 |

## Key Insights & Explainability (SHAP)
Using SHAP feature importance on the trained tree model, the strongest drivers of customer churn are:
- **Contract Type:** Month-to-month contracts have a substantially higher churn rate than one-year or two-year contracts.
- **Tenure:** Newer customers are at the highest risk of leaving; churn drops sharply as tenure increases.
- **Monthly Charges & Internet Service:** Higher monthly bills—particularly among Fiber Optic subscribers—correlate strongly with churn.

## Repository Structure
```text
customer-churn-prediction/
├── notebooks/
│   └── customer_churn_prediction.ipynb   # Full EDA, preprocessing, training & SHAP analysis
├── churn_model.pkl                       # Saved best-performing Scikit-learn pipeline
├── requirements.txt                      # Python dependencies
└── README.md                             # Project documentation

```

## How to Run Locally
1. Clone the repository:
   ```bash
   git clone https://github.com/Stratbuilds/customer-churn-prediction.git
   cd customer-churn-prediction
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from Kaggle and place it in the project directory.
4. Open and run `notebooks/customer_churn_prediction.ipynb` in Jupyter Notebook or Google Colab.
