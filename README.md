# No-Churn Telecom: Customer Churn Prediction (PM-PR-0017)

A machine learning project that predicts customer churn for a European telecom operator, creates churn risk scores, and builds a `CHURN-FLAG` (YES/NO) for retention campaigns.

## Business Problem

No-Churn Telecom's churn rate is well above 10% because of strong competition. The company wants to:

1. Understand which variables influence customers to leave
2. Create churn risk scores to drive retention campaigns
3. Create a `CHURN-FLAG` variable (YES = 1, NO = 0) so offer emails can target likely churners

The output can also help customer care, request fulfilment and automatic high-priority ticket handling.

## Dataset

- **Source:** MySQL database `project_telecom`, table `telecom_churn_data`
- **Size:** 243,553 customers, 14 columns
- **Target:** `churn` (0 = stayed, 1 = churned)
- **Class balance:** about 20% churned (48,827) vs 80% stayed (194,726)

| Column | Description |
|---|---|
| customer_id | Unique customer ID (dropped) |
| telecom_partner | Operator (Airtel, BSNL, Reliance Jio, Vodafone) |
| gender, age | Customer demographics |
| state, city, pincode | Location (pincode dropped) |
| date_of_registration | Registration date (converted to `tenure_days`) |
| num_dependents | Number of dependents |
| estimated_salary | Estimated salary |
| calls_made, sms_sent, data_used | Usage details |
| churn | Target variable |

## Project Workflow

1. **Data loading:** read from MySQL with SQLAlchemy and PyMySQL (password entered at runtime, never stored)
2. **Data quality checks:** no missing values or duplicates; found negative values in `calls_made` (6,713), `sms_sent` (7,375) and `data_used` (6,050)
3. **Data cleaning:** negatives replaced with 0, identifier columns dropped, registration date converted to `tenure_days`
4. **Analysis:** churn rate by partner, gender, city, state, age group and data usage
5. **Preprocessing:** one-hot encoding (44 columns), stratified 80/20 train-test split, scaling for Logistic Regression
6. **Modeling:** 8 models compared (Dummy baseline, Logistic Regression, Naive Bayes, Decision Tree, Random Forest, Hist Gradient Boosting, LightGBM, XGBoost)
7. **Validation:** 5-fold stratified cross-validation
8. **Tuning:** GridSearchCV (Logistic Regression) and RandomizedSearchCV (LightGBM, Random Forest)
9. **Final evaluation:** unseen test data, ROC curve, confusion matrix, bootstrap confidence interval, decile (risk group) analysis
10. **Sanity test:** added an artificial signal column to confirm the pipeline works
11. **Deliverables:** churn risk score (0-100), risk level (Low/Medium/High), `CHURN-FLAG`, campaign list, ticket priority and recommended action

## Key Results

| Check | Result |
|---|---|
| Test ROC-AUC (all models) | about 0.50, same as the Dummy baseline |
| 5-fold CV mean ROC-AUC | LightGBM 0.5061, XGBoost 0.5034, Random Forest 0.5004, Decision Tree 0.4977, Logistic Regression 0.4909 |
| Tuned LightGBM test ROC-AUC | 0.4997 (95% CI: 0.4939 to 0.5066, includes 0.5) |
| Strongest correlation with churn | 0.0052 |
| Churn rate by partner | 19.86% to 20.37% |
| Churn rate by predicted risk group | about 20% in every group |
| Sanity test with artificial signal | ROC-AUC 0.76, so the pipeline works |

## Key Findings

- Customers who churn look almost identical to customers who stay across every available variable.
- No model performs better than random guessing, even after cross-validation and tuning.
- The sanity test shows the code is correct, so the weak result comes from the **data**, which carries almost no information about churn.
- The risk score and `CHURN-FLAG` were created as the brief asks, but they **cannot separate churners from non-churners** on this dataset.

## Recommendations

Do not use these scores for real campaigns yet. Before going live, the company should:

1. Collect more informative data: customer-service calls, complaints, billing and plan details, network quality
2. Run a pilot with a control group and compare churn between targeted and non-targeted customers
3. Use the model only if the High-risk group churns clearly more than the Low-risk group

## Business Use Cases

| Use case | How it is used |
|---|---|
| Retention email campaigns | Customers with `CHURN-FLAG = YES` receive offers |
| Customer care | High-risk customers get proactive calls |
| Request fulfilment | High-risk requests are handled first |
| Ticket prioritisation | High-risk tickets are marked High priority |
| Monitoring | Track churn by risk level monthly and retrain with new data |

## Tech Stack

- Python, Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn, LightGBM, XGBoost
- SQLAlchemy, PyMySQL, MySQL
- Jupyter Notebook

## How to Run

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
pip install pandas numpy matplotlib seaborn scikit-learn lightgbm xgboost sqlalchemy pymysql
jupyter notebook No_Churn_Telecom.ipynb
```

The notebook reads from a MySQL database and asks for the password when you run it. If you do not have database access, use the saved `telecom_churn_data.csv` backup and replace the SQL loading cell with `pd.read_csv("telecom_churn_data.csv")`.

## Project Structure

```
├── No_Churn_Telecom.ipynb       # Full analysis and modeling notebook
├── telecom_churn_data.csv       # Local data backup (if included)
├── churn_scores_and_flags.csv   # Output: scores, flags, campaign list
└── README.md
```

## Author

**Bhavani**
B.Tech CSE | Aspiring Data Analyst
[LinkedIn](https://linkedin.com/in/bhavani-saragandla-5b3221257) | [GitHub](https://github.com/bhavanisaragandla)
