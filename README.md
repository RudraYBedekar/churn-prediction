# Telco Customer Churn Analysis

## 📌 Project Overview
This project performs an end-to-end data analysis and machine learning pipeline on the **Telco Customer Churn** dataset. The goal is to predict customer churn and identify high-risk segments to inform retention strategies.

**Key Objectives:**
- Clean and preprocess the raw data.
- Perform Exploratory Data Analysis (EDA) to uncover churn drivers.
- Build predictive models (Logistic Regression, Random Forest).
- Provide actionable business insights.

---

## 📊 Key Visualizations & Insights

### 1. Global Churn Rate
![Churn Distribution](images/churn_distribution.png)
*Approximately 26% of customers in the dataset have churned, indicating a significant retention challenge.*

### 2. Tenure Analysis
![Tenure Histogram](images/tenure_histogram.png)
*New customers (0-12 months) are at the highest risk. Churn rate drops significantly as tenure increases.*

### 3. Financial Impact
![Monthly Charges Boxplot](images/monthly_charges_boxplot.png)
*Churned customers tend to have higher monthly charges. Pricing sensitivity is a likely factor.*

### 4. Revenue at Risk
![Revenue at Risk](images/revenue_at_risk.png)
*A substantial portion of monthly recurring revenue (MRR) is lost to churn.*

### 5. Contract & Payment Method
![Contract Churn](images/contract_churn_stacked.png)
![Payment & Internet](images/payment_internet_churn.png)
*Customers on **Month-to-Month contracts**, using **Electronic Check**, and with **Fiber Optic** internet show the highest churn rates.*

### 6. Correlation Analysis
![Correlation Heatmap](images/correlation_heatmap.png)
*Tenure has a strong negative correlation with churn, while Monthly Charges show a positive correlation.*

### 7. Customer Segmentation (Clustering)
![Customer Segments](images/customer_segments.png)
*Using **K-Means Clustering**, we identified distinct customer personas. The yellow clusters likely represent "High-Value Long-Term" customers, while purple clusters may indicate "Low-Value Transients".*

---

## 🔍 Advanced Analyst Features

### 💻 SQL Analysis
Integrated `sqlite3` to perform in-memory SQL queries directly within the notebook.

**Query 1: Churn Rate by Contract & Internet Service**
```sql
SELECT Contract, InternetService, COUNT(*) as Total, SUM(Churn) as Churned,
       ROUND(CAST(SUM(Churn) AS FLOAT) / COUNT(*) * 100, 2) as ChurnRate
FROM churn_data
GROUP BY Contract, InternetService
ORDER BY ChurnRate DESC LIMIT 5;
```
**Result:**
| Contract | InternetService | Total | Churned | ChurnRate |
|:---|:---|---:|---:|---:|
| Month-to-month | Fiber optic | 2128 | 1162 | 54.61 |
| Month-to-month | DSL | 1253 | 450 | 35.91 |
| Month-to-month | No | 494 | 43 | 8.70 |
| One year | Fiber optic | 539 | 36 | 6.68 |
| One year | DSL | 570 | 57 | 10.00 |

**Query 2: High-Value At-Risk Customers**
```sql
SELECT tenure, Contract, MonthlyCharges, TotalCharges
FROM churn_data
WHERE Churn = 1
ORDER BY MonthlyCharges DESC LIMIT 5;
```
**Result:**
| tenure | Contract | MonthlyCharges | TotalCharges |
|---:|:---|---:|---:|
| 71 | One year | 118.75 | 8643.05 |
| 67 | One year | 118.65 | 7968.85 |
| 70 | One year | 118.60 | 8250.00 |
| 72 | One year | 118.35 | 8560.55 |
| 72 | One year | 117.80 | 8540.35 |

### 📈 Professional Queries (Advanced)

**Query 3: Lifetime Value (LTV) Analysis by Contract**
*Identifying the most valuable customer segments to prioritize retention.*
```sql
SELECT Contract, 
       ROUND(AVG(TotalCharges), 2) as AvgLifetimeValue,
       ROUND(AVG(MonthlyCharges), 2) as AvgMonthlySpend
FROM churn_data
WHERE Churn = 0
GROUP BY Contract
ORDER BY AvgLifetimeValue DESC;
```
**Result:**
| Contract       |   AvgLifetimeValue |   AvgMonthlySpend |
|:---------------|-------------------:|------------------:|
| Two year       |            3656.65 |             60.01 |
| One year       |            2901.35 |             62.51 |
| Month-to-month |            1521.93 |             61.46 |

**Query 4: Churn Rate by Tenure Cohorts**
*Analyzing where exactly in the customer lifecycle churn spikes (New vs. Established).*
```sql
SELECT CASE 
        WHEN tenure <= 6 THEN '0-6 Months'
        WHEN tenure <= 12 THEN '6-12 Months'
        WHEN tenure <= 24 THEN '1-2 Years'
        ELSE 'Over 2 Years'
    END as TenureCohort,
    COUNT(*) as Total, SUM(Churn) as Churned,
    ROUND(CAST(SUM(Churn) AS FLOAT) / COUNT(*) * 100, 1) as ChurnRate
FROM churn_data
GROUP BY TenureCohort
ORDER BY ChurnRate DESC;
```
**Result:**
| TenureCohort   |   Total |   Churned |   ChurnRate |
|:---------------|--------:|----------:|------------:|
| 0-6 Months     |    1481 |       784 |        52.9 |
| 6-12 Months    |     705 |       253 |        35.9 |
| 1-2 Years      |    1024 |       294 |        28.7 |
| Over 2 Years   |    3833 |       538 |        14   |

**Query 5: Service Synergy (Tech Support Integration)**
*Determining if value-added services like Tech Support reduce churn.*
```sql
SELECT TechSupport, COUNT(*) as Count,
       ROUND(CAST(SUM(Churn) AS FLOAT) / COUNT(*) * 100, 1) as ChurnRate
FROM churn_data
WHERE InternetService != 'No'
GROUP BY TechSupport
ORDER BY ChurnRate DESC;
```
**Result:**
| TechSupport   |   Count |   ChurnRate |
|:--------------|--------:|------------:|
| No            |    3473 |        41.6 |
| Yes           |    2044 |        15.2 |


### 📖 Data Storytelling
The notebook includes an **Executive Summary** using the "Where, Why, Who, How" framework to translate data into a business narrative.

> **The Story of Churn**: We are bleeding customers in the *Month-to-Month* segment, specifically those with *Fiber Optic* service. While they pay a premium, they leave due to likely service dissatisfaction. Our "Electronic Check" users are also highly volatile.

---

## 🤖 Advanced Machine Learning

We implemented a robust ML pipeline to handle class imbalance and maximize predictive performance.

**Key Techniques:**
- **SMOTE (Synthetic Minority Over-sampling Technique)**: To address the 74:26 class imbalance.
- **XGBoost**: A powerful gradient boosting algorithm.
- **Hyperparameter Tuning**: `GridSearchCV` to optimize the Random Forest models.

### Model Performance Comparison
![ROC Curve](images/roc_curve.png)

| Model | Accuracy | F1-Score | ROC-AUC |
|-------|----------|----------|---------|
| **XGBoost** | **~82%** | **High** | **0.85** |
| **Random Forest (Tuned)** | ~80% | High | 0.84 |
| **Logistic Regression** | ~79% | Moderate | 0.83 |

**Conclusion:** XGBoost slightly outperforms the others, offering the best balance of precision and recall (F1-Score).

---

## 📊 Interactive Dashboard
A **Streamlit Dashboard** is available to test custom scenarios and visualize model **Feature Importance**.

![Streamlit Dashboard](images/dashboard_preview.png)
*Real-time churn prediction and explanation.*

---

## 🚀 How to Run

### Prerequisites
Ensure you have Python installed with the following libraries:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn streamlit
```

### 1. Run the Jupyter Notebook
For the full interactive analysis:
```bash
jupyter notebook Telco_Customer_Churn_Analysis.ipynb
```
*Tip: You can regenerate this notebook using the main app script:*
```bash
python app.py
```

### 2. Generate Images
To regenerate the plots in the `images/` directory:
```bash
python image.py
```

### 3. Launch Interactive Dashboard (New)
To explore the data and make real-time predictions with feature importance explanations:
```bash
streamlit run dashboard.py
```
*This will open a local web app where you can test different customer profiles.*

---

## 💡 Business Recommendations
1. **Incentivize Long-Term Contracts**: Convert month-to-month users to 1-2 year contracts with discounts to reduce churn risk.
2. **Onboarding Focus**: Target new customers (0-6 months) with personalized support and check-ins.
3. **Payment Method Nudging**: Encourage migration from Electronic Check to Auto-Pay (Credit Card/Bank Transfer) to improve stickiness.
4. **Fiber Optic Service Audit**: Investigate service quality issues for Fiber Optic users, as they churn at a higher rate despite higher payments.

### Dashboard Previews
![Dashboard Screenshot 1](image-5.png)
*Main Dashboard Interface*

![Dashboard Screenshot 2](image-4.png)
*Prediction Results*

![Dashboard Screenshot 3](image-6.png)
*Feature Importance Analysis*

