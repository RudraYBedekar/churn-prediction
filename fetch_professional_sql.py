import pandas as pd
import sqlite3

# Load data
try:
    df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
except FileNotFoundError:
    print("Error: Dataset not found.")
    exit()

# Preprocess for SQL
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'].fillna(0, inplace=True)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

conn = sqlite3.connect(':memory:')
df.to_sql('churn_data', conn, index=False, if_exists='replace')

def run_query(query):
    return pd.read_sql_query(query, conn)

print("### Query 3: Lifetime Value (LTV)")
query3 = """
SELECT 
    Contract, 
    ROUND(AVG(TotalCharges), 2) as AvgLifetimeValue,
    ROUND(AVG(MonthlyCharges), 2) as AvgMonthlySpend
FROM churn_data
WHERE Churn = 0
GROUP BY Contract
ORDER BY AvgLifetimeValue DESC
"""
print(run_query(query3).to_markdown(index=False))

print("\n### Query 4: Tenure Cohorts")
query4 = """
SELECT 
    CASE 
        WHEN tenure <= 6 THEN '0-6 Months'
        WHEN tenure <= 12 THEN '6-12 Months'
        WHEN tenure <= 24 THEN '1-2 Years'
        ELSE 'Over 2 Years'
    END as TenureCohort,
    COUNT(*) as Total,
    SUM(Churn) as Churned,
    ROUND(CAST(SUM(Churn) AS FLOAT) / COUNT(*) * 100, 1) as ChurnRate
FROM churn_data
GROUP BY TenureCohort
ORDER BY ChurnRate DESC
"""
print(run_query(query4).to_markdown(index=False))

print("\n### Query 5: Tech Support Impact")
query5 = """
SELECT 
    TechSupport,
    COUNT(*) as Count,
    ROUND(CAST(SUM(Churn) AS FLOAT) / COUNT(*) * 100, 1) as ChurnRate
FROM churn_data
WHERE InternetService != 'No'
GROUP BY TechSupport
ORDER BY ChurnRate DESC
"""
print(run_query(query5).to_markdown(index=False))
