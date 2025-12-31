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

print("### Query 1 Results: Churn Rate by Contract & Internet")
query1 = """
SELECT 
    Contract, 
    InternetService,
    COUNT(*) as Total,
    SUM(Churn) as Churned,
    ROUND(CAST(SUM(Churn) AS FLOAT) / COUNT(*) * 100, 2) as ChurnRate
FROM churn_data
GROUP BY Contract, InternetService
ORDER BY ChurnRate DESC
LIMIT 5
"""
print(run_query(query1).to_markdown(index=False))

print("\n### Query 2 Results: Top 5 High-Value Churned Customers")
query2 = """
SELECT 
    tenure, 
    Contract,
    MonthlyCharges,
    TotalCharges
FROM churn_data
WHERE Churn = 1
ORDER BY MonthlyCharges DESC
LIMIT 5
"""
print(run_query(query2).to_markdown(index=False))
