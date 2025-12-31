import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.cluster import KMeans
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc

# Set style
plt.style.use('seaborn-v0_8-whitegrid')

# Create images directory
if not os.path.exists('images'):
    os.makedirs('images')

print("Loading data...")
try:
    df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
except FileNotFoundError:
    print("Error: Dataset not found.")
    exit()

# Data Cleaning
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'].fillna(0, inplace=True)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
target = 'Churn'

print("Generating plots...")

# 1. Churn Distribution
plt.figure(figsize=(6, 4))
churn_counts = df['Churn'].value_counts()
plt.bar(['No Churn (0)', 'Churn (1)'], churn_counts.values, color=['#2ca02c', '#d62728'])
plt.title('Churn vs Non-Churn Distribution', fontsize=14)
plt.ylabel('Number of Customers')
plt.grid(axis='y', alpha=0.3)
plt.savefig('images/churn_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 2. Tenure Histogram
plt.figure(figsize=(10, 6))
plt.hist([df[df['Churn']==0]['tenure'], df[df['Churn']==1]['tenure']], 
         bins=30, stacked=False, color=['green', 'red'], label=['No Churn', 'Churn'], alpha=0.7)
plt.title('Histogram of Tenure split by Churn', fontsize=14)
plt.xlabel('Tenure (Months)')
plt.ylabel('Frequency')
plt.legend()
plt.grid(alpha=0.3)
plt.savefig('images/tenure_histogram.png', dpi=300, bbox_inches='tight')
plt.close()

# 3. Monthly Charges Boxplot
plt.figure(figsize=(8, 5))
plt.boxplot([df[df['Churn']==0]['MonthlyCharges'], df[df['Churn']==1]['MonthlyCharges']], 
            labels=['No Churn', 'Churn'], patch_artist=True, 
            boxprops=dict(facecolor='lightblue', color='blue'),
            medianprops=dict(color='red'))
plt.title('Box Plot of Monthly Charges by Churn', fontsize=14)
plt.ylabel('Monthly Charges ($)')
plt.grid(alpha=0.3)
plt.savefig('images/monthly_charges_boxplot.png', dpi=300, bbox_inches='tight')
plt.close()

# 4. Contract Type Stacked Bar
contract_churn = df.groupby(['Contract', 'Churn']).size().unstack()
ax = contract_churn.plot(kind='bar', stacked=True, figsize=(8, 5), color=['green', 'red'], alpha=0.8)
plt.title('Stacked Bar Chart of Contract Type vs Churn', fontsize=14)
plt.xlabel('Contract Type')
plt.ylabel('Number of Customers')
plt.legend(['No Churn', 'Churn'], bbox_to_anchor=(1.05, 1), loc='upper left')
plt.xticks(rotation=0)
plt.grid(axis='y', alpha=0.3)
plt.savefig('images/contract_churn_stacked.png', dpi=300, bbox_inches='tight')
plt.close()

# 5. Payment and Internet Service
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
payment_churn = df.groupby('PaymentMethod')['Churn'].mean().sort_values()
axes[0].barh(payment_churn.index, payment_churn.values, color='skyblue')
axes[0].set_title('Churn Rate by Payment Method')
axes[0].set_xlabel('Churn Rate')
axes[0].grid(axis='x', alpha=0.3)

internet_churn = df.groupby('InternetService')['Churn'].mean().sort_values()
axes[1].bar(internet_churn.index, internet_churn.values, color='orange')
axes[1].set_title('Churn Rate by Internet Service')
axes[1].set_ylabel('Churn Rate')
axes[1].grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('images/payment_internet_churn.png', dpi=300, bbox_inches='tight')
plt.close()

# 6. Correlation Heatmap
plt.figure(figsize=(10, 6))
numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']
corr_matrix = df[numerical_cols].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Correlation Heatmap', fontsize=14)
plt.savefig('images/correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()

# 7. Revenue at Risk
revenue_at_risk = df[df['Churn'] == 1]['MonthlyCharges'].sum()
total_revenue = df['MonthlyCharges'].sum()
plt.figure(figsize=(6, 6))
plt.pie([total_revenue - revenue_at_risk, revenue_at_risk], labels=['Retained Revenue', 'Lost Revenue'], 
        autopct='%1.1f%%', colors=['#66b3ff', '#ff9999'], startangle=90, explode=(0, 0.1))
plt.title('Monthly Revenue Distribution')
plt.savefig('images/revenue_at_risk.png', dpi=300, bbox_inches='tight')
plt.close()

# 8. Feature Importance (Simple Model)
print("Training simple model for feature importance...")
categorical_cols = df.select_dtypes(include=['object']).columns
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
scaler = StandardScaler()
cols_to_scale = ['tenure', 'MonthlyCharges', 'TotalCharges']
df_encoded[cols_to_scale] = scaler.fit_transform(df_encoded[cols_to_scale])

X = df_encoded.drop('Churn', axis=1)
y = df_encoded['Churn']
log_reg = LogisticRegression(random_state=42, max_iter=1000)
log_reg.fit(X, y)

weights = pd.Series(log_reg.coef_[0], index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(10, 8))
weights.iloc[:10].plot(kind='barh', color='green')
plt.title('Top 10 Positive Features (Churn Drivers)')
plt.xlabel('Coefficient Value')
plt.tight_layout()
plt.savefig('images/feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()

# 9. Customer Segments (Clustering)
print("Generating customer segments (K-Means)...")
X_cluster = df[['tenure', 'MonthlyCharges', 'TotalCharges']].copy()
scaler_cluster = StandardScaler()
X_cluster_scaled = scaler_cluster.fit_transform(X_cluster)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_cluster_scaled)
df['Cluster'] = clusters

plt.figure(figsize=(10, 6))
sns.scatterplot(x='tenure', y='MonthlyCharges', hue='Cluster', data=df, palette='viridis', alpha=0.6)
plt.title('Customer Segments (Tenure vs Monthly Charges)')
plt.savefig('images/customer_segments.png', dpi=300, bbox_inches='tight')
plt.close()

plt.savefig('images/customer_segments.png', dpi=300, bbox_inches='tight')
plt.close()

# 10. ROC-AUC Curve (Advanced ML)
print("Generating ROC-AUC Curve...")
# Re-prep data for ML
X = df_encoded.drop('Churn', axis=1)
y = df_encoded['Churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# SMOTE
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# Models
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(random_state=42),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
}

plt.figure(figsize=(10, 8))
for name, model in models.items():
    model.fit(X_train_resampled, y_train_resampled)
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC-AUC Curve Comparison')
plt.legend(loc="lower right")
plt.savefig('images/roc_curve.png', dpi=300, bbox_inches='tight')
plt.close()

print("All images generated successfully in 'images/' folder.")
