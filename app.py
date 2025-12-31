import json
import os

notebook_filename = "Telco_Customer_Churn_Analysis.ipynb"

# Define the cells of the notebook
cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Telco Customer Churn Analysis\n",
            "\n",
            "## Project Overview\n",
            "This notebook presents an end-to-end data analysis and machine learning project using the Telco Customer Churn dataset. \n",
            "The goal is to predict customer churn and identify high-risk segments to inform retention strategies.\n",
            "\n",
            "### Table of Contents\n",
            "1. [Data Loading & Cleaning](#part-1-data-loading--cleaning)\n",
            "2. [Exploratory Data Analysis (EDA)](#part-2-exploratory-data-analysis)\n",
            "3. [Feature Engineering](#part-3-feature-engineering)\n",
            "4. [Machine Learning (Churn Prediction)](#part-4-machine-learning-churn-prediction)\n",
            "5. [Model Interpretation](#part-5-model-interpretation)\n",
            "6. [Business Insights & Recommendations](#part-6-business-insights--recommendations)\n",
            "7. [SQL Analysis (Advanced)](#part-7-sql-analysis-advanced)\n",
            "8. [Customer Segmentation (K-Means)](#part-8-customer-segmentation-k-means)\n",
            "9. [Executive Summary / Data Storytelling](#part-9-executive-summary--data-storytelling)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Imports and Setup"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import pandas as pd\n",
            "import numpy as np\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "\n",
            "from sklearn.model_selection import train_test_split\n",
            "from sklearn.preprocessing import LabelEncoder, StandardScaler\n",
            "import sqlite3\n",
            "from sklearn.cluster import KMeans\n",
            "import sqlite3\n",
            "from sklearn.cluster import KMeans\n",
            "from sklearn.linear_model import LogisticRegression\n",
            "from sklearn.ensemble import RandomForestClassifier\n",
            "from xgboost import XGBClassifier\n",
            "from imblearn.over_sampling import SMOTE\n",
            "from sklearn.model_selection import train_test_split, GridSearchCV\n",
            "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, roc_curve, auc\n",
            "\n",
            "# Visual settings\n",
            "plt.style.use('seaborn-v0_8-whitegrid')\n",
            "pd.set_option('display.max_columns', None)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Part 1: Data Loading & Cleaning"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Load the dataset\n",
            "try:\n",
            "    df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')\n",
            "    print(\"Dataset loaded successfully.\")\n",
            "except FileNotFoundError:\n",
            "    print(\"Error: CSV file not found. Please ensure 'WA_Fn-UseC_-Telco-Customer-Churn.csv' is in the working directory.\")\n",
            "\n",
            "# Display first few rows\n",
            "df.head()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Handling Missing Values\n",
            "The `TotalCharges` column is often read as an object due to blank strings representing missing values. We will coerce it to numeric and fill missing values."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Convert TotalCharges to numeric, coercing errors to NaN\n",
            "df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')\n",
            "\n",
            "# Check for missing values\n",
            "print(\"Missing values before handling:\")\n",
            "print(df.isnull().sum()[df.isnull().sum() > 0])\n",
            "\n",
            "# Fill missing TotalCharges with 0 (assuming new customers with 0 tenure) or median\n",
            "# Checking rows with null TotalCharges\n",
            "print(\"\\nRows with null TotalCharges:\")\n",
            "print(df[df['TotalCharges'].isnull()][['tenure', 'MonthlyCharges', 'TotalCharges']])\n",
            "\n",
            "# Since tenure is 0 for these, filling TotalCharges with 0 is appropriate\n",
            "df['TotalCharges'].fillna(0, inplace=True)\n",
            "\n",
            "# Confirm no missing values remain\n",
            "print(\"\\nMissing values after handling:\", df.isnull().sum().sum())"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Data Preprocessing\n",
            "- Drop `customerID` as it is not needed for prediction.\n",
            "- Convert `Churn` to binary (1 for Yes, 0 for No).\n",
            "- Identify categorical columns for later encoding."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Drop customerID\n",
            "if 'customerID' in df.columns:\n",
            "    df.drop('customerID', axis=1, inplace=True)\n",
            "\n",
            "# Convert Churn to binary\n",
            "df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})\n",
            "\n",
            "# Separate target and features\n",
            "target = 'Churn'\n",
            "\n",
            "print(f\"Target Variable '{target}' distribution:\")\n",
            "print(df[target].value_counts(normalize=True))"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Part 2: Exploratory Data Analysis"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 1. Churn Distribution"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "plt.figure(figsize=(6, 4))\n",
            "churn_counts = df['Churn'].value_counts()\n",
            "plt.bar(['No Churn (0)', 'Churn (1)'], churn_counts.values, color=['#2ca02c', '#d62728'])\n",
            "plt.title('Churn vs Non-Churn Distribution', fontsize=14)\n",
            "plt.ylabel('Number of Customers')\n",
            "plt.grid(axis='y', alpha=0.3)\n",
            "for i, v in enumerate(churn_counts.values):\n",
            "    plt.text(i, v + 50, str(v), ha='center', fontweight='bold')\n",
            "plt.show()\n",
            "\n",
            "print(\"Insight: The dataset is imbalanced, with fewer customers churning than staying. Roughly 26% of customers churned.\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 2. Tenure Distribution by Churn"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "plt.figure(figsize=(10, 6))\n",
            "plt.hist([df[df['Churn']==0]['tenure'], df[df['Churn']==1]['tenure']], \n",
            "         bins=30, stacked=False, color=['green', 'red'], label=['No Churn', 'Churn'], alpha=0.7)\n",
            "plt.title('Histogram of Tenure split by Churn', fontsize=14)\n",
            "plt.xlabel('Tenure (Months)')\n",
            "plt.ylabel('Frequency')\n",
            "plt.legend()\n",
            "plt.grid(alpha=0.3)\n",
            "plt.show()\n",
            "\n",
            "print(\"Insight: New customers (low tenure) have a significantly higher churn rate. Long-term customers are more stable.\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 3. Monthly Charges Distribution"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "plt.figure(figsize=(8, 5))\n",
            "plt.boxplot([df[df['Churn']==0]['MonthlyCharges'], df[df['Churn']==1]['MonthlyCharges']], \n",
            "            labels=['No Churn', 'Churn'], patch_artist=True, \n",
            "            boxprops=dict(facecolor='lightblue', color='blue'),\n",
            "            medianprops=dict(color='red'))\n",
            "plt.title('Box Plot of Monthly Charges by Churn', fontsize=14)\n",
            "plt.ylabel('Monthly Charges ($)')\n",
            "plt.grid(alpha=0.3)\n",
            "plt.show()\n",
            "\n",
            "print(\"Insight: Churned customers tend to have higher median monthly charges compared to those who stay.\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 4. Contract Type vs Churn"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "contract_churn = df.groupby(['Contract', 'Churn']).size().unstack()\n",
            "\n",
            "ax = contract_churn.plot(kind='bar', stacked=True, figsize=(8, 5), color=['green', 'red'], alpha=0.8)\n",
            "\n",
            "plt.title('Stacked Bar Chart of Contract Type vs Churn', fontsize=14)\n",
            "plt.xlabel('Contract Type')\n",
            "plt.ylabel('Number of Customers')\n",
            "plt.legend(['No Churn', 'Churn'], bbox_to_anchor=(1.05, 1), loc='upper left')\n",
            "plt.xticks(rotation=0)\n",
            "plt.grid(axis='y', alpha=0.3)\n",
            "plt.show()\n",
            "\n",
            "print(\"Insight: Month-to-month contracts have a drastically higher churn rate compared to one or two-year contracts.\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 5. Churn Rate by Payment Method & Internet Service"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
            "\n",
            "# Payment Method\n",
            "payment_churn = df.groupby('PaymentMethod')['Churn'].mean().sort_values()\n",
            "axes[0].barh(payment_churn.index, payment_churn.values, color='skyblue')\n",
            "axes[0].set_title('Churn Rate by Payment Method')\n",
            "axes[0].set_xlabel('Churn Rate')\n",
            "axes[0].grid(axis='x', alpha=0.3)\n",
            "\n",
            "# Internet Service\n",
            "internet_churn = df.groupby('InternetService')['Churn'].mean().sort_values()\n",
            "axes[1].bar(internet_churn.index, internet_churn.values, color='orange')\n",
            "axes[1].set_title('Churn Rate by Internet Service')\n",
            "axes[1].set_ylabel('Churn Rate')\n",
            "axes[1].grid(axis='y', alpha=0.3)\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()\n",
            "\n",
            "print(\"Insight: Electronic check users have the highest churn rate. Fiber optic users also churn more than DSL or No Internet users.\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 6. Correlation Heatmap"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "plt.figure(figsize=(10, 6))\n",
            "numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']\n",
            "corr_matrix = df[numerical_cols].corr()\n",
            "\n",
            "sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)\n",
            "plt.title('Correlation Heatmap', fontsize=14)\n",
            "plt.show()\n",
            "\n",
            "print(\"Insight: Tenure is negatively correlated with Churn (longer tenure = less churn). Monthly Charges are positively correlated.\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 7. Revenue at Risk"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "revenue_at_risk = df[df['Churn'] == 1]['MonthlyCharges'].sum()\n",
            "total_revenue = df['MonthlyCharges'].sum()\n",
            "\n",
            "print(f\"Total Monthly Revenue: ${total_revenue:,.2f}\")\n",
            "print(f\"Revenue Lost to Churn: ${revenue_at_risk:,.2f}\")\n",
            "print(f\"Percentage of Revenue Churned: {(revenue_at_risk/total_revenue)*100:.2f}%\")\n",
            "\n",
            "plt.figure(figsize=(6, 6))\n",
            "plt.pie([total_revenue - revenue_at_risk, revenue_at_risk], labels=['Retained Revenue', 'Lost Revenue'], \n",
            "        autopct='%1.1f%%', colors=['#66b3ff', '#ff9999'], startangle=90, explode=(0, 0.1))\n",
            "plt.title('Monthly Revenue Distribution')\n",
            "plt.show()\n",
            "\n",
            "print(\"Insight: A significant portion of monthly recurring revenue is lost due to churn, highlighting the specific financial impact.\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Part 3: Feature Engineering"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Create tenure groups\n",
            "def tenure_group(t):\n",
            "    if t <= 6: return '0-6'\n",
            "    elif t <= 12: return '6-12'\n",
            "    elif t <= 24: return '12-24'\n",
            "    else: return '24+'\n",
            "\n",
            "df['tenure_group'] = df['tenure'].apply(tenure_group)\n",
            "\n",
            "# Encode Group for visualization check\n",
            "tenure_churn = df.groupby('tenure_group')['Churn'].mean().reindex(['0-6', '6-12', '12-24', '24+'])\n",
            "print(\"Churn Rate by Tenure Group:\")\n",
            "print(tenure_churn)\n",
            "\n",
            "# One-Hot Encoding for categorical variables\n",
            "categorical_cols = df.select_dtypes(include=['object']).columns\n",
            "print(f\"\\nEncoding columns: {list(categorical_cols)}\")\n",
            "\n",
            "df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)\n",
            "\n",
            "# Normalization/Scaling\n",
            "scaler = StandardScaler()\n",
            "cols_to_scale = ['tenure', 'MonthlyCharges', 'TotalCharges']\n",
            "df_encoded[cols_to_scale] = scaler.fit_transform(df_encoded[cols_to_scale])\n",
            "\n",
            "df_encoded.head()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Part 4: Machine Learning (Advanced)\n",
            "We will implement a robust pipeline handling class imbalance (SMOTE) and comparing advanced models (XGBoost)."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Features and Target\n",
            "X = df_encoded.drop('Churn', axis=1)\n",
            "y = df_encoded['Churn']\n",
            "\n",
            "# Train-test split\n",
            "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n",
            "\n",
            "# Handle Class Imbalance with SMOTE\n",
            "print(\"Class distribution before SMOTE:\", y_train.value_counts(normalize=True).to_dict())\n",
            "smote = SMOTE(random_state=42)\n",
            "X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)\n",
            "print(\"Class distribution after SMOTE:\", y_train_resampled.value_counts(normalize=True).to_dict())"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Model Training & Comparison\n",
            "1. **Logistic Regression** (Baseline)\n",
            "2. **Random Forest** (Ensemble)\n",
            "3. **XGBoost** (Gradient Boosting)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "models = {\n",
            "    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),\n",
            "    'Random Forest': RandomForestClassifier(random_state=42),\n",
            "    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)\n",
            "}\n",
            "\n",
            "results = {}\n",
            "\n",
            "for name, model in models.items():\n",
            "    # Train on resampled data\n",
            "    model.fit(X_train_resampled, y_train_resampled)\n",
            "    y_pred = model.predict(X_test)\n",
            "    \n",
            "    acc = accuracy_score(y_test, y_pred)\n",
            "    prec = precision_score(y_test, y_pred)\n",
            "    rec = recall_score(y_test, y_pred)\n",
            "    f1 = f1_score(y_test, y_pred)\n",
            "    \n",
            "    results[name] = [acc, prec, rec, f1]\n",
            "    print(f\"\\n{name} Performance:\")\n",
            "    print(classification_report(y_test, y_pred))\n",
            "\n",
            "# Comparison DataFrame\n",
            "metrics_df = pd.DataFrame(results, index=['Accuracy', 'Precision', 'Recall', 'F1 Score']).T\n",
            "print(\"\\nModel Comparison Summary:\")\n",
            "print(metrics_df)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Hyperparameter Tuning (Random Forest)\n",
            "Optimizing the Random Forest model to balance precision and recall."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "param_grid = {\n",
            "    'n_estimators': [50, 100, 200],\n",
            "    'max_depth': [10, 20, None],\n",
            "    'min_samples_split': [2, 5, 10]\n",
            "}\n",
            "\n",
            "grid_search = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3, scoring='f1', n_jobs=-1)\n",
            "grid_search.fit(X_train_resampled, y_train_resampled)\n",
            "\n",
            "print(\"Best Parameters:\", grid_search.best_params_)\n",
            "best_rf = grid_search.best_estimator_\n",
            "y_pred_tuned = best_rf.predict(X_test)\n",
            "\n",
            "print(\"\\nTuned Random Forest Report:\")\n",
            "print(classification_report(y_test, y_pred_tuned))"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### ROC-AUC Curve Analysis\n",
            "Comparing the ability of the models to distinguish between churners and non-churners."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "plt.figure(figsize=(10, 8))\n",
            "\n",
            "for name, model in models.items():\n",
            "    y_prob = model.predict_proba(X_test)[:, 1]\n",
            "    fpr, tpr, _ = roc_curve(y_test, y_prob)\n",
            "    roc_auc = auc(fpr, tpr)\n",
            "    plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {roc_auc:.2f})')\n",
            "\n",
            "plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')\n",
            "plt.xlim([0.0, 1.0])\n",
            "plt.ylim([0.0, 1.05])\n",
            "plt.xlabel('False Positive Rate')\n",
            "plt.ylabel('True Positive Rate')\n",
            "plt.title('ROC-AUC Curve Comparison')\n",
            "plt.legend(loc=\"lower right\")\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Confusion Matrix Visualization (Best Model)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "plt.figure(figsize=(6, 5))\n",
            "sns.heatmap(confusion_matrix(y_test, y_pred_tuned), annot=True, fmt='d', cmap='Greens')\n",
            "plt.title('Confusion Matrix: Tuned Random Forest')\n",
            "plt.ylabel('Actual')\n",
            "plt.xlabel('Predicted')\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Part 5: Model Interpretation"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Feature Importance from Logistic Regression\n",
            "weights = pd.Series(log_reg.coef_[0], index=X.columns).sort_values(ascending=False)\n",
            "\n",
            "plt.figure(figsize=(10, 8))\n",
            "weights.iloc[:10].plot(kind='barh', color='green', title='Top 10 Positive Features (Increase Churn Focus)')\n",
            "plt.xlabel('Coefficient Value')\n",
            "plt.show()\n",
            "\n",
            "plt.figure(figsize=(10, 8))\n",
            "weights.iloc[-10:].plot(kind='barh', color='red', title='Top 10 Negative Features (Decrease Churn Focus)')\n",
            "plt.xlabel('Coefficient Value')\n",
            "plt.show()\n",
            "\n",
            "print(\"Interpretation: Features with high positive coefficients increase the likelihood of churn (e.g., Month-to-month contract, Fiber Optic). Features with negative coefficients reduce churn (e.g., Two-year contract, tenure).\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Part 6: Business Insights & Recommendations\n",
            "\n",
            "### Summary of Findings\n",
            "1. **High Risk Segments**: Customers with **Month-to-month contracts**, those using **Electronic Check** for payment, and **Fiber Optic** internet users have the highest churn rates.\n",
            "2. **Tenure Impact**: New customers (0-12 months) are at the highest risk. Churn drops significantly after the first year.\n",
            "3. **Financial Impact**: High monthly charges are correlated with churn. A significant portion of revenue is currently at risk.\n",
            "\n",
            "### Recommendations\n",
            "1. **Incentivize Long-Term Contracts**: Offer discounts or value-added services (like free tech support) for customers converting from Month-to-month to 1 or 2-year contracts.\n",
            "2. **Target New Customers**: Implement an intense onboarding program for the first 6 months. Check-in calls or promotional offers during this critical period could reduce early churn.\n",
            "3. **Payment Method Nudging**: Encourage customers to switch from Electronic Check to automatic Credit Card or Bank Transfer payments by offering a small one-time billing credit.\n",
            "4. **Fiber Optic Service Review**: Investigate why Fiber Optic users churn more. Is it price or service quality? A satisfaction survey specifically for this segment is recommended."
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Part 7: SQL Analysis (Advanced)\n",
            "Demonstrating capability to query data using SQL within Python."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Create in-memory SQLite database\n",
            "conn = sqlite3.connect(':memory:')\n",
            "df.to_sql('churn_data', conn, index=False, if_exists='replace')\n",
            "\n",
            "def run_query(query):\n",
            "    return pd.read_sql_query(query, conn)\n",
            "\n",
            "# Query 1: Average Churn Rate by Contract Type and Internet Service\n",
            "query1 = \"\"\"\n",
            "SELECT \n",
            "    Contract, \n",
            "    InternetService,\n",
            "    COUNT(*) as TotalCustomers,\n",
            "    SUM(Churn) as ChurnedCustomers,\n",
            "    ROUND(CAST(SUM(Churn) AS FLOAT) / COUNT(*) * 100, 2) as ChurnRatePercentage\n",
            "FROM churn_data\n",
            "GROUP BY Contract, InternetService\n",
            "ORDER BY ChurnRatePercentage DESC\n",
            "\"\"\"\n",
            "print(\"SQL Result: Churn Rate by Contract & Internet Service\")\n",
            "display(run_query(query1))\n",
            "\n",
            "# Query 2: Identify High-Value At-Risk Customers (Top 10 by Monthly Charges)\n",
            "query2 = \"\"\"\n",
            "SELECT \n",
            "    tenure, \n",
            "    Contract,\n",
            "    MonthlyCharges,\n",
            "    TotalCharges\n",
            "FROM churn_data\n",
            "WHERE Churn = 1\n",
            "ORDER BY MonthlyCharges DESC\n",
            "LIMIT 10\n",
            "\"\"\"\n",
            "print(\"\\nSQL Result: Top 10 High-Value Churned Customers\")\n",
            "display(run_query(query2))\n",
            "\n",
            "# Query 3: Lifetime Value (LTV) Analysis by Contract\n",
            "query3 = \"\"\"\n",
            "SELECT \n",
            "    Contract, \n",
            "    ROUND(AVG(TotalCharges), 2) as AvgLifetimeValue,\n",
            "    ROUND(AVG(MonthlyCharges), 2) as AvgMonthlySpend\n",
            "FROM churn_data\n",
            "WHERE Churn = 0\n",
            "GROUP BY Contract\n",
            "ORDER BY AvgLifetimeValue DESC\n",
            "\"\"\"\n",
            "print(\"\\nSQL Result: Average LTV of Retained Customers\")\n",
            "display(run_query(query3))\n",
            "\n",
            "# Query 4: Churn Rate by Tenure Cohorts\n",
            "query4 = \"\"\"\n",
            "SELECT \n",
            "    CASE \n",
            "        WHEN tenure <= 6 THEN '0-6 Months'\n",
            "        WHEN tenure <= 12 THEN '6-12 Months'\n",
            "        WHEN tenure <= 24 THEN '1-2 Years'\n",
            "        ELSE 'Over 2 Years'\n",
            "    END as TenureCohort,\n",
            "    COUNT(*) as Total,\n",
            "    SUM(Churn) as Churned,\n",
            "    ROUND(CAST(SUM(Churn) AS FLOAT) / COUNT(*) * 100, 1) as ChurnRate\n",
            "FROM churn_data\n",
            "GROUP BY TenureCohort\n",
            "ORDER BY ChurnRate DESC\n",
            "\"\"\"\n",
            "print(\"\\nSQL Result: Churn Risk by Tenure Cohort\")\n",
            "display(run_query(query4))\n",
            "\n",
            "# Query 5: Tech Support & Churn (Service Synergy)\n",
            "query5 = \"\"\"\n",
            "SELECT \n",
            "    TechSupport,\n",
            "    COUNT(*) as Count,\n",
            "    ROUND(CAST(SUM(Churn) AS FLOAT) / COUNT(*) * 100, 1) as ChurnRate\n",
            "FROM churn_data\n",
            "WHERE InternetService != 'No'\n",
            "GROUP BY TechSupport\n",
            "ORDER BY ChurnRate DESC\n",
            "\"\"\"\n",
            "print(\"\\nSQL Result: Impact of Tech Support on Churn\")\n",
            "display(run_query(query5))"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Part 8: Customer Segmentation (K-Means)\n",
            "Using unsupervised learning to find distinct customer groups based on usage behavior."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Select features for clustering\n",
            "X_cluster = df[['tenure', 'MonthlyCharges', 'TotalCharges']].copy()\n",
            "\n",
            "scaler_cluster = StandardScaler()\n",
            "X_cluster_scaled = scaler_cluster.fit_transform(X_cluster)\n",
            "\n",
            "# Apply K-Means\n",
            "kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)\n",
            "clusters = kmeans.fit_predict(X_cluster_scaled)\n",
            "df['Cluster'] = clusters\n",
            "\n",
            "# Analyze Clusters\n",
            "cluster_summary = df.groupby('Cluster')[['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']].mean()\n",
            "print(\"Cluster Summary (Mean Values):\")\n",
            "print(cluster_summary)\n",
            "\n",
            "# Visualize Clusters\n",
            "plt.figure(figsize=(10, 6))\n",
            "sns.scatterplot(x='tenure', y='MonthlyCharges', hue='Cluster', data=df, palette='viridis', alpha=0.6)\n",
            "plt.title('Customer Segments (Tenure vs Monthly Charges)')\n",
            "plt.show()\n",
            "\n",
            "print(\"Insight: We can clearly see distinct groups. For example, one cluster might represent 'New, Low-Spenders' while another is 'Long-Term, High-Value'.\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Part 9: Executive Summary / Data Storytelling\n",
            "\n",
            "### The Story of Churn at Telco\n",
            "\n",
            "**1. The \"Where\":**  \n",
            "Churn is mainly happening in our **Month-to-Month** contracts. We are bleeding customers who have the freedom to leave at any time. Specifically, those using **Fiber Optic** internet are leaving at alarming rates despite being our highest paying segment.\n",
            "\n",
            "**2. The \"Why\":**  \n",
            "Price sensitivity and likely service quality are the culprits. The correlation analysis showed that higher monthly charges lead to higher churn. The high churn in Fiber Optic suggests that while these customers pay more, they might feel they aren't getting value for money, possibly due to technical issues or lack of support.\n",
            "\n",
            "**3. The \"Who\":**  \n",
            "Our most vulnerable customers are **New Joiners** (tenure < 12 months). If they survive the first year, they tend to stay. We also found a specific \"Electronic Check\" paying segment that is highly volatile.\n",
            "\n",
            "**4. The \"How\" (Action Plan):**  \n",
            "- **Immediate**: Launch a \"First 90 Days\" VIP support program for new Fiber Optic customers to secure the high-risk, high-value segment.\n",
            "- **Medium Term**: A/B test pricing models. Offer a small discount for switching payment methods to Credit Card.\n",
            "- **Long Term**: Revisit Fiber Optic infrastructure or service guarantees to justify the premium price point."
        ]
    }
]

# Create the dictionary structure
notebook_content = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {
                "name": "ipython",
                "version": 3
            },
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.8.5"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

# Write to file
try:
    with open(notebook_filename, 'w', encoding='utf-8') as f:
        json.dump(notebook_content, f, indent=2)
    print(f"Successfully created {notebook_filename}")
except Exception as e:
    print(f"Error creating notebook: {e}")
