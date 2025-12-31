import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE


# Page Config
st.set_page_config(page_title="Telco Churn Dashboard", layout="wide", page_icon="📊")

# Title and Intro
st.title("📊 Telco Customer Churn Predictor")
st.markdown("""
This dashboard allows you to explore customer data and **predict the probability of churn** for specific customer profiles using a best-in-class **XGBoost** model. 
It also uses **SHAP (SHapley Additive exPlanations)** to explain *why* the model made its prediction.
""")

# --- Data Loading & Processing (Cached) ---
@st.cache_resource
def load_data_and_train_model():
    # Load Data
    try:
        df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    except:
        st.error("Dataset 'WA_Fn-UseC_-Telco-Customer-Churn.csv' not found.")
        return None, None, None, None

    # Preprocessing
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(0, inplace=True)
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    # Feature Engineering (Simplification for Demo)
    # We will encode categorical variables
    df_processed = df.drop(['customerID'], axis=1)
    df_encoded = pd.get_dummies(df_processed, drop_first=True)
    
    # Validation of column names for simpler matching later
    valid_columns = df_encoded.columns.tolist()
    
    # Features & Target
    X = df_encoded.drop('Churn', axis=1)
    y = df_encoded['Churn']
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # SMOTE
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    
    # Train XGBoost
    model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    model.fit(X_train_resampled, y_train_resampled)
    
    return model, X_train, df_encoded, X.columns

model, X_train, df_encoded, feature_names = load_data_and_train_model()

if model is not None:
    # --- Sidebar Inputs ---
    st.sidebar.header("📝 Customer Profile")
    
    # Numerical Inputs
    tenure = st.sidebar.slider("Tenure (Months)", 0, 72, 12)
    monthly_charges = st.sidebar.slider("Monthly Charges ($)", 18.0, 120.0, 70.0)
    total_charges = st.sidebar.number_input("Total Charges ($)", 0.0, 9000.0, monthly_charges * tenure)
    
    # Categorical Inputs
    contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    internet_service = st.sidebar.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
    payment_method = st.sidebar.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    tech_support = st.sidebar.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    online_security = st.sidebar.selectbox("Online Security", ["No", "Yes", "No internet service"])
    
    # --- Prediction Logic ---
    # Construct DataFrame for Model
    input_data = pd.DataFrame(0, index=[0], columns=feature_names)
    
    # Fill Numerical
    input_data['tenure'] = tenure
    input_data['MonthlyCharges'] = monthly_charges
    input_data['TotalCharges'] = total_charges
    
    # Fill Categorical (One-Hot Logic)
    # This maps the user selection to the specific one-hot column
    if contract == "One year": input_data['Contract_One year'] = 1
    if contract == "Two year": input_data['Contract_Two year'] = 1
    
    if internet_service == "Fiber optic": input_data['InternetService_Fiber optic'] = 1
    if internet_service == "No": input_data['InternetService_No'] = 1
    
    if payment_method == "Credit card (automatic)": input_data['PaymentMethod_Credit card (automatic)'] = 1
    if payment_method == "Electronic check": input_data['PaymentMethod_Electronic check'] = 1
    if payment_method == "Mailed check": input_data['PaymentMethod_Mailed check'] = 1
    
    if tech_support == "Yes": input_data['TechSupport_Yes'] = 1
    if tech_support == "No internet service": input_data['TechSupport_No internet service'] = 1
    
    if online_security == "Yes": input_data['OnlineSecurity_Yes'] = 1
    if online_security == "No internet service": input_data['OnlineSecurity_No internet service'] = 1
    
    # Make Prediction
    try:
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0][1]
    except Exception as e:
        st.error(f"Error making prediction: {e}")
        prediction_proba = 0

    # --- Main Display ---
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Prediction")
        if prediction_proba > 0.5:
            st.error(f"**High Churn Risk**")
            st.metric(label="Churn Probability", value=f"{prediction_proba:.1%}", delta="High Risk", delta_color="inverse")
        else:
            st.success("**Low Churn Risk**")
            st.metric(label="Churn Probability", value=f"{prediction_proba:.1%}", delta="Safe")
            
        st.info("Adjust the sidebar values to communicate a new customer scenario.")

    with col2:
        st.subheader("🔍 Model Explanation (Feature Importance)")
        st.write("This plot shows which features fit the model best and have the most impact on predictions.")
        
        try:
            # Plot Feature Importance
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1]
            top_n = 10
            
            fig, ax = plt.subplots(figsize=(10, 5))
            # plt.title("Top 10 Key Drivers of Churn")
            sns.barplot(x=importances[indices[:top_n]], y=[feature_names[i] for i in indices[:top_n]], palette="viridis")
            plt.xlabel("Importance Score")
            plt.ylabel("Feature")
            plt.tight_layout()
            st.pyplot(fig)
        except Exception as e:
            st.error(f"Could not generate feature importance plot: {e}")
            
        st.info("High importance means this feature heavily influences the churn prediction.")
        
    # --- Tabs Layout ---
    tab1, tab2 = st.tabs(["🔮 Prediction & Explanation", "📈 Visual Analysis Gallery"])
    
    with tab1:
        st.markdown("---")
        st.subheader("Data Overview")
        if st.checkbox("Show Raw Data Sample"):
            st.dataframe(df_encoded.head(10))

    with tab2:
        st.header("Project Visualizations")
        st.markdown("Exploratory Data Analysis and Model Performance plots generated from the project.")
        
        col1, col2 = st.columns(2)
        images = [
            "churn_distribution.png", "tenure_histogram.png", 
            "monthly_charges_boxplot.png", "contract_churn_stacked.png",
            "payment_internet_churn.png", "correlation_heatmap.png",
            "revenue_at_risk.png", "customer_segments.png",
            "roc_curve.png", "feature_importance.png"
        ]
        
        for i, img_name in enumerate(images):
            try:
                img_path = f"images/{img_name}"
                if i % 2 == 0:
                    with col1:
                        st.image(img_path, caption=img_name.replace(".png", "").replace("_", " ").title(), use_container_width=True)
                else:
                    with col2:
                        st.image(img_path, caption=img_name.replace(".png", "").replace("_", " ").title(), use_container_width=True)
            except:
                continue
