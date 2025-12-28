import streamlit as st
import pandas as pd
import requests
import json
import shap
import numpy as np
import matplotlib.pyplot as plt

# --- A. Setup ---
API_URL = "http://localhost:8000/predict_churn" # Update if your API runs elsewhere

st.set_page_config(page_title="Churn Risk Analyzer", layout="wide")
st.title("👨‍💼 Customer Churn Risk Analyzer (MLOps Demo)")
st.caption("Inputs are sent to the FastAPI service, which returns a prediction and SHAP explanation.")

# Helper function to call the API
def get_prediction(data):
    try:
        response = requests.post(API_URL, json=data)
        response.raise_for_status() # Raise exception for bad status codes (4xx or 5xx)
        return response.json()
    except requests.exceptions.ConnectionError:
        st.error(f"Cannot connect to FastAPI server at {API_URL}. Ensure the API is running.")
        return None
    except requests.exceptions.RequestException as e:
        st.error(f"API Request Error: {e}")
        return None

# --- B. Input Form ---
with st.sidebar:
    st.header("Customer Input Data")
    # Simple form fields (Match CustomerData Pydantic schema)
    gender = st.selectbox('Gender', ('Male', 'Female'))
    SeniorCitizen = st.selectbox('Senior Citizen', (0, 1))
    Partner = st.selectbox('Partner', ('Yes', 'No'))
    Dependents = st.selectbox('Dependents', ('Yes', 'No'))
    tenure = st.slider('Tenure (Months)', 1, 72, 24)
    MonthlyCharges = st.number_input('Monthly Charges ($)', 18.0, 150.0, 70.0, 0.1)
    TotalCharges = st.number_input('Total Charges ($)', 18.0, 8000.0, float(tenure * MonthlyCharges), 10.0) # Simple default calc
    
    # Select boxes for categorical features
    Contract = st.selectbox('Contract Type', ('Month-to-month', 'One year', 'Two year'))
    InternetService = st.selectbox('Internet Service', ('DSL', 'Fiber optic', 'No'))
    TechSupport = st.selectbox('Tech Support', ('Yes', 'No', 'No internet service'))
    # ... Add more fields as needed to match the schema ...

    input_data = {
        "gender": gender, "SeniorCitizen": SeniorCitizen, "Partner": Partner, 
        "Dependents": Dependents, "tenure": tenure, "PhoneService": "Yes", # Assuming PhoneService is Yes for simplicity
        "MultipleLines": "No", "InternetService": InternetService, "OnlineSecurity": "No", 
        "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": TechSupport, 
        "StreamingTV": "No", "StreamingMovies": "No", "Contract": Contract, 
        "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", 
        "MonthlyCharges": MonthlyCharges, "TotalCharges": TotalCharges
    }

    if st.button("Predict Churn Risk"):
        results = get_prediction(input_data)

# --- C. Output Display ---
if 'results' in locals() and results:
    prob = results['churn_probability']
    
    st.subheader(f"Prediction Result: {prob*100:.2f}% Churn Risk")
    
    # Conditional display based on risk level
    if prob >= results['threshold']:
        st.error(f"🔴 High Risk! Churn is predicted at the {results['threshold']} threshold.")
    else:
        st.success("🟢 Low Risk. Customer is predicted to stay.")

    # --- SHAP Visualization ---
    st.subheader("Why this prediction?")
    st.info("The chart below shows which features pushed the prediction toward Churn (Red) or away from Churn (Blue).")
    
    explanation_df = pd.DataFrame(results['explanation'])
    
    # Create SHAP bar plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Features pushing toward churn (positive contribution)
    pos_contrib = explanation_df[explanation_df['contribution'] > 0]
    # Features pulling away from churn (negative contribution)
    neg_contrib = explanation_df[explanation_df['contribution'] <= 0]
    
    # Plot positive contributions (red)
    ax.barh(pos_contrib['feature'], pos_contrib['contribution'], color='red', label='Toward Churn')
    # Plot negative contributions (blue)
    ax.barh(neg_contrib['feature'], neg_contrib['contribution'], color='blue', label='Away from Churn')
    
    ax.set_xlabel("SHAP Value Contribution")
    ax.invert_yaxis() # Top-down display
    ax.legend()
    st.pyplot(fig) #