import joblib
import pandas as pd
import numpy as np
import shap
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict

# --- 1. Initialization (Load Model Artifacts) ---
try:
    # Load the entire pipeline (preprocessor, SMOTE, XGBoost)
    pipeline = joblib.load("churn_prediction_pipeline.pkl")
    # Extract the XGBoost classifier for SHAP explanation
    xgb_model = pipeline['classifier']
except Exception as e:
    print(f"Error loading model: {e}")
    pipeline = None
    xgb_model = None

# Initialize FastAPI App
app = FastAPI(title="Churn Prediction MLOps API")

# --- 2. Define Input Data Schema (Pydantic) ---
# Use the structure of your raw input data (before preprocessing)
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float # Note: Pydantic handles the Float/Int, Pipeline handles the NaN/Imputation

# Define Output Schema for SHAP
class Explanation(BaseModel):
    feature: str
    value: float
    contribution: float # SHAP value

# --- 3. Prediction Endpoint ---
@app.post("/predict_churn")
async def predict_churn(data: CustomerData):
    if pipeline is None:
        return {"error": "Model not loaded."}, 500

    # Convert Pydantic model to Pandas DataFrame (required by the pipeline)
    input_df = pd.DataFrame([data.dict()])

    # --- Prediction ---
    # Prediction: The pipeline automatically preprocesses and predicts
    churn_proba = pipeline.predict_proba(input_df)[:, 1][0]
    prediction = 1 if churn_proba >= 0.35 else 0 # Use the business-tuned threshold

    # --- Explainability (SHAP) ---
    # 1. Preprocess the input data to get the feature vector
    X_processed = pipeline['preprocessor'].transform(input_df)
    
    # 2. Get the feature names after one-hot encoding
    feature_names = pipeline['preprocessor'].get_feature_names_out()

    # 3. Calculate SHAP values for the single input
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_processed)[0]
    
    # 4. Create Explanation list for the API response
    explanations: List[Explanation] = []
    
    # Sort features by absolute SHAP contribution
    sorted_indices = np.argsort(np.abs(shap_values))[::-1]
    
    for idx in sorted_indices:
        explanations.append(Explanation(
            feature=feature_names[idx],
            value=X_processed[0, idx],
            contribution=float(shap_values[idx])
        ))

    return {
        "prediction": prediction,
        "churn_probability": round(float(churn_proba), 4),
        "explanation": explanations[:10], # Return top 10 contributing features
        "threshold": 0.35
    }

# --- 4. Deployment/Running ---
# Run locally: uvicorn api_app:app --host 0.0.0.0 --port 8000