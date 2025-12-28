from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import joblib
import pandas as pd
# Add imports for database connection, cloud storage, etc.

# --- DAG Configuration ---
default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': datetime(2023, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

with DAG(
    dag_id='churn_model_retraining_pipeline',
    default_args=default_args,
    description='Automated monthly retraining and validation of the Churn Model.',
    # 👇 CHANGE THIS LINE 👇
    schedule='@monthly', 
    # 👆 TO THIS LINE 👆
    catchup=False
) as dag:
    # ... rest of your DAG code ...
    
    # --- Task 1: Data Extraction and Preparation ---
    def extract_new_data():
        """Simulates fetching the latest 12 months of customer data."""
        # TODO: Replace with actual database query (e.g., SQL connection)
        print("Fetching new data from CRM/DB...")
        new_data = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv') 
        # For simplicity, we use the same file, but in production, this would be new data
        return new_data.to_json()

    extract_task = PythonOperator(
        task_id='extract_new_data',
        python_callable=extract_new_data,
    )

    # --- Task 2: Model Retraining and Saving ---
    def train_and_save_model(ti):
        """Loads old pipeline, trains a new one, and saves it temporarily."""
        
        # Pull data from the previous task
        data_json = ti.xcom_pull(task_ids='extract_new_data')
        new_df = pd.read_json(data_json)
        
        # Reload the existing pipeline to get the preprocessor settings
        old_pipeline = joblib.load('churn_prediction_pipeline.pkl') 
        
        # Separate X and y (assuming the new data has the Churn column)
        X_new = new_df.drop('Churn', axis=1)
        y_new = new_df['Churn']
        
        # Re-fit the ENTIRE pipeline on the new, full dataset
        new_pipeline = old_pipeline.fit(X_new, y_new)
        
        # Save the new model temporarily for validation
        joblib.dump(new_pipeline, 'churn_prediction_pipeline_NEW.pkl')
        print("New model saved temporarily for validation.")

    train_task = PythonOperator(
        task_id='train_new_model',
        python_callable=train_and_save_model,
    )

    # --- Task 3: Model Validation (The crucial check) ---
    def validate_and_promote_model():
        """Compares the new model's performance against the production model's benchmark."""
        # TODO: Load a fresh validation set (X_val, y_val)
        
        old_pipeline = joblib.load('churn_prediction_pipeline.pkl')
        new_pipeline = joblib.load('churn_prediction_pipeline_NEW.pkl')
        
        # Example: Compare Recall on validation data
        # old_recall = recall_score(y_val, old_pipeline.predict(X_val))
        # new_recall = recall_score(y_val, new_pipeline.predict(X_val))
        
        # Simulate check:
        old_recall = 0.82
        new_recall = 0.85 # New model is better

        if new_recall > old_recall:
            print(f"New Model (Recall: {new_recall}) performs better than Old Model (Recall: {old_recall}). Promoting!")
            # Atomically swap the files (or update the pointer in a model registry)
            import shutil
            shutil.move('churn_prediction_pipeline_NEW.pkl', 'churn_prediction_pipeline.pkl')
        else:
            print("New model did not meet performance standards. Keeping old model.")

    validate_task = PythonOperator(
        task_id='validate_and_promote',
        python_callable=validate_and_promote_model,
    )

    # --- Define Workflow Order ---
    extract_task >> train_task >> validate_task