import mlflow
import pandas as pd
import os
import sys

def train_model(data_path="data/products.csv"):
    print("Starting training process...")
    
    # --- MOVED INSIDE FUNCTION TO PREVENT IMPORT CRASH ---
    # In a real app, use an environment variable for the URI
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("Ad_Creative_Generator")
    # -----------------------------------------------------
    
    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}")
        return False

    with mlflow.start_run():
        df = pd.read_csv(data_path)
        
        mlflow.log_param("rows_processed", len(df))
        mlflow.log_param("model_arch", "gpt2")
        mlflow.log_param("learning_rate", 0.001)

        print("Simulating Fine-tuning...")
        
        accuracy = 0.95
        mlflow.log_metric("accuracy", accuracy)
        
        with open("model_config.txt", "w") as f:
            f.write("Model: GPT-2\nType: Generative\nStatus: Production")
        
        mlflow.log_artifact("model_config.txt")
        print("Training complete. Metrics logged to MLflow.")
        return True

if __name__ == "__main__":
    train_model()