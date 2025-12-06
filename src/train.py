import mlflow
import pandas as pd
import os
import sys

# Connect to local MLflow (when running locally)
# In CI/CD, this might fail if not mocked, so we handle it gracefully or mock it in tests.
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("Ad_Creative_Generator")

def train_model(data_path="data/products.csv"):
    print("Starting training process...")
    
    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}")
        return False

    # Start MLflow run
    with mlflow.start_run():
        df = pd.read_csv(data_path)
        
        # Log Parameters
        mlflow.log_param("rows_processed", len(df))
        mlflow.log_param("model_arch", "gpt2")
        mlflow.log_param("learning_rate", 0.001)

        print("Simulating Fine-tuning...")
        # (Here is where you would put real PyTorch/HuggingFace training code)
        
        # Log Metrics
        accuracy = 0.95
        mlflow.log_metric("accuracy", accuracy)
        
        # Log Artifact (Dummy model config)
        with open("model_config.txt", "w") as f:
            f.write("Model: GPT-2\nType: Generative\nStatus: Production")
        
        mlflow.log_artifact("model_config.txt")
        print("Training complete. Metrics logged to MLflow.")
        return True

if __name__ == "__main__":
    train_model()