import os
import sys
import shutil
from unittest.mock import patch, MagicMock

# --- CRITICAL FIX: Add the project root to Python path ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# ---------------------------------------------------------

from src.data_ingestion import load_data
from src.train import train_model

def test_data_ingestion():
    # Define a test path
    test_path = "tests/temp_data/products.csv"
    
    # Run function
    result = load_data(test_path)
    
    # Check if file exists
    assert os.path.exists(result)
    
    # Clean up
    if os.path.exists("tests/temp_data"):
        shutil.rmtree("tests/temp_data")

@patch("mlflow.start_run")
@patch("mlflow.log_param")
@patch("mlflow.log_metric")
@patch("mlflow.log_artifact")
def test_training_flow(mock_artifact, mock_metric, mock_param, mock_start):
    # 1. Create dummy data first
    os.makedirs("data", exist_ok=True)
    with open("data/products.csv", "w") as f:
        f.write("product_name,category,description\nA,B,C")

    # 2. Run training (with mocked MLflow)
    # Mock the context manager for start_run
    mock_start.return_value.__enter__.return_value = MagicMock()
    
    success = train_model("data/products.csv")
    
    # 3. Assertions
    assert success is True
    # We check if log_metric was called with "accuracy"
    args, _ = mock_metric.call_args
    assert args[0] == "accuracy"