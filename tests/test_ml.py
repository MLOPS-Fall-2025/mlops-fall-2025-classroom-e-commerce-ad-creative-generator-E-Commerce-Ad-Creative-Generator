import os
import sys
import shutil
from unittest.mock import patch, MagicMock

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_ingestion import load_data
from src.train import train_model

def test_data_ingestion():
    test_path = "tests/temp_data/products.csv"
    result = load_data(test_path)
    assert os.path.exists(result)
    if os.path.exists("tests/temp_data"):
        shutil.rmtree("tests/temp_data")

# Patch ALL mlflow functions so they don't hit the real server
@patch("mlflow.set_experiment")
@patch("mlflow.set_tracking_uri")
@patch("mlflow.start_run")
@patch("mlflow.log_param")
@patch("mlflow.log_metric")
@patch("mlflow.log_artifact")
def test_training_flow(mock_artifact, mock_metric, mock_param, mock_start, mock_uri, mock_exp):
    # 1. Create dummy data
    os.makedirs("data", exist_ok=True)
    with open("data/products.csv", "w") as f:
        f.write("product_name,category,description\nA,B,C\n")

    # 2. Mock the start_run context manager
    mock_start.return_value.__enter__.return_value = MagicMock()
    
    # 3. Run training
    success = train_model("data/products.csv")
    
    # 4. Verify it worked
    assert success is True
    # Check if accuracy was logged
    args, _ = mock_metric.call_args
    assert args[0] == "accuracy"