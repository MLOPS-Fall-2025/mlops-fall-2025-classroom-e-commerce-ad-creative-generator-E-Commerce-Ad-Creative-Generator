"""Configuration management utilities"""
import os
import yaml
from pathlib import Path
from typing import Dict, Any
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file"""
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_file, "r") as f:
        config = yaml.safe_load(f)
    
    # Override with environment variables if present
    override_with_env(config)
    
    return config


def override_with_env(config: Dict[str, Any]) -> None:
    """Override config values with environment variables"""
    # MLflow
    if os.getenv("MLFLOW_TRACKING_URI"):
        config["mlflow"]["tracking_uri"] = os.getenv("MLFLOW_TRACKING_URI")
    if os.getenv("MLFLOW_EXPERIMENT_NAME"):
        config["mlflow"]["experiment_name"] = os.getenv("MLFLOW_EXPERIMENT_NAME")
    
    # Model
    if os.getenv("MODEL_NAME"):
        config["model"]["name"] = os.getenv("MODEL_NAME")
    if os.getenv("MODEL_PATH"):
        config["model"]["model_path"] = os.getenv("MODEL_PATH")
    
    # API
    if os.getenv("API_HOST"):
        config["api"]["host"] = os.getenv("API_HOST")
    if os.getenv("API_PORT"):
        config["api"]["port"] = int(os.getenv("API_PORT"))
    
    # Data
    if os.getenv("CSV_FILE_PATH"):
        config["data"]["csv_path"] = os.getenv("CSV_FILE_PATH")


# Global config instance
_config = None


def get_config() -> Dict[str, Any]:
    """Get global configuration instance"""
    global _config
    if _config is None:
        _config = load_config()
    return _config

