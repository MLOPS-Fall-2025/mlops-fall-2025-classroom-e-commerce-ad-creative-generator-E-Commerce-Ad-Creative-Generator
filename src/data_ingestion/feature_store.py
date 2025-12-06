"""Feature store for storing processed product data"""
import pandas as pd
import numpy as np
import logging
import json
from pathlib import Path
from typing import Optional, Dict, List, Any
from datetime import datetime
import pickle

logger = logging.getLogger(__name__)


def convert_to_serializable(obj: Any) -> Any:
    """
    Convert numpy/pandas types to native Python types for JSON serialization
    
    Args:
        obj: Object to convert
    
    Returns:
        JSON-serializable object
    """
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    elif pd.isna(obj):
        return None
    else:
        return obj


class FeatureStore:
    """Simple file-based feature store"""
    
    def __init__(self, store_path: str):
        """
        Initialize feature store
        
        Args:
            store_path: Base path for feature store
        """
        self.store_path = Path(store_path)
        self.store_path.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.store_path / "metadata.json"
        self._load_metadata()
    
    def _load_metadata(self):
        """Load feature store metadata"""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {
                'features': [],
                'created_at': datetime.now().isoformat(),
                'last_updated': None
            }
    
    def _save_metadata(self):
        """Save feature store metadata"""
        self.metadata['last_updated'] = datetime.now().isoformat()
        with open(self.metadata_file, 'w') as f:
            json.dump(convert_to_serializable(self.metadata), f, indent=2)
    
    def save_features(
        self,
        df: pd.DataFrame,
        feature_name: str,
        version: Optional[str] = None,
        metadata: Optional[Dict] = None
    ) -> str:
        """
        Save features to feature store
        
        Args:
            df: DataFrame with features
            feature_name: Name of the feature set
            version: Optional version identifier (defaults to timestamp)
            metadata: Optional metadata dictionary
        
        Returns:
            Path where features were saved
        """
        if version is None:
            version = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        feature_dir = self.store_path / feature_name / version
        feature_dir.mkdir(parents=True, exist_ok=True)
        
        # Save DataFrame as parquet (more efficient) and CSV (human readable)
        parquet_path = feature_dir / "features.parquet"
        csv_path = feature_dir / "features.csv"
        
        df.to_parquet(parquet_path, index=False)
        df.to_csv(csv_path, index=False)
        
        # Save metadata
        feature_metadata = {
            'feature_name': feature_name,
            'version': version,
            'rows': int(len(df)),  # Convert to native int
            'columns': list(df.columns),
            'saved_at': datetime.now().isoformat(),
            'metadata': convert_to_serializable(metadata or {})
        }
        
        metadata_path = feature_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(convert_to_serializable(feature_metadata), f, indent=2)
        
        # Update store metadata
        feature_entry = {
            'name': feature_name,
            'version': version,
            'path': str(feature_dir),
            'rows': int(len(df)),  # Convert to native int
            'saved_at': feature_metadata['saved_at']
        }
        
        # Remove old entry if exists
        self.metadata['features'] = [
            f for f in self.metadata['features']
            if not (f['name'] == feature_name and f['version'] == version)
        ]
        self.metadata['features'].append(feature_entry)
        self._save_metadata()
        
        logger.info(f"Saved features '{feature_name}' version '{version}' "
                   f"with {len(df)} rows to {feature_dir}")
        
        return str(feature_dir)
    
    def load_features(
        self,
        feature_name: str,
        version: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Load features from feature store
        
        Args:
            feature_name: Name of the feature set
            version: Version to load (defaults to latest)
        
        Returns:
            DataFrame with features
        """
        if version is None:
            # Get latest version
            versions = [
                f for f in self.metadata['features']
                if f['name'] == feature_name
            ]
            if not versions:
                raise ValueError(f"Feature '{feature_name}' not found in store")
            
            version = max(versions, key=lambda x: x['saved_at'])['version']
        
        feature_dir = self.store_path / feature_name / version
        parquet_path = feature_dir / "features.parquet"
        
        if not parquet_path.exists():
            raise FileNotFoundError(
                f"Feature '{feature_name}' version '{version}' not found"
            )
        
        df = pd.read_parquet(parquet_path)
        logger.info(f"Loaded features '{feature_name}' version '{version}' "
                   f"with {len(df)} rows")
        
        return df
    
    def list_features(self) -> List[Dict]:
        """
        List all available features
        
        Returns:
            List of feature metadata dictionaries
        """
        return self.metadata['features'].copy()
    
    def get_latest_version(self, feature_name: str) -> Optional[str]:
        """
        Get latest version of a feature
        
        Args:
            feature_name: Name of the feature
        
        Returns:
            Latest version string or None if not found
        """
        versions = [
            f for f in self.metadata['features']
            if f['name'] == feature_name
        ]
        if not versions:
            return None
        
        latest = max(versions, key=lambda x: x['saved_at'])
        return latest['version']
    
    def delete_features(self, feature_name: str, version: Optional[str] = None):
        """
        Delete features from store
        
        Args:
            feature_name: Name of the feature set
            version: Version to delete (if None, deletes all versions)
        """
        if version:
            feature_dir = self.store_path / feature_name / version
            if feature_dir.exists():
                import shutil
                shutil.rmtree(feature_dir)
                logger.info(f"Deleted feature '{feature_name}' version '{version}'")
            
            # Update metadata
            self.metadata['features'] = [
                f for f in self.metadata['features']
                if not (f['name'] == feature_name and f['version'] == version)
            ]
        else:
            # Delete all versions
            feature_base_dir = self.store_path / feature_name
            if feature_base_dir.exists():
                import shutil
                shutil.rmtree(feature_base_dir)
                logger.info(f"Deleted all versions of feature '{feature_name}'")
            
            # Update metadata
            self.metadata['features'] = [
                f for f in self.metadata['features']
                if f['name'] != feature_name
            ]
        
        self._save_metadata()

