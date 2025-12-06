"""Complete data ingestion pipeline"""
import logging
from pathlib import Path
from typing import Optional, Dict
import pandas as pd

from .csv_loader import CSVDataLoader
from .api_fetcher import APIDataFetcher
from .preprocessor import DataPreprocessor
from .feature_store import FeatureStore

logger = logging.getLogger(__name__)


class DataIngestionPipeline:
    """Complete pipeline for data ingestion and preprocessing"""
    
    def __init__(
        self,
        csv_path: Optional[str] = None,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        feature_store_path: str = "./data/feature_store"
    ):
        """
        Initialize data ingestion pipeline
        
        Args:
            csv_path: Path to CSV file (optional)
            api_url: API endpoint URL (optional)
            api_key: API key for authentication (optional)
            feature_store_path: Path to feature store directory
        """
        self.csv_path = csv_path
        self.api_url = api_url
        self.api_key = api_key
        self.feature_store = FeatureStore(feature_store_path)
        self.preprocessor = DataPreprocessor()
        
        # Initialize loaders
        self.csv_loader = None
        if csv_path:
            self.csv_loader = CSVDataLoader(csv_path)
        
        self.api_fetcher = None
        if api_url:
            self.api_fetcher = APIDataFetcher(api_url, api_key)
    
    def ingest_from_csv(
        self,
        max_samples: Optional[int] = None,
        save_to_store: bool = True
    ) -> pd.DataFrame:
        """
        Ingest data from CSV file
        
        Args:
            max_samples: Maximum number of samples to load
            save_to_store: Whether to save to feature store
        
        Returns:
            Loaded DataFrame
        """
        if not self.csv_loader:
            raise ValueError("CSV loader not initialized. Provide csv_path.")
        
        logger.info("Starting CSV data ingestion")
        
        # Load data
        df = self.csv_loader.load(max_samples=max_samples)
        
        # Validate
        validation = self.csv_loader.validate_data(df)
        logger.info(f"Validation: {validation}")
        
        # Preprocess
        df = self.preprocessor.preprocess(df, create_targets=True)
        
        # Save to feature store
        if save_to_store:
            self.feature_store.save_features(
                df,
                feature_name="products",
                metadata={
                    'source': 'csv',
                    'validation': validation,
                    'preprocessing_stats': self.preprocessor.get_stats()
                }
            )
        
        return df
    
    def ingest_from_api(
        self,
        max_products: Optional[int] = None,
        save_to_store: bool = True
    ) -> pd.DataFrame:
        """
        Ingest data from API
        
        Args:
            max_products: Maximum number of products to fetch
            save_to_store: Whether to save to feature store
        
        Returns:
            Loaded DataFrame
        """
        if not self.api_fetcher:
            raise ValueError("API fetcher not initialized. Provide api_url.")
        
        logger.info("Starting API data ingestion")
        
        # Test connection
        if not self.api_fetcher.test_connection():
            raise ConnectionError("Failed to connect to API")
        
        # Fetch data
        df = self.api_fetcher.fetch_all_products(max_products=max_products)
        
        # Preprocess
        df = self.preprocessor.preprocess(df, create_targets=True)
        
        # Save to feature store
        if save_to_store:
            self.feature_store.save_features(
                df,
                feature_name="products",
                metadata={
                    'source': 'api',
                    'preprocessing_stats': self.preprocessor.get_stats()
                }
            )
        
        return df
    
    def split_and_save(
        self,
        df: pd.DataFrame,
        train_split: float = 0.8,
        val_split: float = 0.1,
        test_split: float = 0.1,
        save_to_store: bool = True
    ) -> Dict[str, pd.DataFrame]:
        """
        Split data and optionally save to feature store
        
        Args:
            df: DataFrame to split
            train_split: Training set proportion
            val_split: Validation set proportion
            test_split: Test set proportion
            save_to_store: Whether to save splits to feature store
        
        Returns:
            Dictionary with train/val/test splits
        """
        splits = self.preprocessor.split_data(
            df,
            train_split=train_split,
            val_split=val_split,
            test_split=test_split
        )
        
        if save_to_store:
            for split_name, split_df in splits.items():
                self.feature_store.save_features(
                    split_df,
                    feature_name=f"products_{split_name}",
                    metadata={
                        'split': split_name,
                        'rows': len(split_df)
                    }
                )
        
        return splits
    
    def run_full_pipeline(
        self,
        source: str = "csv",
        max_samples: Optional[int] = None,
        train_split: float = 0.8,
        val_split: float = 0.1,
        test_split: float = 0.1
    ) -> Dict[str, pd.DataFrame]:
        """
        Run complete ingestion pipeline
        
        Args:
            source: Data source ('csv' or 'api')
            max_samples: Maximum samples to ingest
            train_split: Training set proportion
            val_split: Validation set proportion
            test_split: Test set proportion
        
        Returns:
            Dictionary with train/val/test splits
        """
        logger.info(f"Running full pipeline from {source}")
        
        # Ingest data
        if source == "csv":
            df = self.ingest_from_csv(max_samples=max_samples)
        elif source == "api":
            df = self.ingest_from_api(max_products=max_samples)
        else:
            raise ValueError(f"Unknown source: {source}. Use 'csv' or 'api'")
        
        # Split data
        splits = self.split_and_save(
            df,
            train_split=train_split,
            val_split=val_split,
            test_split=test_split
        )
        
        logger.info("Pipeline completed successfully")
        return splits

