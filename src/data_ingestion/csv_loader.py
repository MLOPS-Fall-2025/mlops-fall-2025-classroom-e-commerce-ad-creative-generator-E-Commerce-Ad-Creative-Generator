"""CSV data loader for product data"""
import pandas as pd
import logging
from pathlib import Path
from typing import Optional, Dict, List
from datetime import datetime

logger = logging.getLogger(__name__)


class CSVDataLoader:
    """Load product data from CSV files"""
    
    def __init__(self, csv_path: str):
        """
        Initialize CSV data loader
        
        Args:
            csv_path: Path to CSV file containing product data
        """
        self.csv_path = Path(csv_path)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
    
    def load(self, max_samples: Optional[int] = None) -> pd.DataFrame:
        """
        Load data from CSV file
        
        Args:
            max_samples: Maximum number of samples to load (None for all)
        
        Returns:
            DataFrame with product data
        """
        logger.info(f"Loading data from {self.csv_path}")
        
        try:
            df = pd.read_csv(self.csv_path)
            logger.info(f"Loaded {len(df)} rows from CSV")
            
            # Validate required columns
            required_columns = ['title', 'description']
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                raise ValueError(f"Missing required columns: {missing_columns}")
            
            # Limit samples if specified
            if max_samples and len(df) > max_samples:
                df = df.head(max_samples)
                logger.info(f"Limited to {max_samples} samples")
            
            # Add metadata
            df['loaded_at'] = datetime.now().isoformat()
            df['source'] = 'csv'
            
            return df
        
        except Exception as e:
            logger.error(f"Error loading CSV: {e}")
            raise
    
    def validate_data(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Validate loaded data
        
        Args:
            df: DataFrame to validate
        
        Returns:
            Dictionary with validation results
        """
        validation_results = {
            'total_rows': len(df),
            'null_titles': df['title'].isna().sum(),
            'null_descriptions': df['description'].isna().sum(),
            'empty_titles': (df['title'].str.strip() == '').sum(),
            'empty_descriptions': (df['description'].str.strip() == '').sum(),
            'valid_rows': len(df.dropna(subset=['title', 'description'])),
        }
        
        logger.info(f"Validation results: {validation_results}")
        return validation_results
    
    def get_sample_data(self, n: int = 5) -> List[Dict]:
        """
        Get sample data for inspection
        
        Args:
            n: Number of samples to return
        
        Returns:
            List of sample records
        """
        df = self.load()
        return df.head(n).to_dict('records')

