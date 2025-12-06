"""Data preprocessing pipeline for product data"""
import pandas as pd
import logging
import re
from typing import Optional, Dict, List
from pathlib import Path

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Preprocess product data for model training"""
    
    def __init__(self):
        """Initialize preprocessor"""
        self.stats = {}
    
    def clean_text(self, text: str) -> str:
        """
        Clean text data
        
        Args:
            text: Raw text string
        
        Returns:
            Cleaned text
        """
        if pd.isna(text) or text is None:
            return ""
        
        text = str(text).strip()
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\-]', '', text)
        
        return text
    
    def create_input_text(self, row: pd.Series) -> str:
        """
        Create input text from product data
        
        Args:
            row: Product row with title and description
        
        Returns:
            Formatted input text for model
        """
        title = self.clean_text(row.get('title', ''))
        description = self.clean_text(row.get('description', ''))
        category = self.clean_text(row.get('category', ''))
        
        # Format: "Product: {title}. Description: {description}. Category: {category}"
        parts = []
        if title:
            parts.append(f"Product: {title}")
        if description:
            parts.append(f"Description: {description}")
        if category:
            parts.append(f"Category: {category}")
        
        return ". ".join(parts) if parts else ""
    
    def create_target_text(self, row: pd.Series, target_column: str = 'ad_creative') -> str:
        """
        Create target text (ad creative) from product data
        
        Args:
            row: Product row
            target_column: Column name containing target text
        
        Returns:
            Target text for training
        """
        if target_column in row and pd.notna(row[target_column]):
            return self.clean_text(row[target_column])
        
        # If no target exists, create a simple one from title
        title = self.clean_text(row.get('title', ''))
        if title:
            return f"Discover {title}! Shop now and get amazing deals."
        
        return ""
    
    def preprocess(
        self,
        df: pd.DataFrame,
        create_targets: bool = False,
        target_column: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Preprocess entire dataframe
        
        Args:
            df: Raw dataframe
            create_targets: Whether to create target ad creatives
            target_column: Column name for target text if exists
        
        Returns:
            Preprocessed dataframe
        """
        logger.info(f"Preprocessing {len(df)} rows")
        
        # Create a copy to avoid modifying original
        processed_df = df.copy()
        
        # Clean text columns
        text_columns = ['title', 'description', 'category']
        for col in text_columns:
            if col in processed_df.columns:
                processed_df[col] = processed_df[col].apply(self.clean_text)
        
        # Create input text
        processed_df['input_text'] = processed_df.apply(
            self.create_input_text,
            axis=1
        )
        
        # Create target text if needed
        if create_targets or target_column:
            processed_df['target_text'] = processed_df.apply(
                lambda row: self.create_target_text(row, target_column or 'ad_creative'),
                axis=1
            )
        
        # Remove rows with empty input text
        initial_count = len(processed_df)
        processed_df = processed_df[processed_df['input_text'].str.len() > 0]
        removed_count = initial_count - len(processed_df)
        
        if removed_count > 0:
            logger.warning(f"Removed {removed_count} rows with empty input text")
        
        # Calculate statistics
        self.stats = {
            'total_rows': len(processed_df),
            'avg_input_length': processed_df['input_text'].str.len().mean(),
            'max_input_length': processed_df['input_text'].str.len().max(),
            'min_input_length': processed_df['input_text'].str.len().min(),
        }
        
        logger.info(f"Preprocessing complete. Stats: {self.stats}")
        
        return processed_df
    
    def split_data(
        self,
        df: pd.DataFrame,
        train_split: float = 0.8,
        val_split: float = 0.1,
        test_split: float = 0.1,
        shuffle: bool = True,
        random_state: int = 42
    ) -> Dict[str, pd.DataFrame]:
        """
        Split data into train/val/test sets
        
        Args:
            df: Dataframe to split
            train_split: Training set proportion
            val_split: Validation set proportion
            test_split: Test set proportion
            shuffle: Whether to shuffle before splitting
            random_state: Random seed
        
        Returns:
            Dictionary with 'train', 'val', 'test' dataframes
        """
        # Validate splits
        total_split = train_split + val_split + test_split
        if abs(total_split - 1.0) > 0.01:
            raise ValueError(f"Splits must sum to 1.0, got {total_split}")
        
        df_to_split = df.copy()
        
        if shuffle:
            df_to_split = df_to_split.sample(frac=1, random_state=random_state).reset_index(drop=True)
        
        n = len(df_to_split)
        train_end = int(n * train_split)
        val_end = train_end + int(n * val_split)
        
        splits = {
            'train': df_to_split[:train_end],
            'val': df_to_split[train_end:val_end],
            'test': df_to_split[val_end:]
        }
        
        logger.info(f"Data split - Train: {len(splits['train'])}, "
                   f"Val: {len(splits['val'])}, Test: {len(splits['test'])}")
        
        return splits
    
    def get_stats(self) -> Dict:
        """Get preprocessing statistics"""
        return self.stats.copy()

