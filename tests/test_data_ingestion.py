"""Tests for data ingestion module"""
import pytest
import pandas as pd
from pathlib import Path
import tempfile
import shutil

from src.data_ingestion.csv_loader import CSVDataLoader
from src.data_ingestion.preprocessor import DataPreprocessor
from src.data_ingestion.feature_store import FeatureStore
from src.data_ingestion.pipeline import DataIngestionPipeline


@pytest.fixture
def sample_csv(tmp_path):
    """Create a sample CSV file for testing"""
    csv_path = tmp_path / "products.csv"
    df = pd.DataFrame({
        'title': ['Product 1', 'Product 2', 'Product 3'],
        'description': ['Description 1', 'Description 2', 'Description 3'],
        'category': ['Category A', 'Category B', 'Category A']
    })
    df.to_csv(csv_path, index=False)
    return str(csv_path)


@pytest.fixture
def temp_feature_store():
    """Create a temporary feature store"""
    temp_dir = tempfile.mkdtemp()
    store = FeatureStore(temp_dir)
    yield store
    shutil.rmtree(temp_dir)


def test_csv_loader(sample_csv):
    """Test CSV data loader"""
    loader = CSVDataLoader(sample_csv)
    df = loader.load()
    
    assert len(df) == 3
    assert 'title' in df.columns
    assert 'description' in df.columns
    assert 'loaded_at' in df.columns
    
    validation = loader.validate_data(df)
    assert validation['total_rows'] == 3
    assert validation['valid_rows'] == 3


def test_preprocessor():
    """Test data preprocessor"""
    preprocessor = DataPreprocessor()
    
    df = pd.DataFrame({
        'title': ['  Product 1  ', 'Product 2', ''],
        'description': ['Description 1', '  Description 2  ', 'Description 3'],
        'category': ['Category A', '', 'Category B']
    })
    
    processed = preprocessor.preprocess(df, create_targets=True)
    
    assert 'input_text' in processed.columns
    assert 'target_text' in processed.columns
    assert len(processed) <= len(df)  # Empty rows may be removed
    
    stats = preprocessor.get_stats()
    assert 'total_rows' in stats
    assert 'avg_input_length' in stats


def test_feature_store(temp_feature_store):
    """Test feature store"""
    df = pd.DataFrame({
        'title': ['Product 1', 'Product 2'],
        'description': ['Desc 1', 'Desc 2'],
        'input_text': ['Input 1', 'Input 2']
    })
    
    # Save features
    path = temp_feature_store.save_features(df, 'test_features')
    assert Path(path).exists()
    
    # Load features
    loaded_df = temp_feature_store.load_features('test_features')
    assert len(loaded_df) == 2
    assert 'title' in loaded_df.columns
    
    # List features
    features = temp_feature_store.list_features()
    assert len(features) == 1
    assert features[0]['name'] == 'test_features'


def test_pipeline(sample_csv, temp_feature_store):
    """Test complete pipeline"""
    pipeline = DataIngestionPipeline(
        csv_path=sample_csv,
        feature_store_path=temp_feature_store.store_path
    )
    
    splits = pipeline.run_full_pipeline(
        source='csv',
        max_samples=3,
        train_split=0.6,
        val_split=0.2,
        test_split=0.2
    )
    
    assert 'train' in splits
    assert 'val' in splits
    assert 'test' in splits
    assert len(splits['train']) > 0

