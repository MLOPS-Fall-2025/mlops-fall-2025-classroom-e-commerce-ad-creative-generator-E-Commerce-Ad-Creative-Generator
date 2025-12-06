"""CLI entry point for data ingestion"""
import argparse
import logging
import sys
from pathlib import Path

from src.utils.config import get_config
from .pipeline import DataIngestionPipeline

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main CLI function"""
    parser = argparse.ArgumentParser(description="Data Ingestion Pipeline")
    parser.add_argument(
        '--source',
        type=str,
        choices=['csv', 'api'],
        default='csv',
        help='Data source (csv or api)'
    )
    parser.add_argument(
        '--csv-path',
        type=str,
        help='Path to CSV file'
    )
    parser.add_argument(
        '--api-url',
        type=str,
        help='API endpoint URL'
    )
    parser.add_argument(
        '--api-key',
        type=str,
        help='API key for authentication'
    )
    parser.add_argument(
        '--max-samples',
        type=int,
        help='Maximum number of samples to ingest'
    )
    parser.add_argument(
        '--feature-store-path',
        type=str,
        help='Path to feature store directory'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to config file'
    )
    
    args = parser.parse_args()
    
    # Load config
    try:
        config = get_config()
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        sys.exit(1)
    
    # Use config values if not provided via CLI
    csv_path = args.csv_path or config.get('data', {}).get('csv_path')
    api_url = args.api_url
    api_key = args.api_key
    feature_store_path = args.feature_store_path or config.get('data', {}).get('feature_store_path')
    max_samples = args.max_samples or config.get('data', {}).get('max_samples')
    
    # Initialize pipeline
    try:
        pipeline = DataIngestionPipeline(
            csv_path=csv_path,
            api_url=api_url,
            api_key=api_key,
            feature_store_path=feature_store_path
        )
    except Exception as e:
        logger.error(f"Failed to initialize pipeline: {e}")
        sys.exit(1)
    
    # Run pipeline
    try:
        splits = pipeline.run_full_pipeline(
            source=args.source,
            max_samples=max_samples,
            train_split=config.get('data', {}).get('train_split', 0.8),
            val_split=config.get('data', {}).get('val_split', 0.1),
            test_split=config.get('data', {}).get('test_split', 0.1)
        )
        
        logger.info("=" * 50)
        logger.info("Pipeline Summary:")
        logger.info(f"  Train samples: {len(splits['train'])}")
        logger.info(f"  Val samples: {len(splits['val'])}")
        logger.info(f"  Test samples: {len(splits['test'])}")
        logger.info("=" * 50)
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

