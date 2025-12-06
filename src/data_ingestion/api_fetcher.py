"""API data fetcher for product data"""
import requests
import logging
import time
from typing import Optional, Dict, List
from datetime import datetime
import pandas as pd

logger = logging.getLogger(__name__)


class APIDataFetcher:
    """Fetch product data from REST API"""
    
    def __init__(
        self,
        api_url: str,
        api_key: Optional[str] = None,
        timeout: int = 30,
        rate_limit: Optional[float] = None
    ):
        """
        Initialize API data fetcher
        
        Args:
            api_url: Base URL of the API endpoint
            api_key: Optional API key for authentication
            timeout: Request timeout in seconds
            rate_limit: Optional delay between requests in seconds
        """
        self.api_url = api_url
        self.api_key = api_key
        self.timeout = timeout
        self.rate_limit = rate_limit
        self.last_request_time = 0
    
    def _get_headers(self) -> Dict[str, str]:
        """Get request headers with authentication if needed"""
        headers = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        return headers
    
    def _rate_limit_check(self):
        """Apply rate limiting if configured"""
        if self.rate_limit:
            elapsed = time.time() - self.last_request_time
            if elapsed < self.rate_limit:
                time.sleep(self.rate_limit - elapsed)
            self.last_request_time = time.time()
    
    def fetch_products(
        self,
        limit: Optional[int] = None,
        offset: int = 0,
        params: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Fetch products from API
        
        Args:
            limit: Maximum number of products to fetch
            offset: Offset for pagination
            params: Additional query parameters
        
        Returns:
            List of product dictionaries
        """
        self._rate_limit_check()
        
        query_params = {'offset': offset}
        if limit:
            query_params['limit'] = limit
        if params:
            query_params.update(params)
        
        try:
            logger.info(f"Fetching products from {self.api_url}")
            response = requests.get(
                self.api_url,
                headers=self._get_headers(),
                params=query_params,
                timeout=self.timeout
            )
            response.raise_for_status()
            
            data = response.json()
            
            # Handle different API response formats
            if isinstance(data, dict):
                products = data.get('products', data.get('data', data.get('results', [])))
            elif isinstance(data, list):
                products = data
            else:
                raise ValueError(f"Unexpected API response format: {type(data)}")
            
            # Add metadata
            for product in products:
                product['loaded_at'] = datetime.now().isoformat()
                product['source'] = 'api'
            
            logger.info(f"Fetched {len(products)} products from API")
            return products
        
        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching from API: {e}")
            raise
    
    def fetch_all_products(
        self,
        max_products: Optional[int] = None,
        batch_size: int = 100
    ) -> pd.DataFrame:
        """
        Fetch all products with pagination
        
        Args:
            max_products: Maximum total products to fetch
            batch_size: Number of products per API call
        
        Returns:
            DataFrame with all products
        """
        all_products = []
        offset = 0
        
        while True:
            batch = self.fetch_products(limit=batch_size, offset=offset)
            
            if not batch:
                break
            
            all_products.extend(batch)
            offset += len(batch)
            
            if max_products and len(all_products) >= max_products:
                all_products = all_products[:max_products]
                break
            
            if len(batch) < batch_size:
                break
        
        # Convert to DataFrame
        df = pd.DataFrame(all_products)
        
        # Ensure required columns exist
        if 'title' not in df.columns and 'name' in df.columns:
            df['title'] = df['name']
        if 'description' not in df.columns and 'desc' in df.columns:
            df['description'] = df['desc']
        
        logger.info(f"Fetched total of {len(df)} products")
        return df
    
    def test_connection(self) -> bool:
        """
        Test API connection
        
        Returns:
            True if connection successful
        """
        try:
            response = requests.get(
                self.api_url,
                headers=self._get_headers(),
                timeout=5
            )
            response.raise_for_status()
            logger.info("API connection test successful")
            return True
        except Exception as e:
            logger.error(f"API connection test failed: {e}")
            return False

