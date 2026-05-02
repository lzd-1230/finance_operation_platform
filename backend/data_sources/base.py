"""
Abstract base class for data sources.
Provides a unified interface for fetching stock data from different providers.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from datetime import datetime
import pandas as pd


class DataSourceBase(ABC):
    """Abstract base class for stock data sources."""
    
    @abstractmethod
    def get_source_name(self) -> str:
        """Return the name of the data source."""
        pass
    
    @abstractmethod
    def get_source_id(self) -> str:
        """Return unique identifier for the data source."""
        pass
    
    @abstractmethod
    def fetch_stock_data(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        period: str = "daily",
        adjust: str = "hfq"
    ) -> pd.DataFrame:
        """
        Fetch historical stock data.
        
        Args:
            symbol: Stock symbol/code
            start_date: Start date in format YYYYMMDD
            end_date: End date in format YYYYMMDD
            period: Data period (daily, weekly, monthly)
            adjust: Price adjustment type (qfq: forward, hfq: backward, none)
            
        Returns:
            DataFrame with columns: date, open, high, low, close, volume, amount
        """
        pass
    
    @abstractmethod
    def list_available_stocks(self, market: Optional[str] = None) -> List[Dict[str, str]]:
        """
        List available stocks.
        
        Args:
            market: Optional market filter (e.g., 'sh', 'sz')
            
        Returns:
            List of dicts with 'code' and 'name' keys
        """
        pass
    
    @abstractmethod
    def search_stocks(self, keyword: str) -> List[Dict[str, str]]:
        """
        Search stocks by keyword.
        
        Args:
            keyword: Search keyword (code or name)
            
        Returns:
            List of matching stocks with 'code' and 'name' keys
        """
        pass
    
    def validate_symbol(self, symbol: str) -> bool:
        """
        Validate if a symbol is valid for this data source.
        
        Args:
            symbol: Stock symbol to validate
            
        Returns:
            True if valid, False otherwise
        """
        # Default implementation - can be overridden
        return len(symbol) == 6 and symbol.isdigit()
    
    def normalize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize DataFrame column names to standard format.
        
        Standard columns: date, open, high, low, close, volume, amount, code
        
        Args:
            df: Raw DataFrame from data source
            
        Returns:
            Normalized DataFrame with standard column names
        """
        # Default implementation - should be overridden for specific sources
        return df
    
    def get_latest_trade_date(self) -> str:
        """
        Get the latest trading date.
        
        Returns:
            Date string in YYYYMMDD format
        """
        # Default: return today's date
        return datetime.now().strftime("%Y%m%d")
    
    def is_available(self) -> bool:
        """
        Check if the data source is available/accessible.
        
        Returns:
            True if available, False otherwise
        """
        try:
            # Try to fetch a simple query to check availability
            return True
        except Exception:
            return False
