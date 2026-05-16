"""
Test ETF NAV fallback functionality with allow_nav_fallback parameter.
"""
import pytest
from fastapi.testclient import TestClient
import pandas as pd
import sys
import os

# Add backend to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from api.main import app
from api.routes.data import _looks_like_nav_fallback_frame, _is_etf_code


client = TestClient(app)


class TestNAVFallbackDetection:
    """Test NAV fallback detection logic."""

    def test_detect_nav_fallback_zero_volume(self):
        """Test detection of NAV data with all zero volume/amount/turnover."""
        # Create realistic NAV data pattern:
        # - high/low exact envelope of open/close
        # - open equals previous close
        # - all volume/amount/turnover zero
        df = pd.DataFrame({
            '开盘': [10.0, 10.5, 11.0, 10.8, 10.9],
            '收盘': [10.5, 11.0, 10.8, 10.9, 11.0],
            '最高': [10.5, 11.0, 11.0, 10.9, 11.0],  # max(open, close)
            '最低': [10.0, 10.5, 10.8, 10.8, 10.9],  # min(open, close)
            '成交量': [0, 0, 0, 0, 0],
            '成交额': [0, 0, 0, 0, 0],
            '换手率': [0, 0, 0, 0, 0]
        })
        assert _looks_like_nav_fallback_frame(df) == True

    def test_detect_normal_market_data(self):
        """Test that normal market data is not flagged as NAV fallback."""
        df = pd.DataFrame({
            '开盘': [10.0, 10.5, 11.0],
            '收盘': [10.5, 11.0, 10.8],
            '最高': [10.8, 11.2, 11.1],  # Different from max(open, close)
            '最低': [9.8, 10.3, 10.6],   # Different from min(open, close)
            '成交量': [1000, 1200, 900],
            '成交额': [10500, 13200, 9720],
            '换手率': [0.5, 0.6, 0.45]
        })
        assert _looks_like_nav_fallback_frame(df) is False

    def test_etf_code_detection(self):
        """Test ETF code pattern matching."""
        assert _is_etf_code('510300') is True  # Shanghai ETF
        assert _is_etf_code('159915') is True  # Shenzhen ETF
        assert _is_etf_code('600019') is False  # Stock


class TestAllowNAVFallbackParameter:
    """Test allow_nav_fallback parameter in download API."""

    @pytest.fixture
    def mock_nav_data_request(self):
        """Create mock NAV fallback data request."""
        return {
            'symbol': '513130',
            'start_date': '20200101',
            'end_date': '20201231',
            'adjust': 'qfq',
            'allow_nav_fallback': False
        }

    @pytest.fixture
    def mock_nav_dataframe(self):
        """Create mock NAV-like dataframe that triggers NAV detection."""
        return pd.DataFrame({
            '开盘': [1.0, 1.01, 1.02, 1.01, 1.03],
            '收盘': [1.01, 1.02, 1.01, 1.03, 1.04],
            '最高': [1.01, 1.02, 1.02, 1.03, 1.04],  # max(open, close)
            '最低': [1.0, 1.01, 1.01, 1.01, 1.03],   # min(open, close)
            '成交量': [0, 0, 0, 0, 0],
            '成交额': [0, 0, 0, 0, 0],
            '换手率': [0, 0, 0, 0, 0]
        })

    def test_download_rejects_nav_without_flag(self, mock_nav_data_request, mock_nav_dataframe, monkeypatch):
        """
        Test that download rejects NAV data when allow_nav_fallback=False.
        
        This test verifies the 422 error includes helpful instructions.
        """
        from api.routes import data
        
        # Mock the data source to return NAV-like data
        def mock_fetch(*args, **kwargs):
            return mock_nav_dataframe
        
        monkeypatch.setattr(data._data_sources['akshare'], 'fetch_stock_data', mock_fetch)

        response = client.post('/api/data/stocks/download', json=mock_nav_data_request)

        assert response.status_code == 422
        detail = response.json()['detail']
        assert 'NAV-derived fallback' in detail
        assert 'allow_nav_fallback=true' in detail

    def test_download_accepts_nav_with_flag(self, mock_nav_data_request, mock_nav_dataframe, monkeypatch):
        """
        Test that download accepts NAV data when allow_nav_fallback=True.
        
        This test verifies:
        1. Download succeeds (200 status)
        2. Response includes warning message
        """
        from api.routes import data
        
        # Mock the data source to return NAV-like data
        def mock_fetch(*args, **kwargs):
            return mock_nav_dataframe
        
        monkeypatch.setattr(data._data_sources['akshare'], 'fetch_stock_data', mock_fetch)

        # Update request to allow NAV fallback
        mock_nav_data_request['allow_nav_fallback'] = True

        response = client.post('/api/data/stocks/download', json=mock_nav_data_request)

        assert response.status_code == 200
        result = response.json()
        assert result['status'] == 'success'
        assert 'warning' in result
        assert 'volume=0' in result['warning']

    def test_download_normal_data_no_warning(self, monkeypatch):
        """
        Test that normal market data download does not include warning.
        """
        from api.routes import data
        
        def mock_fetch(*args, **kwargs):
            return pd.DataFrame({
                '开盘': [10.0, 10.5, 11.0],
                '收盘': [10.5, 11.0, 10.8],
                '最高': [10.8, 11.2, 11.1],
                '最低': [9.8, 10.3, 10.6],
                '成交量': [1000, 1200, 900],
                '成交额': [10500, 13200, 9720],
                '换手率': [0.5, 0.6, 0.45]
            })

        monkeypatch.setattr(data._data_sources['akshare'], 'fetch_stock_data', mock_fetch)

        request_data = {
            'symbol': '600019',
            'start_date': '20200101',
            'end_date': '20201231',
            'adjust': 'qfq',
            'allow_nav_fallback': False
        }

        response = client.post('/api/data/stocks/download', json=request_data)

        assert response.status_code == 200
        result = response.json()
        assert result['status'] == 'success'
        assert 'warning' not in result
