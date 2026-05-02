"""
Portfolio Complete Flow Tests

完整流程测试：使用 Mock 数据测试训练、回测和推理
"""

import os
import sys
import pytest
from unittest.mock import MagicMock, patch
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

# Add backend to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.core.config import SystemConfig, PortfolioConfig
from backend.portfolio.networks import PortfolioActorCritic
from backend.api.routes.portfolio import safe_json


def create_mock_cache(code: str, num_rows: int = 100, num_features: int = 30):
    """创建模拟股票数据缓存对象"""
    dates = pd.date_range(start='2024-01-01', periods=num_rows, freq='D')
    base_price = 10.0 + np.random.rand() * 90.0
    prices = base_price * (1 + np.cumsum(np.random.randn(num_rows) * 0.02))

    df = pd.DataFrame({
        'date': dates,
        'open': prices * (1 + np.random.randn(num_rows) * 0.01),
        'high': prices * (1 + np.abs(np.random.randn(num_rows) * 0.02)),
        'low': prices * (1 - np.abs(np.random.randn(num_rows) * 0.02)),
        'close': prices,
        'volume': np.abs(np.random.randn(num_rows) * 1000000) + 500000,
    })

    for i in range(5, num_features + 1):
        df[f'feature_{i}'] = np.random.randn(num_rows)

    class MockCache:
        def __init__(self, df, dates, code):
            self.df = df
            self.dates = np.array([str(d) for d in dates])
            self.price_offset = 0.0
            self.stock_code = code
            self.dataset_type = 'raw'
            self.columns = list(df.columns)

    return MockCache(df, dates, code)


def create_mock_data_manager(stock_codes: List[str], num_rows: int = 100):
    """创建模拟数据管理器"""
    mock_dm = MagicMock()

    # 预创建缓存
    cache_data = {code: create_mock_cache(code, num_rows) for code in stock_codes}

    def get_stock_data(code: str, dataset_type: str = "raw"):
        return cache_data.get(code, create_mock_cache(code, num_rows))

    def get_data_window(stock_code: str, date_idx: int, seq_length: int,
                        dataset_type: str = "train") -> Tuple[pd.DataFrame, int]:
        stock_cache = cache_data.get(stock_code)
        if stock_cache is not None:
            df = stock_cache.df
            start_idx = max(0, date_idx - seq_length + 1)
            end_idx = min(date_idx + 1, len(df))
            window = df.iloc[start_idx:end_idx].copy()
            return window, start_idx
        return pd.DataFrame(), 0

    def get_aligned_dates(stock_codes_list: List[str], dataset_type: str = "raw") -> List:
        if not stock_codes_list:
            return []
        first_stock = stock_codes_list[0]
        stock_cache = cache_data.get(first_stock)
        if stock_cache is not None:
            return list(stock_cache.dates)
        return list(range(num_rows))

    def preload(stock_pool: List[Tuple[str, str]], seq_length: int):
        for code, dataset in stock_pool:
            if code not in cache_data:
                cache_data[code] = create_mock_cache(code, num_rows)

    def get_cache_keys() -> set:
        return set(cache_data.keys())

    mock_dm.get_stock_data = get_stock_data
    mock_dm.get_data_window = get_data_window
    mock_dm.get_aligned_dates = get_aligned_dates
    mock_dm.preload = preload
    mock_dm.get_cache_keys = get_cache_keys

    return mock_dm


def create_mock_config(
    stock_codes: List[str] = None,
    min_stocks: int = 0,
    max_stocks: int = 0,
    initial_cash: float = 1000000.0
) -> SystemConfig:
    """创建测试配置"""
    if stock_codes is None:
        stock_codes = ["600019", "600000", "000001"]

    config = SystemConfig()
    config.portfolio.stock_pool = [(code, "raw") for code in stock_codes]
    config.portfolio.min_stocks = min_stocks
    config.portfolio.max_stocks = max_stocks
    config.portfolio.initial_cash = initial_cash
    config.portfolio.use_curriculum = False
    return config


class TestSafeJsonSerialization:
    """JSON 安全序列化测试"""

    def test_safe_json_serialization(self):
        """测试 JSON 安全序列化"""
        test_cases = [
            (float('-inf'), None),
            (float('inf'), None),
            (float('nan'), None),
            (1.5, 1.5),
            (0.0, 0.0),
            (-100.0, -100.0),
            (np.array([1.0, float('inf'), -float('inf')]), [1.0, None, None]),
            ({"value": float('inf')}, {"value": None}),
            ([1.0, float('nan'), 3.0], [1.0, None, 3.0]),
        ]

        for input_val, expected in test_cases:
            result = safe_json(input_val)
            if isinstance(expected, list):
                assert result == expected, f"Failed for {input_val}: got {result}, expected {expected}"
            elif expected is None:
                assert result is None, f"Failed for {input_val}: got {result}, expected None"
            else:
                assert result == expected, f"Failed for {input_val}: got {result}, expected {expected}"

        print("[PASS] Safe JSON serialization")


class TestPortfolioNetwork:
    """网络测试"""

    def test_portfolio_actor_critic(self):
        """测试 Portfolio Actor-Critic 网络"""
        state_dim = 35
        max_stocks = 5
        hidden_dim = 64
        n_attention_heads = 2
        n_attention_layers = 2

        policy = PortfolioActorCritic(
            state_dim=state_dim,
            max_stocks=max_stocks,
            hidden_dim=hidden_dim,
            n_attention_heads=n_attention_heads,
            n_attention_layers=n_attention_layers,
            use_return_prediction=True,
            return_pred_horizons=(1, 5, 10)
        )

        batch_size = 2
        seq_length = 10
        num_active_stocks = 3  # N 只活跃股票

        # 网络期望状态格式: (B, N, T, F) - batch, num_stocks, seq_len, features
        state = torch.randn(batch_size, num_active_stocks, seq_length, state_dim)

        with torch.no_grad():
            # 网络返回: (weight_logits, combined_value, return_preds, head_values)
            weight_logits, combined_value, return_preds, head_values = policy(state)

        # 验证输出形状 (根据网络 docstring)
        # weight_logits: (B, N+1) - N只股票 + 1个现金
        assert weight_logits.shape == (batch_size, num_active_stocks + 1), \
            f"Expected {(batch_size, num_active_stocks + 1)}, got {weight_logits.shape}"
        # combined_value: (B, 1) - 组合价值估计
        assert combined_value.shape == (batch_size, 1), \
            f"Expected {(batch_size, 1)}, got {combined_value.shape}"
        # return_preds: (B, N, 3) - 3个预测 horizon
        assert return_preds.shape == (batch_size, num_active_stocks, 3), \
            f"Expected {(batch_size, num_active_stocks, 3)}, got {return_preds.shape}"
        # head_values: (B, 5) - MHV 各头
        assert head_values.shape == (batch_size, 5), \
            f"Expected {(batch_size, 5)}, got {head_values.shape}"

        # 验证值是有限值
        assert torch.all(torch.isfinite(weight_logits)), "weight_logits contains non-finite values"
        assert torch.all(torch.isfinite(combined_value)), "combined_value contains non-finite values"
        assert torch.all(torch.isfinite(return_preds)), "return_preds contains non-finite values"
        assert torch.all(torch.isfinite(head_values)), "head_values contains non-finite values"

        print(f"[PASS] Portfolio Actor-Critic: weight_logits={weight_logits.shape}, value={combined_value.shape}")

    def test_pretrained_backbone_loading(self):
        """测试预训练 backbone 加载"""
        state_dim = 35
        max_stocks = 5
        hidden_dim = 64

        policy = PortfolioActorCritic(
            state_dim=state_dim,
            max_stocks=max_stocks,
            hidden_dim=hidden_dim
        )

        assert hasattr(policy, 'load_pretrained_backbone') or hasattr(policy, 'backbone')

        print("[PASS] Pretrained backbone loading available")


class TestPortfolioConfig:
    """配置测试"""

    def test_config_defaults(self):
        """测试默认配置"""
        config = PortfolioConfig()

        assert config.min_stocks == 0, "min_stocks should be 0"
        assert config.max_stocks == 0, "max_stocks should be 0 (auto)"
        assert config.initial_cash == 1000000.0
        assert config.use_curriculum == True

        print("[PASS] Config defaults: min_stocks=0, max_stocks=0 (auto)")

    def test_config_custom_values(self):
        """测试自定义配置"""
        config = PortfolioConfig()
        config.stock_pool = [("600019", "raw"), ("600000", "raw")]
        config.min_stocks = 1
        config.max_stocks = 5
        config.initial_cash = 500000.0

        assert len(config.stock_pool) == 2
        assert config.min_stocks == 1
        assert config.max_stocks == 5
        assert config.initial_cash == 500000.0

        print("[PASS] Config custom values set correctly")


class TestPortfolioMockDataManager:
    """Mock DataManager 测试"""

    def test_mock_data_manager_creation(self):
        """测试 Mock DataManager 创建"""
        stock_codes = ["600019", "600000"]
        mock_dm = create_mock_data_manager(stock_codes)

        # 测试基本方法存在
        assert hasattr(mock_dm, 'get_stock_data')
        assert hasattr(mock_dm, 'get_data_window')
        assert hasattr(mock_dm, 'get_aligned_dates')
        assert hasattr(mock_dm, 'preload')
        assert hasattr(mock_dm, 'get_cache_keys')

        # 测试 get_stock_data
        result = mock_dm.get_stock_data("600019")
        assert result is not None
        assert hasattr(result, 'df')
        assert hasattr(result, 'dates')

        # 测试 get_data_window
        window, start_idx = mock_dm.get_data_window("600019", 50, 10)
        assert isinstance(window, pd.DataFrame)
        assert isinstance(start_idx, int)

        # 测试 get_aligned_dates
        dates = mock_dm.get_aligned_dates(stock_codes)
        assert len(dates) == 100

        print("[PASS] Mock DataManager creation and methods")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
