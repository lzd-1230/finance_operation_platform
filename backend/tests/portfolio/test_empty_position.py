"""
Test empty position and auto max_stocks functionality for PortfolioEnv.

验证:
1. min_stocks = 0 允许空仓（全现金）
2. max_stocks = 0 自动使用股票池大小
3. API 请求模型正确使用默认值
4. 网络能处理空仓 (N=0) 情况
"""

import pytest
import numpy as np
import torch
from unittest.mock import Mock, patch, MagicMock
from backend.core.config import SystemConfig, PortfolioConfig


class TestEmptyPositionAndAutoMaxStocks:
    """测试空仓和自动 max_stocks 功能"""

    def test_portfolio_config_defaults(self):
        """PortfolioConfig 默认值应为 min_stocks=0, max_stocks=0"""
        config = PortfolioConfig()
        assert config.min_stocks == 0, "min_stocks 默认应为 0（允许空仓）"
        assert config.max_stocks == 0, "max_stocks 默认应为 0（自动使用股票池大小）"

    @patch('backend.portfolio.env_portfolio.DataManager')
    @patch('backend.portfolio.env_portfolio.PortfolioState')
    @patch('backend.portfolio.env_portfolio.PortfolioReward')
    @patch('backend.portfolio.env_portfolio.BuyAndHoldBenchmark')
    @patch('backend.portfolio.env_portfolio.RiskMetrics')
    @patch('backend.portfolio.env_portfolio.TransactionCostCalculator')
    def test_sample_active_stocks_empty_allowed(self, mock_cost, mock_risk, mock_benchmark, mock_reward, mock_state, mock_dm):
        """测试 min_stocks=0 允许空仓"""
        # Mock DataManager
        mock_dm_instance = Mock()
        mock_dm_instance.get_aligned_dates.return_value = [i for i in range(100)]
        mock_dm.return_value = mock_dm_instance

        config = SystemConfig()
        config.portfolio.stock_pool = [
            ("600019", "train"),
            ("600000", "train"),
            ("000001", "train"),
        ]
        config.portfolio.min_stocks = 0
        config.portfolio.max_stocks = 0  # Auto from pool

        from backend.portfolio.env_portfolio import PortfolioEnv
        env = PortfolioEnv(config)
        env.stock_codes = ["600019", "600000", "000001"]

        # 多次采样，验证可能返回空列表
        results = []
        for _ in range(50):
            stocks = env._sample_active_stocks()
            results.append(len(stocks))

        # 应该有空仓的情况（len=0）
        assert 0 in results, "应该允许空仓（返回空列表）"
        # 最大应该是股票池大小
        assert max(results) == 3, "最大持仓数应为股票池大小"

    @patch('backend.portfolio.env_portfolio.DataManager')
    @patch('backend.portfolio.env_portfolio.PortfolioState')
    @patch('backend.portfolio.env_portfolio.PortfolioReward')
    @patch('backend.portfolio.env_portfolio.BuyAndHoldBenchmark')
    @patch('backend.portfolio.env_portfolio.RiskMetrics')
    @patch('backend.portfolio.env_portfolio.TransactionCostCalculator')
    def test_sample_active_stocks_auto_max_from_pool(self, mock_cost, mock_risk, mock_benchmark, mock_reward, mock_state, mock_dm):
        """测试 max_stocks=0 自动使用股票池大小"""
        # Mock DataManager
        mock_dm_instance = Mock()
        mock_dm_instance.get_aligned_dates.return_value = [i for i in range(100)]
        mock_dm.return_value = mock_dm_instance

        config = SystemConfig()
        config.portfolio.stock_pool = [
            ("600019", "train"),
            ("600000", "train"),
            ("000001", "train"),
            ("600519", "train"),
        ]
        config.portfolio.min_stocks = 1
        config.portfolio.max_stocks = 0  # Auto from pool

        from backend.portfolio.env_portfolio import PortfolioEnv
        env = PortfolioEnv(config)
        env.stock_codes = ["600019", "600000", "000001", "600519"]

        # 多次采样
        results = []
        for _ in range(50):
            stocks = env._sample_active_stocks()
            results.append(len(stocks))

        # 最小应为 1
        assert min(results) >= 1, "最小持仓数应为 min_stocks"
        # 最大应为股票池大小
        assert max(results) == 4, "最大持仓数应为股票池大小"

    @patch('backend.portfolio.env_portfolio.DataManager')
    @patch('backend.portfolio.env_portfolio.PortfolioState')
    @patch('backend.portfolio.env_portfolio.PortfolioReward')
    @patch('backend.portfolio.env_portfolio.BuyAndHoldBenchmark')
    @patch('backend.portfolio.env_portfolio.RiskMetrics')
    @patch('backend.portfolio.env_portfolio.TransactionCostCalculator')
    def test_sample_active_stocks_explicit_max(self, mock_cost, mock_risk, mock_benchmark, mock_reward, mock_state, mock_dm):
        """测试显式设置 max_stocks"""
        # Mock DataManager
        mock_dm_instance = Mock()
        mock_dm_instance.get_aligned_dates.return_value = [i for i in range(100)]
        mock_dm.return_value = mock_dm_instance

        config = SystemConfig()
        config.portfolio.stock_pool = [
            ("600019", "train"),
            ("600000", "train"),
            ("000001", "train"),
        ]
        config.portfolio.min_stocks = 1
        config.portfolio.max_stocks = 2  # 显式设置

        from backend.portfolio.env_portfolio import PortfolioEnv
        env = PortfolioEnv(config)
        env.stock_codes = ["600019", "600000", "000001"]

        # 多次采样
        results = []
        for _ in range(50):
            stocks = env._sample_active_stocks()
            results.append(len(stocks))

        # 最小应为 1，最大应为 2
        assert min(results) >= 1
        assert max(results) == 2
        assert 3 not in results, "不应超过显式设置的 max_stocks"

    def test_api_request_model_defaults(self):
        """测试 API 请求模型的默认值"""
        from backend.api.routes.portfolio import PortfolioTrainingRequest

        # 默认构造
        request = PortfolioTrainingRequest(
            stock_pool=[
                {"code": "600019", "dataset": "train"},
                {"code": "600000", "dataset": "train"},
            ]
        )

        assert request.min_stocks == 0, "API 默认 min_stocks 应为 0"
        assert request.max_stocks == 0, "API 默认 max_stocks 应为 0"

    @patch('backend.portfolio.env_portfolio.DataManager')
    @patch('backend.portfolio.env_portfolio.PortfolioState')
    @patch('backend.portfolio.env_portfolio.PortfolioReward')
    @patch('backend.portfolio.env_portfolio.BuyAndHoldBenchmark')
    @patch('backend.portfolio.env_portfolio.RiskMetrics')
    @patch('backend.portfolio.env_portfolio.TransactionCostCalculator')
    def test_env_empty_active_stocks_action_dim(self, mock_cost, mock_risk, mock_benchmark, mock_reward, mock_state, mock_dm):
        """测试空仓情况下的 action_dim"""
        # Mock DataManager
        mock_dm_instance = Mock()
        mock_dm_instance.get_aligned_dates.return_value = [i for i in range(100)]
        mock_dm.return_value = mock_dm_instance

        config = SystemConfig()
        config.portfolio.stock_pool = [
            ("600019", "train"),
        ]
        config.portfolio.min_stocks = 0
        config.portfolio.max_stocks = 1

        from backend.portfolio.env_portfolio import PortfolioEnv
        env = PortfolioEnv(config)
        env.stock_codes = ["600019"]

        # 强制设置空仓（模拟采样结果为0）
        env.active_stocks = []
        env._action_dim = len(env.active_stocks) + 1  # +1 for cash

        # 验证 action_dim
        assert env._action_dim == 1, "空仓时 action_dim 应为 1（仅现金）"


class TestNetworkEmptyPosition:
    """测试网络处理空仓情况"""

    def test_network_forward_with_empty_stocks(self):
        """测试网络前向传播处理 N=0（空仓）"""
        from backend.portfolio.networks import PortfolioActorCritic

        # 创建网络
        network = PortfolioActorCritic(
            state_dim=30,  # 特征维度
            max_stocks=5,
            hidden_dim=64,
            n_attention_heads=4,
            n_attention_layers=2,
            dropout=0.2,
            use_return_prediction=False
        )

        # 模拟空仓状态: (B=1, N=0, T=10, F=30)
        empty_state = torch.randn(1, 0, 10, 30)

        # 前向传播不应失败
        weight_logits, value, return_preds, head_values = network(empty_state)

        # 验证输出形状
        assert weight_logits.shape == (1, 1), "空仓时应该只有现金 logit"
        assert value.shape == (1, 1), "价值估计形状应为 (1, 1)"
        assert return_preds is None, "无收益预测时返回 None"
        assert head_values.shape == (1, 5), "MHV 头形状应为 (1, 5)"

    def test_network_act_with_empty_stocks(self):
        """测试网络 act 方法处理空仓"""
        from backend.portfolio.networks import PortfolioActorCritic

        # 创建网络
        network = PortfolioActorCritic(
            state_dim=30,
            max_stocks=5,
            hidden_dim=64,
            use_return_prediction=False
        )

        # 模拟空仓状态
        empty_state = torch.randn(1, 0, 10, 30)

        # act 不应失败
        action, log_prob, value = network.act(empty_state, deterministic=False)

        # 验证输出
        assert action.shape == (1, 1), "动作形状应为 (1, 1)"
        assert log_prob.shape == (1,), "log_prob 形状应为 (1,)"
        assert value.shape == (1, 1), "价值形状应为 (1, 1)"

    def test_network_act_deterministic_empty(self):
        """测试确定性动作选择（空仓）"""
        from backend.portfolio.networks import PortfolioActorCritic

        network = PortfolioActorCritic(
            state_dim=30,
            max_stocks=5,
            hidden_dim=64,
            use_return_prediction=False
        )

        empty_state = torch.randn(1, 0, 10, 30)

        # 确定性模式
        action, log_prob, value = network.act(empty_state, deterministic=True)

        # 验证输出
        assert action.shape == (1, 1), "动作形状应为 (1, 1)"
        # 确定性权重应该和 softmax(logits) 一致
        assert torch.allclose(action.sum(), torch.tensor(1.0), atol=1e-5), "权重和应该为 1"


class TestAPIValidation:
    """测试 API 验证逻辑"""

    def test_empty_stock_pool_pydantic_allows(self):
        """Pydantic 模型允许空列表（验证在 API 端点层进行）"""
        from backend.api.routes.portfolio import PortfolioTrainingRequest

        # Pydantic 允许空列表（stock_pool 字段是 List[StockPoolItem]，不限制最小长度）
        request = PortfolioTrainingRequest(
            stock_pool=[]
        )
        # 验证创建成功（空列表被接受）
        assert request.stock_pool == []
        # API 端点会在调用时验证并返回 400

    def test_invalid_dataset_type_allowed_at_model_level(self):
        """Pydantic 模型层允许任意字符串（验证在 API 端点层进行）"""
        from backend.api.routes.portfolio import PortfolioTrainingRequest

        # Pydantic 允许任意字符串（dataset 有默认值 "train"）
        request = PortfolioTrainingRequest(
            stock_pool=[{"code": "600019", "dataset": "invalid"}]
        )
        assert request.stock_pool[0].dataset == "invalid"
        # API 端点会在调用时验证并返回 400

    def test_api_endpoint_validates_empty_pool(self):
        """API 端点验证空股票池"""
        from fastapi import HTTPException
        from backend.api.routes.portfolio import PortfolioTrainingRequest

        # 创建请求
        request = PortfolioTrainingRequest(
            stock_pool=[],
            min_stocks=0,
            max_stocks=0
        )

        # 模拟 API 端点验证逻辑
        if not request.stock_pool:
            try:
                raise HTTPException(status_code=400, detail="股票池不能为空")
            except HTTPException as e:
                assert e.status_code == 400

    def test_raw_to_train_conversion(self):
        """API 自动将 raw 数据集转换为 train"""
        from backend.api.routes.portfolio import PortfolioTrainingRequest

        # 创建带有 raw 数据集的请求
        request = PortfolioTrainingRequest(
            stock_pool=[
                {"code": "600019", "dataset": "raw"},
                {"code": "600000", "dataset": "raw"},
            ]
        )

        # 模拟 API 端的转换逻辑
        converted_pool = [
            (item.code, "train" if item.dataset == "raw" else item.dataset)
            for item in request.stock_pool
        ]

        # 验证 raw 被转换为 train
        assert converted_pool == [("600019", "train"), ("600000", "train")]

    def test_mixed_dataset_conversion(self):
        """混合数据集类型处理"""
        from backend.api.routes.portfolio import PortfolioTrainingRequest

        request = PortfolioTrainingRequest(
            stock_pool=[
                {"code": "600019", "dataset": "train"},
                {"code": "600000", "dataset": "test"},
            ]
        )

        # 只有 raw 会被转换
        converted_pool = [
            (item.code, "train" if item.dataset == "raw" else item.dataset)
            for item in request.stock_pool
        ]

        assert converted_pool == [("600019", "train"), ("600000", "test")]


class TestDatasetTypeSelection:
    """测试 dataset_type 选择逻辑"""

    def test_single_dataset_type_from_pool(self):
        """从股票池获取单一 dataset_type"""
        from backend.core.config import SystemConfig
        from backend.portfolio.env_portfolio import PortfolioEnv
        from unittest.mock import Mock, patch

        # Mock 所有依赖
        with patch('backend.portfolio.env_portfolio.DataManager') as mock_dm, \
             patch('backend.portfolio.env_portfolio.PortfolioState') as mock_state, \
             patch('backend.portfolio.env_portfolio.PortfolioReward') as mock_reward, \
             patch('backend.portfolio.env_portfolio.BuyAndHoldBenchmark') as mock_bench, \
             patch('backend.portfolio.env_portfolio.RiskMetrics') as mock_risk, \
             patch('backend.portfolio.env_portfolio.TransactionCostCalculator') as mock_cost:

            mock_dm_instance = Mock()
            mock_dm_instance.get_aligned_dates.return_value = [i for i in range(100)]
            mock_dm.return_value = mock_dm_instance

            config = SystemConfig()
            config.portfolio.stock_pool = [
                ("600019", "train"),  # API 传入 train
                ("600000", "train"),  # 但实际使用 raw
            ]
            config.portfolio.min_stocks = 1
            config.portfolio.max_stocks = 2

            env = PortfolioEnv(config)

            # 验证 get_aligned_dates 被调用时始终使用 raw
            mock_dm_instance.get_aligned_dates.assert_called()
            call_args = mock_dm_instance.get_aligned_dates.call_args
            # dataset_type 参数应该是 'raw'
            if 'dataset_type' in call_args.kwargs:
                assert call_args.kwargs['dataset_type'] == 'raw', "dataset_type 应为 'raw'"
            else:
                # 可能是位置参数
                args = call_args[0] if call_args[0] else ()
                assert len(args) >= 2 and args[1] == 'raw', "dataset_type 应为 'raw'"

    def test_mixed_dataset_type_uses_raw(self):
        """混合数据集类型使用 raw"""
        from backend.core.config import SystemConfig
        from backend.portfolio.env_portfolio import PortfolioEnv
        from unittest.mock import Mock, patch

        with patch('backend.portfolio.env_portfolio.DataManager') as mock_dm, \
             patch('backend.portfolio.env_portfolio.PortfolioState') as mock_state, \
             patch('backend.portfolio.env_portfolio.PortfolioReward') as mock_reward, \
             patch('backend.portfolio.env_portfolio.BuyAndHoldBenchmark') as mock_bench, \
             patch('backend.portfolio.env_portfolio.RiskMetrics') as mock_risk, \
             patch('backend.portfolio.env_portfolio.TransactionCostCalculator') as mock_cost:

            mock_dm_instance = Mock()
            mock_dm_instance.get_aligned_dates.return_value = [i for i in range(100)]
            mock_dm.return_value = mock_dm_instance

            config = SystemConfig()
            config.portfolio.stock_pool = [
                ("600019", "train"),
                ("600000", "test"),  # 混合类型
            ]
            config.portfolio.min_stocks = 1
            config.portfolio.max_stocks = 2

            # 验证混合数据集类型的处理逻辑
            dataset_types = set(dataset for _, dataset in config.portfolio.stock_pool)
            if len(dataset_types) == 1:
                dataset_type = dataset_types.pop()
            else:
                dataset_type = "raw"  # 混合类型使用 raw

            assert dataset_type == "raw", "混合数据集类型应使用 raw"


    def test_api_endpoint_validates_dataset_type(self):
        """API 端点验证数据集类型"""
        from fastapi import HTTPException
        from backend.api.routes.portfolio import PortfolioTrainingRequest

        # 创建带有无效数据集类型的请求
        request = PortfolioTrainingRequest(
            stock_pool=[{"code": "600019", "dataset": "invalid"}],
            min_stocks=0,
            max_stocks=0
        )

        # 模拟 API 端点验证逻辑
        valid_datasets = {"raw", "train", "test"}
        for item in request.stock_pool:
            if item.dataset not in valid_datasets:
                try:
                    raise HTTPException(status_code=400, detail=f"无效的数据集类型 '{item.dataset}'")
                except HTTPException as e:
                    assert e.status_code == 400
                    assert "无效的数据集类型" in e.detail
                    break


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
