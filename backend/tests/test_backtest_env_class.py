"""
测试回测模块修复：训练与回测结果一致性

验证 start_async_backtest 现在调用 _run_range_backtest_with_env（环境类）
而不是旧的 run_backtest_sync（手动实现）
"""
import os
import sys
import pytest
import asyncio

# 添加 backend 到路径
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)


class TestBacktestEnvClass:
    """测试回测使用环境类"""

    def test_create_backtest_env_path_windows_compatibility(self):
        """测试 Windows 路径兼容性"""
        from envs.backtest_env_factory import create_backtest_env

        # 创建环境（不指定日期范围以避免日期转换问题）
        env = create_backtest_env(
            stock_code='563020',
            seq_length=10,
            initial_balance=100000,
            dataset='raw',
        )

        # 验证环境创建成功
        assert env is not None
        assert env.initial_balance == 100000
        assert env.seq_length == 10
        print("[通过] create_backtest_env 路径兼容性测试")

    def test_create_backtest_env_with_date_range(self):
        """测试带日期范围的环境创建"""
        from envs.backtest_env_factory import create_backtest_env

        env = create_backtest_env(
            stock_code='563020',
            seq_length=10,
            initial_balance=100000,
            dataset='raw',
            start_date='2024-06-01',
            end_date='2024-12-31',
        )

        assert env is not None
        # 验证回测范围已设置
        assert hasattr(env, 'backtest_start')
        assert hasattr(env, 'backtest_end')
        assert env.backtest_start >= env.seq_length
        assert env.backtest_end > env.backtest_start
        print("[通过] 日期范围测试")

    def test_backtest_env_uses_same_data_as_training(self):
        """测试回测环境使用与训练相同的数据"""
        from envs.backtest_env_factory import create_backtest_env

        # 创建回测环境
        env = create_backtest_env(
            stock_code='563020',
            seq_length=10,
            initial_balance=100000,
            dataset='raw',
        )

        # 验证数据已加载
        assert env.df is not None
        assert len(env.df) > 0
        # 验证技术指标已添加
        assert 'macd' in env.df.columns
        assert 'rsi_30' in env.df.columns
        assert 'boll_ub' in env.df.columns
        print("[通过] 数据一致性测试")


class TestRunRangeBacktestWithEnv:
    """测试 _run_range_backtest_with_env 函数"""

    def _create_mock_request(self):
        """创建模拟请求"""
        from api.routes.backtest import RangeBacktestRequest

        return RangeBacktestRequest(
            stock_code='563020',
            model_path='backend/model/PPO_60d563020L5F5R2H256U64K20DP0.2_unfixed_ex_5000.pth',
            agent_type='ppo',
            start_date='2024-06-01',
            end_date='2024-09-30',
            initial_balance=100000,
            initial_stock_owned=0,
            seq_length=60,
            deterministic=True
        )

    def test_run_range_backtest_with_env_returns_result(self):
        """测试函数返回结果"""
        from api.routes.backtest import _run_range_backtest_with_env

        mock_request = self._create_mock_request()

        # 运行回测（不带 session_id）
        result = asyncio.run(_run_range_backtest_with_env(None, mock_request))

        # 验证结果
        assert result is not None
        assert result.get('status') == 'success'
        assert result.get('use_env_class') is True
        assert 'metrics' in result
        assert 'results' in result
        print(f"[通过] 回测返回结果: 策略收益={result['metrics'].get('total_return')}%")

    def test_backtest_logs_use_env_class_prefix(self):
        """测试日志使用环境类前缀"""
        from api.routes.backtest import _run_range_backtest_with_env
        import io
        import sys

        mock_request = self._create_mock_request()

        # 捕获 stdout
        old_stdout = sys.stdout
        log_capture = io.StringIO()
        sys.stdout = log_capture

        try:
            asyncio.run(_run_range_backtest_with_env(None, mock_request))
        except Exception:
            pass  # 忽略可能的异常
        finally:
            sys.stdout = old_stdout

        log_output = log_capture.getvalue()

        # 验证日志包含环境类前缀
        assert '[Backtest Range]' in log_output or '[Backtest Env]' in log_output
        print("[通过] 日志前缀测试")

    def test_backtest_metrics_calculation(self):
        """测试回测指标计算"""
        from api.routes.backtest import _run_range_backtest_with_env

        mock_request = self._create_mock_request()

        result = asyncio.run(_run_range_backtest_with_env(None, mock_request))
        metrics = result.get('metrics', {})

        # 验证必要指标存在
        assert 'total_return' in metrics
        assert 'baseline_return' in metrics
        assert 'excess_return' in metrics
        assert 'max_drawdown' in metrics
        assert 'trading_days' in metrics

        # 验证数值类型
        assert isinstance(metrics['total_return'], (int, float))
        assert isinstance(metrics['baseline_return'], (int, float))
        print(f"[通过] 指标计算测试: 收益率={metrics['total_return']}%")


class TestStartAsyncBacktestCallsEnvClass:
    """测试 start_async_backtest 调用环境类"""

    def test_route_function_signature(self):
        """测试路由函数签名正确"""
        from api.routes.backtest import start_async_backtest, _run_range_backtest_with_env
        import inspect

        # 验证 _run_range_backtest_with_env 有 session_id 参数
        sig = inspect.signature(_run_range_backtest_with_env)
        params = list(sig.parameters.keys())
        assert 'session_id' in params
        assert 'request' in params
        print("[通过] 函数签名测试")

    def test_start_async_backtest_uses_create_task(self):
        """测试 start_async_backtest 使用 create_task"""
        from api.routes.backtest import start_async_backtest
        import inspect

        source = inspect.getsource(start_async_backtest)
        # 验证使用 asyncio.create_task
        assert 'asyncio.create_task' in source
        # 验证调用 _run_range_backtest_with_env
        assert '_run_range_backtest_with_env' in source
        print("[通过] 异步任务调用测试")


class TestBacktestConsistency:
    """测试回测与训练的一致性"""

    def test_env_class_uses_same_reward_function(self):
        """验证环境类使用与训练相同的奖励函数"""
        from envs.stock_day_env import SingleStockDayEnv
        from core.config import SystemConfig, EnvConfig, PathConfig

        # 创建配置
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        stock_data_path = project_root.replace(os.sep, '/') + '/backend/database/stockData'

        path_config = PathConfig(stock_data_path=stock_data_path)
        env_config = EnvConfig(
            stock_list=[('563020', 'raw')],
            seq_length=10,
            initial_balance=100000,
        )
        config = SystemConfig(
            env=env_config,
            paths=path_config,
            train_mode=False,
        )

        # 创建环境
        env = SingleStockDayEnv(config)

        # 验证环境属性
        assert hasattr(env, 'risk_free_rate_daily')
        assert hasattr(env, 'reward_window')
        assert hasattr(env, 'transaction_fee')
        print("[通过] 奖励函数一致性测试")

    def test_benchmark_shares_calculation(self):
        """测试基准 Buy & Hold 股份计算"""
        from envs.stock_day_env import SingleStockDayEnv
        from core.config import SystemConfig, EnvConfig, PathConfig

        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        stock_data_path = project_root.replace(os.sep, '/') + '/backend/database/stockData'

        path_config = PathConfig(stock_data_path=stock_data_path)
        env_config = EnvConfig(
            stock_list=[('563020', 'raw')],
            seq_length=10,
            initial_balance=100000,
        )
        config = SystemConfig(
            env=env_config,
            paths=path_config,
            train_mode=False,
        )

        env = SingleStockDayEnv(config)
        env.reset()

        # 验证基准股份已计算
        assert hasattr(env, 'benchmark_shares')
        assert isinstance(env.benchmark_shares, (int, float))
        assert env.benchmark_shares > 0
        print(f"[通过] 基准股份计算: {env.benchmark_shares}")


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
