"""
pytest 全局配置和 fixtures
"""
import sys
import os
from pathlib import Path

import pytest

# 启用 JSON 状态回退模式用于测试（允许在没有 MySQL 的情况下运行）
os.environ.setdefault("ENABLE_JSON_STATE_FALLBACK", "true")

# conftest.py位于 backend/tests/conftest.py
# __file__ = backend/tests/conftest.py
# parent = backend/tests/
# parent.parent = backend/
_backend_dir = Path(__file__).parent.parent.resolve()  # backend 目录
_project_root = _backend_dir.parent  # 项目根目录（backend的父目录）
_tests_dir = Path(__file__).parent.resolve()  # tests 目录


def pytest_configure(config):
    """在 pytest 配置阶段修改 sys.path，确保收集阶段就能正确导入"""
    # 清理 sys.path 中的无效条目（如 pytest fixture 对象）
    sys.path[:] = [p for p in sys.path if '<pytest_' not in p and not p.startswith('<')]

    # 添加 backend 目录（支持从 backend.xxx 导入）
    # 注意：backend 必须在 tests 之前添加，确保优先找到 backend.data_sources 而不是 tests.data_sources
    if str(_backend_dir) not in sys.path:
        sys.path.insert(0, str(_backend_dir))

    # 添加项目根目录（支持从项目根导入 backend.xxx）
    if str(_project_root) not in sys.path:
        sys.path.insert(0, str(_project_root))


# 在模块加载时也添加路径（确保在收集阶段就能工作）
# 注意：backend 必须在 tests 之前添加，确保优先找到 backend.data_sources 而不是 tests.data_sources
if str(_backend_dir) not in sys.path:
    sys.path.insert(0, str(_backend_dir))

if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))


@pytest.fixture(scope="session")
def project_root():
    """项目根目录"""
    return _backend_dir


@pytest.fixture(scope="session")
def backend_dir_fixture():
    """backend 目录"""
    return _backend_dir


@pytest.fixture
def sample_stock_data():
    """返回测试用的股票数据 DataFrame"""
    import pandas as pd
    import numpy as np
    from datetime import datetime

    dates = pd.date_range('2024-01-01', periods=300)
    np.random.seed(42)
    base_price = 100

    return pd.DataFrame({
        'date': dates,
        'open': base_price + np.random.randn(300).cumsum(),
        'close': base_price + np.random.randn(300).cumsum(),
        'high': base_price + np.random.randn(300).cumsum() + 2,
        'low': base_price + np.random.randn(300).cumsum() - 2,
        'volume': np.random.randint(1000000, 10000000, 300),
    })


@pytest.fixture
def mock_price_data():
    """模拟价格数据用于奖励函数测试"""
    import numpy as np

    # 模拟一系列价格
    prices = np.cumsum(np.random.randn(100) * 0.5) + 100
    returns = np.diff(prices) / prices[:-1]
    returns = np.insert(returns, 0, 0)

    return {
        'prices': prices,
        'returns': returns,
    }


@pytest.fixture
def realistic_stock_data(tmp_path):
    """创建模拟真实场景的股票数据

    模拟真实回测场景：
    1. 原始数据400天（2024-01-01开始）
    2. 添加技术指标后dropna()，丢失前119天warmup数据
    3. 保留原始DataFrame索引（不reset_index），索引从119开始
    4. 每行数据用其原始行号标记（便于追踪窗口内容）

    这样模拟了环境加载真实CSV的行为
    """
    import pandas as pd
    import numpy as np
    from data_sources.preprocessor import DataPreprocessor, TRAINING_INDICATORS

    # 原始数据：400天
    n_rows = 400
    start_date = pd.Timestamp('2024-01-01')
    dates = pd.date_range(start_date, periods=n_rows, freq='D')

    # 创建原始数据，用行号作为价格（便于验证）
    # 行0: close=100.0, 行1: close=100.1, ...
    df = pd.DataFrame({
        'date': dates,
        'close': 100.0 + np.arange(n_rows) * 0.1,
        'open': 100.0 + np.arange(n_rows) * 0.1 - 0.05,
        'high': 100.0 + np.arange(n_rows) * 0.1 + 0.1,
        'low': 100.0 + np.arange(n_rows) * 0.1 - 0.1,
        'volume': 1000000 + np.arange(n_rows) * 1000,
        'row_number': np.arange(n_rows)  # 标记原始行号，用于测试验证
    })

    # 保存为原始CSV（环境会重新加载并添加指标）
    csv_path = tmp_path / "TEST_STOCK.csv"
    df.to_csv(csv_path, index=False)

    # 模拟环境的处理流程：添加技术指标 + dropna
    preprocessor = DataPreprocessor()
    df_processed = preprocessor.add_technical_indicators(df, TRAINING_INDICATORS)
    df_processed = df_processed.dropna()  # 注意：不reset_index，保留原始索引

    # 验证warmup损失
    warmup_lost = len(df) - len(df_processed)
    print(f"\n[Fixture] 原始数据: {len(df)}行")
    print(f"[Fixture] 处理后: {len(df_processed)}行")
    print(f"[Fixture] Warmup丢失: {warmup_lost}行")
    print(f"[Fixture] 索引范围: {df_processed.index[0]} ~ {df_processed.index[-1]}")
    print(f"[Fixture] 日期范围: {df_processed['date'].iloc[0]} ~ {df_processed['date'].iloc[-1]}")

    # 返回：处理后的df（用于验证）、CSV路径、数据目录
    return df_processed, csv_path, tmp_path, warmup_lost


@pytest.fixture
def env_with_realistic_data(realistic_stock_data):
    """创建使用真实场景数据的环境

    Returns:
        (env, df_expected, warmup_lost):
            - env: 环境实例
            - df_expected: 预期的处理后DataFrame（用于验证）
            - warmup_lost: warmup丢失的行数
    """
    from core.config import SystemConfig, EnvConfig, PathConfig
    from envs.stock_day_env import SingleStockDayEnv

    df_expected, csv_path, data_dir, warmup_lost = realistic_stock_data

    config = SystemConfig(
        env=EnvConfig(
            stock_list=[("TEST_STOCK", "raw")],
            seq_length=10,
            initial_balance=100000,
            initial_stock_owned=1000,
            random_init=False
        ),
        paths=PathConfig(stock_data_path=str(data_dir)),
        train_mode=False
    )

    env = SingleStockDayEnv(config)

    return env, df_expected, warmup_lost
