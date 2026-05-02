# 测试模块使用指南

## 概述

本项目测试模块采用 **pytest** 框架，遵循统一的目录结构组织测试用例，支持灵活的测试运行方式和自动化的测试报告生成。

## 目录结构

```
backend/tests/
├── pytest.ini              # pytest配置文件
├── conftest.py             # 全局fixtures和共享配置
├── backend/                # 后端核心功能测试
│   ├── test_seq_length.py
│   └── test_session_api.py
├── backtest/               # 回测功能测试
│   ├── test_backtest_index.py
│   ├── test_backtest_process.py
│   └── test_date_index.py
├── data_sources/           # 数据源测试
│   ├── test_akshare_index.py
│   └── test_indicators.py
├── inference/              # 模型推理测试
│   └── test_weight_loading.py
├── llm/                    # LLM集成测试
│   ├── test_llm_backtest.py
│   ├── test_market_overview.py
│   └── test_prompt_builder.py
└── training/               # 训练相关测试
    └── reward/             # 奖励函数测试
        ├── test_annualized_return.py
        ├── test_counterfactual.py
        ├── test_differential_return.py
        ├── test_downside_risk.py
        ├── test_price_offset.py
        └── test_uncertainty.py
```

## 快速开始

### 运行所有测试

```bash
cd backend
python -m pytest tests/ -v
```

### 运行指定分类测试

```bash
# 运行后端测试
python -m pytest tests/backend/ -v

# 运行回测测试
python -m pytest tests/backtest/ -v

# 运行训练奖励函数测试
python -m pytest tests/training/reward/ -v

# 运行LLM相关测试
python -m pytest tests/llm/ -v
```

### 运行单个测试文件

```bash
python -m pytest tests/backend/test_seq_length.py -v
python tests/backend/test_seq_length.py  # 直接运行
```

### 运行单个测试函数

```bash
python -m pytest tests/backend/test_seq_length.py::test_seq_length_none_check -v
```

## pytest 配置说明

`pytest.ini` 配置项：

```ini
[pytest]
testpaths = tests                 # 测试目录
python_files = test_*.py          # 测试文件命名规则
python_classes = Test*            # 测试类命名规则
python_functions = test_*         # 测试函数命名规则
addopts = -v --tb=short           # 输出格式和traceback长度
filterwarnings =                  # 警告过滤
    ignore::DeprecationWarning
    ignore::UserWarning
```

## 全局 Fixtures

`conftest.py` 提供了以下共享 fixtures：

| Fixture | 作用域 | 描述 |
|---------|--------|------|
| `project_root` | session | 项目根目录 |
| `backend_dir_fixture` | session | backend目录 |
| `sample_stock_data` | function | 模拟股票数据DataFrame |
| `mock_price_data` | function | 模拟价格和收益率数据 |

### 使用示例

```python
def test_with_sample_data(sample_stock_data):
    """使用共享的股票数据 fixture"""
    assert len(sample_stock_data) == 300
    assert 'close' in sample_stock_data.columns
```

## 测试分类说明

### 1. backend - 后端核心测试
测试后端API和核心功能的正确性，包括：
- seq_length参数处理
- Session API异常处理

### 2. backtest - 回测功能测试
测试回测流程的正确性，包括：
- 日期到索引的转换
- 回测进程数据处理
- 边界检查

### 3. data_sources - 数据源测试
测试数据获取和处理的正确性，包括：
- AKShare指数数据获取
- 技术指标计算

### 4. inference - 模型推理测试
测试模型加载和推理的正确性，包括：
- 权重加载兼容性
- 模型状态恢复

### 5. llm - LLM集成测试
测试LLM集成功能的正确性，包括：
- Prompt构建
- 大盘概览生成
- 索引越界问题修复

### 6. training/reward - 奖励函数测试
测试各种奖励函数的计算正确性，包括：
- 年化收益
- 反事实信用
- 差分收益
- 下行风险
- 价格偏移
- 不确定性影响

## 最佳实践

### 1. 编写新测试

```python
# tests/backend/test_new_feature.py
import pytest

def test_new_feature():
    """测试新功能"""
    assert True

@pytest.mark.parametrize("input,expected", [
    (1, 2),
    (2, 4),
    (3, 6),
])
def test_parametrized(input, expected):
    """参数化测试示例"""
    assert input * 2 == expected
```

### 2. 使用fixtures

```python
# tests/conftest.py 或各目录下的conftest.py
@pytest.fixture
def custom_fixture():
    setup_data = {"key": "value"}
    yield setup_data
    # 清理逻辑
```

### 3. 跳过测试

```python
@pytest.mark.skip(reason="功能待实现")
def test_future_feature():
    pass

@pytest.mark.skipif(condition, reason="条件不满足")
def test_conditional():
    pass
```

## 常见问题

### Q: 测试导入失败怎么办？
A: 确保在 `backend` 目录下运行测试，或检查 `sys.path` 配置。

### Q: 如何调试测试？
A: 使用 `-s` 参数输出print内容：
```bash
python -m pytest tests/backend/test_seq_length.py -s
```

### Q: 如何生成HTML报告？
```bash
python -m pytest tests/ --html=report.html
```

## 扩展阅读

- [PyTest官方文档](https://docs.pytest.org/)
- [pytest fixtures文档](https://docs.pytest.org/en/stable/fixtures.html)
