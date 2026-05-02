# Portfolio 测试套件

组合交易模块（Portfolio）的完整测试套件。

## 测试概述

| 测试文件 | 描述 | 测试数量 |
|---------|------|---------|
| `test_reward.py` | 奖励函数测试 | 8+ |
| `test_networks.py` | 网络架构测试 | 15+ |
| `test_env_complete.py` | 环境测试 | 20+ |
| `test_api_integration.py` | API 集成测试 | 15+ |
| `test_e2e.py` | 端到端测试 | 12+ |

## 快速开始

### 运行所有测试

```bash
# 从 backend 目录
cd backend
pytest tests/portfolio/ -v

# 或使用运行脚本
python tests/portfolio/run_all_tests.py
```

### 运行单个测试文件

```bash
pytest tests/portfolio/test_reward.py -v
pytest tests/portfolio/test_networks.py -v
pytest tests/portfolio/test_env_complete.py -v
pytest tests/portfolio/test_api_integration.py -v
pytest tests/portfolio/test_e2e.py -v
```

### 生成覆盖率报告

```bash
pytest tests/portfolio/ --cov=portfolio --cov-report=html
```

### 运行特定测试

```bash
# 按关键字
pytest tests/portfolio/ -k "reward" -v
pytest tests/portfolio/ -k "network" -v
pytest tests/portfolio/ -k "api" -v

# 按类名
pytest tests/portfolio/test_reward.py::test_concentration_penalty -v
```

## 测试内容

### 1. 奖励函数测试 (`test_reward.py`)

测试 5 组件奖励函数和 MHV 分解：

- ✅ 奖励计算基本功能
- ✅ 组件范围验证
- ✅ 集中度惩罚（HHI）
- ✅ 换手率惩罚
- ✅ 超额收益
- ✅ MHV 分解一致性
- ✅ 终端奖励

### 2. 网络测试 (`test_networks.py`)

测试 `PortfolioActorCritic` 网络：

- ✅ 网络初始化
- ✅ 前向传播形状
- ✅ 批次大小变化
- ✅ 输出值范围
- ✅ Softmax 归一化
- ✅ 课程学习（冻结/解冻）
- ✅ 梯度流
- ✅ 收益预测功能
- ✅ 确定性输出

### 3. 环境测试 (`test_env_complete.py`)

测试 `PortfolioEnv`：

- ✅ 环境创建和数据加载
- ✅ Reset 功能
- ✅ Step 功能和返回格式
- ✅ 动作处理和归一化
- ✅ 交易功能和成本计算
- ✅ Episode 流程
- ✅ 边界情况

### 4. API 集成测试 (`test_api_integration.py`)

测试 FastAPI 端点：

- ✅ 训练启动 API
- ✅ 训练状态查询 API
- ✅ 训练停止 API
- ✅ 股票打分 API
- ✅ 组合推荐 API
- ✅ 回测启动 API
- ✅ 模型列表 API
- ✅ 错误处理
- ✅ 请求验证

### 5. 端到端测试 (`test_e2e.py`)

测试完整工作流：

- ✅ 完整 Episode 流程
- ✅ 多 Episodes
- ✅ 前向/反向传播循环
- ✅ 梯度流验证
- ✅ 小规模训练循环
- ✅ 检查点保存/加载
- ✅ 奖励一致性
- ✅ 动作执行到组合更新
- ✅ 课程学习阶段转换
- ✅ 带预测特征的状态构建
- ✅ 错误恢复

## 依赖

测试需要以下依赖：

```bash
pytest
pytest-cov
torch
numpy
pandas
fastapi
```

## Mock 数据

部分测试使用 mock 数据，需要：

- 测试数据目录：`backend/database/stockData/`
- 至少包含两只股票的训练集数据（如 `159692`, `159770`）

如果缺少数据，相关测试会被跳过。

## CI/CD 集成

示例 GitHub Actions 配置：

```yaml
name: Portfolio Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.10'
      - name: Install dependencies
        run: |
          cd backend
          pip install -r requirements.txt
          pip install pytest pytest-cov
      - name: Run tests
        run: |
          cd backend
          pytest tests/portfolio/ -v --cov=portfolio --cov-report=xml
      - name: Upload coverage
        uses: codecov/codecov-action@v3
```

## 调试测试

### 查看详细输出

```bash
pytest tests/portfolio/test_e2e.py -v -s
```

### 只运行失败的测试

```bash
pytest tests/portfolio/ --lf
```

### 进入 pdb 调试

```bash
pytest tests/portfolio/test_e2e.py --pdb
```

## 常见问题

### ImportError: No module named 'backend'

确保从项目根目录运行测试，或使用 `-m pytest`：

```bash
cd backend
python -m pytest tests/portfolio/ -v
```

### 测试数据缺失

测试会尝试使用 `database/stockData/` 中的数据。如果数据不存在，某些测试会使用 mock。

### CUDA 相关错误

如果测试在没有 GPU 的机器上运行，确保设置：

```python
device = torch.device("cpu")
```

## 贡献指南

添加新测试时：

1. 使用清晰的测试名称
2. 添加 docstring 说明测试目的
3. 使用 fixtures 复用测试数据
4. 确保测试独立运行
5. 提供清晰的断言消息

## 参考资料

- [pytest 文档](https://docs.pytest.org/)
- [FastAPI 测试文档](https://fastapi.tiangolo.com/tutorial/testing/)
- 项目 CLAUDE.md: `../../../CLAUDE.md`
