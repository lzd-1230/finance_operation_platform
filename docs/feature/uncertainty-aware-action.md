# 不确定度感知的动作调整机制

## 1. 问题背景

在强化学习交易系统中，模型给出的买卖建议可能对输入状态的微小变化非常敏感。如果模型对于某个决策的不确定度很高（即输入稍微变化，输出就大幅波动），那么这个决策的可靠性就较低。

**核心思想**：通过对输入指标进行扰动，观察动作输出的变化程度（标准差），用于衡量决策的不确定度。高不确定度时惩罚动作，使其可能落入"死区"（不交易）。

## 2. 设计方案

### 2.1 架构设计

```
┌─────────────────────────────────────────────────────────────────┐
│                    UncertaintyEstimator                         │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │ 输入: 原始状态 state, 策略网络 policy                        ││
│  │                                                             ││
│  │ 1. 生成扰动状态集合 (对每个指标分别扰动)                      ││
│  │ 2. 批量推理获取所有扰动状态的动作                            ││
│  │ 3. 计算动作的标准差 → uncertainty                           ││
│  │ 4. 调整原始动作: adjusted_action = f(action, uncertainty)   ││
│  │                                                             ││
│  │ 输出: adjusted_action, uncertainty                          ││
│  └─────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 核心组件

#### 2.2.1 UncertaintyConfig (配置)

```python
@dataclass
class UncertaintyConfig:
    enabled: bool = True                    # 是否启用不确定度估计
    perturbation_ratio: float = 0.02        # 扰动幅度 (±2%)
    num_perturbations: int = 2              # 每个指标扰动次数 (+ratio, -ratio)
    uncertainty_threshold: float = 0.3      # 不确定度阈值
    penalty_mode: str = "shrink"            # 惩罚模式: "shrink" | "threshold" | "mixed"
    shrink_factor: float = 1.0              # 收缩因子 (用于shrink模式)
    perturb_indicators: List[str] = None    # 要扰动的指标列表，None表示所有
```

#### 2.2.2 UncertaintyEstimator 类

新文件: `backend/core/uncertainty.py`

```python
class UncertaintyEstimator:
    """
    通过输入扰动估计决策的不确定度。

    工作流程:
    1. 对状态中的每个指标进行轻微扰动 (±2%)
    2. 收集所有扰动状态的模型输出动作
    3. 计算动作的标准差作为不确定度
    4. 根据不确定度调整原始动作
    """

    def __init__(self, config: UncertaintyConfig, device: torch.device):
        self.config = config
        self.device = device
        self.scaling = ScalingConfig()
        self.categories = ColumnCategories()

    def generate_perturbed_states(self, state: np.ndarray) -> np.ndarray:
        """
        生成扰动状态集合。

        对每个特征列分别进行 +ratio 和 -ratio 的扰动。

        Args:
            state: 原始状态 shape (seq_len, num_features)

        Returns:
            扰动状态集合 shape (num_perturbations * num_features, seq_len, num_features)
        """
        pass

    def estimate_uncertainty(
        self,
        state: np.ndarray,
        policy: nn.Module,
        original_action: float
    ) -> Tuple[float, float]:
        """
        估计不确定度并调整动作。

        Args:
            state: 原始状态
            policy: 策略网络
            original_action: 原始动作 [-1, 1]

        Returns:
            (adjusted_action, uncertainty)
        """
        pass

    def adjust_action(self, action: float, uncertainty: float) -> float:
        """
        根据不确定度调整动作。

        惩罚模式:
        - shrink: action * (1 - shrink_factor * uncertainty)
        - threshold: 不确定度超阈值则强制为0
        - mixed: 结合两种方式
        """
        pass
```

### 2.3 集成方式

#### 方案A: 在Env层面集成 (推荐)

修改 `SingleStockDayEnv`，增加不确定度估计功能：

```python
class SingleStockDayEnv:
    def __init__(self, ...):
        # ... 现有初始化 ...
        self.uncertainty_estimator = None
        self.uncertainty_config = UncertaintyConfig()

    def set_policy_for_uncertainty(self, policy: nn.Module, device: torch.device):
        """注入策略网络用于不确定度估计"""
        from core.uncertainty import UncertaintyEstimator
        self.uncertainty_estimator = UncertaintyEstimator(
            self.uncertainty_config, device
        )
        self.uncertainty_estimator.set_policy(policy)

    def step(self, action):
        # 在执行动作前进行不确定度调整
        if self.uncertainty_estimator is not None and self.uncertainty_config.enabled:
            current_state = self._get_state(self.date)
            action, uncertainty = self.uncertainty_estimator.estimate_and_adjust(
                current_state, action
            )
            # 记录到info中
            extra_info = {'uncertainty': uncertainty, 'original_action': original_action}

        # ... 继续原有的step逻辑 ...
```

**优点**：
- 训练和回测统一生效
- 不需要修改agent代码
- info中返回uncertainty可用于分析

#### 方案B: 在Agent层面集成

修改 `PPOAgent.select_action()`，在动作选择后进行调整：

```python
def select_action_with_uncertainty(self, state, env):
    action = self.select_action(state, deterministic=True)

    if self.uncertainty_estimator:
        action, uncertainty = self.uncertainty_estimator.estimate_and_adjust(
            state, self.policy_old, action
        )

    return action, uncertainty
```

**缺点**：需要同时修改训练和回测的调用代码。

### 2.4 扰动策略

#### 2.4.1 指标分组扰动

根据指标类型分组，每组使用不同的扰动策略：

| 指标类型 | 示例 | 扰动方式 |
|---------|------|---------|
| 价格类 | OHLC, 布林带, SMA | 相对扰动 ±2% |
| 成交量 | volume | 相对扰动 ±5% |
| 百分比指标 | RSI, DX | 绝对扰动 ±2 |
| 振荡指标 | MACD, CCI | 相对扰动 ±3% |
| 账户状态 | stock_owned, balance | 不扰动 (确定值) |

#### 2.4.2 扰动实现

```python
def _perturb_feature(self, state: np.ndarray, feature_idx: int, ratio: float) -> np.ndarray:
    """对指定特征列进行扰动"""
    perturbed = state.copy()
    # 只扰动最后一个时间步（当前状态）
    perturbed[-1, feature_idx] *= (1 + ratio)
    return perturbed
```

### 2.5 不确定度计算

```python
def compute_uncertainty(self, actions: np.ndarray) -> float:
    """
    计算动作的不确定度。

    Args:
        actions: 所有扰动状态对应的动作 shape (N,)

    Returns:
        uncertainty: 标准差归一化到 [0, 1]
    """
    std = np.std(actions)
    # 归一化：假设最大std约为0.5 (动作范围[-1,1])
    uncertainty = min(std / 0.5, 1.0)
    return uncertainty
```

### 2.6 动作调整策略

#### 策略1: 收缩模式 (shrink)

```python
adjusted = action * (1 - shrink_factor * uncertainty)
```

效果：高不确定度时，动作幅度缩小，更可能落入死区 (|action| < 0.15)

#### 策略2: 阈值模式 (threshold)

```python
if uncertainty > threshold:
    adjusted = 0.0  # 强制不交易
else:
    adjusted = action
```

#### 策略3: 混合模式 (mixed) - 推荐

```python
if uncertainty > hard_threshold:
    adjusted = 0.0
else:
    # 动态扩大死区
    effective_dead_zone = base_dead_zone + dead_zone_expansion * uncertainty
    if abs(action) < effective_dead_zone:
        adjusted = 0.0
    else:
        adjusted = action * (1 - shrink_factor * uncertainty)
```

## 3. 实现文件清单

| 文件 | 操作 | 描述 |
|-----|------|------|
| `backend/core/uncertainty.py` | 新建 | UncertaintyConfig, UncertaintyEstimator |
| `backend/core/config.py` | 修改 | 在EnvConfig中添加UncertaintyConfig |
| `backend/envs/stock_day_env.py` | 修改 | 集成不确定度估计和动作调整 |
| `backend/core/__init__.py` | 修改 | 导出新模块 |

## 4. 数据流

```
                    训练/回测流程
                         │
                         ▼
┌─────────────────────────────────────────────────────┐
│                   Agent.select_action()             │
│                         │                           │
│                         ▼                           │
│              original_action ∈ [-1, 1]              │
└─────────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────┐
│                   Env.step(action)                  │
│  ┌───────────────────────────────────────────────┐  │
│  │         UncertaintyEstimator (if enabled)     │  │
│  │                                               │  │
│  │  1. state = _get_state(date)                  │  │
│  │  2. perturbed_states = generate_perturbations │  │
│  │  3. perturbed_actions = policy(perturbed)     │  │
│  │  4. uncertainty = std(perturbed_actions)      │  │
│  │  5. adjusted_action = adjust(action, uncert)  │  │
│  └───────────────────────────────────────────────┘  │
│                         │                           │
│                         ▼                           │
│          _execute_continuous_action(adjusted)       │
│                         │                           │
│                         ▼                           │
│              reward, next_state, done               │
│                         │                           │
│                         ▼                           │
│         info = {..., 'uncertainty': float}          │
└─────────────────────────────────────────────────────┘
```

## 5. 配置示例

### 5.1 保守模式 (高不确定度惩罚)

```python
UncertaintyConfig(
    enabled=True,
    perturbation_ratio=0.02,
    penalty_mode="mixed",
    uncertainty_threshold=0.25,
    shrink_factor=1.5,
)
```

### 5.2 激进模式 (低不确定度惩罚)

```python
UncertaintyConfig(
    enabled=True,
    perturbation_ratio=0.01,
    penalty_mode="shrink",
    shrink_factor=0.5,
)
```

## 6. 验证方案

### 6.1 单元测试

```python
def test_uncertainty_estimator():
    # 1. 测试扰动生成
    state = np.random.randn(10, 20)  # seq_len=10, features=20
    estimator = UncertaintyEstimator(UncertaintyConfig(), device)
    perturbed = estimator.generate_perturbed_states(state)
    assert perturbed.shape[0] == 2 * 20  # +/- for each feature

    # 2. 测试不确定度计算
    actions = np.array([0.5, 0.52, 0.48, 0.55, 0.45])
    uncertainty = estimator.compute_uncertainty(actions)
    assert 0 <= uncertainty <= 1

    # 3. 测试动作调整
    adjusted = estimator.adjust_action(0.8, 0.5)  # high uncertainty
    assert abs(adjusted) < 0.8  # should be shrunk
```

### 6.2 集成测试

1. **训练验证**：观察训练曲线是否更稳定
2. **回测验证**：对比有/无不确定度估计的收益和风险指标
3. **可视化**：在前端展示每步的uncertainty值

## 7. 预期效果

1. **减少噪声交易**：高不确定度的决策被抑制
2. **提高鲁棒性**：模型对输入扰动更不敏感
3. **风险控制**：在市场波动大时自动减少交易
4. **可解释性**：uncertainty值可用于分析模型行为

## 8. 潜在问题与解决方案

| 问题 | 解决方案 |
|------|---------|
| 扰动计算增加推理时间 | 批量推理优化，GPU并行 |
| 训练时扰动可能干扰学习 | 可配置只在回测时启用 |
| 阈值难以确定 | 提供自适应阈值选项 |
| 可能过度保守 | 调整shrink_factor和threshold |

## 9. 实现总结 (2024-01 完成)

### 9.1 已完成的修改

| 文件 | 状态 | 改动内容 |
|------|------|---------|
| `backend/core/uncertainty.py` | ✅ 已实现 | `UncertaintyConfig` + `UncertaintyEstimator` 完整实现 |
| `backend/core/config.py` | ✅ 已实现 | `EnvConfig` 包含 uncertainty 相关字段 |
| `backend/core/__init__.py` | ✅ 已实现 | 导出 `UncertaintyConfig`, `UncertaintyEstimator`, `create_uncertainty_estimator` |
| `backend/envs/stock_day_env.py` | ✅ 已实现 | 新增 `set_policy_for_uncertainty()` 方法 + 在 `step()` 中集成不确定度调整 |
| `backend/train_process.py` | ✅ 已实现 | 第239行调用 `env.set_policy_for_uncertainty()` |
| `backend/api/routes/backtest.py` | ✅ 已实现 | 第135行调用 `env.set_policy_for_uncertainty()` |

### 9.2 核心实现细节

#### EnvConfig 配置字段

```python
# backend/core/config.py - EnvConfig 中的不确定度配置
uncertainty_enabled: bool = True           # 是否启用
uncertainty_perturbation_ratio: float = 0.02  # ±2% 扰动
uncertainty_shrink_factor: float = 1.0     # 收缩因子
uncertainty_num_perturbations: int = 10    # 扰动状态数量
```

#### SingleStockDayEnv 集成

```python
# backend/envs/stock_day_env.py

def set_policy_for_uncertainty(self, policy, device) -> None:
    """注入策略网络用于不确定度估计"""
    config = UncertaintyConfig(
        enabled=self.uncertainty_enabled,
        perturbation_ratio=getattr(self.env_config, 'uncertainty_perturbation_ratio', 0.02),
        shrink_factor=getattr(self.env_config, 'uncertainty_shrink_factor', 1.0),
        num_perturbations=getattr(self.env_config, 'uncertainty_num_perturbations', 10)
    )
    self.uncertainty_estimator = UncertaintyEstimator(config, device)
    self.uncertainty_estimator.set_policy(policy)

def step(self, action):
    # 在执行动作前进行不确定度调整
    original_action = action
    uncertainty = 0.0

    if is_continuous and self.uncertainty_estimator is not None:
        current_state = self._get_state(self.date)
        uncertainty, adjusted_action = self.uncertainty_estimator.estimate_and_adjust(
            current_state, float(action)
        )
        action = adjusted_action

    # ... 执行动作 ...

    info = {
        "action": action,
        "original_action": original_action,  # 调整前的动作
        "uncertainty": uncertainty,          # 不确定度 [0, 1]
        # ...
    }
```

### 9.3 工作流程图

```
原始状态 → 生成扰动状态集 → 批量推理 → 计算动作标准差 → 调整原始动作
     ↓           ↓              ↓            ↓              ↓
  [state]   [state±2%]    [actions]   [uncertainty]   [adjusted_action]
```

### 9.4 收缩调整公式

```python
# 收缩模式：高不确定度时缩小动作幅度
adjusted_action = action * (1 - shrink_factor * uncertainty)

# 示例：
# action=0.8, uncertainty=0.5, shrink_factor=1.0
# adjusted = 0.8 * (1 - 1.0 * 0.5) = 0.8 * 0.5 = 0.4
# 若 adjusted < 0.15 (死区阈值)，则不交易
```

### 9.5 验证结果

```
EnvConfig uncertainty fields:
  uncertainty_enabled: True
  uncertainty_perturbation_ratio: 0.02
  uncertainty_shrink_factor: 1.0
  uncertainty_num_perturbations: 10

SingleStockDayEnv methods:
  set_policy_for_uncertainty: True

UncertaintyEstimator test:
  Original state shape: (10, 20)
  Perturbed states shape: (10, 10, 20)
  Account features preserved: True

All implementation checks passed!
```

### 9.6 使用方式

训练和回测都已自动启用此功能：

1. **训练时**: `train_process.py` 在创建环境后自动调用 `env.set_policy_for_uncertainty(agent.policy_old, agent.device)`

2. **回测时**: `backtest.py` 路由在加载模型后自动调用 `env.set_policy_for_uncertainty(agent.policy_old, agent.device)`

3. **禁用**: 在前端配置中设置 `uncertainty_enabled: false` 或通过 EnvConfig 配置
