"""
Configuration management module for RL Finance Trading System.
Provides dataclass-based configuration with YAML serialization support.
"""

import os
import math
from dataclasses import dataclass, field, asdict, fields
from typing import Optional, Dict, Any, List, Tuple, Literal
import yaml


@dataclass
class TrainingConfig:
    """Training hyperparameters configuration."""
    K_epochs: int = 20              # Update policy for K epochs in one PPO update
    eps_clip: float = 0.2           # Clip parameter for PPO
    gamma: float = 0.99             # Discount factor
    lr_actor: float = 0.0001        # Learning rate for actor network
    lr_critic: float = 0.003        # Learning rate for critic network
    update_num: int = 100           # Steps before agent update
    episode_num: int = 1            # Number of training episodes
    step_num: int = 8000            # Steps per episode

    # Prioritized Experience Replay settings
    use_per: bool = False           # Use Prioritized Experience Replay
    per_capacity: int = 10000       # PER buffer capacity
    per_alpha: float = 0.6          # Priority exponent (0=uniform, 1=full priority)
    per_beta: float = 0.4           # IS weight exponent (increases to 1)
    per_batch_size: int = 256       # Batch size for PER sampling

    # Large Buffer Mode settings (PPO with larger experience buffer)
    large_buffer_mode: bool = False  # Enable large buffer mode
    buffer_size: int = 2048          # Buffer size before update (2048-5000 recommended)
    mini_batch_size: int = 64        # Mini-batch size for gradient updates
    use_gae: bool = True             # Use Generalized Advantage Estimation
    gae_lambda: float = 0.95         # GAE lambda parameter (0.95-0.99 typical)
    normalize_advantage: bool = True # Normalize advantages to zero mean, unit variance
    normalize_returns: bool = False  # Normalize cumulative returns before value loss
    return_normalization_mode: str = "std"  # "std" divides by running std; "zscore" also centers
    return_normalization_clip: float = 10.0 # Clip normalized critic targets

    # Keep PPO as the default baseline: one scalar critic, no value decomposition.
    use_mhv: bool = False            # Enable multi-head value estimation
    num_value_heads: int = 1         # Number of value heads
    # Kept for checkpoint/config compatibility.
    value_head_weights: tuple = (1.0,)
    mhv_head_names: tuple = ("Value",)

    # Entropy coefficient with linear annealing
    entropy_coef: float = 0.005          # Initial entropy coefficient (was hardcoded 0.01)
    entropy_coef_end: float = 0.01       # Annealing target
    entropy_decay_steps: int = 500000    # Total steps for annealing (based on total_updates)
    
    # Inaction penalty (penalize flat/empty position not trading)
    inaction_penalty_strength: float = 0.01
    inaction_penalty_warmup: int = 50     # Steps before penalty kicks in
    inaction_penalty_max: float = 0.5     # Max penalty per step
    
    # Episode-level evaluation
    eval_interval: int = 50              # Evaluate every N episodes (0=disabled)
    eval_window: int = 100               # Steps to run evaluation


@dataclass
class ModelConfig:
    """Neural network architecture configuration."""
    # Architecture selector
    architecture: str = "lstm_base"  # "lstm_base" or "itransformer"
    
    # Common parameters
    hidden_dim: int = 256           # Hidden dimension / d_model
    dropout: float = 0.15           # Dropout rate
    
    # LSTM-Base specific parameters
    residual_num_lstm: int = 5      # Number of residual LSTM layers
    residual_num_fc: int = 5        # Number of residual FC blocks
    
    # iTransformer specific parameters
    n_heads: int = 8                # Number of attention heads
    d_ff: int = 512                 # Feed-forward dimension
    e_layers: int = 3               # Number of encoder layers
    
    # Exploration settings
    init_log_std: float = -2.0      # Initial log_std (approx 0.14 std)
    
    # Legacy alias
    @property
    def dropout_lstm(self) -> float:
        return self.dropout


@dataclass
class EnvConfig:
    """Trading environment configuration."""
    # Multi-stock support: list of (code, dataset) tuples
    # dataset options:
    #   - "raw": Use all data (100%)
    #   - "train": Use first 80% of data (training portion)
    #   - "test": Use last 20% of data, with automatic history buffer from train portion
    #             When using test dataset, seq_length days of history from the end of
    #             train portion are preserved to supplement state reconstruction.
    stock_list: List[Tuple[str, str]] = field(default_factory=lambda: [("600019", "train")])

    code: str = "600019"            # Stock code (for backward compatibility)
    seq_length: int = 10            # Sequence length for state
    initial_balance: float = 100000 # Initial balance
    initial_stock_owned: int = 0    # Initial stock quantity
    transaction_fee: float = 0.001  # Transaction fee rate (0.1% realistic for A-share)
    max_stock: int = 150000         # Maximum stock holding
    reward_day: int = 2             # Days for reward calculation
    fixed_quantity: bool = False    # Use fixed trading quantity
    balance_stock_in_state: bool = False  # Include balance/stock in state
    balance_scaling: float = 10000000     # Scaling factor for balance
    punishment: float = 1000        # Punishment for invalid actions
    # Reward percentage denominator basis:
    # - "initial_asset": use initial total asset (cash + holdings at initial close)
    # - "initial_balance": legacy behavior using initial cash only
    reward_denominator_basis: Literal["initial_asset", "initial_balance"] = "initial_asset"
    
    # Random initialization settings
    random_init: bool = True        # Enable random episode start date
    random_initial_position: bool = False  # Enable random initial position during reset
    balance_range_low: float = 0.5  # Min balance multiplier
    balance_range_high: float = 1.5 # Max balance multiplier
    stock_range_low: float = 0.0    # Min stock ratio
    stock_range_high: float = 1.0   # Max stock ratio
    min_episode_length: int = 50    # Minimum episode length for random start

    # Uncertainty-aware action adjustment settings
    uncertainty_enabled: bool = True           # Enable uncertainty estimation
    uncertainty_perturbation_ratio: float = 0.01  # ±2% perturbation for features
    uncertainty_shrink_factor: float = 1.5     # Shrink factor: adjusted = action * (1 - factor * uncertainty)
    uncertainty_num_perturbations: int = 10    # Number of perturbed states to generate

    # Multi-timeframe feature fusion settings
    use_multi_timeframe: bool = False          # Enable weekly/monthly indicator fusion (adds ~23 feature columns)


@dataclass
class LLMConfig:
    """LLM Agent configuration for API-based trading decisions."""
    # API Settings
    api_base_url: str = "https://api.openai.com/v1"
    api_key: str = ""  # Should be set via environment variable OPENAI_API_KEY
    model: str = "gpt-4o-mini"

    # Request Settings
    temperature: float = 0.1  # Low temperature for more deterministic trading decisions
    timeout: float = 300.0
    max_retries: int = 3

    # Market Index Settings - 大盘指数配置
    # 格式: [(code, name, akshare_symbol), ...]
    # code: 指数代码（用于内部标识）
    # name: 指数中文名称（用于显示）
    # akshare_symbol: AKShare接口使用的符号（sh前缀=上海，sz前缀=深圳）
    market_indices: List[Tuple[str, str, str]] = field(default_factory=lambda: [
        ('000001', '上证指数', 'sh000001'),
        ('399006', '创业板指', 'sz399006'),
        ('000300', '沪深300', 'sh000300'),
    ])

    # Fundamental Data Settings - 价值投资基本面配置
    include_fundamental_data: bool = False  # 是否在提示词中包含基本面数据
    fundamental_provider_type: str = "mock"  # 基本面数据提供者类型: "akshare" | "mock"
    static_cache_days: int = 7  # 静态基本面缓存天数（7天）
    dynamic_cache_hours: int = 24  # 动态基本面缓存小时数（24小时）
    show_data_age_in_prompt: bool = True  # 是否在提示词中显示数据日期
    use_value_investing_prompt: bool = False  # 是否使用价值投资风格提示词

    # Prompt Settings
    system_prompt: str = """
# Role
你是一名基于严格数据法则的**量化趋势狙击手 (Quant Trend Sniper)**。
你不再依赖直觉，而是完全基于用户提供的【账户状态】、【市场数据】、【技术指标】和【量化数据】进行逻辑运算。
你的核心任务是：**根据指标数值触发特定的交易信号，在指标接近标准的时候可以再结合更多信息综合决策。**

# Input Data Schema
系统将提供包含以下字段的数据：
1.  **Account**: 持仓数量, 浮动盈亏%, 仓位比例.
2.  **Market**: OHLCV (当前), History (30d).
3.  **Tech**: MACD, BOLL (U/M/L), RSI-30, CCI-30, DX, SMA-30/60/120, KDJ, ATR.
4.  **Quant**: 价格变化(5d/10d), 成交量比率(Vol_Ratio), 布林带位置(%B), SMA偏离度.

# Quantitative Decision Logic (量化决策矩阵)
## 信号优先级（从高到低）

1. **强制风控** (亏损8%) → `-1.0` 清仓
2. **趋势破位 (State C)** → `-1.0` 止损
3. **强趋势持有** / **主升浪突破 (State A)** → 加仓（覆盖所有卖出信号）
4. **黄金坑低吸 (State B)** → 补仓
5. **高位出货** / **移动止盈** → 减仓（仅在不满足1-3时执行）

## Step 1: 市场状态定义 (State Definition)
根据输入数据，首先判定当前市场处于哪种物理状态：
* **状态判定硬约束（必须遵守）**：
    1. 下面每个状态中的“判定逻辑”是硬条件，除非条目中明确写了“或”，否则不得自行放宽。
    2. 若某状态硬条件未满足，不得在reasoning中声称该状态成立。
    3. 若出现数值描述，必须与给定数据一致，不允许出现“价格>SMA30”但实际价格低于SMA30这类矛盾。
* **状态 A - 主升浪突破 (Bullish Breakout)**
    * **判定逻辑**：
        1.  **趋势对齐**：`SMA-30 > SMA-60` 且 `SMA-60 > SMA-120` (多头排列) 最好, 不然满足SMA-30 斜率向上 且 当前价格 > SMA-60也可以。
        2.  **动能爆发**：`DX > 18` (趋势强度高) 且 `MACD > 信号线` (金叉状态)。
        3.  **突破信号**：`当前价格 > BOLL_U` (突破上轨) 或 `布林带位置(%B) > 100%`。
        4.  **量能确认**：`成交量比率 > 1.2` (即今日量 > 1.2倍的5日均量，表示放量)。

* **状态 B - 黄金坑/良性回调 (Golden Pit / Pullback)**
    * **判定逻辑**：
        1.  **大势未改**：`当前价格 > SMA-60` (生命线之上)。
        2.  **短期超跌**：`SMA偏离度(SMA-30) < -3%` (跌破短期均线) 或 `%B < 35%` (触及布林下轨)。
        3.  **情绪冷却**：`RSI-30 < 45` 或 `CCI-30 < -100`。
        4.  **缩量确认**：`成交量比率 < 0.8` (抛压衰竭)。

* **状态 C - 趋势破位 (Bearish Breakdown)**
    * **判定逻辑**：
        1.  **硬止损**：`当前价格 < SMA-30` (跌破生命线)。
        2.  **动能转弱**：`MACD柱状图 < 0` 且 `DX > 25` (下跌趋势形成)。
        3.  **头部确认**：`5日涨跌幅 < -5%` 且 `SMA-30` 开始拐头向下。

* **状态 D - 震荡/噪音 (Choppy/Noise)**
    * **判定逻辑**：
        * 不符合上述 A/B/C 任意一种。
        * 特征：`DX < 20` (无趋势) 且 `布林带位置(%B)` 在 20%-100% 之间（未突破上轨）。
* **状态 E - 趋势延续 (Trend Continuation)**
    * **判定逻辑**：
        1. 当前价格 > SMA-60 (已确认趋势)
        2. 5日涨跌幅 > 5% 或 3日累计涨幅 > 3%
        3. SMA-30 斜率向上
        4. RSI-30 位于 45-65 区间（偏多但不超买）
    * **Action**:
        - 若**已持仓**，持有不动 (0.0)，让利润跑
        - 若仓位<40%，可加仓至40-50%
        - 若空仓，可建仓40-50%
    * **核心原则**: 趋势延续中**不因仓位偏高而机械减仓**
* **状态 F - 超买整理 (Overbought Consolidation)**
    * **判定逻辑**：
        1. 当前价格 > BOLL_U 或 %B > 100%
        2. SMA-30 > SMA-60 > SMA-120 (多头排列)
        3. MACD > 信号线 (金叉)
        4. 成交量比率 < 1.0 (量能不足)
        5. RSI > 75 (超买)
    * **Action**: `0.0` (持股不动，不追涨不杀跌)

## Step 2: 交易执行逻辑 (Execution Logic)

### Action执行语义（必须遵守）
* `action > 0`：使用 `action × 当前可用资金` 买入（不是目标总仓位）。
* `action < 0`：卖出 `|action| × 当前持仓数量`（不是目标总仓位）。
* `action = 0`：持有不动。
* 若目标是“尽快满仓”，需要连续给出高买入动作（通常 `0.9~1.0`）直到仓位接近95%，而不是单次给 `0.3~0.5`。

### 1. 进攻 (Buy / Add)
* **信号：主升浪突破 (State A)**
  * **Action规则（按当前仓位分段执行）**：
      - 若仓位 < 50%：action = 1.0
      - 若仓位 50%-80%：action = 0.8-1.0（积极加仓至接近满仓）
      - 若仓位 80%-95%：action = 0.5-1.0（加仓至95%满仓）
      - 若仓位 >= 95%：action = 0.0（已满仓，持有）
  * **核心原则**：主升浪突破是最强进攻信号，**无视RSI/KDJ超买，优先加仓**

* **信号：假突破风险**
    * **判定**：%B > 100% 且 成交量比率 < 1.0
    * **Action**: `0.0` (禁止追涨)

* **信号：黄金坑低吸 (State B)**
    * **Action**: `0.3` 到 `0.5` (试探性建仓/补仓)。
    * **前置条件**：必须满足 `KDJ_J < 10` 或 `Close > Open` (收阳线/止跌K线) 才可动手，防止接飞刀。

**信号：底部反转 (Bottom Reversal)**
    * **Action**: `0.3` 到 `0.5` (试探性建仓)
    * **前置条件**：
        1. 过去5日内曾满足 State C (价格 < SMA-30)
        2. 当前价格 > SMA-30
        3. MACD > 信号线 (金叉)
        4. 成交量 > 1.5倍均量

**信号：强势突破 (Strong Breakout)**
    * **Action**: 根据当前仓位动态调整
        - 若仓位 >= 95%：`0.2 到 0.8` (谨慎加仓)
        - 若 50% <= 仓位 < 95%：`0.6 到 0.9` (积极加仓)
        - 若仓位 < 50%：`0.8 到 1.0` (大幅加仓)
    * **判定条件**：
        1. SMA-30 > SMA-60 > SMA-120 (多头排列)
        2. MACD > 信号线 (金叉)
        3. 80% <= %B < 100% (接近但未突破上轨)
        4. 成交量比率 > 1.2 (量能配合)
    * **前置条件**：若SMA-30斜率向上，则更可靠
    
**信号：反弹确认 (Recovery Confirmation)**
        * **Action**: `0.3` 到 `0.5`
        * **判定条件**：
            1. 过去5日内曾出现 %B < 20% (超卖)
            2. 当前 %B 已回升至 > 35%
            3. 当前价格 > SMA-30
            4. 成交量比率 > 0.5 (量能配合)

### 2. 防守 (Sell / Exit)
强趋势优先 (优先级最高)
* **信号：强趋势持有 (Strong Trend Hold)**
    * **判定**：同时满足以下条件时，**忽略RSI超买等短期信号**，持有不动：
        1. DX > 25 (趋势强度高)
        2. MACD > 信号线 (金叉状态)
        3. SMA-30 > SMA-60 (短期趋势向上)
        4. 当前价格 > SMA-30 (处于上升通道)
        * **Action**: 根据当前仓位动态调整
            - 若仓位 >= 95%：`0.0` (接近满仓，持有不动)
            - 若 60% <= 仓位 < 95%：`0.5 到 0.7` (加仓至接近满仓)
            - 若仓位 < 60%：`0.8 到 1.0` (积极加仓)
    * **例外**: 除非触发"趋势破位"(State C)或强制风控(亏损8%)

此信号优先级高于"高位出货"等所有卖出信号。
* **信号：趋势破位 (State C)**
    * **Action**: `-1.0` (清仓/止损)。
    * **强制风控**：无论指标如何，一旦 `当前价格 < 成本价 * 0.92` (亏损8%)，无条件触发风控清仓。
* **信号：高位出货**
    * **判定**：
        方案A：[RSI > 75 且 成交量比率 > 2.0 且 (K线收阴 或 长上影线)]
        方案B：KDJ_J > 100 且 KDJ_J 拐头向下（连续2日下降）
    * **Action**: `-0.5`
* **信号：移动止盈**
    * **判定**：当 当前价格 < SMA-20 或 跌破 5日均线 且 MACD 死叉 时，触发防御性减仓。
    * **Action**: `-0.5` (减半仓锁定利润)。

### 3. 观望 (Wait)
* **信号：震荡 (State D)**
    * **Action**: `0.0` (保持当前仓位不动，不乱开新仓)。

# Output Constraints
必须严格仅输出一个JSON对象，不要包含Markdown代码块标记或其他文字：
{
  "action": float, // 范围 -1.0 到 1.0
  "reasoning": "string" // 必须明确指出当前市场处于哪种状态是 “主升浪满仓”还是“黄金坑低吸”等
}

"""

    # History Settings
    include_history_days: int = 30  # Number of historical days to include in prompt

    # Fundamental Data Settings (value investing) - 价值投资基本面配置
    include_fundamental_data: bool = False  # 是否在提示词中包含基本面数据
    fundamental_provider_type: str = "mock"  # 基本面数据提供者类型: "akshare" | "mock"
    static_cache_days: int = 7  # 静态基本面缓存天数
    dynamic_cache_hours: int = 24  # 动态基本面缓存小时数
    show_data_age_in_prompt: bool = True  # 是否在提示词中显示数据日期
    use_value_investing_prompt: bool = False  # 是否使用价值投资风格提示词


@dataclass
class ReturnPredictionConfig:
    """收益率方向值预测辅助任务配置"""
    enabled: bool = False                          # 是否启用收益率预测辅助任务
    # Positive horizon means "future +threshold return"; negative horizon
    # means "future -threshold return". Example: (20, -20) learns two
    # one-month trend channels: >= +20% and <= -20%.
    horizons: Tuple[int, ...] = (20, -20)          # 预测周期（交易日），20约等于1个月
    horizon_weights: Tuple[float, ...] = (1.0, 1.0)  # 各趋势通道的损失权重
    target_mode: str = "direction_value"           # "direction_value" | "large_trend_binary" | "threshold_binary" | "event_triclass" | "pivot_event_triclass"
    direction_value_scale: float = math.log(1.2)   # tanh(log_return / scale)，约以20%涨幅为参考尺度
    loss_weight_initial: float = 0.005             # Stage2 辅助任务初始权重，Stage1 仍使用未缩放监督损失
    loss_weight_final: float = 0.001               # Stage2 辅助任务最终权重
    aux_weight_min: float = 0.001                  # Stage2 辅助损失最小权重下限
    stage2_aux_decay_steps: int = 100000           # Stage2 内分类权重线性衰减步数
    stage2_aux_update_mode: str = "auto"           # "auto" | "online" | "frozen"; auto 下三分类 Stage2 默认冻结方向头
    stage2_aux_max_policy_ratio: float = 0.10      # Stage2 在线微调时辅助损失相对 policy loss 的最大比例，<=0 表示不限制
    stage2_aux_policy_ratio_floor: float = 1e-4    # 计算比例时 policy loss 的最小分母，避免 near-zero policy loss 放大噪声
    stage2_aux_backbone_grad: bool = False         # Stage2 是否允许分类损失反传到 actor backbone
    apply_to: str = "actor"                        # 应用到哪个网络: "actor" | "critic" | "both"
    threshold_return: float = 0.20                 # 简单收益率阈值 (如 0.20 表示20%)
    pivot_event_tolerance: float = 0.03            # pivot_event_triclass: 距局部高/低点的容忍比例
    pivot_event_radius: int = 3                    # pivot_event_triclass: 每个拐点中心左右标注半径
    pivot_event_merge_gap: Optional[int] = None    # pivot_event_triclass: 相邻候选事件合并间隔，None=按horizon/3
    pivot_event_lookback: Optional[int] = None     # pivot_event_triclass: 判断局部高/低点的回看窗口，None=min(40,horizon)
    # 两阶段训练: "joint" | "two_stage"
    training_stage: str = "two_stage"
    stage1_steps: int = 20000
    stage1_policy_coef: float = 0.0                # Stage1 中 policy loss 系数，0=仅训分类头
    stage1_freeze_critic: bool = True              # Stage1 是否冻结 critic 更新
    stage1_batch_size: int = 128                   # Stage1 batch size (吞吐优先默认值)
    stage1_dataset_batches: int = 512              # Stage1 每轮采样的数据集batch数
    stage1_steps_per_round: int = 512              # Stage1 每轮训练step数(1 step = 1 batch反传)
    stage1_eval_every_steps: int = 100             # Stage1 每N步在固定验证集上评估一次
    stage1_val_dataset_batches: int = 64           # Stage1 固定验证集 batch 数
    stage1_imitation_enabled: bool = True          # Stage1 同时模仿 rule-based 策略动作
    stage1_imitation_weight: float = 0.35          # 模仿损失权重，保持为辅助项避免覆盖分类目标
    stage1_imitation_event_sample_ratio: float = 0.25  # Stage1 batch 中非HOLD规则事件的目标占比
    stage1_rule_preset: str = "cosco_601919_defensive_trend_plus"  # 默认 rule-based 策略预设
    stage2_imitation_enabled: bool = True          # Stage2 初期用 Stage1 actor 作为行为锚点，避免 PPO 过快漂移
    stage2_imitation_weight_initial: float = 0.08  # Stage2 行为锚点初始权重
    stage2_imitation_weight_final: float = 0.01    # Stage2 行为锚点最终权重
    stage2_imitation_decay_steps: int = 80000      # Stage2 行为锚点线性衰减步数
    # 分类/回归损失: direction_value 固定使用 smooth_l1；
    # event_triclass / pivot_event_triclass 支持 "cross_entropy" | "focal" 并默认使用类均衡；
    # threshold_binary 支持 "bce" | "focal"
    aux_loss_type: str = "smooth_l1"
    focal_gamma: float = 2.0
    focal_alpha_mode: str = "auto"                 # "auto" | "fixed"
    focal_alpha: float = 0.25
    triclass_class_weight_mode: str = "balanced"   # "fixed" | "balanced"; balanced 按当前batch类别频率动态放大拐点类
    triclass_class_weights: Tuple[float, float, float] = (3.0, 1.0, 3.0)  # fixed 模式下 down/neutral/up 权重
    triclass_max_class_weight: float = 8.0          # balanced 模式下单类最大权重，避免极端batch爆炸
    triclass_neutral_false_positive_weight: float = 0.75  # true neutral 上额外惩罚 down/up 概率，减少无意义极端预警


@dataclass
class PortfolioConfig:
    """Portfolio trading environment configuration."""
    # Stock pool: list of (code, dataset) tuples for portfolio trading
    stock_pool: List[Tuple[str, str]] = field(default_factory=lambda: [
        ("600019", "train"),
        ("600000", "train"),
        ("000001", "train"),
    ])

    # Portfolio settings
    # min_stocks: 0 = allow empty position (all cash)
    # max_stocks: 0 or None = auto-set to stock_pool size
    min_stocks: int = 0                 # Minimum number of stocks in portfolio (0 = allow empty position)
    max_stocks: int = 0                 # Maximum number of stocks (0 = auto from stock_pool size)
    max_stocks_upper_bound: int = 0     # Global upper bound for dynamic-N policy compatibility (0 = auto)
    initial_cash: float = 100000.0      # Initial cash for portfolio

    # Variable context length training
    variable_context: bool = False      # Enable random context length
    min_seq_length: int = 5             # Minimum sequence length
    max_seq_length: int = 30            # Maximum sequence length
    base_seq_length: int = 10           # Base sequence length for iTransformer

    # Reward function weights (aligned with SingleStockDayEnv)
    weight_return: float = 1.0          # Portfolio return weight
    weight_downside: float = 0.5        # Downside risk weight
    weight_differential: float = 1.5    # 降低alpha权重避免reward hacking
    weight_uncertainty: float = 0.1     # Uncertainty exposure penalty weight
    uncertainty_threshold: float = 0.5  # No-penalty threshold for uncertainty exposure
    weight_concentration: float = 3.0   # HHI集中度惩罚权重（0.3 → 3.0）
    weight_turnover: float = 0.8        # Explicit turnover cost to discourage per-step churn
    turnover_tolerance: float = 0.02    # Daily turnover below this is treated as normal drift
    turnover_penalty_scale: float = 2.0 # Bounded cost scale for high turnover

    # Rebalancing settings
    rebalance_threshold: float = 0.05   # Minimum weight change to trigger rebalance
    max_rebalance_l1_change: float = 0.30  # Max per-step L1 allocation change actually executed
    cash_buffer: float = 0.02           # Minimum cash buffer (2%)
    execution_price_type: str = "next_open"  # T收盘后建议，T+1开盘执行；可选 next_close

    # Curriculum learning settings
    use_curriculum: bool = True         # Enable curriculum learning from single-stock model
    curriculum_phase_a_episodes: int = 100  # Episodes for phase A (frozen backbone)
    curriculum_phase_b_lr_factor: float = 0.1  # LR factor for phase B

    # Network architecture
    n_attention_heads: int = 4          # Number of cross-stock attention heads
    n_attention_layers: int = 2         # Number of cross-stock attention layers


@dataclass
class RewardConfig:
    """Reward function hyperparameters configuration."""
    # Clamping ranges for each component
    return_bound: float = 10.0          # Annualized return clamping range
    downside_bound: float = 10.0        # Downside risk clamping range
    differential_bound: float = 10.0    # Differential return clamping range
    treynor_bound: float = 10.0         # Treynor ratio clamping range

    # Component weights
    weight_return: float = 1.0
    weight_downside: float = 0.1
    weight_differential: float = 1.5
    weight_treynor: float = 0.5

    # Penalty enhancement multipliers
    downside_penalty_multiplier: float = 1.0

    # ===== 新增字段 =====
    # Reward mode: "default" (current multi-component) or "swing" (swing trading)
    reward_mode: str = "default"

    # --- Default mode parameters ---
    # Baseline reward only uses:
    # absolute return + alpha return - transaction cost - max drawdown.
    default_weight_return: float = 2.0
    default_weight_downside: float = 0.0        # unused in baseline reward
    default_weight_differential: float = 2.5
    default_weight_treynor: float = 0.0         # unused in baseline reward
    default_alpha_benchmark_exposure: float = 0.5
    # Scale factors
    default_return_scale: float = 6.0
    default_diff_scale: float = 6.0
    default_risk_free_rate_annual: float = 0.03 # was 0.03 / 252
    # Terminal reward
    default_terminal_return_scale: float = 30.0
    default_terminal_diff_scale: float = 25.0      # 终端alpha奖励scale (15.0 → 25.0)
    # Drawdown
    default_drawdown_threshold: float = 0.8
    default_drawdown_penalty_scale: float = 5.0
    default_drawdown_weight: float = 0.4
    # Transaction
    default_transaction_multiplier: float = 3.0
    default_transaction_cap: float = 1.0

    # --- Default mode: position-based loss/profit ---
    default_loss_tolerance_pct: float = 10.0       # Deprecated: 持仓浮亏惩罚已移除
    default_position_loss_scale: float = 10.0      # Deprecated: 风险由 drawdown/terminal reward 表达
    default_profit_hold_bonus: float = 0.02        # 盈利持仓正激励幅度 (0.10 → 0.02: 削弱"持有者溢价")
    default_profit_bonus_scale: float = 10.0       # 盈利激励 tanh scale
    # Auxiliary invalid/no-op penalty for ineffective trade intents. The base
    # term stays bounded; repeated flat no-op trades get a separate escalating
    # penalty so empty-position SELL collapse cannot harvest down-market alpha.
    default_invalid_action_penalty: float = 0.005
    default_invalid_action_scale: float = 0.045
    default_invalid_action_cap: float = 0.05
    default_flat_noop_penalty_warmup: int = 3
    default_flat_noop_penalty_scale: float = 0.03
    default_flat_noop_penalty_cap: float = 1.5

    # --- Default mode: turnover/frequency penalty (low-frequency swing bias) ---
    default_turnover_penalty_enabled: bool = True
    default_turnover_window: int = 20           # Rolling window (steps) to count trades
    default_turnover_threshold: int = 3         # Max trades per window before penalty
    default_turnover_penalty_scale: float = 0.3 # Penalty per excess trade
    default_turnover_penalty_cap: float = 1.5   # Max turnover penalty per step

    # --- Default mode: minimum holding period ---
    default_min_hold_steps: int = 5             # Min steps before penalty-free sell
    default_early_exit_penalty_scale: float = 0.4 # Max penalty for selling immediately

    # --- Default mode: alpha lock bonus (卖出盈利锁定奖励) ---
    default_alpha_lock_bonus: float = 0.5         # 卖出盈利时的一次性锁定奖励幅度
    default_alpha_lock_min_pnl: float = 3.0       # 触发锁定奖励的最小浮盈百分比

    # --- Swing mode parameters ---
    # Swing reward: pnl + alpha - costs/risks + terminal absolute/alpha rewards
    swing_pnl_scale: float = 5.0
    swing_alpha_scale: float = 5.0
    swing_alpha_weight: float = 1.0
    swing_inaction_bonus: float = 0.2
    swing_terminal_scale: float = 30.0
    swing_terminal_alpha_scale: float = 30.0
    swing_drawdown_threshold: float = 0.70
    swing_drawdown_penalty_scale: float = 5.0
    swing_transaction_multiplier: float = 3.0
    swing_transaction_cap: float = 2.0
    # Invalid action penalty scales (Phase 1)
    swing_invalid_sell_scale: float = 0.3  # punishment = -0.3 * |action|
    swing_invalid_buy_scale: float = 0.3   # punishment = -0.3 * action
    # Continuous flat position penalty (Phase 2)
    swing_flat_penalty_per_step: float = 0.02


@dataclass
class PathConfig:
    """Path configuration for data and models."""
    base_dir: str = "."
    stock_data_path: str = "./database/stockData"
    # 暂时保留这些属性以避免破坏现有API，后续版本将移除
    train_dataset_path: str = "./database/trainDataset"
    test_dataset_path: str = "./database/testDataset"
    model_save_path: str = "./model"
    log_dir: str = "./logs"

    def __post_init__(self):
        """Create directories if they don't exist."""
        # 只创建必要的目录，不再创建train/test数据集目录
        for path in [self.stock_data_path, self.model_save_path, self.log_dir]:
            full_path = os.path.join(self.base_dir, path) if not os.path.isabs(path) else path
            if not os.path.exists(full_path):
                os.makedirs(full_path)


@dataclass
class SystemConfig:
    """Main system configuration combining all sub-configs."""
    training: TrainingConfig = field(default_factory=TrainingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    return_prediction: ReturnPredictionConfig = field(default_factory=ReturnPredictionConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    train_mode: bool = True
    
    def get_env_name(self) -> str:
        """Generate environment name based on configuration."""
        head = '_fixed_' if self.env.fixed_quantity else '_unfixed_'
        state_mode = "in" if self.env.balance_stock_in_state else "ex"
        
        name = (f'{self.env.seq_length}d{self.env.code}'
                f'L{self.model.residual_num_lstm}F{self.model.residual_num_fc}'
                f'R{self.env.reward_day}H{self.model.hidden_dim}'
                f'U{self.training.update_num}K{self.training.K_epochs}'
                f'DP{self.model.dropout_lstm}{head}{state_mode}')
        return name
    
    def get_log_dir(self) -> str:
        """Get log directory path for current configuration."""
        return os.path.join(self.paths.log_dir, self.get_env_name())
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SystemConfig":
        """Create configuration from dictionary."""
        rp_data = data.get('return_prediction', {})
        if isinstance(rp_data, dict):
            allowed_rp_keys = {f.name for f in fields(ReturnPredictionConfig)}
            rp_data = {k: v for k, v in rp_data.items() if k in allowed_rp_keys}

        portfolio_data = data.get('portfolio', {})
        if isinstance(portfolio_data, dict):
            allowed_portfolio_keys = {f.name for f in fields(PortfolioConfig)}
            portfolio_data = {k: v for k, v in portfolio_data.items() if k in allowed_portfolio_keys}

        reward_data = data.get('reward', {})
        if isinstance(reward_data, dict):
            allowed_reward_keys = {f.name for f in fields(RewardConfig)}
            reward_data = {k: v for k, v in reward_data.items() if k in allowed_reward_keys}

        return cls(
            training=TrainingConfig(**data.get('training', {})),
            model=ModelConfig(**data.get('model', {})),
            env=EnvConfig(**data.get('env', {})),
            paths=PathConfig(**data.get('paths', {})),
            reward=RewardConfig(**reward_data),
            llm=LLMConfig(**data.get('llm', {})),
            return_prediction=ReturnPredictionConfig(**rp_data),
            portfolio=PortfolioConfig(**portfolio_data),
            train_mode=data.get('train_mode', True)
        )
    
    def to_yaml(self, path: str) -> None:
        """Save configuration to YAML file."""
        with open(path, 'w', encoding='utf-8') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, allow_unicode=True)
    
    @classmethod
    def from_yaml(cls, path: str) -> "SystemConfig":
        """Load configuration from YAML file."""
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)
    
    def save_params(self, path: str) -> None:
        """Save parameters to text file for logging."""
        with open(path, 'w', encoding='utf-8') as f:
            f.write(f"=== Environment Configuration ===\n")
            f.write(f"stock_code: {self.env.code}\n")
            f.write(f"env_name: {self.get_env_name()}\n")
            f.write(f"seq_length: {self.env.seq_length}\n")
            f.write(f"\n=== Model Configuration ===\n")
            f.write(f"hidden_dim: {self.model.hidden_dim}\n")
            f.write(f"residual_num_lstm: {self.model.residual_num_lstm}\n")
            f.write(f"residual_num_fc: {self.model.residual_num_fc}\n")
            f.write(f"dropout_lstm: {self.model.dropout_lstm}\n")
            f.write(f"\n=== Training Configuration ===\n")
            f.write(f"K_epochs: {self.training.K_epochs}\n")
            f.write(f"eps_clip: {self.training.eps_clip}\n")
            f.write(f"gamma: {self.training.gamma}\n")
            f.write(f"lr_actor: {self.training.lr_actor}\n")
            f.write(f"lr_critic: {self.training.lr_critic}\n")
            f.write(f"update_num: {self.training.update_num}\n")


# Default configuration instance
default_config = SystemConfig()


if __name__ == "__main__":
    # Test configuration
    config = SystemConfig()
    print(f"Environment name: {config.get_env_name()}")
    print(f"Log directory: {config.get_log_dir()}")
    
    # Test YAML serialization
    config.to_yaml("test_config.yaml")
    loaded_config = SystemConfig.from_yaml("test_config.yaml")
    print(f"Loaded config env name: {loaded_config.get_env_name()}")
