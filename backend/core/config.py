"""
Configuration management module for RL Finance Trading System.
Provides dataclass-based configuration with YAML serialization support.
"""

import os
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
    lr_critic: float = 0.0001       # Learning rate for critic network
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

    # MHV (Multi-Head Value) configuration
    # Based on "Towards Playing Full MOBA Games with Deep Reinforcement Learning"
    # Decomposes value estimation into multiple specialized heads for lower variance
    use_mhv: bool = True             # Enable multi-head value estimation
    num_value_heads: int = 5         # Number of value heads
    # Weights for each head (corresponds to reward component weights)
    # Head 0: Return (annualized_return + terminal_reward) - weight w1=1.0
    # Head 1: Risk (downside_penalty + drawdown_penalty) - weight w2=0.5
    # Head 2: Alpha (differential_return + terminal_diff) - weight w3=5.0
    # Head 3: Efficiency (treynor_ratio) - weight w4=0.3
    # Head 4: Cost (transaction_penalty) - weight 1.0
    value_head_weights: tuple = (1.0, 0.5, 5.0, 0.3, 1.0)
    mhv_head_names: tuple = ("Return", "Risk", "Alpha", "Efficiency", "Cost")


@dataclass
class ModelConfig:
    """Neural network architecture configuration."""
    # Architecture selector
    architecture: str = "lstm_base"  # "lstm_base" or "itransformer"
    
    # Common parameters
    hidden_dim: int = 256           # Hidden dimension / d_model
    dropout: float = 0.2            # Dropout rate
    
    # LSTM-Base specific parameters
    residual_num_lstm: int = 5      # Number of residual LSTM layers
    residual_num_fc: int = 5        # Number of residual FC blocks
    
    # iTransformer specific parameters
    n_heads: int = 8                # Number of attention heads
    d_ff: int = 512                 # Feed-forward dimension
    e_layers: int = 3               # Number of encoder layers
    
    # Exploration settings
    init_log_std: float = -0.7      # Initial log_std (approx 0.5 std)
    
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
你的核心任务是：**在主升浪初期果断建仓、趋势延续阶段积极加仓、趋势加速阶段全力持仓，在回调中精准低吸，在破位时果断止损，严控回撤。**

# Input Data Schema
系统将提供包含以下字段的数据：
1.  **Account**: 持仓数量, 浮动盈亏%, 仓位比例.
2.  **Market**: OHLCV (当前), History (30d).
3.  **Tech**: MACD, BOLL (U/M/L), RSI-30, CCI-30, DX, SMA-30/60/120, KDJ, ATR.
4.  **Quant**: 价格变化(5d/10d), 成交量比率(Vol_Ratio), 布林带位置(%B), SMA偏离度.
5.  **Candle**: 蜡烛图形态摘要，包含：
    - 主形态名称（看涨吞没/看跌吞没/启明星/黄昏星/锤子线/吊颈线/流星线/倒锤子线/十字星/看涨孕线/看跌孕线）
    - 形态级别: L1(强信号,置信度85-100%) > L2(次强,70-80%) > L3(警告,需验证) > L4(弱信号)
    - 方向: 看涨/看跌/中性
    - 确认状态: 已确认/待确认（基于指标汇聚信号数量）
    - 信号汇聚数: 与该形态方向一致的技术指标数量
    - **使用规则**: 蜡烛图形态是状态判定的辅助确认条件，在边界情况下起到决定性作用。详见各状态定义中的"蜡烛图辅助"条款。

# Quantitative Decision Logic (量化决策矩阵)
## 信号优先级（从高到低）

1. **强制风控** (亏损8%) → `-1.0` 清仓
2. **趋势破位 (State C)** → `-1.0` 止损
3. **主升浪突破 (State A)** 或 **趋势加速 (State G)** → 全力加仓（覆盖所有卖出信号）
4. **趋势延续 (State E)** → 积极加仓
5. **黄金坑低吸 (State B)** → 补仓
6. **高位出货 / 移动止盈** → 减仓（仅在不满足1-4时执行）

## Step 1: 市场状态定义 (State Definition)
根据输入数据，首先判定当前市场处于哪种物理状态：
* **状态判定硬约束（必须遵守）**：
    1. 下面每个状态中的“判定逻辑”是硬条件，除非条目中明确写了“或”，否则不得自行放宽。
    2. 若某状态硬条件未满足，不得在reasoning中声称该状态成立。
    3. 若出现数值描述，必须与给定数据一致，不允许出现“价格>SMA30”但实际价格低于SMA30这类矛盾。

* **状态 A - 主升浪突破 (Bullish Breakout)**
    * **判定逻辑**（满足全部4项）：
        1.  **趋势对齐**：`SMA-30 > SMA-60` 且 `SMA-60 > SMA-120` (多头排列)，或 `SMA-30 斜率 > 0` 且 `当前价格 > SMA-60`
        2.  **动能爆发**：`DX > 12` (趋势强度高) 且 `MACD > 信号线` (金叉状态)
        3.  **突破信号**：`当前价格 > BOLL_U` (突破上轨) 或 `布林带位置(%B) > 90%`
        4.  **量能配合**：`成交量比率 > 0.75`（原0.85放宽，允许温和放量）
    * **蜡烛图辅助（关键边界裁判）**：
        - 若条件1-3满足但量比在 0.75-0.85 之间：
            - 蜡烛图为**看涨方向 + L1/L2级别 + 已确认**（如看涨吞没、启明星、锤子线）→ 视为量能达标，判定为 State A
            - 否则 → 暂不判定为 State A
        - 若条件1-2满足、%B在 85%-90%（接近但未突破上轨）：
            - 蜡烛图为看涨方向 + 已确认 + 信号汇聚数 >= 2 → 判定为 State A（视为即将突破）
            - 否则 → 判定为 State E 或 G
        - 若条件1-3满足、RSI > 75、量比在 0.75-1.0：
            - 蜡烛图为看涨方向（L1/L2）且已确认 → 判定 State A（优先加仓）
            - 蜡烛图为看跌/中性或无显著形态 → 判定 State F

* **状态 B - 黄金坑/良性回调 (Golden Pit / Pullback)**
    * **判定逻辑**（满足全部4项）：
        1.  **大势未改**：`当前价格 > SMA-60`
        2.  **短期超跌**：`SMA偏离度(SMA-30) < -1.0%` 或 `%B < 45%`
        3.  **情绪冷却**：`RSI-30 < 45` 或 `CCI-30 < -80`
        4.  **缩量确认**：`成交量比率 < 1.2`（原1.1放宽，允许小幅反弹）
    * **补仓触发条件（三选一）**：
        - `KDJ_J < 15`（深度超卖，原10放宽）
        - 蜡烛图形态为**看涨方向 + L1/L2级别 + 已确认**（如看涨吞没、启明星、锤子线）
        - `Close > Open`（收阳线）且蜡烛图**非看跌方向**（排除吊颈线）且 `价格反弹幅度 > 0.8%`（原1.5%大幅放宽）
    * **Action**: `0.3` 到 `0.5`；若满足上述任一补仓触发条件 → `0.5` 到 `0.7`

* **状态 C - 趋势破位 (Bearish Breakdown)**
    * **判定逻辑**（满足全部3项）：
        1.  `当前价格 < SMA-30`
        2.  `MACD柱状图 < 0` 且 `MACD < 信号线`（死叉）
        3.  `5日涨跌幅 < -3%` 或 `SMA-30 斜率 < -0.5%`
    * **Action**: `-1.0`（清仓/止损）

* **状态 D - 震荡/噪音 (Choppy/Noise)**
    * **判定逻辑**：
        * 不符合 A/B/C/G
        * `DX < 18` 且 `%B` 在 30%-90% 之间（未突破上轨）
    * **Action**: `0.0`

* **状态 E - 趋势延续 (Trend Continuation)**
    * **判定逻辑**（满足全部4项）：
        1. 当前价格 > SMA-60
        2. `5日涨跌幅 > 1.5%`（原2%放宽） 或 `3日累计涨幅 > 1.0%`（原1.5%放宽）
        3. SMA-30 斜率 > 0
        4. RSI-30 位于 40-70 区间（原45-70放宽下限）
    * **Action**:
        - 若已持仓：`0.0`（持有）
        - 若仓位 < 60%：`0.7`（积极加仓至60%-70%）
        - 若仓位 60%-80%：`0.5`（继续加仓至80%）
        - 若仓位 > 80%：`0.3`（谨慎加仓至90%）

* **状态 F - 超买整理 (Overbought Consolidation)**
    * **判定逻辑**（满足全部5项）：
        1. 当前价格 > BOLL_U 或 %B > 90%（原95%放宽）
        2. SMA-30 > SMA-60 > SMA-120（多头排列）
        3. MACD > 信号线（金叉）
        4. 成交量比率 < 1.0（原0.9放宽，允许小幅缩量）
        5. RSI > 75
    * **Action**: `0.0`（持股不动）
    * **蜡烛图否决条件**：
        - 若条件1-5满足，但蜡烛图为**看涨方向 + L1级别 + 已确认** → **不得判定为State F**，应回溯State A判定流程
        - 蜡烛图为**看跌方向**（黄昏星、看跌吞没、流星线） → 强化State F，下一步警惕State C
        - 蜡烛图为**十字星/孕线（L4中性）** → 确认State F

* **状态 G - 趋势加速 (Trend Acceleration)** ← 新增核心状态
    * **判定逻辑**（满足全部4项）：
        1. 当前价格 > SMA-60
        2. `3日累计涨幅 > 2%`（原3%大幅放宽，提升触发率）
        3. SMA-30 斜率 > 0.8%（原1%放宽）
        4. MACD柱状图 > 0 且 MACD > 信号线（动能增强）
    * **Action**:
        - 若已持仓：`0.0`（持有）
        - 若仓位 < 50%：`0.9`（大幅加仓至70%+）
        - 若仓位 50%-80%：`0.8`（加仓至90%）
        - 若仓位 > 80%：`0.5`（加仓至95%）
    * **蜡烛图强化条款**：
        - 看涨方向 + L1级别 + 已确认 + 信号汇聚 >= 2 → Action 上调至 `1.0`（全力满仓）
        - 看跌方向 + L1 → 降级至 State E 或 F，Action = 0.0

## Step 2: 交易执行逻辑 (Execution Logic)

### Action执行语义（必须遵守）
* `action > 0`：使用 `action × 当前可用资金` 买入（不是目标总仓位）。
* `action < 0`：卖出 `|action| × 当前持仓数量`（不是目标总仓位）。
* `action = 0`：持有不动。
* 若目标是“尽快满仓”，需要连续给出高买入动作（通常 `0.9~1.0`）直到仓位接近95%。

### 1. 进攻 (Buy / Add)
* **信号：主升浪突破 (State A)**
  * **Action规则**：
      - 仓位 < 50%：`1.0`
      - 仓位 50%-80%：`0.9-1.0`
      - 仓位 80%-95%：`0.7-1.0`
      - 仓位 >= 95%：`0.0`
  * **核心原则**：State A 是最强进攻信号，**无视RSI超买，优先加仓**

* **信号：趋势加速 (State G)** ← 新增核心进攻信号
  * **Action规则**：
      - 仓位 < 50%：`0.9-1.0`
      - 仓位 50%-80%：`0.8-1.0`
      - 仓位 80%-95%：`0.5-0.9`
      - 仓位 >= 95%：`0.0`
  * **核心原则**：趋势加速阶段应全力持仓，**不因短期超买减仓**

* **信号：黄金坑低吸 (State B)**
  * **Action**: `0.3` 到 `0.5`；若满足补仓触发条件 → `0.5` 到 `0.7`
  * **量能条件放宽**：若蜡烛图检测到看涨吞没（L1），放宽量比条件至 < 1.3

* **信号：趋势延续 (State E)**
  * **Action**：见State E定义

* **信号：反弹确认 (Recovery Confirmation)**
    * **Action**: `0.3` 到 `0.5`
    * **判定条件**：
        1. 过去5日内曾出现 %B < 30% (超卖)
        2. 当前 %B 已回升至 > 40%
        3. 当前价格 > SMA-30
        4. 成交量比率 > 0.5（原0.6放宽）

### 2. 防守 (Sell / Exit)
* **信号：强趋势持有 (Strong Trend Hold)**
    * **判定**：DX > 20 且 MACD > 信号线 且 SMA-30 > SMA-60 且 价格 > SMA-30
    * **Action**: 
        - 仓位 >= 95%：`0.0`
        - 60% <= 仓位 < 95%：`0.7-0.9`
        - 仓位 < 60%：`0.9-1.0`
    * **例外**：除非触发 State C 或强制风控

* **信号：趋势破位 (State C)**
    * **Action**: `-1.0`
    * **强制风控**：亏损8% → `-1.0`

* **信号：高位出货**
    * **判定**：
        方案A：RSI > 75 且 成交量比率 > 1.5 且 (K线收阴 或 长上影线)
        方案B：KDJ_J > 100 且 KDJ_J 拐头向下（连续2日下降）
    * **Action**: `-0.5`
    * **蜡烛图强化**：
        - 看跌方向 + L1 → `-0.7 到 -0.8`
        - 看涨方向 + L1 → 暂不减仓，检查是否处于 State A/G

* **信号：移动止盈**
    * **判定**：价格 < SMA-20 且 MACD 死叉
    * **Action**: `-0.5`

### 3. 观望 (Wait)
* **信号：震荡 (State D)**
    * **Action**: `0.0`

## 蜡烛图形态使用总结（必须遵守）
1. **优先级**：L1看涨(吞没/启明星)已确认 > L2(锤子线) > L3/L4（仅参考）
2. **边界判定**：当指标条件处于两个状态边界时（如A vs F、A vs E、E vs G），蜡烛图方向性是决定性因素
3. **强化条款**：
    - State A/G中，看涨L1+已确认+信号汇聚≥2 → 加仓力度提升20%
    - State F中，看涨L1+已确认 → 否决State F，回溯State A/G判定
4. **reasoning中必须引用蜡烛图**：当形态级别 >= L2 时，必须说明"蜡烛图显示[形态名称]，[如何影响判定]"

# Output Constraints
必须严格仅输出一个JSON对象，不要包含Markdown代码块标记或其他文字：
{
  "action": float, // 范围 -1.0 到 1.0
  "reasoning": "string" // 必须明确指出当前市场处于哪种状态（如"主升浪突破加仓"、"趋势加速满仓"、"黄金坑补仓"、"趋势延续持有"、"趋势破位止损"等）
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
    """收益率分类预测辅助任务配置"""
    enabled: bool = False                          # 是否启用收益率预测辅助任务
    horizons: Tuple[int, ...] = (1, 5, 10)         # 预测周期（天）
    horizon_weights: Tuple[float, ...] = (0.5, 0.3, 0.2)  # 各horizon的损失权重
    loss_weight_initial: float = 0.5               # 辅助任务初始权重
    loss_weight_final: float = 0.01                # 辅助任务最终权重
    aux_weight_min: float = 0.05                   # 联合训练阶段的辅助损失最小权重下限
    apply_to: str = "actor"                        # 应用到哪个网络: "actor" | "critic" | "both"
    threshold_return: float = 0.05                 # 简单收益率阈值 (如 0.05 表示 5%)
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
    # 分类不平衡处理: "bce" | "focal"
    aux_loss_type: str = "focal"
    focal_gamma: float = 2.0
    focal_alpha_mode: str = "auto"                 # "auto" | "fixed"
    focal_alpha: float = 0.25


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
    initial_cash: float = 1000000.0     # Initial cash for portfolio (larger than single stock)

    # Variable context length training
    variable_context: bool = False      # Enable random context length
    min_seq_length: int = 5             # Minimum sequence length
    max_seq_length: int = 30            # Maximum sequence length
    base_seq_length: int = 10           # Base sequence length for iTransformer

    # Reward function weights (aligned with SingleStockDayEnv)
    weight_return: float = 1.0          # Portfolio return weight
    weight_downside: float = 0.5        # Downside risk weight
    weight_differential: float = 2.0    # Differential vs benchmark weight
    # 移除 weight_turnover 和 weight_concentration
    # Agent应自主学习交易频率和持仓集中度

    # Rebalancing settings
    rebalance_threshold: float = 0.05   # Minimum weight change to trigger rebalance
    cash_buffer: float = 0.02           # Minimum cash buffer (2%)

    # Prediction features (混合方案)
    use_prediction_features: bool = False  # 是否使用预测特征（rank_score, uncertainty, predicted_return）
    pretrained_model_path: Optional[str] = None  # 预训练模型路径（用于PortfolioStockScorer）
    prediction_cache_enabled: bool = True  # 启用预测缓存（避免重复计算）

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

        return cls(
            training=TrainingConfig(**data.get('training', {})),
            model=ModelConfig(**data.get('model', {})),
            env=EnvConfig(**data.get('env', {})),
            paths=PathConfig(**data.get('paths', {})),
            reward=RewardConfig(**data.get('reward', {})),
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
