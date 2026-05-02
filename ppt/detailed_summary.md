# Deep Reinforcement Learning in Quantitative Finance: System Architecture & Algorithms

## 1. Project Vision & Core Competencies
### Investment Philosophy vs. RL Reality
- **Objective**: Bridge the gap between academic PPO algorithms and real-world trading constraints.
- **Key Challenges**:
  - Sample Efficiency: Financial data is noisy and limited.
  - Delayed Rewards: Buy-and-hold strategies often mask true agent performance.
  - Risk Management: Pure profit maximization leads to catastrophic drawdowns.
- **Our Solution**: A **Dual-Layer Reward Optimization** system coupled with **Risk-Aware PPO** and **Transformer-based** state representation.

## 2. Advanced Environment Engineering (`StockDayEnv`)
### State Space Construction
- **Sequence Length**: 10-day lookback window (Configurable).
- **Feature Engineering**: 78+ dimensions including:
  - **OHLCV**: Open, High, Low, Close, Volume.
  - **Technical Indicators**: MACD, RSI, KDJ, BOLL, PSY, CCI, ATR.
  - **Account State**: Current Balance, Stock Owned, Asset Value.
- **Normalization**: Dynamic state normalization to $\mu=0, \sigma=1$.

### Complex Action Space
- **Continuous Mode**: Action $a \in [-1, 1]$.
  - $a > 0$: Buy with $a \times 100\%$ of available cash.
  - $a < 0$: Sell with $|a| \times 100\%$ of held stock.
  - Dead-zone: $|a| < 0.05$ counts as **HOLD**.
- **Discrete Mode**: 21 discrete levels (Sell 100% ... Hold ... Buy 100%).

## 3. The Core: PPO with FinRL Enhancements
### Algorithm: PPO-Clip
- **Objective Function**:
  $$ L^{CLIP}(\theta) = \hat{\mathbb{E}}_t [\min(r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t)] $$
- **Modifications for Finance**:
  1.  **Normalized Returns**: Rolling Normalization of rewards to stabilize Critic training ($[-3, 3]$ range).
  2.  **GAE (Generalized Advantage Estimation)**: $\lambda=0.95$ to balance bias and variance.
  3.  **Entropy Regularization**: Coefficient $\beta=0.02$ to prevent premature convergence to "Buy & Hold".

### Neural Network Architecture
- **Backbone**: **iTransformer** (Inverted Transformer).
  - **Key Innovation**: Embeds *series* (feature dimensions) rather than *time steps*, capturing multivariate correlations better than Vanilla Transformers.
- **Actor-Critic Heads**:
  - **Actor**: $\mu(s)$ (Action Mean) + Learnable $\sigma$ (Log Std).
  - **Critic**: $V(s)$ (State Value) for Baseline.

## 4. Multi-Objective Reward Machine
### The Reward Equation
$$ R_{total} = w_1 R_{norm} - w_2 \sigma_{down} + w_3 D_{ret} + w_4 T_{ry} - C_{trans} - C_{draw} $$

### Component Breakdown
1.  **Likelihood-Weighted Return ($R_{norm}$)**: Log-returns compressed via Tanh.
    $$ R_{norm} = 20 \times \tanh(\frac{\ln(A_t / A_{t-1}) \times 100}{20}) $$
2.  **Downside Risk Penalty ($\sigma_{down}$)**: Penalizes negative volatility only.
    $$ \sigma_{down} = \sqrt{\frac{1}{T} \sum \min(0, r_t)^2} $$
3.  **Differential Return ($D_{ret}$)**: Excess return over Benchmark (Market).
    $$ D_{ret} = \frac{R_p - R_m}{\beta} $$
4.  **Treynor Ratio ($T_{ry}$)**: Risk-adjusted return per unit of systematic risk ($\beta$).
5.  **Drawdown Punishment**: Recursive penalty when $Asset < 0.8 \times Initial$.

## 5. System Architecture
### Tech Stack Matrix
- **Backend Intelligence**:
  - **PyTorch**: Deep Learning Framework.
  - **FastAPI**: Asynchronous Inference Server.
  - **AKShare**: Real-time Financial Data Pipeline.
- **Frontend Command Center**:
  - **Vue 3**: Reactive UI Framework.
  - **ECharts 5**: Millisecond-level Training Visualization.
  - **WebSocket**: Full-duplex communication for training logs.

### Data Pipeline Flow
1.  **Ingestion**: AKShare API -> Raw CSV.
2.  **Preprocessing**: Cleaning -> indicator computation (MACD, RSI...) -> `StockDataCache`.
3.  **Training**: `RolloutBuffer` -> `PPO.update()` -> Model Weights.
4.  **Inference**: `Backtest` Engine -> JSON Result -> Frontend Chart.

## 6. Performance Evaluation Metrics
We go beyond simple PnL:
- **Sharpe Ratio**: $\frac{R_p - R_f}{\sigma_p}$
- **Sortino Ratio**: Focuses on downside deviation.
- **Calmar Ratio**: Annual Return / Max Drawdown.
- **Win Rate Analysis**: "Should-Do" vs. "Did-Do" classification accuracy.
