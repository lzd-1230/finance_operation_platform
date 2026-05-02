# Risk-Aware Reinforcement Learning Reward for Financial Trading

Uditansh Srivastava

MNNIT Allahabad uditansh.20233294@mnnit.ac.in

Shivam Aryan MNNIT Allahabad shivam.20233265@mnnit.ac.in

Shaurya Singh

MNNIT Allahabad

shaurya.20233262@mnnit.ac.in

## Abstract

We propose a novel composite reward function for a reinforcement learning (RL) trading agent that explicitly balances return and risk by combining four differentiable components—annualized return, downside risk, differential return, and the Treynor ratio. Unlike traditional single-metric objectives (e.g., Sharpe or cumulative return), which can encourage reward hacking or over-optimization of one aspect of trading, our formulation is inherently modular and weighted \(w _ { 1 } \ldots w _ { 4 }\) to allow practitioners to encode diverse investor preferences and adjust emphasis across multiple financial goals. We also demonstrate hyperparameter tuning of these weights via grid search to identify configurations that align with different risk–return profiles. We present the full mathematical form of the reward, derive closed-form gradients for each term to ensure compatibility with gradient-based learning, and analyze key theoretical properties including monotonicity, boundedness, and modularity. This abstract framework serves as a general blueprint for constructing robust, multi-objective reward functions in complex trading environments and can be readily extended with additional risk measures or adaptive weighting schemes.

# 1 Introduction

In financial trading and portfolio optimization, designing effective objective functions that capture both return and risk is essential. Modern Portfolio Theory (MPT) emphasizes this trade-off [3], and performance metrics such as the Sharpe ratio [7] and the Treynor ratio [11] extend this notion by measuring returns relative to total and systematic risk, respectively. In reinforcement learning (RL) applications to trading, prior work has shown that directly optimizing such financial performance metrics can be effective [5]. However, traditional RL reward formulations often rely on a single metric—such as cumulative return or Sharpe ratio—which can lead to reward hacking and poor generalization in the inherently multi-objective landscape of financial markets.

To address this limitation, we propose a modular, multi-objective reward framework that explicitly balances return and risk using four domain-informed components. This formulation enables the reward to reflect a broader range of investor preferences and reduces the risk of over-optimization on any single aspect of trading performance.

Our main contributions are as follows:

• We introduce a composite reward function \(R\) that combines annualized return, downside risk (penalty), benchmark outperformance, and the Treynor ratio, and provide its full mathematical formulation.

• We offer comprehensive financial interpretations of each component in \(R\) —including return, risk penalty, alpha, and systematic risk adjustment—supported by key references to financial theory [6, 9].   
• We derive and analyze the partial derivatives (gradients) of each component of \(R\) with respect to portfolio weights, confirming that the reward is piecewise differentiable and thus suitable for gradient-based optimization.   
• We propose a grid-search procedure for tuning the weight coefficients \(w _ { 1 } , w _ { 2 } , w _ { 3 } , w _ { 4 }\) . We explore how variations in these weights influence the agent’s risk preferences and decisionmaking.   
• We investigate the theoretical properties of the reward, including monotonicity (the relationship between returns and risk), boundedness of each term, and modularity (the independence of components), ensuring a robust design.   
• We highlight the practical implications of our reward framework for RL-based stock trading and portfolio management, demonstrating how the agent’s objectives align with diverse financial goals.

# 2 Related Work

Modern portfolio theory, initiated by Markowitz (1952) [3], formalized the trade-off between expected return and variance in portfolio selection. Later, the Capital Asset Pricing Model (CAPM) and related metrics were developed to evaluate portfolio performance relative to market risk [6]. The Sharpe ratio uses total volatility (standard deviation) as a risk measure [7], while the Treynor ratio uses systematic risk (beta) relative to a benchmark [11]. Both are foundational in risk-adjusted performance evaluation. The concept of downside risk (e.g., semi-variance or Sortino ratio) emphasizes losses below a threshold (such as zero or a minimum return) [9].

In reinforcement learning for finance, Moody and Saffell [5] pioneered the idea of optimizing trading policies by maximizing financial performance functions directly, such as profits, Sharpe ratio, or other utility functions. Subsequent work in deep RL for portfolio management has used similar reward structures. However, most existing RL studies optimize a single metric (e.g., Sharpe or cumulative return). Our approach generalizes this by linearly combining multiple performance criteria into one reward. This multi-component reward captures a richer set of financial objectives: maximizing returns, limiting downside risk, outperforming a benchmark (alpha), and achieving high risk-adjusted returns per unit of systematic risk.

# 3 Methodology

We consider a portfolio of \(N\) assets. Let \({ r } _ { i , t }\) be the return of asset \(i\) at time \(t\) , and let \(w _ { i , t }\) be the corresponding portfolio weight chosen by the agent. The portfolio return at time \(t\) is

\[
R _ {p, t} = \sum_ {i = 1} ^ {N} w _ {i, t} r _ {i, t}. \tag {1}
\]

We focus on a trading horizon of \(T\) periods.

## Annualized Return

\[
R _ {\mathrm {a n n}} = \left(\prod_ {t = 1} ^ {T} \left(1 + R _ {p, t}\right)\right) ^ {\frac {2 5 2}{T}} - 1, \tag {2}
\]

or approximately \(\begin{array} { r } { R _ { \mathrm { a n n } } \approx \frac { 2 5 2 } { T } \sum _ { t = 1 } ^ { T } R _ { p , t } } \end{array}\) . This term measures total performance, encouraging the agent to earn high returns. It generalizes the classic expected return term in Markowitz portfolio theory [3].

## Downside Risk

\[
\sigma_ {\text {d o w n}} = \sqrt {\frac {1}{T} \sum_ {t = 1} ^ {T} \max  \left(0 , - R _ {p , t}\right) ^ {2}}. \tag {3}
\]

The downside deviation is a well-known risk metric used in the Sortino ratio [9]. By subtracting this in the reward, the agent is discouraged from incurring large losses.

## Differential Return

\[
D _ {r e t} = \frac {1}{\beta_ {p}} (\mu_ {p} - \mu_ {b}) = \frac {1}{\beta_ {p} T} \sum_ {t = 1} ^ {T} (R _ {p, t} - R _ {b, t}), \tag {4}
\]

where \(\mu _ { p }\) and \(\mu _ { b }\) denote the average returns of the agent and benchmark, respectively. The term \(\beta _ { p }\) is the portfolio beta, defined as \(\beta _ { p } = \mathrm { C o v } ( R _ { p } , R _ { m } ) / \mathrm { V a r } ( R _ { m } )\) , capturing the agent’s sensitivity to market fluctuations.

This risk-adjusted measure, termed the differential return \(( D R )\) , represents the average outperformance of a portfolio relative to a benchmark, normalized by systematic (market) risk. It reflects a reward-per-unit-risk framework similar in spirit to the alpha from CAPM [6], but explicitly accounts for the portfolio’s market exposure.

Our formulation is a simplified differential return (SDR) derived from the foundational work by Simpson and formalized by Alam [1]. While Alam proposes more complex versions incorporating risk ratios and Sharpe-based scaling, our SDR focuses on systematic risk adjustment via beta only, avoiding explicit benchmark beta terms or volatility scaling. This maintains the key intention — rewarding portfolios that consistently outperform the benchmark on a risk-adjusted basis — while reducing sensitivity to unstable second-order statistics (like benchmark variance or cross-volatility) and non-convex functions that may hinder stable optimization in reinforcement learning.

We later show the correctness of our formulation in our theoretical analysis (Section 4). The concept of differential return itself originates from Simpson’s work [8], with subsequent refinements by Alam [1], whose formulation informed our choice of SDR as a practical and principled performance metric.

## Treynor Ratio

\[
T _ {\mathrm {r y}} = \frac {R _ {\mathrm {a n n}} - R _ {f}}{\beta_ {p}}, \tag {5}
\]

where \(R _ { \mathrm { a n n } }\) is the portfolio’s annualized return, \(R _ { f }\) is the risk-free rate, and \(\beta _ { p }\) is the portfolio’s beta relative to the market return \(R _ { m }\) . The Treynor ratio rewards returns achieved per unit of systematic risk: a well-diversified, low-beta portfolio that still earns strong returns will score highly on \(T _ { \mathrm { r y } }\) . The use of the Treynor ratio as a foundational component in risk-adjusted performance measurement is supported by Alam [1], who identifies it as one of the core metrics underlying differential return formulations.

## 3.1 Proposed Reward Function

Putting these components together, our composite reward is

\[
\mathcal {R} = w _ {1} R _ {\text {a n n}} - w _ {2} \sigma_ {\text {d o w n}} + w _ {3} D _ {r e t} + w _ {4} T _ {\mathrm {r y}}, \tag {6}
\]

Here \(w _ { 1 } , \ldots , w _ { 4 }\) are non-negative weights set by design. We subtract the downside term so that higher downside risk lowers the reward. In practice, one may normalize or scale each component so they have comparable magnitudes when choosing \(w _ { i }\) .

### 3.2 Financial Significance of Reward Terms

Each term in \(\mathcal { R }\) has a clear economic meaning:

• Annualized Return \(( R _ { \mathrm { a n n } } )\) : This measures the overall growth of the portfolio over the evaluation period [3]. Maximizing this term alone corresponds to pure return maximization, aligning with the classical ”maximize return” objective in modern portfolio theory.   
• Downside Risk \(( D _ { \mathrm { d o w n } } )\) : This penalizes negative returns [9]. It is conceptually aligned with the Sortino ratio, which focuses on downside deviation rather than total variance. A larger \(D _ { \mathrm { d o w n } }\) indicates greater drawdowns, which reduces the reward \(\mathcal { R }\) , thereby incentivizing capital preservation.

• Differential Return (DR): We adopt a simplified differential return (SDR) formulation tailored to reinforcement learning agents. This approach is inspired by Alam’s formalization [1], building on the original concept introduced by Simpson [8]. The underlying idea of risk-adjusted benchmark outperformance is rooted in the Capital Asset Pricing Model (CAPM) [6].   
• Treynor Ratio \(( T _ { \mathrm { r y } } )\) : This term captures return per unit of systematic risk [11]. It rewards agents that either reduce beta exposure or achieve high returns relative to beta. Alam [1] emphasizes the Treynor ratio as a core element of risk-adjusted performance and a foundational component in differential return models.

These components together create a rich reward signal. For example, an allocation might achieve high raw return but suffer from high risk; the downside and Treynor terms will moderate its reward. Conversely, a low-risk strategy might get a good Treynor score even if raw return is modest. The benchmark term ensures attention to market-relative performance, avoiding trivial solutions that merely follow the index.

### 3.3 Weight Optimization

Tuning the weights \(\{ w _ { i } \}\) is treated as a hyperparameter-optimization task on the reward function itself. In our experiments, we trained multiple agents—each with a different weight configuration sampled via a simple grid search over the simplex \(( \textstyle \sum _ { i } w _ { i } = 1 )\) —and evaluated their risk–return performance on historical data. This process clearly demonstrates how emphasizing downside-risk penalties or benchmark outperformance shifts the agent toward more conservative or aggressive trading behaviors.

While our study uses grid search as a proof of concept, any hyperparameter-tuning framework (e.g., Bayesian optimization or population-based training) can be applied in the same way: by treating \(\{ w _ { i } \}\) as tunable parameters and retraining the model under each candidate set. This approach allows practitioners to systematically customize the composite reward to match different market regimes and investor preferences without modifying the reward’s core design.

# 4 Theoretical Analysis

We analyze the composite reward function \(R\) and its components, focusing on differentiability, gradients, and functional characteristics. We show that this reward function is theoretically sound for reinforcement learning in financial trading, satisfying desirable properties such as monotonicity, differentiability, boundedness, and convergence under standard optimization procedures.

## 4.1 Monotonicity and Differentiability

Each term in \(\mathcal { R }\) is monotonic in its respective financial variable, and can be independently treated as a convex optimization problem for the financial terms to improve risk-adjusted returns. To show this, we consider the gradients of individual terms of \(\mathcal { R }\) with respect to financial terms. We also show that \(R\) is differentiable with respect to all weights, making it suitable for backpropagationbased reinforcement learning algorithms. For simplicity, we assume weights are rebalanced only at time 1 and held constant (the analysis extends to dynamic rebalancing with time-indexed weights).

Annualized Return. If we approximate \(R _ { \mathrm { a n n } }\) by the average return \(\textstyle { \frac { 2 5 2 } { T } } \sum _ { t } R _ { p , t }\) , we simplify our expression to

\[
f _ {1} (\mu) = \frac {2 5 2 \mu}{T} \tag {7}
\]

\[
\frac {\partial f _ {1}}{\partial \mu} = \frac {2 5 2}{T} > 0. \tag {8}
\]

This term strictly increases with the expected return, in agreement with the mean component of Markowitz’s mean–variance theory [3]. And differentiating with respect to weights, More generally, using the exact power form in (2), one can show \(R _ { \mathrm { a n n } }\) is a smooth function of the \(R _ { p , t }\) (hence of the weights). In either case, the derivative exists and is continuous in the weights, so \(R _ { \mathrm { a n n } }\) is also differentiable everywhere.

Downside Risk Penalty. Let \(f _ { 2 } ( \sigma _ { \mathrm { d o w n } } ) = - w _ { 2 } \sigma _ { \mathrm { d o w n } }\) . Then

\[
\frac {d f _ {2}}{d \sigma_ {\mathrm {d o w n}}} = - w _ {2} <   0. \tag {9}
\]

This term penalizes increased downside volatility, in the spirit of the Sortino ratio [9], thereby discouraging asymmetric losses.

For the standard deviation itself, from (3),

\[
D _ {\text {d o w n}} = \sqrt {\frac {1}{T} \sum_ {t = 1} ^ {T} \left(\max  \left(0 , - R _ {p , t}\right)\right) ^ {2}}. \tag {10}
\]

This is differentiable except at points where \(R _ { p , t } = 0\) .

When \(R _ { p , t } < 0\) , we have \(\operatorname* { m a x } ( 0 , - R _ { p , t } ) = - \dot { R } _ { p , t }\) . Then

\[
\frac {\partial D _ {\text {d o w n}}}{\partial R _ {p , t}} = \frac {1}{D _ {\text {d o w n}}} \frac {- R _ {p , t}}{T}, \quad \text {f o r} R _ {p, t} <   0, \tag {11}
\]

and \(\partial D _ { \mathrm { d o w n } } / \partial R _ { p , t } = 0\) when \(R _ { p , t } > 0\) . Thus, \(D _ { \mathrm { d o w n } }\) is piecewise differentiable and all partial derivatives exist (one can handle the point \(R _ { p , t } = 0\) by a subgradient). In summary, this term is almost everywhere differentiable in w.

Treynor Ratio. For simplification, we ignore risk-free rate. Let \(\begin{array} { r } { f _ { 3 } ( \mu ) = \frac { 2 5 2 \mu } { \beta } } \end{array}\) , where \(\beta > 0\)

\[
\frac {d f _ {3}}{d \mu} = \frac {2 5 2}{\beta} > 0. \tag {12}
\]

This term rewards excess return per unit of systematic risk, consistent with the Treynor ratio [11]. The Treynor Ratio is continuous and differentiable for all \(\beta \neq 0\) , which is sufficient under standard market assumptions where \(\beta\) is generally bounded away from zero, with a standard value of \(\beta = 1\) when stock moves in line with market.

Differential Return. Let \(\begin{array} { r } { f _ { 4 } ( \mu , \mu _ { b } ) = \frac { \mu - \mu _ { b } } { \beta } } \end{array}\) , where \(\mu\) is the expected return of the portfolio, \(\mu _ { b }\) is the expected return of the benchmark, and \(\beta > 0\) is the portfolio’s systematic risk. This Simplified Differential Return (SDR) term captures the differential return originally formulated by Simpson [8] and refined by Alam [1]. Drawing insights from Alam’s approach, we define the metric as the difference between the portfolio and its benchmark, normalized by market exposure.

Calculating its partial derivatives:

\[
\frac {\partial f _ {4}}{\partial \mu} = \frac {1}{\beta} > 0, \quad \frac {\partial f _ {4}}{\partial \mu_ {b}} = - \frac {1}{\beta} <   0. \tag {13}
\]

This reflects two key insights: differential return increases with portfolio outperformance, and decreases as the benchmark improves — aligning with the goal of alpha generation in CAPM [6].

Extending this to the reward function \(\mathcal { R }\) , suppose the differential return contributes to \(\mathcal { R }\) with weight \(w _ { 4 } > 0\) . Then,

\[
\frac {\partial \mathcal {R}}{\partial \mu_ {b}} = - \frac {w _ {4}}{\beta} <   0 \quad (\text {i f} w _ {4} > 0, \beta > 0). \tag {14}
\]

Interpretation: the reward diminishes as the benchmark performs better, reinforcing the objective of outperforming the market. In other words, it becomes harder to earn positive reward when the benchmark is strong.

These results collectively indicate that:

• \(\mathcal { R }\) increases with higher expected returns,   
• \(\mathcal { R }\) decreases with higher downside risk, and   
• \(\mathcal { R }\) decreases when the benchmark performs well (since outperforming a strong benchmark is more difficult).

## 4.2 Applicability in Reinforcement Learning

Monotonicity Since all weights \(w _ { i } > 0\) , the full reward \(R\) is:

• strictly increasing in expected return \(\mu\) ,   
• strictly decreasing in downside deviation \(\sigma _ { \mathrm { d o w n } }\)   
• strictly decreasing in benchmark return \(\mu _ { b }\)

while remaining monotonically increasing in financial reward and decreasing in financial risk.

Differentiability Each term in also \(R\) is differentiable almost everywhere.

• Linear terms: \(\mu \mapsto 2 5 2 \mu\) , \(\mu \mapsto \mu / \beta\) , and \(\mu _ { b } \mapsto \mu _ { b } / \beta\) are smooth \(( C ^ { \infty } )\) .   
• The downside risk \(\sigma _ { \mathrm { d o w n } }\) is defined as

\[
\sigma_ {\text {d o w n}} = \left(\mathbb {E} \left[ \max  \left(0, - R _ {t}\right) ^ {2} \right]\right) ^ {1 / 2}, \tag {15}
\]

which is composed of the ReLU function and a square root over an expectation. Despite the non-smooth kink at 0 in m \(\mathrm { u x } ( 0 , - R _ { t } )\) , \(\sigma _ { \mathrm { d o w n } }\) is piecewise differentiable.

Therefore, by the chain rule, \(R\) is differentiable almost everywhere—sufficient for policy-gradient methods [10].

Boundedness Under typical financial constraints, each term in the reward function remains bounded:

• Annualized Return. Expected returns lie in a bounded interval \(\mu \in [ - r _ { \operatorname* { m a x } } , r _ { \operatorname* { m a x } } ]\) , where \(r _ { \mathrm { m a x } }\) reflects extreme observed return rates. In practice, \(r _ { \operatorname* { m a x } } = 3 . 0\) (i.e., \(300 \%\) annual return) suffices to cover even highly volatile assets.   
• Downside Deviation. Since downside deviation is a form of standard deviation computed only over negative returns, it is bounded by the overall volatility, which in turn is limited by return magnitude. Thus, \(\sigma _ { \mathrm { d o w n } } \in [ 0 , r _ { \mathrm { m a x } } ]\) .   
• Treynor Ratio. The term \(\frac { 2 5 2 \mu } { \beta }\) is bounded as long as \(\beta\) is bounded away from zero. In standard financial markets, \(\beta \doteq [ \beta _ { \mathrm { m i n } } , \beta _ { \mathrm { m a x } } ]\) with \(\beta _ { \mathrm { m i n } } > 0\) , typically in the range [0.3, 3]. For example, assuming \(\beta _ { \mathrm { m i n } } = 0 . 3\) , we have

\[
\left| \frac {2 5 2 \mu}{\beta} \right| \leq \frac {2 5 2 r _ {\max }}{\beta_ {\min }}. \tag {16}
\]

• Differential Return. Our formulation mirrors the Treynor ratio structure, differing only in the numerator so its boundedness follows identically:

\[
\left| \frac {\mu - \mu_ {b}}{\beta} \right| \leq \frac {2 r _ {\max }}{\beta_ {\min }}. \tag {17}
\]

Thus, all components of the reward function are bounded. This boundedness is critical for numerical stability, especially during early training when policy outputs may vary wildly, and it enables robust learning techniques such as reward clipping [4].

Convergence of Optimization The reward function \(R\) is:

• continuous,   
• bounded,   
• and differentiable almost everywhere.

These conditions ensure that stochastic gradient ascent with diminishing step sizes converges to a local optimum under standard conditions [2]. In practice, we observe diminishing marginal gains in \(\mathcal { R }\) as training progresses, indicating convergence.

Summary The proposed reward function \(R\) integrates classical financial objectives into a unified, mathematically well-behaved signal for reinforcement learning:

• Monotonic: Increases with return, decreases with risk.   
• Differentiable: Allows valid gradient computation.   
• Bounded: Ensures numerical stability.   
• Optimizable: Admits convergent policy-gradient training.

This makes \(R\) not only theoretically grounded but also practically effective as a reward function for financial RL agents.

## 4.3 Risk–Return Trade-Off

Rewriting the reward as:

\[
R = \underbrace {w _ {1} 2 5 2 \mu + w _ {3} \frac {2 5 2 \mu}{\beta}} _ {\text {R e t u m R e a r d}} - \underbrace {w _ {2} \sigma_ {\text {d o w n}}} _ {\text {R i s k P e n a l t y}} + \underbrace {w _ {4} \frac {\mu - \mu_ {b}}{\beta}} _ {\text {B e n c h m a r k B o u n s}} \tag {18}
\]

makes its trade-off structure explicit:

• Return reward: Encourages higher expected returns, following mean–variance principles [3].   
• Risk penalty: Penalizes downside volatility, aligning with asymmetric risk concerns [9].   
• Benchmark bonus: Drives relative outperformance, incentivizing alpha generation [7].

Tuning \(\{ w _ { i } \}\) dynamically navigates the risk–return frontier, adapting to the investor’s preference.

# 5 Experimental Results

## 5.1 Experimental Setup and Evaluation Metrics

We implemented our reinforcement learning trading agent in a realistic market simulation environment. The agent operates on daily price data with a sliding window of historical observations and can take long, short, or neutral positions. Transaction costs of \(0 . 1 \%\) per trade were applied to simulate real-world trading friction.

Environment. Our implementation extends the StockTradingEnv from the FinRL library, which is built on top of OpenAI Gym. This provides a standardized interface for the agent to interact with the market simulation. We use the Stable Baselines3 framework to implement our RL algorithms and yfinance to source historical market data.

Action Space. The agent’s action space is defined as \(\mathcal { A } \in [ - 1 , 1 ]\) for each stock, which is scaled based on the maximum allowed position size \(\left( h _ { \operatorname* { m a x } } \right)\) . This parameter is calculated as:

\[
h _ {\max } = \left\lfloor \frac {\text {i n i t i a l} _ {\text {a m o u n t}}}{\text {m a x} _ {\text {p r i c e}}} \right\rfloor \tag {19}
\]

effectively constraining the number of shares that can be bought or sold in a single time step. For multi-stock environments with \(n\) assets, the action space expands to an \(n\) -dimensional vector:

\[
\mathcal {A} = \left\{\mathbf {a} \in \mathbb {R} ^ {n}: a _ {i} \in [ - 1, 1 ] \text {f o r} i = 1, \dots , n \right\} \tag {20}
\]

where each dimension corresponds to a trading decision for a specific asset. The implemented transaction costs of \(0 . 1 \%\) per trade provide a realistic friction that penalizes excessive trading, similar to real-world market conditions.

State Space. The state representation provided to the agent captures both portfolio and market information:

\[
\mathcal {S} = \{s \in \mathbb {R} ^ {d}: d = 1 + 2 \times \text {s t o c k} _ {-} \dim + \operatorname {l e n} (\text {i n d i c a t o r s}) \times \text {s t o c k} _ {-} \dim \} \tag {21}
\]

where the first term represents the portfolio value, the second term accounts for current holdings and prices of each stock, and the third term incorporates technical indicators. These indicators include:

• Volume: Trading volume representing market activity and liquidity   
• MACD: Moving Average Convergence Divergence, calculated as \(\mathrm { M A C D } = \mathrm { E M A _ { 1 2 } } -\) EMA26   
• Bollinger Bands: Upper and lower bands calculated as \({ \mathrm { U p p e r } } = { \mathrm { S M A } } + k \sigma\) and Lower \(=\) SMA − kσ   
• RSI: Relative Strength Index, measuring overbought/oversold conditions   
• CCI: Commodity Channel Index, identifying cyclical trends   
• DMI: Directional Movement Index, measuring trend strength   
• Moving Averages: 30-day and 60-day SMAs for price trend identification   
• Turbulence: Market volatility index to detect abnormal price movements

Algorithm. We employ Proximal Policy Optimization (PPO), a state-of-the-art policy gradient method that offers stable policy updates through clipping the objective function. This clipping mechanism prevents large policy updates that could destabilize training.

PPO balances exploration and exploitation effectively, making it particularly suitable for financial environments with high volatility and non-stationarity. The algorithm’s policy and value networks learn simultaneously, with the value network providing estimates of state values that help reduce variance in policy updates.

The core PPO objective function that we optimize is:

\[
L ^ {\mathrm {C L I P}} (\theta) = \mathbb {E} _ {t} \left[ \min  \left(r _ {t} (\theta) \hat {A} _ {t}, \operatorname {c l i p} \left(r _ {t} (\theta), 1 - \epsilon , 1 + \epsilon\right) \hat {A} _ {t}\right) \right] \tag {22}
\]

where \(\begin{array} { r } { r _ { t } ( \theta ) = \frac { \pi _ { \theta } \left( a _ { t } | s _ { t } \right) } { \pi _ { \theta _ { \mathrm { o l d } } } \left( a _ { t } | s _ { t } \right) } } \end{array}\) is the probability ratio between the new and old policies, \(\hat { A } _ { t }\) is the estimated advantage function, and \(\epsilon\) is a hyperparameter that constrains the policy update.

To evaluate our agent’s performance, we use the following key metrics:

• Annualized Return: Measures the agent’s absolute performance normalized to a yearly basis.   
• Maximum Drawdown: The largest peak-to-trough decline in portfolio value, indicating downside risk.   
• Sharpe Ratio: The risk-adjusted return calculated as the excess return over the risk-free rate divided by the standard deviation of returns, defined as:

\[
\text {S h a r p e} = \frac {\text {A v e r a g e R e t u r n - R i s k - F r e e R a t e}}{\text {S t a n d a r d D e v i a t i o n o f R e t u r n s}} \tag {23}
\]

• Sortino Ratio: Similar to Sharpe, but only penalizes downside volatility rather than total volatility, making it a more refined measure of risk-adjusted return:

\[
\text {S o r t i n o R a t i o} = \frac {\text {A v e r a g e R e t u r n - R i s k - F r e e R a t e}}{\text {D o w n s i d e D e v i a t i o n}} \tag {24}
\]

• Beta: The portfolio’s sensitivity to overall market movements.   
• Win Rate: The percentage of trades that resulted in profit.

## 5.2 Comparison with Algorithmic Trading Strategies

We evaluated our risk-aware RL trading agent against leading alternative algorithmic trading strategies available on the Ticheron quantitative trading platform. The comparisons highlight our agent’s performance across different market conditions and volatility profiles.

![](images/04b6b1c300237fb2584f46f87014e14636bde60fe86ba670470a02d26ef72cde.jpg)  
Figure 1: Ticheron quantitative trading platform interface used for comparative algorithm benchmarking.

### 5.2.1 High Volatility Market Case: NVIDIA (NVDA)

To evaluate performance in highly volatile market conditions, we tested our agent on NVIDIA stock data, which represents a high-growth technology stock with significant price fluctuations. The results demonstrate our agent’s superior risk management capabilities:

![](images/ee6ba23cd79d2338f14a4e98a3ce41f8ff5942d346cba5cfa5c5b013666ce935.jpg)

![](images/47fc1756ed050159a495307e96884013ed3051d88929008d3a7a6041ac3ac6f6.jpg)  
Figure 2: Our RL agent’s performance on NVIDIA stock with \(+ 4 2 \%\) peak profit and minimal drawdowns. Note the smooth equity curve even during periods of market turbulence.   
Figure 3: Competing algorithmic strategies on NVIDIA stock showing higher volatility, increased drawdowns, and maximum \(+ 3 8 \%\) return.

The NVIDIA comparison clearly illustrates our approach’s advantage in high-volatility environments. Competing algorithms experienced drawdowns of up to \(15 \%\) with erratic equity curves, while our RL agent maintained disciplined risk management with maximum drawdowns of only \(8 \%\) while simultaneously achieving higher peak returns \(44 \%\) vs \(+ 3 8 \%\) ). The smoothness of our equity curve demonstrates how the composite reward function effectively balances return maximization with downside protection.

### 5.2.2 Low Volatility Market Case: Costco (COST)

To demonstrate adaptability across different market conditions, we also evaluated our agent on Costco stock, a more defensive consumer staples equity with typically lower volatility:

![](images/497a66edb59ddf9a40ced5a39264106b69f95e37452047dd600e907a58ae1d94.jpg)

![](images/766816daacdf3f1b579604066a4e0c21402f1db6ec47c248d2d6c2206be6dd99.jpg)  
Figure 4: Our RL agent’s performance on Costco stock showing \(+ 2 2 \%\) peak profit with steady and consistent equity growth.   
Figure 5: Competing strategies on Costco stock displaying higher volatility despite the underlying asset’s lower risk profile.

The Costco results further validate our agent’s adaptability. Even in a lower-volatility environment, our agent maintained its edge over competitors with more consistent returns \(( + 2 2 \%\) vs \(+ 2 0 \%\) ) and significantly reduced drawdowns. This demonstrates that our composite reward function effectively adapts to different market volatility profiles without requiring manual parameter adjustments.

# 6 Performance Analysis and Benchmark Comparisons

## 6.1 Exceptional Returns on Broadcom (AVGO)

Our model achieved remarkable performance when deployed on Broadcom Inc. (AVGO) stock, as shown in Figure 6:

The model achieved an annualized return of \(3 6 . 4 \%\) on Broadcom Inc. (AVGO), significantly outperforming the S&P 500’s historical average of approximately \(10 \%\) . With a Sharpe ratio of 1.042, the model maintains a reasonable risk-adjusted performance, suggesting higher returns than the market at a controlled risk level.

This performance is particularly noteworthy when compared to elite quantitative hedge funds. For instance, Renaissance Technologies, widely regarded as one of the most successful quantitative investment firms, achieves approximately \(40 \%\) annualized returns. Our model’s performance is competitive with such top-tier quantitative strategies, despite using a more transparent and interpretable approach.

## 6.2 Market Downturn Resilience: Netflix Case Study

A critical test of any trading strategy is its performance during market downturns. We evaluated our model during the challenging 2022 market correction, using Netflix as a test case:

The model’s performance declines align more closely with overall market trends rather than individual stock volatility. When trained on Netflix, the model effectively navigated the 2022 market

![](images/71c7f9c43b5a6468b0021e6887b325ea6f9d4a9f15d20fa64a102e6c8071c6e5.jpg)  
Figure 6: Our model’s performance on Broadcom (AVGO) stock, achieving a \(3 6 . 4 \%\) annualized return with a Sharpe ratio of 1.042.

![](images/b2006a978febf1cca3655af154190fd4ce18c27fb275c13151c9eab6e705c997.jpg)  
Figure 7: Netflix stock price during the 2022 market downturn, showing significant losses.

![](images/7ccc79a5b5fc32e1ed1e5838575683e9ca5b9d1919a82044714c5f3a665f5daa.jpg)  
Figure 8: Our model’s performance while trading Netflix during the same period, demonstrating resilience.

![](images/61f3d24b2ed99843688b94bd796ac40e1f6da8398f49ced4d6e7e7390679aba8.jpg)  
Figure 9: S&P 500 (GSPC) benchmark performance during the same market downturn period.

downturn, experiencing smaller losses than Netflix itself and tracking more closely to the S&P 500 benchmark, ultimately achieving a \(3 5 . 2 5 \%\) compound annual growth rate (CAGR).

This resilience during market downturns highlights one of the key advantages of our composite reward function: by explicitly accounting for downside risk through the \(\sigma _ { \mathrm { d o w n } }\) component and incorporating benchmark-relative performance, the agent learns to effectively manage risk during adverse market conditions while still capitalizing on available opportunities.

## 6.3 Generalization Across Multiple Stocks

The agent’s true strength lies in its ability to generalize across heterogeneous assets. By training simultaneously on AAPL, GOOGL, MSFT, NFLX and TSLA, the policy learns to identify and exploit overarching market signals—such as momentum shifts, volatility clustering, and cross-asset correlations—rather than memorizing a single price series.

![](images/c288a351a522ebfe0d6b27d1d81b235a852e1826f452bad6bd04ea3360e68b2b.jpg)  
Figure 10: Daily closing prices of the five major tech stocks (AAPL, GOOGL, MSFT, NFLX, TSLA) used for training our multi-stock trading agent. The diverse price patterns and volatility profiles across these assets provide a challenging environment for generalization.

Figure 10 illustrates the closing prices of the five major tech stocks used in our multi-stock trading experiment. The significant variations in price levels, volatility, and correlation structures among these assets create a complex trading environment that requires the agent to develop sophisticated decision-making capabilities beyond single-asset strategies.

When deployed on this diverse asset pool, our RL agent demonstrated remarkable adaptability. During bull markets (e.g., 2017–2021), the agent progressively increased allocations to high-beta names (NFLX, TSLA) as sustained uptrends and relative strength emerged. Conversely, in the 2022 technology pullback, it rotated into defensive large-cap names (MSFT, AAPL), demonstrating an implicit understanding of each stock’s risk–return profile. This dynamic reallocation is feasible because the composite reward continues to evaluate performance via Sortino, Treynor and differential return in real time.

![](images/68d4cde7f2a873144766f7ebb840e0dbe17988b1e92205a8100506882c70e6bb.jpg)  
Figure 11: Performance of our multi-stock trading agent across the five-stock portfolio. The agent achieves consistent positive returns while effectively managing drawdowns during market volatility periods, demonstrating the effectiveness of our composite reward function in multi-asset environments.

As shown in Figure 11, the multi-stock portfolio managed by our agent achieved impressive riskadjusted returns. The performance chart reveals several key strengths of our approach when trading multiple stocks simultaneously.

This multi-asset performance confirms that our risk-aware reward formulation can effectively scale to more complex portfolio management tasks while maintaining strong risk-adjusted returns. The agent’s success across heterogeneous assets with different fundamental characteristics validates the generalizability of our approach beyond single-stock trading scenarios.

# 7 Discussion

Our composite reward function integrates multiple financial metrics into a unified objective, enabling an agent to pursue balanced performance and risk management simultaneously. By combining return maximization with explicit downside protection and benchmark-relative components, the reward shape guides the agent toward smoother equity growth while capturing market upside.

The experimental results confirm that our risk-aware RL trading agent consistently outperforms traditional algorithmic strategies across various market regimes. In volatile environments, it achieves higher peak returns with notably lower drawdowns; in calmer markets, it delivers steadier gains without sacrificing upside potential.

Looking ahead, we plan to explore alternative reward parameterizations, such as incorporating a differential Sharpe ratio component to more directly optimize for risk-adjusted performance. By dynamically adjusting reward terms based on rolling Sharpe calculations or tail-risk measures, the agent could emphasize strategies that maximize risk-adjusted returns under varying market conditions. Investigating the impact of these enhanced parameters in live simulation environments will be a key direction for future research.

# References

[1] S.M. Ikhtiar Alam. Portfolio performance and risk penalty measurement with differential return. International Journal of Services Sciences, 2:24–32, 2021. URL https://www.researchgate.net/publication/356127405_Portfolio_ Performance_and_Risk_Penalty_Measurement_with_Differential_Return.   
[2] Vivek S. Borkar. Stochastic Approximation: A Dynamical Systems Viewpoint. Cambridge Series in Statistical and Probabilistic Mathematics. Springer, Cambridge, UK, 2009. ISBN 9780521762403.

[3] Harry Markowitz. Portfolio selection. The Journal of Finance, 7(1):77–91, 1952. URL https: //onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.1952.tb01525.x.   
[4] Volodymyr Mnih, Koray Kavukcuoglu, David Silver, Andrei A Rusu, Joel Veness, Marc G Bellemare, Alex Graves, Martin Riedmiller, Andreas K Fidjeland, Georg Ostrovski, et al. Human-level control through deep reinforcement learning. Nature, 518(7540):529–533, 2015.   
[5] John E. Moody and Matthew Saffell. Reinforcement learning for trading. In Advances in Neural Information Processing Systems (NeurIPS), pages 917–923, 1999. URL https:// papers.nips.cc/paper/1551-reinforcement-learning-for-trading.   
[6] William F. Sharpe. Capital asset prices: A theory of market equilibrium under conditions of risk. The Journal of Finance, 19(3):425–442, 1964. URL https://onlinelibrary.wiley. com/doi/10.1111/j.1540-6261.1964.tb02865.x.   
[7] William F. Sharpe. Mutual fund performance. The Journal of Business, 39(1):119–138, 1966. URL https://finance.martinsewell.com/fund-performance/Sharpe1966.pdf.   
[8] John D. Simpson. Understanding differential return, part 1: vs. subtraction alpha. https://spauldinggrp.com/ understanding-differential-return-part-1-vs-subtraction-alpha/, 2014. Accessed September 24, 2020.   
[9] Frank A. Sortino and Lee N. Price. Performance measurement in a downside risk framework. The Journal of Investing, 3(3):59–64, 1994. URL https://www.pm-research.com/ content/iijinvest/3/3/59.   
[10] Richard S. Sutton and Andrew G. Barto. Reinforcement Learning: An Introduction. MIT Press, 2nd edition, 2018.   
[11] Jack L. Treynor. How to rate management of investment funds. Harvard Business Review, 43(1):63–75, 1965. URL https://www.econbiz.de/Record/ how-to-rate-management-of-investment-funds-treynor-jack/10002940615.