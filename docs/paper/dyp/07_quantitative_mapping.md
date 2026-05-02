# 段永平投资理念的定量映射

> "投资是艺术，但可以科学化。" —— 将段永平的投资智慧映射到量化指标

## 一、映射框架概述

### 1.1 目的

本文档将段永平的投资理念**定性描述**转换为**定量指标**，使其可以：
1. 应用于**股票筛选**
2. 支持**量化回测**
3. 集成到**LLM交易决策**
4. 生成**价值投资提示词**

### 1.2 核心理念映射

| 段永平理念 | 量化维度 | 指标 |
|-----------|---------|------|
| 做对的事情 | 质量筛选 | ROE、毛利率 |
| 不做空 | 仓位管理 | 不允许负仓位 |
| 护城河 | 竞争优势 | 毛利率、ROE、市占率 |
| 安全边际 | 估值 | PE、PB、PE分位 |
| 长期持有 | 换手率 | 低换手偏好 |
| 能力圈 | 行业覆盖 | 消费、医药、互联网 |

### 1.3 指标体系结构

```
┌─────────────────────────────────────────────┐
│           价值投资指标体系                    │
├─────────────────────────────────────────────┤
│  质量因子 (Quality)                         │
│    - ROE、ROA、ROIC                        │
│    - 毛利率、净利率                         │
│    - 资产负债率                              │
├─────────────────────────────────────────────┤
│  成长因子 (Growth)                          │
│    - 营收增速                               │
│    - 净利润增速                             │
│    - 自由现金流增速                          │
├─────────────────────────────────────────────┤
│  估值因子 (Valuation)                       │
│    - PE、PB、PS                            │
│    - PE分位、PB分位                         │
│    - 股息率                                 │
├─────────────────────────────────────────────┤
│  动量因子 (Momentum)                        │
│    - 价格动量                               │
│    - 相对强弱                               │
├─────────────────────────────────────────────┤
│  质量控制 (Quality Control)                 │
│    - 财务健康                               │
│    - 审计意见                               │
│    - 管理层稳定性                            │
└─────────────────────────────────────────────┘
```

## 二、质量因子（Quality）

### 2.1 ROE系列指标

**段永平观点**：ROE是最重要的盈利指标

**量化指标**：

| 指标 | 计算公式 | 筛选标准 |
|------|---------|---------|
| **ROE** | 净利润 / 股东权益 | > 15% |
| **ROE_5Y** | 5年平均ROE | > 15% |
| **ROE_趋势** | ROE(今年) / ROE(去年) | > 0.95 |
| **ROE稳定性** | ROE标准差 / ROE均值 | < 0.3 |

**代码实现**：

```python
def calc_quality_roe(financial_data):
    """计算ROE系列质量指标"""
    results = {}

    # ROE（最新）
    results['roe'] = financial_data['net_profit'] / financial_data['shareholders_equity']

    # ROE（5年平均）
    results['roe_5y'] = np.mean([
        financial_data['net_profit_y1'] / financial_data['shareholders_equity_y1'],
        financial_data['net_profit_y2'] / financial_data['shareholders_equity_y2'],
        financial_data['net_profit_y3'] / financial_data['shareholders_equity_y3'],
        financial_data['net_profit_y4'] / financial_data['shareholders_equity_y4'],
        financial_data['net_profit_y5'] / financial_data['shareholders_equity_y5'],
    ])

    # ROE趋势（需稳定或上升）
    results['roe_trend'] = results['roe'] / (financial_data['net_profit_y5'] / financial_data['shareholders_equity_y5'])

    return results
```

### 2.2 毛利率指标

**段永平观点**：毛利率反映护城河宽度

**量化指标**：

| 指标 | 计算公式 | 筛选标准 |
|------|---------|---------|
| **毛利率** | (收入-成本)/收入 | > 40% |
| **毛利率_5Y** | 5年平均毛利率 | > 40% |
| **毛利率稳定性** | 毛利率标准差 | < 0.15 |

**毛利率分段**：

| 毛利率范围 | 护城河评级 | 投资价值 |
|-----------|-----------|---------|
| > 60% | AAA | 极好 |
| 40-60% | AA | 好 |
| 20-40% | A | 一般 |
| < 20% | B | 差 |

### 2.3 净利率指标

**量化指标**：

| 指标 | 计算公式 | 筛选标准 |
|------|---------|---------|
| **净利率** | 净利润/收入 | > 10% |
| **净利率_5Y** | 5年平均净利率 | > 10% |
| **净利率_趋势** | 净利率(今年)/净利率(去年) | > 0.9 |

### 2.4 资产负债率

**段永平观点**：财务杠杆不宜过高

**量化指标**：

| 指标 | 计算公式 | 筛选标准 |
|------|---------|---------|
| **资产负债率** | 总负债/总资产 | < 50% |
| **流动比率** | 流动资产/流动负债 | > 1.5 |
| **利息保障倍数** | EBIT/利息费用 | > 5 |

### 2.5 现金流质量

**段永平观点**：自由现金流是真实的盈利

**量化指标**：

| 指标 | 计算公式 | 筛选标准 |
|------|---------|---------|
| **经营现金流/净利润** | CFO/净利润 | > 0.8 |
| **自由现金流/净利润** | FCF/净利润 | > 0.5 |
| **现金流趋势** | FCF(今年)/FCF(去年) | > 0.8 |

### 2.6 杜邦分析分解

**ROE分解**：

```
ROE = 净利率 × 资产周转率 × 权益乘数

分解分析：
- 高净利率驱动 → 品牌溢价型（茅台模式）
- 高周转驱动 → 规模效率型（沃尔玛模式）
- 高杠杆驱动 → 财务杠杆型（需谨慎）
```

## 三、成长因子（Growth）

### 3.1 营收增长

**量化指标**：

| 指标 | 计算公式 | 筛选标准 |
|------|---------|---------|
| **营收YoY** | (营收-去年营收)/去年营收 | > 10% |
| **营收3年CAGR** | (营收/3年前营收)^(1/3)-1 | > 8% |
| **营收稳定性** | 营收标准差/营收均值 | < 0.3 |

### 3.2 利润增长

**量化指标**：

| 指标 | 计算公式 | 筛选标准 |
|------|---------|---------|
| **净利润YoY** | (净利润-去年净利润)/去年净利润 | > 10% |
| **净利润3年CAGR** | (净利润/3年前净利润)^(1/3)-1 | > 8% |
| **扣非净利润YoY** | 扣除非经常性损益后的净利润增速 | > 8% |

### 3.3 成长质量

**量化指标**：

| 指标 | 说明 | 筛选标准 |
|------|------|---------|
| **营收增长/资产增长** | 增长效率 | > 0.8 |
| **净利润增长/营收增长** | 盈利质量 | > 0.5 |
| **现金流增长/利润增长** | 现金质量 | > 0.6 |

## 四、估值因子（Valuation）

### 4.1 PE系列

**量化指标**：

| 指标 | 计算公式 | 筛选标准 |
|------|---------|---------|
| **PE_TTM** | 市价/过去12个月每股收益 | < 25 |
| **PE_5Y** | 5年平均PE | < 历史中位数 |
| **PE分位** | 当前PE在历史PE中的分位 | < 50% |
| **PEG** | PE / 净利润增长率(G) | < 1 |

**PE分位计算**：

```python
def calc_pe_percentile(current_pe, historical_pes):
    """计算PE历史分位"""
    sorted_pes = sorted(historical_pes)
    percentile = sum(1 for p in sorted_pes if p < current_pe) / len(sorted_pes)
    return percentile
```

### 4.2 PB系列

**量化指标**：

| 指标 | 计算公式 | 筛选标准 |
|------|---------|---------|
| **PB** | 市价/每股净资产 | < 3 |
| **PB_5Y** | 5年平均PB | < 历史中位数 |
| **PB分位** | 当前PB在历史PB中的分位 | < 50% |

### 4.3 股息率

**段永平观点**：分红是回报股东的方式

**量化指标**：

| 指标 | 计算公式 | 筛选标准 |
|------|---------|---------|
| **股息率** | 年度股息/股价 | > 2% |
| **分红率** | 股息/净利润 | 30-70% |
| **分红稳定性** | 股息标准差/股息均值 | < 0.3 |

### 4.4 综合估值评分

**估值评分公式**：

```python
def calc_valuation_score(stock_data):
    """计算综合估值评分（0-100分，越高越便宜）"""
    score = 0

    # PE评分（30分）
    if stock_data['pe_ttm'] < 10:
        score += 30
    elif stock_data['pe_ttm'] < 15:
        score += 25
    elif stock_data['pe_ttm'] < 20:
        score += 20
    elif stock_data['pe_ttm'] < 25:
        score += 15
    else:
        score += max(0, 15 - (stock_data['pe_ttm'] - 25) * 2)

    # PE分位评分（30分）
    pe_percentile = stock_data['pe_percentile']
    score += 30 * (1 - pe_percentile)

    # PB评分（20分）
    if stock_data['pb'] < 1.5:
        score += 20
    elif stock_data['pb'] < 2:
        score += 15
    elif stock_data['pb'] < 3:
        score += 10
    else:
        score += max(0, 10 - (stock_data['pb'] - 3) * 3)

    # 股息率评分（20分）
    if stock_data['dividend_yield'] > 4:
        score += 20
    elif stock_data['dividend_yield'] > 3:
        score += 15
    elif stock_data['dividend_yield'] > 2:
        score += 10
    else:
        score += stock_data['dividend_yield'] * 3

    return max(0, min(100, score))
```

## 五、安全边际指标

### 5.1 内在价值估算

**DCF简化模型**：

```python
def estimate_intrinsic_value(financial_data, discount_rate=0.10, terminal_growth=0.03):
    """简化DCF内在价值估算"""

    # 预测未来5年现金流
    fcf = financial_data['free_cash_flow']
    growth_rate = financial_data['fcf_growth_rate']

    projected_fcfs = []
    for i in range(5):
        if i == 0:
            projected_fcfs.append(fcf * (1 + growth_rate))
        else:
            projected_fcfs.append(projected_fcfs[-1] * (1 + growth_rate))

    # 计算现值
    pv_fcfs = sum(
        fcf / (1 + discount_rate) ** (i + 1)
        for i, fcf in enumerate(projected_fcfs)
    )

    # 永续价值
    terminal_value = projected_fcfs[-1] * (1 + terminal_growth) / (discount_rate - terminal_growth)
    pv_terminal = terminal_value / (1 + discount_rate) ** 5

    # 内在价值
    intrinsic_value = pv_fcfs + pv_terminal

    return intrinsic_value
```

### 5.2 安全边际计算

**安全边际公式**：

```
安全边际 = (内在价值 - 当前市值) / 内在价值 × 100%

安全边际评级：
- > 30%：极好买入时机
- 20-30%：较好买入时机
- 10-20%：合理估值
- < 10%：估值偏高
- < 0：高估
```

### 5.3 相对估值

**与历史对比**：

| 指标 | 当前值 | 历史中位数 | 相对位置 |
|------|-------|-----------|---------|
| PE | 20X | 25X | 20%分位（便宜） |
| PB | 3X | 4X | 25%分位（便宜） |
| 股息率 | 3% | 2% | 70%分位（高股息） |

## 六、LLM提示词映射

### 6.1 价值投资提示词模板

**基于段永平理念的LLM提示词**：

```markdown
=== 价值投资评估 ===

【选股标准】
1. ROE > 15%，且连续5年稳定
2. 毛利率 > 40%，反映护城河
3. 资产负债率 < 50%
4. 自由现金流持续为正

【估值标准】
1. PE < 25，且处于历史低位
2. PEG < 1，增长支撑估值
3. 有安全边际（内在价值 > 市值30%以上）

【买入时机】
1. 危机时买入（市场恐慌）
2. 估值合理或偏低时
3. 基本面良好但股价下跌时

【持有策略】
1. 长期持有（3-5年）
2. 忽略短期波动
3. 定期检视基本面

【卖出时机】
1. 严重高估（PE > 历史最高80%）
2. 基本面恶化
3. 发现更好的投资机会

【决策权重】
- 基本面质量：40%
- 估值合理性：30%
- 成长性：20%
- 技术面：10%
```

### 6.2 质量因子提示词

```markdown
=== 企业质量锚点 ===

【ROE评估】
当前ROE: {roe}%
行业平均ROE: {roe_industry}%
ROE 5年平均: {roe_5y}%
评估: {'优秀' if roe > 20 else '良好' if roe > 15 else '一般'}

【毛利率评估】
当前毛利率: {gross_margin}%
毛利率5年平均: {gross_margin_5y}%
评估: {'极好(>60%)' if gross_margin > 60 else '良好(40-60%)' if gross_margin > 40 else '一般(20-40%)'}

【财务健康】
资产负债率: {debt_ratio}%
流动比率: {current_ratio}%
利息保障倍数: {interest_coverage}
评估: {'优秀' if debt_ratio < 30 else '良好' if debt_ratio < 50 else '一般'}
```

### 6.3 估值提示词

```markdown
=== 估值动态 ===

【当前估值】
PE_TTM: {pe_ttm}
PE_5年分位: {pe_percentile}%
PB: {pb}
PB_5年分位: {pb_percentile}%

【估值评估】
{pe_assessment}
{pb_assessment}
{overall_valuation}

【安全边际】
内在价值估算: {intrinsic_value}
当前市值: {market_cap}
安全边际: {margin_of_safety}%

【结论】
{valuation_conclusion}
```

### 6.4 综合决策提示词

```markdown
=== 综合投资决策 ===

【基本面评分】
质量得分: {quality_score}/100
成长得分: {growth_score}/100
估值得分: {valuation_score}/100
综合得分: {total_score}/100

【投资建议】
{'强烈推荐' if total_score > 80 else '推荐' if total_score > 60 else '观望' if total_score > 40 else '回避'}

【关键风险】
{key_risks}

【关键亮点】
{key_strengths}

【建议操作】
{recommended_action}
```

## 七、选股策略实现

### 7.1 价值选股策略

**筛选条件**：

```python
VALUE_SCREENING_CRITERIA = {
    # 质量因子
    'roe_min': 0.15,              # ROE > 15%
    'roe_5y_min': 0.15,          # ROE_5Y > 15%
    'gross_margin_min': 0.40,     # 毛利率 > 40%
    'debt_ratio_max': 0.50,       # 资产负债率 < 50%
    'cf_netprofit_min': 0.8,      # 经营现金流/净利润 > 0.8

    # 成长因子
    'revenue_growth_min': 0.10,   # 营收增长 > 10%
    'profit_growth_min': 0.10,     # 利润增长 > 10%

    # 估值因子
    'pe_max': 25,                 # PE < 25
    'pe_percentile_max': 0.50,    # PE分位 < 50%
    'pb_max': 3,                  # PB < 3
    'dividend_yield_min': 0.02,   # 股息率 > 2%
}
```

### 7.2 评分系统

```python
def calc_value_score(stock_data, criteria):
    """计算价值投资综合评分"""

    score = 0
    max_score = 100

    # 质量因子 (40分)
    # ROE评分（15分）
    if stock_data['roe'] >= 0.25:
        score += 15
    elif stock_data['roe'] >= 0.20:
        score += 12
    elif stock_data['roe'] >= 0.15:
        score += 8
    else:
        score += max(0, stock_data['roe'] / 0.15 * 8)

    # 毛利率评分（10分）
    if stock_data['gross_margin'] >= 0.60:
        score += 10
    elif stock_data['gross_margin'] >= 0.40:
        score += 7
    else:
        score += max(0, stock_data['gross_margin'] / 0.40 * 7)

    # 财务健康评分（15分）
    if stock_data['debt_ratio'] < 0.30:
        score += 15
    elif stock_data['debt_ratio'] < 0.50:
        score += 10
    else:
        score += max(0, (1 - stock_data['debt_ratio'] / 0.60) * 10)

    # 成长因子 (20分)
    growth_score = min(
        stock_data['revenue_growth'] * 0.5 + stock_data['profit_growth'] * 0.5,
        0.30  # 封顶30%增长贡献
    ) / 0.30 * 20
    score += max(0, growth_score)

    # 估值因子 (40分)
    # PE评分（15分）
    if stock_data['pe_ttm'] <= 15:
        score += 15
    elif stock_data['pe_ttm'] <= 20:
        score += 12
    elif stock_data['pe_ttm'] <= 25:
        score += 8
    else:
        score += max(0, 8 - (stock_data['pe_ttm'] - 25) * 0.5)

    # PE分位评分（15分）
    score += 15 * (1 - stock_data['pe_percentile'])

    # 股息率评分（10分）
    if stock_data['dividend_yield'] >= 0.04:
        score += 10
    elif stock_data['dividend_yield'] >= 0.02:
        score += 6
    else:
        score += stock_data['dividend_yield'] * 300

    return min(score, max_score)
```

### 7.3 选股回测

**策略表现指标**：

| 指标 | 计算方法 | 目标 |
|------|---------|------|
| **年化收益率** | (终值/初值)^(1/年数)-1 | > 15% |
| **最大回撤** | max(peak - trough)/peak | < 20% |
| **夏普比率** | (年化收益 - 无风险利率)/波动率 | > 1.0 |
| **胜率** | 盈利交易数/总交易数 | > 60% |
| **盈亏比** | 平均盈利/平均亏损 | > 2.0 |

## 八、集成到LLM Agent

### 8.1 数据结构设计

```python
@dataclass
class ValueInvestingData:
    """价值投资数据结构"""

    # 基本面数据
    stock_code: str
    stock_name: str

    # 质量因子
    roe: float                          # ROE
    roe_5y: float                       # ROE 5年平均
    gross_margin: float                 # 毛利率
    net_margin: float                   # 净利率
    debt_ratio: float                   # 资产负债率
    current_ratio: float                # 流动比率
    cfo_to_netprofit: float             # 经营现金流/净利润
    fcf_to_netprofit: float             # 自由现金流/净利润

    # 成长因子
    revenue_growth: float               # 营收增长
    profit_growth: float               # 净利润增长
    fcf_growth: float                  # 自由现金流增长

    # 估值因子
    pe_ttm: float                      # PE TTM
    pe_percentile: float               # PE历史分位
    pb: float                          # PB
    pb_percentile: float               # PB历史分位
    dividend_yield: float              # 股息率

    # 综合评分
    quality_score: float               # 质量评分
    growth_score: float               # 成长评分
    valuation_score: float            # 估值评分
    total_score: float                 # 综合评分

    # 时效性
    report_date: str                   # 报告期
    data_update_time: str              # 数据更新时间
```

### 8.2 提示词增强

```python
class ValueInvestingPromptBuilder:
    """价值投资提示词构建器"""

    def build_fundamental_section(self, data: ValueInvestingData) -> str:
        """构建基本面分析section"""

        lines = ["=== 基本面分析 ===", ""]

        # ROE
        roe_level = "优秀" if data.roe > 0.20 else "良好" if data.roe > 0.15 else "一般"
        lines.append(f"ROE: {data.roe*100:.1f}% ({roe_level})")
        lines.append(f"ROE 5年均值: {data.roe_5y*100:.1f}%")

        # 毛利率
        margin_level = "极好" if data.gross_margin > 0.60 else "良好" if data.gross_margin > 0.40 else "一般"
        lines.append(f"毛利率: {data.gross_margin*100:.1f}% ({margin_level})")

        # 财务健康
        debt_level = "优秀" if data.debt_ratio < 0.30 else "良好" if data.debt_ratio < 0.50 else "一般"
        lines.append(f"资产负债率: {data.debt_ratio*100:.1f}% ({debt_level})")

        # 现金流
        lines.append(f"经营现金流/净利润: {data.cfo_to_netprofit*100:.1f}%")

        # 成长性
        lines.append(f"营收增长: {data.revenue_growth*100:+.1f}%")
        lines.append(f"净利润增长: {data.profit_growth*100:+.1f}%")

        # 估值
        valuation_level = "低估" if data.pe_percentile < 0.30 else "合理" if data.pe_percentile < 0.70 else "高估"
        lines.append(f"PE: {data.pe_ttm:.1f}倍 ({valuation_level}，历史分位{data.pe_percentile*100:.0f}%)")
        lines.append(f"股息率: {data.dividend_yield*100:.2f}%")

        # 综合评分
        score_level = "优秀" if data.total_score > 80 else "良好" if data.total_score > 60 else "一般"
        lines.append(f"综合评分: {data.total_score:.0f}/100 ({score_level})")

        # 评估结论
        lines.append("")
        lines.append(f"【评估结论】")
        if data.quality_score > 70 and data.valuation_score > 60:
            lines.append("基本面优秀，估值合理偏低，建议关注")
        elif data.quality_score > 60 and data.valuation_score > 40:
            lines.append("基本面良好，估值合理，可以考虑")
        else:
            lines.append("基本面一般或估值偏高，建议观望")

        return "\n".join(lines)
```

## 总结

本文档将段永平投资理念映射为定量指标：

1. **质量因子**：ROE、毛利率、资产负债率、现金流
2. **成长因子**：营收增长、利润增长
3. **估值因子**：PE、PB、股息率、历史分位
4. **安全边际**：内在价值估算、相对估值
5. **LLM集成**：价值投资提示词模板

**使用建议**：

1. **选股筛选**：使用多因子筛选条件
2. **投资评分**：计算综合投资评分
3. **决策支持**：生成结构化提示词
4. **回测验证**：测试策略历史表现
5. **持续优化**：根据回测结果调整参数

**核心原则**：段永平强调的投资纪律（护城河、安全边际、长期持有）已集成到量化框架中，确保策略符合价值投资理念。
