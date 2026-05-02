# Training/Reward 测试

测试RL训练中各种奖励函数的正确性。

## 测试文件

### test_annualized_return.py

**功能**: 测试年化收益奖励计算

**测试函数**:
- `test_log_return_additivity()` - 测试对数收益率累加性质
- `test_annualized_return_sign_consistency()` - 测试符号一致性
- `test_normalized_return_compression()` - 测试tanh压缩符号保持
- `test_reward_components_tracking()` - 测试奖励组件跟踪

**问题背景**:
- Episode 90 (510300) 策略亏损约-6%到-9%
- 年化收益reward显示正值10.06
- 亏损策略不应获得正奖励

**数学验证**:
```
Σ ln(P_t/P_{t-1}) = ln(P_final/P_initial)
```

**运行方式**:
```bash
python tests/training/reward/test_annualized_return.py
```

---

### test_counterfactual.py

**功能**: 测试反事实信用分配

**测试函数**:
- `test_counterfactual_credit()` - 测试反事实信用计算
- `test_counterfactual_calculation()` - 测试反事实逻辑

**概念说明**:
- 反事实收益 = 实际收益 - 假设收益
- 用于评估交易决策的机会成本

**运行方式**:
```bash
python tests/training/reward/test_counterfactual.py
```

---

### test_differential_return.py

**功能**: 测试差分收益奖励

**测试函数**:
- `test_differential_return_opportunity_cost()` - 测试机会成本计算
- `test_differential_return_benchmark()` - 测试基准比较

**场景测试**:
- 持有盈利 vs 基准
- 持有亏损 vs 基准
- 跑输/跑赢基准

**运行方式**:
```bash
python tests/training/reward/test_differential_return.py
```

---

### test_downside_risk.py

**功能**: 测试下行风险惩罚

**测试函数**:
- `test_compare()` - 对比新旧公式输出
- `test_find_optimal_scale()` - 寻找最优缩放因子

**公式对比**:
- 旧公式: tanh + clamp
- 新公式: 简化版

**建议**:
- 使用scale=5使新公式输出范围与旧公式相近

**运行方式**:
```bash
python tests/training/reward/test_downside_risk.py
```

---

### test_price_offset.py

**功能**: 测试价格偏移奖励

**测试函数**:
- `test_price_offset_formula()` - 测试价格偏移计算

**概念**:
- 价格偏移应该是负的
- 鼓励持有而非频繁交易

**运行方式**:
```bash
python tests/training/reward/test_price_offset.py
```

---

### test_uncertainty.py

**功能**: 测试不确定性对奖励的影响

**测试函数**:
- `test_uncertainty_impact()` - 测试不确定性惩罚
- `test_risk_adjusted_reward()` - 测试风险调整后奖励

**应用场景**:
- 高波动时增加惩罚
- 风险调整收益 (类似Sharpe ratio)

**运行方式**:
```bash
python tests/training/reward/test_uncertainty.py
```

## 奖励函数汇总

| 奖励函数 | 作用 | 符号 |
|---------|------|------|
| 年化收益 | 衡量投资回报 | 正/负 |
| 反事实信用 | 评估决策质量 | 正/负 |
| 差分收益 | 相对基准表现 | 正/负 |
| 下行风险 | 惩罚下行波动 | 负 |
| 价格偏移 | 惩罚频繁交易 | 负 |
| 不确定性 | 风险调整 | 负 |
