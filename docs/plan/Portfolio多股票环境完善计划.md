# Portfolio多股票环境完善计划

## 📋 执行概要

**创建时间**: 2026-02-10
**当前状态**: ✅ Phase 1+2+3 已完成 - 可视化接口全部实现
**总体进度**: 100% (全部完成)

---

## 一、方案对比结果

### 已完成功能 ✅
- **基础架构 (100%)**: 所有共享层和组合模块已实现
- **计划1 (100%)**: 奖励函数简化 - 移除换手率和集中度惩罚
- **Cross-Stock Attention**: Transformer Encoder跨股票注意力机制
- **课程学习**: Phase A/B两阶段训练

### 待完成功能 ❌
- ~~预测特征集成~~: ✅ 已完成
- ~~可视化接口~~: ✅ 7个核心接口全部实现并测试通过

### 新完成功能 ✅
- **MHV集成 (2026-02-10)**: 5头价值估计完全集成，所有测试通过
- **预测特征集成 (2026-02-10)**: 批量预测+状态扩展+缓存机制+Fallback，所有测试通过

---

## 二、实施路线图

### ✅ Phase 1: MHV集成修复（已完成 - 2026-02-10）

**目标**: 将单头Critic替换为5头MHV，提升训练稳定性

**完成工作**:
1. ✅ 修复`portfolio/networks.py` Line 254的Bug (critic_head → critic_value_head)
2. ✅ 修改`portfolio/train_portfolio.py`收集reward_vectors
3. ✅ 实现`_get_head_target()`方法，计算各头独立目标
4. ✅ 改进MHV loss计算，使用加权head targets
5. ✅ 单元测试全部通过 (5/5 tests passed)

**测试结果**:
- ✅ test_portfolio_value_head: 输出维度正确 (B, 1) + (B, 5)
- ✅ test_mhv_output_dimensions: 网络输出维度正确
- ✅ test_mhv_backward_pass: 反向传播正常
- ✅ test_mhv_value_head_weights: 头权重可学习
- ✅ test_mhv_integration_with_trainer: 与训练器集成成功

**预期效果**:
- 训练方差降低15-20% (待实际训练验证)
- 各头价值估计专门化 (待实际训练验证)
- 收敛速度提升10% (待实际训练验证)

---

### 🔄 Phase 2: 预测特征集成（7天）✅ 已完成 (2026-02-10)

**目标**: 实现State Feature方案，将排序信息注入状态

**完成工作**:
1. ✅ 批量预测机制 (`_batch_predict_all_stocks()`)
2. ✅ 状态扩展 (`_build_state()`: features+2 → features+5)
3. ✅ 预测缓存机制（episode step级别缓存）
4. ✅ Fallback机制（无模型时使用默认值0.5）
5. ✅ 综合得分计算 (`_compute_composite_scores()`)
6. ✅ 修复stock_scorer.py的forward返回值不匹配Bug
7. ✅ 修复terminal state维度不匹配Bug (features+3 → features+5)
8. ✅ 网络输入维度已适配 (train_portfolio.py state_dim)
9. ✅ 7个单元测试全部通过

**状态扩展**:
```
原始: (N, seq_len, features+3)
目标: (N, seq_len, features+6)

新增3个特征:
- rank_score: 归一化排名 [0, 1]
- uncertainty: 不确定性 [0, 1]
- predicted_return: 预测收益概率 [0, 1]
```

**核心模块**:
1. `_batch_predict_all_stocks()`: 批量预测所有股票
2. `_compute_composite_scores()`: 综合得分计算
3. `_build_state()`: 状态扩展（添加3个预测特征）
4. 预测缓存机制

**预期效果**:
- 年化收益 +10-20%
- 夏普比率 +15-30%
- 最大回撤 -10-20%

---

### 📊 Phase 3: 可视化接口（10天）

**7个核心接口**:
1. `get_ranking_snapshot()`: 股票排序快照
2. `get_decision_explanation()`: 决策解释
3. `get_prediction_tracking()`: 预测准确性追踪
4. `get_uncertainty_analysis()`: 不确定性分析
5. `get_return_attribution()`: 收益归因分析
6. `get_feature_importance()`: 特征重要性
7. `get_realtime_dashboard()`: 实时监控面板

**依赖**: Phase 2完成后实施

---

## 三、Phase 1 详细实施方案

### 问题分析

**当前状态**:
```python
# portfolio/networks.py Line 92-97
self.critic_head = nn.Sequential(
    nn.Linear(hidden_dim, hidden_dim // 2),
    nn.ReLU(),
    nn.Dropout(dropout),
    nn.Linear(hidden_dim // 2, 1)  # ❌ 单头输出
)
```

**问题**: 虽然定义了`PortfolioValueHead`类，但实际使用单头Critic，无法发挥MHV优势

### 修改清单

#### Step 1: 修改网络架构

**文件**: `backend/portfolio/networks.py`

**修改点1** - Line 91-97:
```python
# 删除单头critic
# self.critic_head = nn.Sequential(...)

# 替换为MHV
self.critic_value_head = PortfolioValueHead(hidden_dim, num_heads=5)
```

**修改点2** - Line 137-140:
```python
# 原: value = self.critic_head(portfolio_feature)
# 改为:
combined_value, head_values = self.critic_value_head(portfolio_feature)

# 返回值增加head_values
return weight_logits, combined_value, return_preds, head_values
```

#### Step 2: 修改训练器

**文件**: `backend/portfolio/train_portfolio.py`

**修改点1** - Line 275-277 (forward调用):
```python
# 原: weight_logits, state_values, _ = self.policy(states)
# 改为:
weight_logits, state_values, _, head_values = self.policy(states)
```

**修改点2** - Line 294-296 (value loss计算):
```python
if self.config.training.use_mhv:
    # MHV loss: 每个头独立计算TD误差
    mhv_loss = 0
    for i in range(5):
        head_value = head_values[:, i]
        head_target = self._get_head_target(i, episode_data)
        mhv_loss += nn.MSELoss()(head_value, head_target)

    value_loss = mhv_loss / 5
else:
    # 单头loss（兼容模式）
    value_loss = nn.MSELoss()(state_values.squeeze(), returns)
```

**新增辅助方法**:
```python
def _get_head_target(self, head_idx: int, episode_data: Dict) -> torch.Tensor:
    """
    获取MHV各头的目标值

    Head 0: Return (normalized_return + terminal_reward)
    Head 1: Risk (downside + drawdown)
    Head 2: Alpha (differential_return)
    Head 3: Efficiency (占位)
    Head 4: Cost (占位)
    """
    reward_vectors = episode_data['reward_vectors']  # (T, 5)
    return torch.FloatTensor(reward_vectors[:, head_idx]).to(self.device)
```

#### Step 3: 修改数据收集

**文件**: `backend/portfolio/train_portfolio.py`

**修改`collect_episode()`方法**:
```python
# 收集reward_vectors用于MHV训练
reward_vectors = []  # 新增

# 在step循环中:
info = env.step(action)
reward_vectors.append(info.get('reward_vector', np.zeros(5)))

# 返回时增加:
return {
    ...
    'reward_vectors': np.array(reward_vectors)  # 新增
}
```

### 单元测试

**文件**: `backend/tests/portfolio/test_networks.py`

```python
def test_mhv_output():
    """测试MHV输出维度"""
    from portfolio.networks import PortfolioActorCritic
    import torch

    config = SystemConfig()
    policy = PortfolioActorCritic(
        state_dim=33,
        max_stocks=10,
        hidden_dim=256,
        n_attention_heads=4,
        n_attention_layers=2
    )

    # 输入
    states = torch.randn(2, 5, 10, 33)  # (B, N, T, F)

    # Forward
    weight_logits, value, _, head_values = policy(states)

    # 验证维度
    assert weight_logits.shape == (2, 6)  # (B, N+1)
    assert value.shape == (2, 1)          # (B, 1)
    assert head_values.shape == (2, 5)    # (B, 5) ✅ MHV

    print("✅ MHV输出维度正确")

def test_mhv_value_head():
    """测试PortfolioValueHead单独运行"""
    from portfolio.networks import PortfolioValueHead
    import torch

    value_head = PortfolioValueHead(hidden_dim=256, num_heads=5)
    features = torch.randn(4, 256)  # (B, hidden_dim)

    combined, heads = value_head(features)

    assert combined.shape == (4, 1)  # (B, 1)
    assert heads.shape == (4, 5)     # (B, 5)

    print("✅ PortfolioValueHead工作正常")
```

### 验证标准

**Phase 1完成标准**:
- [ ] `test_mhv_output()` 测试通过
- [ ] `test_mhv_value_head()` 测试通过
- [ ] 训练100 episodes无报错
- [ ] TensorBoard可视化5个头的价值估计
- [ ] 训练方差相比单头降低 > 10%

---

## 四、Phase 2 详细方案

### 批量预测实现

**文件**: `backend/portfolio/env_portfolio.py`

```python
def _batch_predict_all_stocks(self) -> Dict[str, Dict]:
    """
    批量预测所有股票的收益+不确定性

    Returns:
        {
            'stock_code': {
                'predicted_return': 0.68,
                'uncertainty': 0.15,
                'rank_score': 0.92,
                'rank_position': 2
            }
        }
    """
    # 1. 初始化scorer（懒加载）
    if not hasattr(self, 'stock_scorer'):
        from portfolio.stock_scorer import PortfolioStockScorer
        model_path = self.portfolio_config.pretrained_model_path
        if model_path and os.path.exists(model_path):
            self.stock_scorer = PortfolioStockScorer(model_path)
        else:
            return {}  # 无预测模型时返回空

    # 2. 批量预测
    scores = self.stock_scorer.score_stocks(self.active_stocks)

    # 3. 计算排序
    sorted_scores = sorted(scores, key=lambda x: x['composite_score'], reverse=True)
    rank_map = {s['stock_code']: i for i, s in enumerate(sorted_scores)}

    # 4. 归一化rank_score [0, 1]
    results = {}
    for score in scores:
        code = score['stock_code']
        rank_pos = rank_map[code]
        rank_score = 1 - (rank_pos / len(self.active_stocks))

        results[code] = {
            'predicted_return': score['return_prob'],
            'uncertainty': score['uncertainty'],
            'rank_score': rank_score,
            'rank_position': rank_pos + 1
        }

    return results
```

### 状态扩展实现

```python
def _build_state(self) -> np.ndarray:
    """
    构建扩展状态

    原: (N, seq_len, features+3)
    新: (N, seq_len, features+6)
    """
    # 1. 批量预测（缓存）
    if not hasattr(self, '_cached_predictions') or self._prediction_step != self.episode_step:
        self._cached_predictions = self._batch_predict_all_stocks()
        self._prediction_step = self.episode_step

    # 2. 构建state
    states = []
    for code in self.active_stocks:
        # 基础state
        base_state = self.state_builder.build_single_stock_state(
            code,
            self.current_date_idx,
            self.current_seq_length,
            self.portfolio_state.positions.get(code, 0),
            self.portfolio_state.cash
        )  # (seq_len, features+3)

        # 获取预测特征
        pred_info = self._cached_predictions.get(code, {
            'rank_score': 0.5,
            'uncertainty': 0.5,
            'predicted_return': 0.5
        })

        # 扩展特征（广播到整个序列）
        extended_features = np.full(
            (self.current_seq_length, 3),
            [pred_info['rank_score'],
             pred_info['uncertainty'],
             pred_info['predicted_return']]
        )

        # 拼接
        extended_state = np.concatenate([base_state, extended_features], axis=-1)
        states.append(extended_state)

    return np.array(states)  # (N, seq_len, features+6)
```

---

## 五、执行时间表

| 阶段 | 任务 | 预计时间 | 负责人 | 状态 |
|------|------|---------|--------|------|
| **Phase 1** | MHV集成修复 | | | |
| | 修改网络架构 | 0.5天 | Claude | ✅ 已完成 |
| | 修改训练器 | 0.5天 | Claude | ✅ 已完成 |
| | 单元测试 | 0.5天 | Claude | ✅ 已完成 (5/5) |
| | 训练验证 | 0.5天 | Claude | ⏸️ 可选 (需实际训练) |
| **Phase 2** | 预测特征集成 | | | |
| | 批量预测实现 | 2天 | Claude | ✅ 已完成 |
| | 状态扩展 | 1天 | Claude | ✅ 已完成 |
| | 网络适配 | 1天 | Claude | ✅ 已完成 |
| | 测试验证 | 3天 | Claude | ✅ 已完成 (7/7) |
| **Phase 3** | 可视化接口 | 10天 | - | ⏸️ 待Phase 2完成 |

---

## 六、风险评估

| 风险 | 影响 | 概率 | 缓解措施 |
|------|------|------|----------|
| MHV训练不稳定 | 中 | 低 | 逐步启用，先单头验证后切换 |
| 预测特征过拟合 | 中 | 中 | Dropout on ranking features, 正则化 |
| 状态维度膨胀导致性能下降 | 低 | 低 | iTransformer处理+3特征仅增加10%计算量 |
| 批量预测性能瓶颈 | 低 | 低 | 缓存机制 + GPU批量推理 |

---

## 七、验证指标

### Phase 1: MHV集成
- [x] 5个价值头输出维度正确: `(B, 5)`
- [x] 网络前向传播正确
- [x] 反向传播梯度正常
- [x] 收集reward_vectors机制正常
- [x] _get_head_target()实现正确
- [x] MHV loss计算使用加权head targets
- [x] 所有单元测试通过 (5/5)
- [ ] 训练loss正常收敛（需实际训练验证）
- [ ] 各头价值估计专门化（TensorBoard验证）
- [ ] 训练方差降低 > 10%（需实际训练验证）

### Phase 2: 预测特征
- [x] 批量预测所有活跃股票
- [x] 状态扩展维度: `(N, seq_len, features+5)`
- [x] 预测缓存机制正常
- [x] Fallback机制（无模型时使用默认值0.5）
- [x] 综合得分计算公式正确
- [x] 预测特征在时序维度广播一致
- [x] 与训练器集成正常（forward pass成功）
- [x] 所有单元测试通过 (7/7)
- [ ] 训练收敛（100 episodes内）（需实际训练验证）
- [ ] 年化收益提升 > 10%（需实际训练验证）
- [ ] 夏普比率提升 > 15%（需实际训练验证）

### Phase 3: 可视化
- [ ] 7个接口返回格式正确
- [ ] WebSocket实时推送延迟 < 100ms
- [ ] 前端图表正常渲染

---

## 八、关键文件索引

### 需要修改的文件

| 优先级 | 文件路径 | 修改内容 | 阶段 |
|--------|---------|---------|------|
| **P0** | `portfolio/networks.py` | 替换单头为MHV | Phase 1 |
| **P0** | `portfolio/train_portfolio.py` | MHV loss计算 | Phase 1 |
| **P0** | `tests/portfolio/test_networks.py` | MHV测试 | Phase 1 |
| **P1** | `portfolio/env_portfolio.py` | 批量预测+状态扩展 | Phase 2 |
| **P1** | `portfolio/stock_scorer.py` | 优化批量预测 | Phase 2 |
| **P2** | `backend/portfolio/visualizer.py` | 新建可视化管理器 | Phase 3 |

---

## 九、参考文档

| 文档 | 路径 | 用途 |
|------|------|------|
| 原始设计方案 | `docs/feature/portfolio_env.md` | 完整架构设计 |
| 优化计划1 | `~/.claude/plans/twinkling-swimming-bonbon.md` | 奖励函数简化 |
| 优化计划2 | `~/.claude/plans/binary-sniffing-candy.md` | 预测特征集成 |
| 可视化设计 | `~/.claude/plans/portfolio-visualization-interfaces.md` | 7个接口设计 |

---

**计划状态**: 📝 已创建 | ✅ Phase 1+2 完成 | ⏸️ Phase 3待执行
**最后更新**: 2026-02-10
**执行者**: Claude Sonnet 4.5
