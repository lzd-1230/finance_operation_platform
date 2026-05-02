# Prompt Tuning 前端 UI 设计

## 设计目标

基于后端 WebSocket 推送的数据类型，设计实时状态展示 UI，包括：
- 回测进度
- 收益对比图
- Judge 评价
- 轮次对比

---

## 一、消息类型与 UI 组件映射

| 消息类型 | UI 组件 | 位置 |
|---------|---------|------|
| `init` | 初始化会话数据 | 进度面板头部 |
| `progress` | 实时进度条 + 详情 | 进度面板 |
| `round_complete` | 轮次完成卡片 | 轮次时间线 |
| `round_detail` | 轮次详细数据 | 轮次时间线展开内容 |
| `judging` | Judge 分析中提示 | 轮次卡片状态 |
| `judge_result` | Judge 分析结果 | 轮次卡片展开内容 |
| `completed` | 完成总结 | 结果面板 |
| `error` | 错误提示 | 全局 Toast |

---

## 二、UI 布局设计

### 2.1 整体布局

```
┌─────────────────────────────────────────────────────────────────────┐
│  Prompt Tuning 页面布局                                              │
├─────────────────────────────────────────────────────────────────────┤
│  ┌─────────────────────────────────────────────────────────────────┐│
│  │ [Header] 页面标题 + 副标题                                       ││
│  └─────────────────────────────────────────────────────────────────┘│
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────────┐│
│  │ [快速测试面板] Quick Test Panel                                  ││
│  │  回测Profile选择 | Judge Profile选择 | 启动按钮                  ││
│  └─────────────────────────────────────────────────────────────────┘│
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────────┐│
│  │ [配置面板] Config Panel                                          ││
│  │  测试用例表格 | Profile选择 | Judge配置 | 调优参数 | 开始按钮      ││
│  └─────────────────────────────────────────────────────────────────┘│
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────────┐│
│  │ [进度面板] Progress Panel (运行时显示)                            ││
│  │  ┌─────────────────────────────────────────────────────────────┐│
│  │  │ 总进度条 + 详情 + 百分比                                      ││
│  │  └─────────────────────────────────────────────────────────────┘│
│  │  ┌─────────────────────────────────────────────────────────────┐│
│  │  │ [轮次时间线] Round Timeline                                  ││
│  │  │  ┌─────────────────────────────────────────────────────────┐│
│  │  │  │ Round 1 [回测中] → [完成] → [Judge分析中] → [Judge完成]   ││
│  │  │  │   ├─ 平均评分、超额收益、绝对收益、最大回撤               ││
│  │  │  │   ├─ 回测结果表格                                         ││
│  │  │  │   ├─ Judge 分析文本                                      ││
│  │  │  │   └─ 优化后的 Prompt                                     ││
│  │  │  └─────────────────────────────────────────────────────────┘│
│  │  │  ┌─────────────────────────────────────────────────────────┐│
│  │  │  │ Round 2 [回测中] → [完成] → [Judge分析中] → [Judge完成]   ││
│  │  │  │   └─ ...                                                ││
│  │  │  └─────────────────────────────────────────────────────────┘│
│  │  └─────────────────────────────────────────────────────────────┘│
│  └─────────────────────────────────────────────────────────────────┘│
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────────┐│
│  │ [结果面板] Results Panel (完成后显示)                             ││
│  │  ┌───────────────────────┬─────────────────────────────────────┐│
│  │  │ [评分趋势图] ECharts   │ [轮次对比表] Table                   ││
│  │  │  - 综合评分曲线        │  - 各轮次评分对比                    ││
│  │  │  - 超额收益曲线        │  - 最佳轮次高亮                     ││
│  │  │  - 绝对收益曲线        │                                     ││
│  │  └───────────────────────┴─────────────────────────────────────┘│
│  │  ┌─────────────────────────────────────────────────────────────┐│
│  │  │ [最佳 Prompt] Best Prompt Display                            ││
│  │  │  最佳轮次: 第 X 轮 | 最佳评分: X.XXXX                          ││
│  │  │  [复制到剪贴板] [应用到 Profile]                               ││
│  │  │  ┌─────────────────────────────────────────────────────────┐│
│  │  │  │ System Prompt 文本框 (只读)                               ││
│  │  │  └─────────────────────────────────────────────────────────┘│
│  │  └─────────────────────────────────────────────────────────────┘│
│  └─────────────────────────────────────────────────────────────────┘│
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────────┐│
│  │ [历史会话] History Sessions                                       ││
│  │  会话列表表格 (会话ID | 状态 | 当前轮次 | 最佳评分 | 进度% | 操作) ││
│  └─────────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────────┘
```

### 2.2 轮次卡片详细设计

```
┌─────────────────────────────────────────────────────────────────────┐
│  [Timeline] 第 1 轮                                    [完成] success │
│  ┌─────────────────────────────────────────────────────────────────┐│
│  │ 状态指示器: ●●●●○○○○○○ (回测完成 → Judge分析 → 优化完成)           ││
│  └─────────────────────────────────────────────────────────────────┘│
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────────┐│
│  │ 📊 本轮统计数据                                                  ││
│  │  平均评分: 0.5234 | 超额收益: 2.34% | 绝对收益: 5.67% | 回撤: -3.21% ││
│  └─────────────────────────────────────────────────────────────────┘│
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────────┐│
│  │ 📈 回测结果 (点击展开/折叠)                                       ││
│  │  ┌─────────────────────────────────────────────────────────────┐│
│  │  │ 股票  │ 标签    │ 状态  │ 收益%  │ 超额%  │ 评分    │         ││
│  │  ├─────────────────────────────────────────────────────────────┤│
│  │  │ 600019│ 宝钢    │ 完成  │ +5.67 │ +2.34 │ 0.5234  │         ││
│  │  │ 601919│ 中远海控│ 完成  │ +3.21 │ +1.12 │ 0.3421  │         ││
│  │  └─────────────────────────────────────────────────────────────┘│
│  └─────────────────────────────────────────────────────────────────┘│
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────────┐│
│  │ 🤖 Judge LLM 分析                                                ││
│  │  ┌─────────────────────────────────────────────────────────────┐│
│  │  │ 状态: [分析中...] / [完成]                                    ││
│  │  │ ┌─────────────────────────────────────────────────────────┐ ││
│  │  │ │ 分析内容:                                                 │ ││
│  │  │ │ 本轮策略在震荡市中表现较好...                              │ ││
│  │  │ │ 建议: 加强趋势识别规则...                                  │ ││
│  │  │ └─────────────────────────────────────────────────────────┘ ││
│  │  │ 评分变化: +0.0234                                             ││
│  │  │ 新 Prompt 长度: 1234 字符                                    ││
│  │  └─────────────────────────────────────────────────────────────┘│
│  └─────────────────────────────────────────────────────────────────┘│
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────────┐│
│  │ ✨ 优化后的 Prompt (点击展开/折叠)                                 ││
│  │  ┌─────────────────────────────────────────────────────────────┐│
│  │  │ [Prompt 预览 - 前500字]                                      ││
│  │  │ 你是一位专精金融交易的系统...                                 ││
│  │  │ [查看完整 Prompt] 按钮                                        ││
│  │  └─────────────────────────────────────────────────────────────┘│
│  └─────────────────────────────────────────────────────────────────┘│
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────────┐│
│  │ 📊 与上一轮对比                                                  ││
│  │  上一轮评分: 0.5000 → 本轮评分: 0.5234 (↑ +0.0234)                ││
│  └─────────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────────┘
```

---

## 三、状态指示器设计

### 3.1 轮次状态指示

| 状态 | 图标 | 颜色 | 进度 |
|------|------|------|------|
| `pending` | ⏱️ | gray | 0% |
| `running_backtests` | 🔄 | blue | 25% |
| `completed` (回测完成) | ✅ | green | 50% |
| `judging` | 🤖 | orange | 75% |
| `completed` (Judge完成) | ✨ | purple | 100% |
| `failed` | ❌ | red | - |

### 3.2 进度指示器样式

```
●●●●○○○○○○  (50% - 回测完成)
●●●●●●●●○○  (80% - Judge 分析中)
●●●●●●●●●●  (100% - 完成)
```

---

## 四、WebSocket 数据处理

### 4.1 数据流向

```
[后端] progress 消息
   ↓
[前端] onProgress 回调
   ↓
[更新] currentSession.progress_detail
   ↓
[更新] currentSession.overall_progress_percent
   ↓
[渲染] 进度条 + 详情文本
```

### 4.2 回调处理函数

```javascript
// progress → 进度面板
onProgress: (data) => {
  currentSession.value.progress_detail = data.detail
  currentSession.value.overall_progress_percent = data.percent
  currentSession.value.current_round = data.round
}

// round_complete → 轮次卡片
onRoundComplete: (data) => {
  const round = currentSession.value.rounds[data.round]
  round.avg_composite_score = data.avg_score
  round.avg_excess_return = data.avg_excess_return
  round.avg_absolute_return = data.avg_absolute_return
  round.avg_max_drawdown = data.avg_max_drawdown
  round.backtest_results = data.results
  round.status = 'completed'
  updateScoreChart()
}

// judging → Judge 分析中提示
onJudging: (data) => {
  const round = currentSession.value.rounds[data.round]
  round.status = 'judging'
  round.judge_analysis = '分析中...'
}

// judge_result → Judge 分析结果
onJudgeResult: (data) => {
  const round = currentSession.value.rounds[data.round]
  round.judge_analysis = data.analysis
  round.score_improvement = data.score_improvement
  round.new_prompt_length = data.new_prompt_length
}
```

---

## 五、新增/改进组件

### 5.1 轮次状态进度条组件

```vue
<el-steps :active="currentStep" finish-status="success" align-center>
  <el-step title="回测中" icon="Loading" />
  <el-step title="回测完成" icon="CircleCheck" />
  <el-step title="Judge分析" icon="ChatLineRound" />
  <el-step title="优化完成" icon="Star" />
</el-steps>
```

### 5.2 Judge 分析卡片

```vue
<el-card shadow="hover" class="judge-card">
  <template #header>
    <div class="judge-header">
      <span>🤖 Judge LLM 分析</span>
      <el-tag v-if="round.status === 'judging'" type="warning">
        <el-icon class="is-loading"><Loading /></el-icon> 分析中...
      </el-tag>
      <el-tag v-else-if="round.judge_analysis" type="success">完成</el-tag>
    </div>
  </template>
  <div class="judge-content">
    <div v-if="round.status === 'judging'" class="judge-loading">
      <el-skeleton :rows="3" animated />
    </div>
    <div v-else-if="round.judge_analysis" class="judge-result">
      <el-input
        type="textarea"
        :model-value="round.judge_analysis"
        :rows="4"
        readonly
      />
      <div class="judge-stats">
        <span>评分变化:
          <span :class="round.score_improvement > 0 ? 'positive' : 'negative'">
            {{ round.score_improvement > 0 ? '+' : ''}}{{ round.score_improvement }}
          </span>
        </span>
        <span>新 Prompt 长度: {{ round.new_prompt_length }} 字符</span>
      </div>
    </div>
  </div>
</el-card>
```

### 5.3 轮次对比统计

```vue
<div class="round-comparison" v-if="idx > 0">
  <h4>📊 与上一轮对比</h4>
  <el-row :gutter="16">
    <el-col :span="6">
      <el-statistic title="评分变化" :value="scoreDelta">
        <template #suffix>
          <span :class="scoreDelta > 0 ? 'positive' : 'negative'">
            {{ scoreDelta > 0 ? '↑' : '↓' }}
          </span>
        </template>
      </el-statistic>
    </el-col>
    <el-col :span="6">
      <el-statistic title="超额收益" :value="round.avg_excess_return + '%'" />
    </el-col>
    <el-col :span="6">
      <el-statistic title="绝对收益" :value="round.avg_absolute_return + '%'" />
    </el-col>
    <el-col :span="6">
      <el-statistic title="最大回撤" :value="round.avg_max_drawdown + '%'">
        <template #suffix>
          <span class="negative">{{ round.avg_max_drawdown }}</span>
        </template>
      </el-statistic>
    </el-col>
  </el-row>
</div>
```

---

## 六、样式增强

### 6.1 状态颜色

```scss
// 正向收益
.positive {
  color: #67C23A;
  background-color: #f0f9eb;
}

// 负向收益
.negative {
  color: #F56C6C;
  background-color: #fef0f0;
}

// 最佳轮次
.best-row {
  background-color: #ecf5ff;
  border-left: 4px solid #409EFF;
}

.best-score {
  color: #67C23A;
  font-weight: bold;
  font-size: 16px;
}
```

### 6.2 Judge 卡片样式

```scss
.judge-card {
  border-radius: 8px;
  margin-bottom: 16px;

  .judge-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
  }

  .judge-stats {
    display: flex;
    gap: 16px;
    margin-top: 12px;
    padding-top: 12px;
    border-top: 1px solid #ebeef5;
    font-size: 13px;
    color: #606266;
  }

  .judge-loading {
    padding: 16px 0;
  }

  .judge-result {
    textarea {
      font-family: 'Monaco', 'Consolas', monospace;
      font-size: 13px;
      line-height: 1.6;
    }
  }
}
```

---

## 七、实现优先级

| 优先级 | 组件 | 描述 |
|--------|------|------|
| P0 | 轮次状态进度条 | 展示回测→Judge→优化的进度 |
| P0 | Judge 分析卡片 | 显示 Judge 分析结果 |
| P1 | 轮次对比统计 | 显示与上一轮的对比数据 |
| P1 | 状态指示器增强 | 更清晰的状态图标和颜色 |
| P2 | 动画效果 | 进度更新时的平滑过渡 |

---

## 八、设计文件变更清单

```
frontend/src/views/PromptTuning.vue
  ├── 新增: RoundStatusProgress 组件
  ├── 新增: JudgeAnalysisCard 组件
  ├── 新增: RoundComparisonStats 组件
  ├── 修改: onJudging 回调处理
  ├── 修改: onJudgeResult 回调处理
  └── 新增: 样式规则

frontend/src/components/tuning/ (新建目录)
  ├── RoundStatusProgress.vue
  ├── JudgeAnalysisCard.vue
  └── RoundComparisonStats.vue
```

---

## 九、设计验证清单

- [ ] 进度面板能正确显示 `progress` 消息
- [ ] 轮次卡片能正确显示 `round_complete` 消息
- [ ] Judge 分析区域能正确显示 `judging` 消息
- [ ] Judge 分析区域能正确显示 `judge_result` 消息
- [ ] 轮次对比统计能正确计算并显示
- [ ] 最佳轮次能正确高亮
- [ ] 完成状态能正确触发结果面板显示
- [ ] 错误消息能正确显示为 Toast 提示

---

创建时间: 2026-02-11
设计者: Backend-Data-Analyst
