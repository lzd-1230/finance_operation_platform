# Prompt Tuning 实时状态展示 UI 设计

## 设计目标

让用户实时看到调优进度和中间结果，提供流畅的用户体验。

---

## 一、回测进度面板

### 1.1 布局设计

```
┌─────────────────────────────────────────────────────────────────────────┐
│  📊 调优进度                                              [停止调优] 按钮 │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐│
│  │ 总体进度: ████████████░░░░░░░░░░░░░░░░ 45% (第 2/5 轮)              ││
│  │ 当前状态: 正在回测第 1/2 个用例...                                  ││
│  │ 预计剩余: 约 8 分钟                                                ││
│  └─────────────────────────────────────────────────────────────────────┘│
│                                                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐│
│  │ 📋 当前轮次详情                                                       ││
│  ├─────────────────────────────────────────────────────────────────────┤│
│  │                                                                       ││
│  │  第 2 轮                                                            ││
│  │  ┌───────────────────────────────────────────────────────────────┐ ││
│  │  │ 回测进度                                                       │ ││
│  │  │ ┌─────────────────────────────────────────────────────────┐   │ ││
│  │  │ │ 用例 1: 600019 宝钢股份 [████████████████████] 100% ✅    │   │ ││
│  │  │ │ 收益: +5.67% | 超额: +2.34% | 评分: 0.5234               │   │ ││
│  │  │ └─────────────────────────────────────────────────────────┘   │ ││
│  │  │                                                                 │ ││
│  │  │ ┌─────────────────────────────────────────────────────────┐   │ ││
│  │  │ │ 用例 2: 601919 中远海控 [████████████░░░░░░] 60% 🔄      │   │ ││
│  │  │ │ 当前日期: 2023-03-15 | 资产: ¥105,230                    │   │ ││
│  │  │ └─────────────────────────────────────────────────────────┘   │ ││
│  │  └───────────────────────────────────────────────────────────────┘ ││
│  │                                                                     ││
│  │  ┌─────────────────────────────────────────────────────────────┐   ││
│  │  │ 🤖 Judge 分析状态                                            │   ││
│  │  │ ⏸️ 等待回测完成后开始...                                      │   ││
│  │  └─────────────────────────────────────────────────────────────┘   ││
│  └─────────────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────────────┘
```

### 1.2 组件设计

```vue
<!-- ProgressPanel.vue -->
<template>
  <el-card class="progress-panel" shadow="hover">
    <template #header>
      <div class="panel-header">
        <div class="header-left">
          <el-icon class="status-icon" :class="statusClass">
            <component :is="statusIcon" />
          </el-icon>
          <span class="panel-title">📊 调优进度</span>
          <el-tag :type="statusType" size="small">{{ statusText }}</el-tag>
        </div>
        <el-button
          v-if="isRunning"
          type="danger"
          size="small"
          @click="$emit('stop')"
        >
          停止调优
        </el-button>
      </div>
    </template>

    <!-- 总体进度 -->
    <div class="overall-progress">
      <div class="progress-header">
        <span class="progress-label">总体进度</span>
        <span class="progress-value">{{ progress.percent.toFixed(1) }}%</span>
      </div>
      <el-progress
        :percentage="progress.percent"
        :stroke-width="20"
        :format="() => `第 ${progress.round}/${progress.totalRounds} 轮`"
        :color="progressColor"
      />
      <div class="progress-detail">
        <span>{{ progress.detail }}</span>
        <span v-if="estimatedTime" class="estimated-time">
          预计剩余: {{ estimatedTime }}
        </span>
      </div>
    </div>

    <!-- 当前轮次详情 -->
    <div class="current-round">
      <h4>📋 当前轮次详情</h4>

      <!-- 用例进度列表 -->
      <div class="case-progress-list">
        <div
          v-for="(case, idx) in currentRound.cases"
          :key="idx"
          class="case-progress-item"
          :class="{ active: idx === currentRound.currentCaseIndex }"
        >
          <div class="case-header">
            <span class="case-name">用例 {{ idx + 1 }}: {{ case.stockCode }} {{ case.label }}</span>
            <el-tag :type="getStatusType(case.status)" size="small">
              {{ getStatusText(case.status) }}
            </el-tag>
          </div>

          <!-- 进度条 -->
          <div class="case-progress-bar">
            <el-progress
              :percentage="case.percent"
              :stroke-width="16"
              :show-text="false"
              :status="getProgressStatus(case.status)"
            />
            <span class="case-percent">{{ case.percent }}%</span>
          </div>

          <!-- 已完成的用例显示结果 -->
          <div v-if="case.status === 'completed'" class="case-result">
            <span class="result-item">
              收益: <span :class="{ positive: case.totalReturn > 0, negative: case.totalReturn < 0 }">
                {{ case.totalReturn?.toFixed(2) }}%
              </span>
            </span>
            <span class="result-item">超额: {{ case.excessReturn?.toFixed(2) }}%</span>
            <span class="result-item">评分: {{ case.compositeScore?.toFixed(4) }}</span>
          </div>

          <!-- 进行中的用例显示实时状态 -->
          <div v-else-if="case.status === 'running'" class="case-running">
            <span>当前日期: {{ case.currentDate }}</span>
            <span>资产: ¥{{ case.currentAsset?.toLocaleString() }}</span>
          </div>
        </div>
      </div>

      <!-- Judge 分析状态 -->
      <div class="judge-status">
        <h5>🤖 Judge 分析状态</h5>
        <div v-if="judgeStatus === 'waiting'" class="judge-waiting">
          <el-icon><Clock /></el-icon>
          <span>等待回测完成后开始...</span>
        </div>
        <div v-else-if="judgeStatus === 'running'" class="judge-running">
          <el-icon class="is-loading"><Loading /></el-icon>
          <span>正在分析本轮结果...</span>
          <el-skeleton :rows="2" animated />
        </div>
        <div v-else-if="judgeStatus === 'completed'" class="judge-completed">
          <el-icon><CircleCheck /></el-icon>
          <span>分析完成</span>
          <div class="judge-summary">
            <span>评分变化:
              <span :class="{ positive: judgeImprovement > 0, negative: judgeImprovement < 0 }">
                {{ judgeImprovement > 0 ? '+' : '' }}{{ judgeImprovement }}
              </span>
            </span>
            <span>新 Prompt 长度: {{ judgePromptLength }} 字符</span>
          </div>
        </div>
      </div>
    </div>
  </el-card>
</template>

<script setup>
import { computed } from 'vue'

const props = defineProps({
  progress: {
    type: Object,
    required: true
  },
  currentRound: {
    type: Object,
    required: true
  },
  judgeStatus: {
    type: String,
    default: 'waiting'
  },
  judgeImprovement: Number,
  judgePromptLength: Number,
  isRunning: Boolean
})

const emit = defineEmits(['stop'])

const statusIcon = computed(() => {
  if (!props.isRunning) return 'CircleCheck'
  if (props.judgeStatus === 'running') return 'ChatLineRound'
  return 'Loading'
})

const statusClass = computed(() => {
  if (!props.isRunning) return 'completed'
  if (props.judgeStatus === 'running') return 'judging'
  return 'running'
})

const statusType = computed(() => {
  if (!props.isRunning) return 'success'
  return 'primary'
})

const statusText = computed(() => {
  if (!props.isRunning) return '已完成'
  if (props.judgeStatus === 'running') return 'Judge 分析中'
  return '运行中'
})

const progressColor = computed(() => {
  const p = props.progress.percent
  if (p < 30) return '#F56C6C'
  if (p < 70) return '#E6A23C'
  return '#67C23A'
})

const estimatedTime = computed(() => {
  // 根据当前进度估算剩余时间
  const total = props.progress.totalRounds * props.progress.totalCases
  const completed = props.progress.round * props.progress.totalCases + props.progress.caseIndex
  const remaining = total - completed
  const avgTimePerCase = 300 // 假设每个用例 5 分钟
  const minutes = Math.ceil(remaining * avgTimePerCase / 60)
  if (minutes < 60) return `约 ${minutes} 分钟`
  const hours = Math.floor(minutes / 60)
  const mins = minutes % 60
  return `约 ${hours} 小时 ${mins} 分钟`
})

function getStatusType(status) {
  const map = { pending: 'info', running: 'warning', completed: 'success', failed: 'danger' }
  return map[status] || 'info'
}

function getStatusText(status) {
  const map = { pending: '等待中', running: '运行中', completed: '完成', failed: '失败' }
  return map[status] || status
}

function getProgressStatus(status) {
  if (status === 'completed') return 'success'
  if (status === 'failed') return 'exception'
  return undefined
}
</script>

<style scoped lang="scss">
.progress-panel {
  .panel-header {
    display: flex;
    justify-content: space-between;
    align-items: center;

    .header-left {
      display: flex;
      align-items: center;
      gap: 12px;

      .status-icon {
        font-size: 24px;

        &.running { color: #409EFF; animation: spin 1s linear infinite; }
        &.judging { color: #E6A23C; }
        &.completed { color: #67C23A; }
      }
    }
  }

  .overall-progress {
    margin-bottom: 24px;

    .progress-header {
      display: flex;
      justify-content: space-between;
      margin-bottom: 8px;
      font-weight: 500;
    }

    .progress-detail {
      display: flex;
      justify-content: space-between;
      margin-top: 8px;
      font-size: 13px;
      color: #606266;

      .estimated-time {
        color: #909399;
      }
    }
  }

  .current-round {
    h4, h5 {
      margin: 0 0 12px;
      font-size: 14px;
      font-weight: 500;
    }

    .case-progress-list {
      display: flex;
      flex-direction: column;
      gap: 12px;
      margin-bottom: 20px;
    }

    .case-progress-item {
      padding: 12px;
      border: 1px solid #ebeef5;
      border-radius: 8px;
      background-color: #fafafa;

      &.active {
        border-color: #409EFF;
        background-color: #ecf5ff;
      }

      .case-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
      }

      .case-progress-bar {
        display: flex;
        align-items: center;
        gap: 12px;

        .el-progress { flex: 1; }
        .case-percent {
          min-width: 50px;
          text-align: right;
          font-weight: 500;
          color: #409EFF;
        }
      }

      .case-result {
        display: flex;
        gap: 16px;
        margin-top: 8px;
        font-size: 13px;
        color: #606266;

        .result-item { display: flex; align-items: center; gap: 4px; }
      }

      .case-running {
        display: flex;
        gap: 16px;
        margin-top: 8px;
        font-size: 13px;
        color: #409EFF;
      }
    }

    .judge-status {
      padding: 16px;
      background-color: #f4f4f5;
      border-radius: 8px;

      h5 { margin-bottom: 12px; }

      .judge-waiting, .judge-running, .judge-completed {
        display: flex;
        align-items: center;
        gap: 8px;
      }

      .judge-running {
        flex-direction: column;
        align-items: flex-start;
        .el-skeleton { width: 100%; margin-top: 8px; }
      }

      .judge-completed {
        flex-direction: column;
        align-items: flex-start;

        .judge-summary {
          display: flex;
          gap: 16px;
          margin-top: 8px;
          font-size: 13px;
          color: #606266;
        }
      }
    }
  }
}

@keyframes spin {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}

.positive { color: #67C23A; }
.negative { color: #F56C6C; }
</style>
```

---

## 二、轮次详情卡片

### 2.1 布局设计

```
┌─────────────────────────────────────────────────────────────────────────┐
│  第 1 轮                                                  [完成] ✅ 最佳 │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐│
│  │ 📊 本轮统计                                                          ││
│  │ 平均评分: 0.5234 | 超额收益: +2.34% | 绝对收益: +5.67% | 回撤: -3.21% ││
│  └─────────────────────────────────────────────────────────────────────┘│
│                                                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐│
│  │ 📈 回测结果                                    [展开] ▼               ││
│  └─────────────────────────────────────────────────────────────────────┘│
│                                                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐│
│  │ 🤖 Judge LLM 分析                               [展开] ▼               ││
│  │ ┌─────────────────────────────────────────────────────────────────┐││
│  │ │ 分析内容: 本轮策略在震荡市中表现较好，但在突破行情中反应不足...  │││
│  │ │ 建议: 加强趋势识别规则，提高对突破信号的敏感度...                │││
│  │ │                                                                 │││
│  │ │ 评分变化: +0.0234 ↑ | 新 Prompt 长度: 1234 字符                  │││
│  │ └─────────────────────────────────────────────────────────────────┘││
│  └─────────────────────────────────────────────────────────────────────┘│
│                                                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐│
│  │ ✨ 优化后的 Prompt                                [展开] ▼               ││
│  │ 你是一位专精金融交易的量化交易专家... [查看完整]                       ││
│  └─────────────────────────────────────────────────────────────────────┘│
│                                                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐│
│  │ 📊 与上一轮对比                                                     ││
│  │ 上一轮评分: 0.5000 → 本轮评分: 0.5234 (↑ +0.0234)                     ││
│  └─────────────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────────────┘
```

### 2.2 组件设计

```vue
<!-- RoundCard.vue -->
<template>
  <el-card
    class="round-card"
    :class="{ best: round.isBest }"
    shadow="hover"
  >
    <template #header>
      <div class="card-header">
        <div class="header-left">
          <span class="round-title">第 {{ round.roundNumber + 1 }} 轮</span>
          <el-tag v-if="round.isBest" type="success" size="small" effect="dark">
            🏆 最佳
          </el-tag>
          <el-tag :type="roundStatusType" size="small">
            {{ roundStatusText }}
          </el-tag>
        </div>
        <el-icon class="collapse-icon" @click="toggleExpand">
          <component :is="isExpanded ? 'ArrowUp' : 'ArrowDown'" />
        </el-icon>
      </div>
    </template>

    <div v-if="isExpanded" class="card-content">
      <!-- 统计数据 -->
      <div class="stats-section">
        <h4>📊 本轮统计</h4>
        <div class="stats-grid">
          <div class="stat-item">
            <span class="stat-label">平均评分</span>
            <span class="stat-value primary">{{ round.avgScore?.toFixed(4) }}</span>
          </div>
          <div class="stat-item">
            <span class="stat-label">超额收益</span>
            <span class="stat-value" :class="round.avgExcess >= 0 ? 'positive' : 'negative'">
              {{ round.avgExcess >= 0 ? '+' : '' }}{{ round.avgExcess?.toFixed(2) }}%
            </span>
          </div>
          <div class="stat-item">
            <span class="stat-label">绝对收益</span>
            <span class="stat-value" :class="round.avgAbsolute >= 0 ? 'positive' : 'negative'">
              {{ round.avgAbsolute >= 0 ? '+' : '' }}{{ round.avgAbsolute?.toFixed(2) }}%
            </span>
          </div>
          <div class="stat-item">
            <span class="stat-label">最大回撤</span>
            <span class="stat-value negative">{{ round.avgDrawdown?.toFixed(2) }}%</span>
          </div>
        </div>
      </div>

      <!-- 回测结果 -->
      <div class="backtest-section">
        <div class="section-header" @click="toggleSection('backtest')">
          <h4>📈 回测结果</h4>
          <el-icon>
            <component :is="sections.backtest ? 'ArrowUp' : 'ArrowDown'" />
          </el-icon>
        </div>
        <el-collapse-transition>
          <div v-show="sections.backtest" class="section-content">
            <el-table :data="round.backtestResults" size="small" border>
              <el-table-column prop="stockCode" label="股票" width="100" />
              <el-table-column prop="label" label="标签" width="100" />
              <el-table-column label="状态" width="80">
                <template #default="{ row }">
                  <el-tag :type="row.status === 'completed' ? 'success' : 'danger'" size="small">
                    {{ row.status === 'completed' ? '完成' : '失败' }}
                  </el-tag>
                </template>
              </el-table-column>
              <el-table-column label="收益%" width="90">
                <template #default="{ row }">
                  <span :class="{ positive: row.totalReturn > 0, negative: row.totalReturn < 0 }">
                    {{ row.status === 'completed' ? (row.totalReturn >= 0 ? '+' : '') + row.totalReturn?.toFixed(2) : '-' }}
                  </span>
                </template>
              </el-table-column>
              <el-table-column label="超额%" width="90">
                <template #default="{ row }">
                  <span :class="{ positive: row.excessReturn > 0, negative: row.excessReturn < 0 }">
                    {{ row.status === 'completed' ? (row.excessReturn >= 0 ? '+' : '') + row.excessReturn?.toFixed(2) : '-' }}
                  </span>
                </template>
              </el-table-column>
              <el-table-column label="评分" width="90">
                <template #default="{ row }">
                  {{ row.status === 'completed' ? row.compositeScore?.toFixed(4) : '-' }}
                </template>
              </el-table-column>
            </el-table>
          </div>
        </el-collapse-transition>
      </div>

      <!-- Judge 分析 -->
      <div class="judge-section">
        <div class="section-header" @click="toggleSection('judge')">
          <h4>🤖 Judge LLM 分析</h4>
          <el-icon>
            <component :is="sections.judge ? 'ArrowUp' : 'ArrowDown'" />
          </el-icon>
        </div>
        <el-collapse-transition>
          <div v-show="sections.judge" class="section-content">
            <div v-if="round.judgeStatus === 'running'" class="judge-loading">
              <el-icon class="is-loading"><Loading /></el-icon>
              <span>正在分析中...</span>
              <el-skeleton :rows="3" animated />
            </div>
            <div v-else-if="round.judgeAnalysis" class="judge-result">
              <el-input
                type="textarea"
                :model-value="round.judgeAnalysis"
                :rows="4"
                readonly
                class="judge-textarea"
              />
              <div class="judge-stats">
                <span>评分变化:
                  <span :class="{ positive: round.scoreImprovement > 0, negative: round.scoreImprovement < 0 }">
                    {{ round.scoreImprovement > 0 ? '↑ +' : '↓ ' }}{{ Math.abs(round.scoreImprovement)?.toFixed(4) }}
                  </span>
                </span>
                <span>新 Prompt 长度: {{ round.newPromptLength }} 字符</span>
              </div>
            </div>
            <div v-else class="judge-waiting">
              <el-icon><Clock /></el-icon>
              <span>等待回测完成后开始分析...</span>
            </div>
          </div>
        </el-collapse-transition>
      </div>

      <!-- 优化后的 Prompt -->
      <div v-if="round.newPrompt" class="prompt-section">
        <div class="section-header" @click="toggleSection('prompt')">
          <h4>✨ 优化后的 Prompt</h4>
          <el-icon>
            <component :is="sections.prompt ? 'ArrowUp' : 'ArrowDown'" />
          </el-icon>
        </div>
        <el-collapse-transition>
          <div v-show="sections.prompt" class="section-content">
            <div class="prompt-preview">
              <el-input
                type="textarea"
                :model-value="round.newPrompt"
                :rows="6"
                readonly
                class="prompt-textarea"
              />
            </div>
          </div>
        </el-collapse-transition>
      </div>

      <!-- 与上一轮对比 -->
      <div v-if="round.roundNumber > 0" class="comparison-section">
        <h4>📊 与上一轮对比</h4>
        <div class="comparison-stats">
          <span>上一轮评分: {{ round.prevRoundScore?.toFixed(4) }}</span>
          <span>→</span>
          <span>本轮评分: {{ round.avgScore?.toFixed(4) }}</span>
          <span :class="{ positive: round.scoreDelta > 0, negative: round.scoreDelta < 0 }">
            ({{ round.scoreDelta > 0 ? '↑ +' : '↓ ' }}{{ Math.abs(round.scoreDelta)?.toFixed(4) }})
          </span>
        </div>
      </div>
    </div>
  </el-card>
</template>

<script setup>
import { ref, computed } from 'vue'

const props = defineProps({
  round: {
    type: Object,
    required: true
  }
})

const isExpanded = ref(true)
const sections = ref({
  backtest: true,
  judge: true,
  prompt: false
})

const roundStatusType = computed(() => {
  const status = props.round.status
  const map = {
    pending: 'info',
    running_backtests: 'primary',
    judging: 'warning',
    completed: 'success',
    failed: 'danger'
  }
  return map[status] || 'info'
})

const roundStatusText = computed(() => {
  const status = props.round.status
  const map = {
    pending: '等待',
    running_backtests: '回测中',
    judging: '分析中',
    completed: '完成',
    failed: '失败'
  }
  return map[status] || status
})

function toggleExpand() {
  isExpanded.value = !isExpanded.value
}

function toggleSection(key) {
  sections.value[key] = !sections.value[key]
}
</script>

<style scoped lang="scss">
.round-card {
  margin-bottom: 16px;
  border-radius: 12px;
  transition: all 0.3s;

  &.best {
    border: 2px solid #67C23A;
    background: linear-gradient(135deg, #f0f9eb 0%, #ffffff 100%);
  }

  .card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;

    .header-left {
      display: flex;
      align-items: center;
      gap: 12px;

      .round-title {
        font-size: 16px;
        font-weight: 600;
        color: #303133;
      }
    }

    .collapse-icon {
      cursor: pointer;
      transition: transform 0.3s;
      &:hover { color: #409EFF; }
    }
  }

  .card-content {
    > * { margin-bottom: 20px; }
  }

  .stats-section {
    h4 { margin: 0 0 12px; font-size: 14px; font-weight: 500; }

    .stats-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 16px;

      .stat-item {
        display: flex;
        flex-direction: column;
        align-items: center;
        padding: 12px;
        background-color: #fafafa;
        border-radius: 8px;

        .stat-label { font-size: 12px; color: #909399; margin-bottom: 4px; }
        .stat-value { font-size: 16px; font-weight: 600; }

        &.primary .stat-value { color: #409EFF; }
      }
    }
  }

  .backtest-section, .judge-section, .prompt-section {
    .section-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      cursor: pointer;
      user-select: none;

      h4 { margin: 0; font-size: 14px; font-weight: 500; }

      &:hover h4 { color: #409EFF; }
    }

    .section-content {
      margin-top: 12px;
    }
  }

  .judge-section {
    .judge-loading, .judge-waiting {
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 12px;
      padding: 20px;
      color: #909399;

      .el-skeleton { width: 100%; }
    }

    .judge-textarea {
      :deep(textarea) {
        font-family: 'Monaco', 'Consolas', monospace;
        font-size: 13px;
        line-height: 1.6;
      }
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
  }

  .prompt-section {
    .prompt-preview {
      .prompt-textarea {
        :deep(textarea) {
          font-family: 'Monaco', 'Consolas', monospace;
          font-size: 12px;
          line-height: 1.5;
        }
      }
    }
  }

  .comparison-section {
    h4 { margin: 0 0 12px; font-size: 14px; font-weight: 500; }

    .comparison-stats {
      display: flex;
      align-items: center;
      gap: 12px;
      padding: 12px 16px;
      background-color: #f4f4f5;
      border-radius: 8px;
      font-size: 14px;
      color: #606266;
    }
  }
}

.positive { color: #67C23A; }
.negative { color: #F56C6C; }
</style>
```

---

## 三、收益对比可视化

### 3.1 ECharts 图表设计

```vue
<!-- ScoreTrendChart.vue -->
<template>
  <div ref="chartRef" class="score-chart"></div>
</template>

<script setup>
import { ref, onMounted, watch, onUnmounted } from 'vue'
import * as echarts from 'echarts'

const props = defineProps({
  rounds: {
    type: Array,
    required: true
  },
  bestRound: {
    type: Number,
    default: -1
  }
})

const chartRef = ref(null)
let chart = null

const option = computed(() => ({
  tooltip: {
    trigger: 'axis',
    formatter: (params) => {
      const p = params[0]
      const round = props.rounds[p.axisValue]
      return `
        <div style="padding: 8px;">
          <strong>第 ${p.axisValue + 1} 轮</strong><br/>
          评分: <strong style="color: #409EFF">${p.data?.toFixed(4)}</strong><br/>
          超额收益: ${round?.avgExcessReturn?.toFixed(2) || '-'}%<br/>
          绝对收益: ${round?.avgAbsoluteReturn?.toFixed(2) || '-'}%<br/>
          最大回撤: ${round?.avgMaxDrawdown?.toFixed(2) || '-'}%
        </div>
      `
    }
  },
  legend: {
    data: ['综合评分', '超额收益%', '绝对收益%'],
    bottom: 0
  },
  grid: {
    left: '3%',
    right: '4%',
    bottom: '15%',
    containLabel: true
  },
  xAxis: {
    type: 'category',
    data: props.rounds.map((_, i) => `第 ${i + 1} 轮`),
    axisLine: { lineStyle: { color: '#E4E7ED' } },
    axisLabel: { color: '#606266' }
  },
  yAxis: [
    {
      type: 'value',
      name: '评分',
      position: 'left',
      axisLine: { lineStyle: { color: '#E4E7ED' } },
      axisLabel: { color: '#606266' },
      splitLine: { lineStyle: { color: '#F2F3F5', type: 'dashed' } }
    },
    {
      type: 'value',
      name: '收益%',
      position: 'right',
      axisLine: { lineStyle: { color: '#E4E7ED' } },
      axisLabel: {
        color: '#606266',
        formatter: '{value}%'
      },
      splitLine: { show: false }
    }
  ],
  series: [
    {
      name: '综合评分',
      type: 'line',
      data: props.rounds.map((r, i) => ({
        value: r.avgScore || 0,
        itemStyle: i === props.bestRound ? { color: '#67C23A', borderWidth: 3, borderColor: '#67C23A' } : undefined
      })),
      smooth: true,
      lineStyle: { width: 3, color: '#409EFF' },
      itemStyle: { color: '#409EFF' },
      areaStyle: {
        color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
          { offset: 0, color: 'rgba(64, 158, 255, 0.3)' },
          { offset: 1, color: 'rgba(64, 158, 255, 0.05)' }
        ])
      },
      markPoint: {
        data: props.bestRound >= 0 ? [{
          name: '最佳',
          coord: [props.bestRound, props.rounds[props.bestRound]?.avgScore],
          value: '🏆',
          symbolSize: 30
        }] : []
      }
    },
    {
      name: '超额收益%',
      type: 'line',
      yAxisIndex: 1,
      data: props.rounds.map(r => r.avgExcessReturn || 0),
      smooth: true,
      lineStyle: { width: 2, type: 'dashed', color: '#67C23A' },
      itemStyle: { color: '#67C23A' }
    },
    {
      name: '绝对收益%',
      type: 'line',
      yAxisIndex: 1,
      data: props.rounds.map(r => r.avgAbsoluteReturn || 0),
      smooth: true,
      lineStyle: { width: 2, type: 'dashed', color: '#E6A23C' },
      itemStyle: { color: '#E6A23C' }
    }
  ]
}))

onMounted(() => {
  chart = echarts.init(chartRef.value)
  chart.setOption(option.value)
})

watch(() => [props.rounds, props.bestRound], () => {
  if (chart) {
    chart.setOption(option.value)
  }
}, { deep: true })

onUnmounted(() => {
  if (chart) {
    chart.dispose()
  }
})
</script>

<style scoped lang="scss">
.score-chart {
  height: 300px;
  width: 100%;
}
</style>
```

### 3.2 轮次对比表格

```vue
<!-- RoundComparisonTable.vue -->
<template>
  <el-table :data="tableData" stripe class="comparison-table">
    <el-table-column label="轮次" width="80">
      <template #default="{ row, $index }">
        <div class="round-cell" :class="{ best: row.isBest }">
          第 {{ row.round }} 轮
          <el-icon v-if="row.isBest" class="best-icon"><Trophy /></el-icon>
        </div>
      </template>
    </el-table-column>
    <el-table-column label="平均评分" width="100" sortable :sort-method="sortByScore">
      <template #default="{ row }">
        <span :class="{ 'best-score': row.isBest }">{{ row.avgScore?.toFixed(4) }}</span>
      </template>
    </el-table-column>
    <el-table-column label="超额收益%" width="100" sortable>
      <template #default="{ row }">
        <span :class="{ positive: row.avgExcess > 0, negative: row.avgExcess < 0 }">
          {{ row.avgExcess >= 0 ? '+' : '' }}{{ row.avgExcess?.toFixed(2) }}%
        </span>
      </template>
    </el-table-column>
    <el-table-column label="绝对收益%" width="100" sortable>
      <template #default="{ row }">
        <span :class="{ positive: row.avgAbsolute > 0, negative: row.avgAbsolute < 0 }">
          {{ row.avgAbsolute >= 0 ? '+' : '' }}{{ row.avgAbsolute?.toFixed(2) }}%
        </span>
      </template>
    </el-table-column>
    <el-table-column label="最大回撤%" width="100" sortable>
      <template #default="{ row }">
        <span class="negative">{{ row.avgDrawdown?.toFixed(2) }}%</span>
      </template>
    </el-table-column>
    <el-table-column label="状态" width="80">
      <template #default="{ row }">
        <el-tag :type="getStatusType(row.status)" size="small">
          {{ getStatusText(row.status) }}
        </el-tag>
      </template>
    </el-table-column>
  </el-table>
</template>

<script setup>
import { computed } from 'vue'

const props = defineProps({
  rounds: {
    type: Array,
    required: true
  },
  bestRound: {
    type: Number,
    default: -1
  }
})

const tableData = computed(() => {
  return props.rounds.map((r, i) => ({
    round: i + 1,
    avgScore: r.avgScore,
    avgExcess: r.avgExcessReturn,
    avgAbsolute: r.avgAbsoluteReturn,
    avgDrawdown: r.avgMaxDrawdown,
    status: r.status,
    isBest: i === props.bestRound
  }))
})

function getStatusType(status) {
  const map = { pending: 'info', running: 'primary', completed: 'success', failed: 'danger' }
  return map[status] || 'info'
}

function getStatusText(status) {
  const map = { pending: '等待', running: '运行', completed: '完成', failed: '失败' }
  return map[status] || status
}

function sortByScore(a, b) {
  return (b.avgScore || 0) - (a.avgScore || 0)
}
</script>

<style scoped lang="scss">
.comparison-table {
  :deep(.el-table__row) {
    &.best-row {
      background-color: #f0f9eb;
    }
  }

  .round-cell {
    display: flex;
    align-items: center;
    gap: 4px;
    font-weight: 500;

    &.best {
      color: #67C23A;
    }

    .best-icon {
      font-size: 16px;
      color: #E6A23C;
    }
  }

  .best-score {
    color: #67C23A;
    font-weight: bold;
    font-size: 14px;
  }
}

.positive { color: #67C23A; }
.negative { color: #F56C6C; }
</style>
```

---

## 四、响应式设计

### 4.1 断点设计

```scss
// 响应式断点
$breakpoint-mobile: 768px;
$breakpoint-tablet: 1024px;
$breakpoint-desktop: 1440px;

// 移动端适配
@media (max-width: $breakpoint-mobile) {
  .progress-panel {
    .stats-grid {
      grid-template-columns: repeat(2, 1fr) !important;
    }
  }

  .round-card {
    .stats-grid {
      grid-template-columns: repeat(2, 1fr) !important;
    }
  }
}

// 平板适配
@media (min-width: $breakpoint-mobile) and (max-width: $breakpoint-tablet) {
  .comparison-table {
    :deep(.el-table) {
      font-size: 13px;
    }
  }
}
```

---

## 五、动画效果

### 5.1 进度更新动画

```vue
<template>
  <transition name="progress-update" mode="out-in">
    <div :key="progress.round" class="progress-content">
      <!-- 进度内容 -->
    </div>
  </transition>
</template>

<style scoped lang="scss">
.progress-update-enter-active,
.progress-update-leave-active {
  transition: all 0.3s ease;
}

.progress-update-enter-from {
  opacity: 0;
  transform: translateX(-20px);
}

.progress-update-leave-to {
  opacity: 0;
  transform: translateX(20px);
}
</style>
```

### 5.2 新轮次进入动画

```vue
<transition-group name="round-list" tag="div">
  <round-card
    v-for="(round, idx) in rounds"
    :key="idx"
    :round="round"
  />
</transition-group>

<style scoped lang="scss">
.round-list-enter-active {
  transition: all 0.5s ease;
}

.round-list-enter-from {
  opacity: 0;
  transform: translateY(30px);
}
</style>
```

---

## 六、WebSocket 数据处理

### 6.1 数据流处理

```javascript
// composables/useTuningWebSocket.js
import { ref, computed, onUnmounted } from 'vue'
import { createTuningWebSocket } from '@/api/tuning'

export function useTuningWebSocket(sessionId) {
  const progress = ref({
    round: 0,
    totalRounds: 0,
    caseIndex: 0,
    totalCases: 0,
    detail: '',
    percent: 0
  })

  const rounds = ref([])
  const judgeStatus = ref('waiting')
  const judgeImprovement = ref(0)
  const judgePromptLength = ref(0)
  const isRunning = ref(false)

  let ws = null

  const connect = () => {
    ws = createTuningWebSocket(sessionId, {
      onProgress: (data) => {
        progress.value = {
          round: data.round,
          totalRounds: data.total_rounds,
          caseIndex: data.case_index,
          totalCases: data.total_cases,
          detail: data.detail,
          percent: data.percent
        }
        isRunning.value = true
      },

      onRoundComplete: (data) => {
        const idx = data.round
        while (rounds.value.length <= idx) {
          rounds.value.push({})
        }
        rounds.value[idx] = {
          ...rounds.value[idx],
          avgScore: data.avg_score,
          avgExcessReturn: data.avg_excess_return,
          avgAbsoluteReturn: data.avg_absolute_return,
          avgMaxDrawdown: data.avg_max_drawdown,
          backtestResults: data.results,
          status: 'completed'
        }
      },

      onJudging: (data) => {
        judgeStatus.value = 'running'
        if (rounds.value[data.round]) {
          rounds.value[data.round].status = 'judging'
          rounds.value[data.round].judgeStatus = 'running'
        }
      },

      onJudgeResult: (data) => {
        judgeStatus.value = 'completed'
        judgeImprovement.value = data.score_improvement
        judgePromptLength.value = data.new_prompt_length
        if (rounds.value[data.round]) {
          rounds.value[data.round].judgeAnalysis = data.analysis
          rounds.value[data.round].judgeStatus = 'completed'
          rounds.value[data.round].scoreImprovement = data.score_improvement
          rounds.value[data.round].newPromptLength = data.new_prompt_length
          rounds.value[data.round].status = 'completed'
        }
      },

      onComplete: (data) => {
        isRunning.value = false
        rounds.value[data.best_round].isBest = true
      },

      onError: (data) => {
        console.error('Tuning error:', data.message)
      }
    })
  }

  onUnmounted(() => {
    if (ws) {
      ws.disconnect()
    }
  })

  return {
    progress,
    rounds,
    judgeStatus,
    judgeImprovement,
    judgePromptLength,
    isRunning,
    connect
  }
}
```

---

## 七、组件使用示例

```vue
<!-- PromptTuning.vue 中使用 -->
<template>
  <div class="prompt-tuning-page">
    <!-- 进度面板 -->
    <ProgressPanel
      v-if="isRunning || currentSession"
      :progress="progress"
      :current-round="currentRoundData"
      :judge-status="judgeStatus"
      :judge-improvement="judgeImprovement"
      :judge-prompt-length="judgePromptLength"
      :is-running="isRunning"
      @stop="stopTuning"
    />

    <!-- 轮次时间线 -->
    <div class="rounds-timeline">
      <RoundCard
        v-for="(round, idx) in rounds"
        :key="idx"
        :round="round"
      />
    </div>

    <!-- 结果图表 -->
    <div v-if="rounds.length > 0" class="results-charts">
      <el-row :gutter="20">
        <el-col :span="12">
          <el-card>
            <template #header>评分趋势</template>
            <ScoreTrendChart :rounds="rounds" :best-round="bestRound" />
          </el-card>
        </el-col>
        <el-col :span="12">
          <el-card>
            <template #header>轮次对比</template>
            <RoundComparisonTable :rounds="rounds" :best-round="bestRound" />
          </el-card>
        </el-col>
      </el-row>
    </div>
  </div>
</template>

<script setup>
import { useTuningWebSocket } from '@/composables/useTuningWebSocket'
import ProgressPanel from '@/components/tuning/ProgressPanel.vue'
import RoundCard from '@/components/tuning/RoundCard.vue'
import ScoreTrendChart from '@/components/tuning/ScoreTrendChart.vue'
import RoundComparisonTable from '@/components/tuning/RoundComparisonTable.vue'

const {
  progress,
  rounds,
  judgeStatus,
  judgeImprovement,
  judgePromptLength,
  isRunning,
  connect
} = useTuningWebSocket(sessionId)

// 启动调优后连接 WebSocket
async function startTuning() {
  // ... 启动逻辑
  connect()
}
</script>
```

---

## 八、设计验证清单

- [ ] 进度面板正确显示 `progress` 消息
- [ ] 轮次卡片正确显示 `round_complete` 消息
- [ ] Judge 分析正确显示 `judging` 和 `judge_result` 消息
- [ ] 评分趋势图正确渲染并高亮最佳轮次
- [ ] 轮次对比表格正确排序和高亮
- [ ] 展开/折叠功能正常工作
- [ ] 响应式布局在不同屏幕尺寸下正常显示
- [ ] 动画效果流畅自然
- [ ] WebSocket 断线重连机制正常工作

---

创建时间: 2026-02-11
设计者: Frontend-Designer
