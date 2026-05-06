<template>
  <div class="metric-cards" v-if="metrics">
    <el-row :gutter="16">
      <el-col :span="6" v-for="item in displayItems" :key="item.key">
        <div class="metric-card" :class="item.cls">
          <div class="metric-label">{{ item.label }}</div>
          <div class="metric-value">{{ item.display }}</div>
        </div>
      </el-col>
    </el-row>
  </div>
</template>

<script setup>
import { computed } from 'vue'

const props = defineProps({
  metrics: { type: Object, default: null }
})

const displayItems = computed(() => {
  if (!props.metrics) return []
  const m = props.metrics
  return [
    { key: 'total_return', label: '总收益率', display: formatPct(m.total_return), cls: colorClass(m.total_return) },
    { key: 'annual_return', label: '年化收益', display: formatPct(m.annual_return), cls: colorClass(m.annual_return) },
    { key: 'max_drawdown', label: '最大回撤', display: formatPct(m.max_drawdown), cls: 'negative' },
    { key: 'sharpe_ratio', label: 'Sharpe比率', display: m.sharpe_ratio?.toFixed(2) ?? '--', cls: colorClass(m.sharpe_ratio) },
    { key: 'win_rate', label: '胜率', display: formatPct(m.win_rate), cls: colorClass(m.win_rate, 50) },
    { key: 'profit_loss_ratio', label: '盈亏比', display: m.profit_loss_ratio?.toFixed(2) ?? '--', cls: colorClass(m.profit_loss_ratio, 1) },
    { key: 'trade_count', label: '交易次数', display: `${m.trade_count ?? 0} 笔`, cls: '' },
    { key: 'final_value', label: '最终资产', display: formatMoney(m.final_value), cls: '' },
  ]
})

function formatPct(val) {
  if (val == null) return '--'
  return `${val >= 0 ? '+' : ''}${val.toFixed(2)}%`
}

function formatMoney(val) {
  if (val == null) return '--'
  return `¥${val.toLocaleString('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
}

function colorClass(val, threshold = 0) {
  if (val == null) return ''
  return val >= threshold ? 'positive' : 'negative'
}
</script>

<style scoped lang="scss">
.metric-cards {
  margin-bottom: 20px;
}

.metric-card {
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 10px;
  padding: 18px 20px;
  margin-bottom: 16px;
  transition: all 0.25s ease;

  &:hover {
    border-color: rgba(99, 102, 241, 0.3);
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(0, 0, 0, 0.25);
  }
}

.metric-label {
  font-size: 13px;
  color: #94a3b8;
  margin-bottom: 8px;
}

.metric-value {
  font-size: 22px;
  font-weight: 700;
  color: #f8fafc;

  .positive & {
    color: #10b981;
  }

  .negative & {
    color: #ef4444;
  }
}
</style>
