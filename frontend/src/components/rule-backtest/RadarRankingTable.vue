<template>
  <el-table :data="items" height="460" stripe>
    <el-table-column type="index" width="56" label="#" />
    <el-table-column label="股票" width="120" fixed>
      <template #default="{ row }">
        {{ stockDisplayName(row) }}
      </template>
    </el-table-column>
    <template v-if="mode === 'signal'">
      <el-table-column prop="signal_text" label="触发方向" width="100">
        <template #default="{ row }">
          <el-tag :type="row.signal === 'BUY' ? 'danger' : 'success'">
            {{ row.signal_text || row.signal }}
          </el-tag>
        </template>
      </el-table-column>
      <el-table-column prop="signal_date" label="信号日期" width="120" sortable />
      <el-table-column prop="price" label="收盘价" width="100" align="right">
        <template #default="{ row }">{{ formatNumber(row.price) }}</template>
      </el-table-column>
      <el-table-column prop="change_pct" label="涨跌幅" width="100" align="right" sortable>
        <template #default="{ row }">
          <span :class="row.change_pct >= 0 ? 'positive' : 'negative'">{{ formatPct(row.change_pct) }}</span>
        </template>
      </el-table-column>
      <el-table-column prop="strategy_name" label="策略" width="120" />
      <el-table-column prop="reason" label="触发原因" min-width="240" show-overflow-tooltip />
    </template>
    <template v-else>
    <el-table-column prop="score" label="评分" width="90" sortable>
      <template #default="{ row }">
        <el-tag :type="row.score >= 60 ? 'success' : row.score >= 45 ? 'warning' : 'danger'">
          {{ row.score?.toFixed?.(1) ?? row.score }}
        </el-tag>
      </template>
    </el-table-column>
    <el-table-column label="总收益" width="100" sortable>
      <template #default="{ row }">{{ formatPct(row.metrics?.total_return) }}</template>
    </el-table-column>
    <el-table-column label="年化" width="100" sortable>
      <template #default="{ row }">{{ formatPct(row.metrics?.annual_return) }}</template>
    </el-table-column>
    <el-table-column label="最大回撤" width="110" sortable>
      <template #default="{ row }">{{ formatPct(row.metrics?.max_drawdown) }}</template>
    </el-table-column>
    <el-table-column label="Sharpe" width="90" sortable>
      <template #default="{ row }">{{ row.metrics?.sharpe_ratio?.toFixed?.(2) ?? '--' }}</template>
    </el-table-column>
    <el-table-column label="胜率" width="90">
      <template #default="{ row }">{{ formatPct(row.metrics?.win_rate) }}</template>
    </el-table-column>
    <el-table-column label="交易" width="80">
      <template #default="{ row }">{{ row.metrics?.trade_count ?? 0 }}</template>
    </el-table-column>
    <el-table-column label="最终资产" min-width="130">
      <template #default="{ row }">{{ formatMoney(row.metrics?.final_value) }}</template>
    </el-table-column>
    </template>
  </el-table>
</template>

<script setup>
defineProps({
  items: { type: Array, default: () => [] },
  mode: { type: String, default: 'backtest' }
})

function formatPct(value) {
  if (value == null) return '--'
  return `${value >= 0 ? '+' : ''}${Number(value).toFixed(2)}%`
}

function formatMoney(value) {
  if (value == null) return '--'
  return `¥${Number(value).toLocaleString('zh-CN', { maximumFractionDigits: 0 })}`
}

function formatNumber(value) {
  if (value == null) return '--'
  return Number(value).toFixed(2)
}

function stockDisplayName(row) {
  return row?.stock_name || row?.stockName || row?.name || row?.stock_code || '--'
}
</script>

<style scoped>
.positive {
  color: #ef4444;
}

.negative {
  color: #10b981;
}
</style>
