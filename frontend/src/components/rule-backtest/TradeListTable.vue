<template>
  <div class="trade-list-table">
    <el-table
      :data="trades"
      stripe
      border
      style="width: 100%"
      :default-sort="{ prop: 'trade_id', order: 'ascending' }"
      max-height="500"
    >
      <el-table-column prop="trade_id" label="序号" width="70" sortable align="center" />
      <el-table-column prop="buy_date" label="买入日期" width="120" sortable />
      <el-table-column prop="buy_price" label="买入价格" width="100" align="right">
        <template #default="{ row }">{{ row.buy_price?.toFixed(2) }}</template>
      </el-table-column>
      <el-table-column prop="sell_date" label="卖出日期" width="120" sortable />
      <el-table-column prop="sell_price" label="卖出价格" width="100" align="right">
        <template #default="{ row }">{{ row.sell_price?.toFixed(2) }}</template>
      </el-table-column>
      <el-table-column prop="shares" label="数量(股)" width="100" align="right">
        <template #default="{ row }">{{ row.shares?.toLocaleString() }}</template>
      </el-table-column>
      <el-table-column prop="pnl" label="盈亏" width="120" align="right" sortable>
        <template #default="{ row }">
          <span :class="pnlClass(row.pnl)">{{ formatPnl(row.pnl) }}</span>
        </template>
      </el-table-column>
      <el-table-column prop="return_pct" label="收益率" width="110" align="right" sortable>
        <template #default="{ row }">
          <span :class="pnlClass(row.return_pct)">{{ row.return_pct?.toFixed(2) }}%</span>
        </template>
      </el-table-column>
      <el-table-column prop="holding_days" label="持仓天数" width="100" align="center" sortable />
      <el-table-column prop="status" label="状态" width="80" align="center">
        <template #default="{ row }">
          <el-tag :type="row.status === 'closed' ? 'success' : 'warning'" size="small">
            {{ row.status === 'closed' ? '已平' : '持仓' }}
          </el-tag>
        </template>
      </el-table-column>
    </el-table>
  </div>
</template>

<script setup>
defineProps({
  trades: { type: Array, default: () => [] }
})

function formatPnl(val) {
  if (val == null) return '--'
  const prefix = val >= 0 ? '+' : ''
  return `${prefix}¥${val.toLocaleString('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
}

function pnlClass(val) {
  if (val == null) return ''
  return val >= 0 ? 'positive' : 'negative'
}
</script>

<style scoped lang="scss">
.trade-list-table {
  margin-top: 10px;
}

.positive {
  color: #10b981;
  font-weight: 500;
}

.negative {
  color: #ef4444;
  font-weight: 500;
}
</style>
