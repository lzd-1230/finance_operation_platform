<template>
  <div class="trade-pnl-chart">
    <div v-if="summary.count" class="summary-strip">
      <div>
        <span class="label">总盈亏</span>
        <strong :class="pnlClass(summary.totalPnl)">{{ formatMoney(summary.totalPnl) }}</strong>
      </div>
      <div>
        <span class="label">胜率</span>
        <strong>{{ summary.winRate.toFixed(1) }}%</strong>
      </div>
      <div>
        <span class="label">盈利笔数</span>
        <strong class="positive">{{ summary.wins }}</strong>
      </div>
      <div>
        <span class="label">亏损笔数</span>
        <strong class="negative">{{ summary.losses }}</strong>
      </div>
    </div>

    <v-chart
      v-if="chartData.length"
      :option="chartOption"
      autoresize
      style="height: 360px"
    />
    <el-empty v-else description="暂无已完成交易" :image-size="80" />
  </div>
</template>

<script setup>
import { computed } from 'vue'
import VChart from 'vue-echarts'
import { use } from 'echarts/core'
import { BarChart } from 'echarts/charts'
import {
  GridComponent, TooltipComponent, DataZoomComponent, MarkLineComponent
} from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'

use([
  BarChart, GridComponent, TooltipComponent, DataZoomComponent,
  MarkLineComponent, CanvasRenderer
])

const props = defineProps({
  trades: { type: Array, default: () => [] }
})

const chartData = computed(() => {
  return props.trades
    .filter(trade => trade.pnl != null)
    .map(trade => ({
      trade,
      label: `#${trade.trade_id}`,
      value: Number(trade.pnl || 0)
    }))
})

const summary = computed(() => {
  const values = chartData.value.map(item => item.value)
  const wins = values.filter(v => v > 0).length
  const losses = values.filter(v => v <= 0).length
  const totalPnl = values.reduce((sum, v) => sum + v, 0)
  return {
    count: values.length,
    wins,
    losses,
    totalPnl,
    winRate: values.length ? wins / values.length * 100 : 0
  }
})

const chartOption = computed(() => {
  const data = chartData.value
  const labels = data.map(item => item.label)
  const start = data.length > 40 ? Math.max(0, 100 - 40 / data.length * 100) : 0

  return {
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      backgroundColor: '#1e293b',
      borderColor: '#334155',
      textStyle: { color: '#f8fafc', fontSize: 13 },
      formatter(params) {
        const point = params?.[0]
        const item = data[point?.dataIndex]
        const trade = item?.trade || {}
        const pnl = Number(trade.pnl || 0)
        const color = pnl >= 0 ? '#10b981' : '#ef4444'
        return [
          `<div style="margin-bottom:6px;font-weight:600">交易 #${trade.trade_id ?? '--'}</div>`,
          `<div>买入: ${trade.buy_date || '--'} @ ${formatPrice(trade.buy_price)}</div>`,
          `<div>卖出: ${trade.sell_date || '--'} @ ${formatPrice(trade.sell_price)}</div>`,
          `<div>数量: ${Number(trade.shares || 0).toLocaleString('zh-CN')} 股</div>`,
          `<div>持仓: ${trade.holding_days ?? '--'} 天</div>`,
          `<div>收益率: ${trade.return_pct == null ? '--' : `${Number(trade.return_pct).toFixed(2)}%`}</div>`,
          `<div>盈亏: <span style="color:${color};font-weight:700">${formatMoney(pnl)}</span></div>`
        ].join('')
      }
    },
    grid: {
      left: '3%',
      right: '3%',
      top: 24,
      bottom: data.length > 18 ? 64 : 38,
      containLabel: true
    },
    xAxis: {
      type: 'category',
      data: labels,
      axisTick: { alignWithLabel: true },
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: {
        color: '#94a3b8',
        fontSize: 11,
        interval: data.length > 24 ? 'auto' : 0
      }
    },
    yAxis: {
      type: 'value',
      name: '盈亏',
      nameTextStyle: { color: '#94a3b8' },
      axisLine: { show: false },
      splitLine: { lineStyle: { color: 'rgba(51,65,85,0.55)' } },
      axisLabel: {
        color: '#94a3b8',
        formatter: value => formatCompactMoney(value)
      }
    },
    dataZoom: data.length > 18
      ? [
          { type: 'inside', start, end: 100 },
          {
            type: 'slider',
            start,
            end: 100,
            height: 20,
            bottom: 8,
            borderColor: '#334155',
            fillerColor: 'rgba(99,102,241,0.16)',
            handleStyle: { color: '#6366f1' },
            textStyle: { color: '#94a3b8' }
          }
        ]
      : [],
    series: [
      {
        name: '单笔盈亏',
        type: 'bar',
        data: data.map(item => ({
          value: item.value,
          itemStyle: {
            color: item.value >= 0 ? '#10b981' : '#ef4444',
            borderRadius: item.value >= 0 ? [4, 4, 0, 0] : [0, 0, 4, 4]
          }
        })),
        barMaxWidth: 34,
        markLine: {
          symbol: 'none',
          silent: true,
          label: { show: false },
          lineStyle: { color: '#64748b', width: 1, type: 'dashed' },
          data: [{ yAxis: 0 }]
        }
      }
    ]
  }
})

function formatMoney(value) {
  if (value == null) return '--'
  const num = Number(value)
  const prefix = num >= 0 ? '+' : '-'
  return `${prefix}¥${Math.abs(num).toLocaleString('zh-CN', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2
  })}`
}

function formatCompactMoney(value) {
  const abs = Math.abs(Number(value || 0))
  const sign = Number(value || 0) < 0 ? '-' : ''
  if (abs >= 10000) return `${sign}¥${(abs / 10000).toFixed(1)}万`
  if (abs >= 1000) return `${sign}¥${(abs / 1000).toFixed(1)}k`
  return `${sign}¥${abs.toFixed(0)}`
}

function formatPrice(value) {
  if (value == null) return '--'
  return `¥${Number(value).toFixed(2)}`
}

function pnlClass(value) {
  return Number(value || 0) >= 0 ? 'positive' : 'negative'
}
</script>

<style scoped lang="scss">
.trade-pnl-chart {
  background: rgba(0, 0, 0, 0.15);
  border-radius: 8px;
  padding: 12px;
}

.summary-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 12px;

  > div {
    min-width: 0;
    padding: 10px 12px;
    border: 1px solid rgba(51, 65, 85, 0.75);
    border-radius: 6px;
    background: rgba(15, 23, 42, 0.55);
  }
}

.label {
  display: block;
  margin-bottom: 4px;
  color: #94a3b8;
  font-size: 12px;
}

strong {
  color: #f8fafc;
  font-size: 18px;
  font-weight: 700;
}

.positive {
  color: #10b981;
}

.negative {
  color: #ef4444;
}
</style>
