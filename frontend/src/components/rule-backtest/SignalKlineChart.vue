<template>
  <div class="signal-kline-chart">
    <v-chart :option="chartOption" autoresize style="height: 500px" />
  </div>
</template>

<script setup>
import { computed } from 'vue'
import VChart from 'vue-echarts'
import { use } from 'echarts/core'
import { CandlestickChart, ScatterChart, BarChart } from 'echarts/charts'
import {
  TitleComponent, TooltipComponent, LegendComponent,
  GridComponent, DataZoomComponent
} from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'

use([
  CandlestickChart, ScatterChart, BarChart,
  TitleComponent, TooltipComponent, LegendComponent,
  GridComponent, DataZoomComponent, CanvasRenderer
])

const props = defineProps({
  kline: { type: Array, default: () => [] },
  signals: { type: Array, default: () => [] },
  trades: { type: Array, default: () => [] },
  equityCurve: { type: Array, default: () => [] },
  initialBalance: { type: Number, default: 100000 }
})

function normalizeSignal(value) {
  return String(value || '').toUpperCase()
}

function formatMoney(value) {
  if (value == null || Number.isNaN(Number(value))) return '--'
  return Number(value).toLocaleString('zh-CN', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2
  })
}

function formatPct(value) {
  if (value == null || Number.isNaN(Number(value))) return '--'
  return `${Number(value).toFixed(1)}%`
}

function buildSignalReasonMap() {
  const map = {}
  for (const signal of props.signals) {
    const type = normalizeSignal(signal.signal)
    if (!map[signal.date]) map[signal.date] = {}
    map[signal.date][type] = signal.reason || ''
  }
  return map
}

function resolvePositionRatio(date, price, shares, equityByDate) {
  const notional = Number(price || 0) * Number(shares || 0)
  const base = Number(equityByDate[date] || props.initialBalance || 0)
  if (!base || !notional) return null
  return notional / base * 100
}

const chartOption = computed(() => {
  const dates = props.kline.map(d => d.date)
  const ohlc = props.kline.map(d => [d.open, d.close, d.low, d.high])
  const volumes = props.kline.map(d => d.volume)

  const klineByDate = {}
  props.kline.forEach(item => {
    klineByDate[item.date] = item
  })

  const equityByDate = {}
  props.equityCurve.forEach(item => {
    equityByDate[item.date] = item.asset
  })

  const signalMap = {}
  for (const s of props.signals) {
    signalMap[s.date] = s
  }
  const signalReasonMap = buildSignalReasonMap()

  const buySignals = []
  const sellSignals = []
  dates.forEach((date, idx) => {
    const sig = signalMap[date]
    if (!sig) return
    const k = props.kline[idx]
    const signalType = normalizeSignal(sig.signal)
    if (signalType === 'BUY') {
      buySignals.push([idx, k.low, sig.reason || '买入'])
    } else if (signalType === 'SELL') {
      sellSignals.push([idx, k.high, sig.reason || '卖出'])
    }
  })

  const tradeBuyPoints = []
  const tradeSellPoints = []
  for (const trade of props.trades) {
    if (trade.buy_date && klineByDate[trade.buy_date]) {
      const k = klineByDate[trade.buy_date]
      const ratio = resolvePositionRatio(trade.buy_date, trade.buy_price, trade.shares, equityByDate)
      tradeBuyPoints.push({
        value: [trade.buy_date, k.low],
        trade,
        ratio,
        reason: signalReasonMap[trade.buy_date]?.BUY || '成交买入'
      })
    }
    if (trade.sell_date && klineByDate[trade.sell_date]) {
      const k = klineByDate[trade.sell_date]
      const ratio = resolvePositionRatio(trade.sell_date, trade.sell_price, trade.shares, equityByDate)
      tradeSellPoints.push({
        value: [trade.sell_date, k.high],
        trade,
        ratio,
        reason: signalReasonMap[trade.sell_date]?.SELL || '成交卖出'
      })
    }
  }

  return {
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      backgroundColor: '#1e293b',
      borderColor: '#334155',
      textStyle: { color: '#f8fafc', fontSize: 12 },
      axisPointer: { type: 'cross', crossStyle: { color: '#6366f1' } }
    },
    legend: {
      data: ['K线', '成交量', '买入信号', '卖出信号', '买入成交', '卖出成交'],
      textStyle: { color: '#94a3b8' },
      top: 0
    },
    grid: [
      { left: '3%', right: '4%', top: '8%', height: '55%' },
      { left: '3%', right: '4%', top: '72%', height: '16%' }
    ],
    xAxis: [
      {
        type: 'category', data: dates, gridIndex: 0,
        axisLine: { lineStyle: { color: '#334155' } },
        axisLabel: { show: false },
        splitLine: { show: false }
      },
      {
        type: 'category', data: dates, gridIndex: 1,
        axisLine: { lineStyle: { color: '#334155' } },
        axisLabel: { color: '#94a3b8', fontSize: 11, rotate: 30 },
        splitLine: { show: false }
      }
    ],
    yAxis: [
      {
        type: 'value', gridIndex: 0,
        scale: true,
        axisLine: { show: false },
        splitLine: { lineStyle: { color: 'rgba(51,65,85,0.5)' } },
        axisLabel: { color: '#94a3b8', fontSize: 11 }
      },
      {
        type: 'value', gridIndex: 1,
        axisLine: { show: false },
        splitLine: { show: false },
        axisLabel: {
          color: '#94a3b8', fontSize: 10,
          formatter: val => val >= 10000 ? `${(val / 10000).toFixed(0)}万` : val
        }
      }
    ],
    dataZoom: [
      { type: 'inside', xAxisIndex: [0, 1], start: 0, end: 100 },
      {
        type: 'slider', xAxisIndex: [0, 1], start: 0, end: 100,
        height: 20, bottom: 4,
        borderColor: '#334155', fillerColor: 'rgba(99,102,241,0.15)',
        handleStyle: { color: '#6366f1' }, textStyle: { color: '#94a3b8' }
      }
    ],
    series: [
      {
        name: 'K线',
        type: 'candlestick',
        xAxisIndex: 0, yAxisIndex: 0,
        data: ohlc,
        itemStyle: {
          color: '#ef4444', color0: '#10b981',
          borderColor: '#ef4444', borderColor0: '#10b981'
        }
      },
      {
        name: '成交量',
        type: 'bar',
        xAxisIndex: 1, yAxisIndex: 1,
        data: volumes,
        itemStyle: {
          color: function (params) {
            const idx = params.dataIndex
            return ohlc[idx]?.[1] >= ohlc[idx]?.[0] ? 'rgba(239,68,68,0.5)' : 'rgba(16,185,129,0.5)'
          }
        }
      },
      {
        name: '买入信号',
        type: 'scatter',
        xAxisIndex: 0, yAxisIndex: 0,
        data: buySignals.map(([idx, price, reason]) => ({ value: [dates[idx], price], reason })),
        symbol: 'triangle',
        symbolSize: 14,
        itemStyle: { color: '#ef4444' },
        tooltip: {
          formatter: params => {
            const r = params.data?.reason || ''
            return `<b>买入信号</b><br/>日期: ${params.value[0]}<br/>价格: ${params.value[1]?.toFixed(2)}${r ? `<br/>${r}` : ''}`
          }
        }
      },
      {
        name: '卖出信号',
        type: 'scatter',
        xAxisIndex: 0, yAxisIndex: 0,
        data: sellSignals.map(([idx, price, reason]) => ({ value: [dates[idx], price], reason })),
        symbol: 'path://M0,0L10,0L5,10Z',
        symbolSize: 14,
        itemStyle: { color: '#10b981' },
        tooltip: {
          formatter: params => {
            const r = params.data?.reason || ''
            return `<b>卖出信号</b><br/>日期: ${params.value[0]}<br/>价格: ${params.value[1]?.toFixed(2)}${r ? `<br/>${r}` : ''}`
          }
        }
      },
      {
        name: '买入成交',
        type: 'scatter',
        xAxisIndex: 0, yAxisIndex: 0,
        data: tradeBuyPoints,
        symbol: 'pin',
        symbolSize: 30,
        z: 6,
        label: {
          show: true,
          position: 'bottom',
          formatter: params => `买 ${formatPct(params.data?.ratio)}`,
          color: '#fca5a5',
          fontSize: 10,
          distance: 6
        },
        itemStyle: { color: '#ef4444', borderColor: '#fecaca', borderWidth: 1 },
        tooltip: {
          formatter: params => {
            const trade = params.data?.trade || {}
            const ratio = formatPct(params.data?.ratio)
            const notional = Number(trade.buy_price || 0) * Number(trade.shares || 0)
            return [
              '<b>买入成交</b>',
              `交易: #${trade.trade_id ?? '--'}`,
              `日期: ${trade.buy_date || params.value[0]}`,
              `价格: ${formatMoney(trade.buy_price)}`,
              `数量: ${Number(trade.shares || 0).toLocaleString()} 股`,
              `买入金额: ¥${formatMoney(notional)}`,
              `买入比例: ${ratio}`,
              params.data?.reason ? `信号: ${params.data.reason}` : ''
            ].filter(Boolean).join('<br/>')
          }
        }
      },
      {
        name: '卖出成交',
        type: 'scatter',
        xAxisIndex: 0, yAxisIndex: 0,
        data: tradeSellPoints,
        symbol: 'pin',
        symbolRotate: 180,
        symbolSize: 30,
        z: 6,
        label: {
          show: true,
          position: 'top',
          formatter: params => `卖 ${formatPct(params.data?.ratio)}`,
          color: '#86efac',
          fontSize: 10,
          distance: 6
        },
        itemStyle: { color: '#10b981', borderColor: '#bbf7d0', borderWidth: 1 },
        tooltip: {
          formatter: params => {
            const trade = params.data?.trade || {}
            const ratio = formatPct(params.data?.ratio)
            const notional = Number(trade.sell_price || 0) * Number(trade.shares || 0)
            const pnlClass = Number(trade.pnl || 0) >= 0 ? '#10b981' : '#ef4444'
            return [
              '<b>卖出成交</b>',
              `交易: #${trade.trade_id ?? '--'}`,
              `日期: ${trade.sell_date || params.value[0]}`,
              `价格: ${formatMoney(trade.sell_price)}`,
              `数量: ${Number(trade.shares || 0).toLocaleString()} 股`,
              `卖出金额: ¥${formatMoney(notional)}`,
              `卖出比例: ${ratio}`,
              `盈亏: <span style="color:${pnlClass}">¥${formatMoney(trade.pnl)}</span>`,
              `收益率: ${trade.return_pct == null ? '--' : `${Number(trade.return_pct).toFixed(2)}%`}`,
              params.data?.reason ? `信号: ${params.data.reason}` : ''
            ].filter(Boolean).join('<br/>')
          }
        }
      }
    ]
  }
})
</script>

<style scoped lang="scss">
.signal-kline-chart {
  background: rgba(0, 0, 0, 0.15);
  border-radius: 8px;
  padding: 12px;
}
</style>
