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
  signals: { type: Array, default: () => [] }
})

const chartOption = computed(() => {
  const dates = props.kline.map(d => d.date)
  const ohlc = props.kline.map(d => [d.open, d.close, d.low, d.high])
  const volumes = props.kline.map(d => d.volume)

  const signalMap = {}
  for (const s of props.signals) {
    signalMap[s.date] = s
  }

  const buySignals = []
  const sellSignals = []
  dates.forEach((date, idx) => {
    const sig = signalMap[date]
    if (!sig) return
    const k = props.kline[idx]
    if (sig.signal === 'buy') {
      buySignals.push([idx, k.low, sig.reason || '买入'])
    } else if (sig.signal === 'sell') {
      sellSignals.push([idx, k.high, sig.reason || '卖出'])
    }
  })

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
      data: ['K线', '买入信号', '卖出信号'],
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
