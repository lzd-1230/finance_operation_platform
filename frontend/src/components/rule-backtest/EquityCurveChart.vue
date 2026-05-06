<template>
  <div class="equity-curve-chart">
    <v-chart :option="chartOption" autoresize style="height: 420px" />
  </div>
</template>

<script setup>
import { computed } from 'vue'
import VChart from 'vue-echarts'
import { use } from 'echarts/core'
import { LineChart } from 'echarts/charts'
import {
  TitleComponent, TooltipComponent, LegendComponent,
  GridComponent, DataZoomComponent
} from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'

use([
  LineChart, TitleComponent, TooltipComponent, LegendComponent,
  GridComponent, DataZoomComponent, CanvasRenderer
])

const props = defineProps({
  data: { type: Array, default: () => [] }
})

const chartOption = computed(() => {
  const dates = props.data.map(d => d.date)
  const strategy = props.data.map(d => d.asset)
  const benchmark = props.data.map(d => d.benchmark_asset)

  return {
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      backgroundColor: '#1e293b',
      borderColor: '#334155',
      textStyle: { color: '#f8fafc', fontSize: 13 },
      formatter(params) {
        const date = params[0]?.axisValue
        let html = `<div style="margin-bottom:6px;font-weight:600">${date}</div>`
        for (const p of params) {
          const val = p.value?.toLocaleString('zh-CN', { minimumFractionDigits: 2 })
          html += `<div style="display:flex;align-items:center;gap:6px;margin:3px 0">
            ${p.marker}
            <span>${p.seriesName}</span>
            <span style="margin-left:auto;font-weight:600">¥${val}</span>
          </div>`
        }
        return html
      }
    },
    legend: {
      data: ['策略资产', '基准(买入持有)'],
      textStyle: { color: '#94a3b8' },
      top: 0
    },
    grid: {
      left: '3%', right: '4%', bottom: '15%', top: '12%',
      containLabel: true
    },
    xAxis: {
      type: 'category',
      data: dates,
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8', fontSize: 11 },
      boundaryGap: false
    },
    yAxis: {
      type: 'value',
      axisLine: { show: false },
      splitLine: { lineStyle: { color: 'rgba(51,65,85,0.5)' } },
      axisLabel: {
        color: '#94a3b8',
        fontSize: 11,
        formatter: val => `¥${(val / 1000).toFixed(0)}k`
      }
    },
    dataZoom: [
      { type: 'inside', start: 0, end: 100 },
      { type: 'slider', start: 0, end: 100, height: 20, bottom: 8,
        borderColor: '#334155', fillerColor: 'rgba(99,102,241,0.15)',
        handleStyle: { color: '#6366f1' }, textStyle: { color: '#94a3b8' } }
    ],
    series: [
      {
        name: '策略资产',
        type: 'line',
        data: strategy,
        smooth: true,
        symbol: 'none',
        lineStyle: { width: 2, color: '#6366f1' },
        areaStyle: {
          color: {
            type: 'linear', x: 0, y: 0, x2: 0, y2: 1,
            colorStops: [
              { offset: 0, color: 'rgba(99,102,241,0.25)' },
              { offset: 1, color: 'rgba(99,102,241,0.02)' }
            ]
          }
        }
      },
      {
        name: '基准(买入持有)',
        type: 'line',
        data: benchmark,
        smooth: true,
        symbol: 'none',
        lineStyle: { width: 2, color: '#f59e0b', type: 'dashed' }
      }
    ]
  }
})
</script>

<style scoped lang="scss">
.equity-curve-chart {
  background: rgba(0, 0, 0, 0.15);
  border-radius: 8px;
  padding: 12px;
}
</style>
