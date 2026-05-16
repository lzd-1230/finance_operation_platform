<template>
  <v-chart :option="option" autoresize style="height: 320px" />
</template>

<script setup>
import { computed } from 'vue'
import VChart from 'vue-echarts'
import { use } from 'echarts/core'
import { BarChart } from 'echarts/charts'
import { GridComponent, TooltipComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'

use([BarChart, GridComponent, TooltipComponent, CanvasRenderer])

const props = defineProps({
  distribution: { type: Object, default: () => ({}) }
})

const option = computed(() => {
  const labels = Object.keys(props.distribution || {})
  const values = labels.map(k => props.distribution[k])
  return {
    backgroundColor: 'transparent',
    tooltip: { trigger: 'axis' },
    grid: { left: 36, right: 16, top: 20, bottom: 36 },
    xAxis: {
      type: 'category',
      data: labels,
      axisLabel: { color: '#94a3b8' },
      axisLine: { lineStyle: { color: '#334155' } }
    },
    yAxis: {
      type: 'value',
      axisLabel: { color: '#94a3b8' },
      splitLine: { lineStyle: { color: 'rgba(51,65,85,0.5)' } }
    },
    series: [{
      type: 'bar',
      data: values,
      barWidth: 28,
      itemStyle: { color: '#10b981', borderRadius: [4, 4, 0, 0] }
    }]
  }
})
</script>
