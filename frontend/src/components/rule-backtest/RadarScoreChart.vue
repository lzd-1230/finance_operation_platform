<template>
  <v-chart :option="option" autoresize style="height: 320px" />
</template>

<script setup>
import { computed } from 'vue'
import VChart from 'vue-echarts'
import { use } from 'echarts/core'
import { RadarChart } from 'echarts/charts'
import { TooltipComponent, RadarComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'

use([RadarChart, TooltipComponent, RadarComponent, CanvasRenderer])

const props = defineProps({
  radar: { type: Object, default: () => ({}) }
})

const option = computed(() => ({
  backgroundColor: 'transparent',
  tooltip: { trigger: 'item' },
  radar: {
    indicator: [
      { name: '收益', max: 100 },
      { name: '风险控制', max: 100 },
      { name: '稳定性', max: 100 },
      { name: '胜率', max: 100 },
      { name: '超额', max: 100 }
    ],
    axisName: { color: '#94a3b8' },
    splitLine: { lineStyle: { color: '#334155' } },
    splitArea: { areaStyle: { color: ['rgba(15,23,42,0.4)', 'rgba(30,41,59,0.4)'] } },
    axisLine: { lineStyle: { color: '#334155' } }
  },
  series: [{
    type: 'radar',
    data: [{
      value: [
        props.radar.return || 0,
        props.radar.risk || 0,
        props.radar.stability || 0,
        props.radar.win_rate || 0,
        props.radar.excess || 0
      ],
      name: '平均评分',
      areaStyle: { color: 'rgba(99,102,241,0.25)' },
      lineStyle: { color: '#6366f1', width: 2 },
      itemStyle: { color: '#6366f1' }
    }]
  }]
}))
</script>
