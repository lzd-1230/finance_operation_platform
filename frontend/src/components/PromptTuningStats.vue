<template>
  <div class="prompt-tuning-stats">
    <StatCard 
      :value="avgScore" 
      label="平均评分" 
      unit=""
      :is-best="true"
      :is-loading="isLoading"
    />
    <StatCard 
      :value="excessReturn" 
      label="超额收益" 
      unit="%"
      :trend="getTrend('excessReturn')"
      :is-loading="isLoading"
    />
    <StatCard 
      :value="absoluteReturn" 
      label="绝对收益" 
      unit="%"
      :trend="getTrend('absoluteReturn')"
      :is-loading="isLoading"
    />
    <StatCard 
      :value="maxDrawdown" 
      label="最大回撤" 
      unit="%"
      :trend="getTrend('maxDrawdown', 'down')"
      :is-loading="isLoading"
    />
  </div>
</template>

<script setup>
import { computed } from 'vue'
import StatCard from './StatCard.vue'

const props = defineProps({
  avgScore: { type: Number, default: 0 },
  excessReturn: { type: Number, default: 0 },
  absoluteReturn: { type: Number, default: 0 },
  maxDrawdown: { type: Number, default: 0 },
  isLoading: { type: Boolean, default: false }
})

function getTrend(prop, defaultTrend = 'neutral') {
  if (props[prop] > 0) return 'up'
  if (props[prop] < 0) return 'down'
  return defaultTrend
}
</script>

<style scoped>
.prompt-tuning-stats {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 20px;
  margin-bottom: 24px;

  @media (max-width: 1200px) {
    grid-template-columns: repeat(2, 1fr);
  }

  @media (max-width: 768px) {
    grid-template-columns: 1fr;
  }
}
</style>
