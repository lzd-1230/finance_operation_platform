<template>
  <div class="chart-container" :class="{ 'is-loading': loading }">
    <div class="chart-header">
      <h3 class="chart-title">{{ title }}</h3>
      <slot name="header-extra"></slot>
    </div>
    <div class="chart-body" :style="{ height }">
      <el-skeleton v-if="loading" :rows="5" animated />
      <slot v-else></slot>
    </div>
  </div>
</template>

<script setup>
const props = defineProps({
  title: { type: String, default: '' },
  loading: { type: Boolean, default: false },
  height: { type: String, default: '400px' }
})
</script>

<style scoped>
.chart-container {
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 8px;
  overflow: hidden;
  transition: box-shadow 0.3s ease;

  &:hover {
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
  }
}

.chart-header {
  padding: 16px 20px;
  border-bottom: 1px solid #334155;
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.chart-title {
  margin: 0;
  font-size: 16px;
  font-weight: 600;
  color: #f8fafc;
}

.chart-body {
  padding: 20px;
  position: relative;
}

.is-loading .chart-body {
  min-height: v-bind('props.height');
  display: flex;
  align-items: center;
  justify-content: center;
}
</style>
