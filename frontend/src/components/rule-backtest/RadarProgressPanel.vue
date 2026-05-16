<template>
  <div class="radar-progress-panel">
    <div class="progress-head">
      <div>
        <div class="title">{{ status?.status || 'idle' }}</div>
        <div class="meta">
          {{ status?.completed || 0 }}/{{ status?.total || 0 }} 完成
          <span v-if="status?.current_stock"> · 当前 {{ status.current_stock }}</span>
        </div>
      </div>
      <el-tag :type="tagType">{{ statusText }}</el-tag>
    </div>
    <el-progress
      :percentage="Number(status?.progress_pct || 0)"
      :stroke-width="10"
      striped
      striped-flow
    />
    <div class="stats">
      <span>{{ successLabel }} {{ status?.success || 0 }}</span>
      <span v-if="isSignalScan">未触发 {{ status?.no_match || 0 }}</span>
      <span>{{ failureLabel }} {{ status?.failed || 0 }}</span>
      <span>耗时 {{ Math.round(status?.elapsed_seconds || 0) }}s</span>
    </div>
  </div>
</template>

<script setup>
import { computed } from 'vue'

const props = defineProps({
  status: { type: Object, default: null }
})

const isSignalScan = computed(() => props.status?.scan_mode === 'signal_scan')
const successLabel = computed(() => isSignalScan.value ? '触发' : '成功')
const failureLabel = computed(() => isSignalScan.value ? '异常' : '失败')

const statusText = computed(() => {
  const s = props.status?.status
  if (s === 'running') return '扫描中'
  if (s === 'completed') return '已完成'
  if (s === 'cancelled') return '已取消'
  if (s === 'failed') return '失败'
  if (s === 'stale') return '后端重启中断'
  return '未开始'
})

const tagType = computed(() => {
  const s = props.status?.status
  if (s === 'completed') return 'success'
  if (s === 'failed' || s === 'cancelled' || s === 'stale') return 'danger'
  if (s === 'running') return 'warning'
  return 'info'
})
</script>

<style scoped lang="scss">
.radar-progress-panel {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.progress-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.title {
  font-size: 16px;
  font-weight: 650;
  color: #f8fafc;
}

.meta,
.stats {
  color: #94a3b8;
  font-size: 13px;
}

.stats {
  display: flex;
  gap: 18px;
}
</style>
