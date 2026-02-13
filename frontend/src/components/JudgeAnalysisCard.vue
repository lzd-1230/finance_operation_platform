<template>
  <div class="judge-analysis-card">
    <StatusBadge v-if="status" :text="statusText" :type="statusType" size="small" />
    
    <!-- 核心诊断 -->
    <div class="judge-diagnosis">
      <h4 class="diagnosis-title">核心诊断</h4>
      <p class="diagnosis-content">{{ diagnosis }}</p>
    </div>

    <!-- 具体案例 -->
    <div v-if="cases?.length > 0" class="judge-cases">
      <h4 class="cases-title">具体案例</h4>
      <div class="case-list">
        <div v-for="(caseItem, idx) in cases" :key="idx" class="case-item">
          <span class="case-label">{{ caseItem.label }}</span>
          <span class="case-detail">{{ caseItem.detail }}</span>
        </div>
      </div>
    </div>

    <!-- 核心问题列表 -->
    <div v-if="issues?.length > 0" class="judge-issues">
      <h4 class="issues-title">核心问题</h4>
      <ol class="issues-list">
        <li v-for="(issue, idx) in issues" :key="idx">{{ issue }}</li>
      </ol>
    </div>

    <!-- 优化方向 -->
    <div v-if="directions?.length > 0" class="judge-directions">
      <h4 class="directions-title">优化方向</h4>
      <div class="direction-steps">
        <div v-for="(direction, idx) in directions" :key="idx" class="direction-step">
          <span class="step-number">{{ idx + 1 }}</span>
          <span class="step-content">{{ direction }}</span>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed } from 'vue'
import StatusBadge from './StatusBadge.vue'

const props = defineProps({
  analysis: { type: String, default: '' },
  diagnosis: { type: String, default: '' },
  cases: { type: Array, default: () => [] },
  issues: { type: Array, default: () => [] },
  directions: { type: Array, default: () => [] },
  status: { type: String, default: '' } // 'analyzing' | 'completed'
})

const statusType = computed(() => {
  if (props.status === 'completed') return 'success'
  if (props.status === 'analyzing') return 'analyzing'
  return 'info'
})

const statusText = computed(() => {
  if (props.status === 'completed') return '已完成'
  if (props.status === 'analyzing') return '分析中'
  return '待分析'
})
</script>

<style scoped lang="scss">
.judge-analysis-card {
  background: rgba(30, 41, 59, 0.5);
  border-radius: 12px;
  padding: 20px;
  margin-top: 20px;
  border: 1px solid rgba(51, 65, 85, 0.5);
}

.judge-diagnosis {
  background: rgba(245, 158, 11, 0.1);
  border-left: 4px solid #f59e0b;
  padding: 16px;
  border-radius: 0 8px 8px 0;
  margin-bottom: 16px;
  color: #f8fafc;
  line-height: 1.6;
}

.diagnosis-title {
  margin: 0 0 8px 0;
  color: #f59e0b;
  font-size: 14px;
  font-weight: 600;
}

.judge-cases {
  margin-bottom: 16px;
}

.cases-title {
  margin: 0 0 12px 0;
  color: #94a3b8;
  font-size: 14px;
  font-weight: 600;
}

.case-list {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
}

.case-item {
  background: rgba(99, 102, 241, 0.05);
  padding: 8px 12px;
  border-radius: 8px;
  border: 1px solid rgba(99, 102, 241, 0.1);
}

.judge-issues {
  margin-bottom: 16px;
}

.issues-title {
  margin: 0 0 12px 0;
  color: #ef4444;
  font-size: 14px;
  font-weight: 600;
}

.issues-list {
  margin: 0;
  padding-left: 24px;
  color: #f8fafc;
  line-height: 1.8;

  li {
    margin-bottom: 8px;
  }
}

.judge-directions {
  margin-bottom: 16px;
}

.directions-title {
  margin: 0 0 12px 0;
  color: #10b981;
  font-size: 14px;
  font-weight: 600;
}

.direction-steps {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.direction-step {
  display: flex;
  align-items: flex-start;
  gap: 12px;
  color: #f8fafc;
}

.step-number {
  background: linear-gradient(135deg, #6366f1, #818cf8);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  color: white;
  min-width: 24px;
  height: 24px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 12px;
  font-weight: bold;
  flex-shrink: 0;
}

.step-content {
  line-height: 1.6;
}
</style>
