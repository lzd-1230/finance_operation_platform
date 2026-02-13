<template>
  <span class="status-badge" :class="[type, size]">
    <el-icon v-if="icon" class="status-icon">
      <component :is="icon" />
    </el-icon>
    <span class="status-text">{{ text }}</span>
  </span>
</template>

<script setup>
import { computed } from 'vue'
import {
  CircleCheck,
  Warning,
  CircleClose,
  InfoFilled,
  Trophy,
  Loading
} from '@element-plus/icons-vue'

const props = defineProps({
  text: { type: String, required: true },
  type: {
    type: String,
    default: 'info',
    validator: (v) => ['success', 'warning', 'danger', 'info', 'primary', 'best', 'analyzing'].includes(v)
  },
  size: { type: String, default: 'default' },
  icon: { type: [String, Object], default: null }
})

const iconMap = {
  success: CircleCheck,
  warning: Warning,
  danger: CircleClose,
  info: InfoFilled,
  primary: InfoFilled,
  best: Trophy,
  analyzing: Loading
}

const badgeIcon = computed(() => props.icon || iconMap[props.type])
</script>

<style scoped>
.status-badge {
  padding: 4px 12px;
  border-radius: 12px;
  font-size: 12px;
  font-weight: 500;
  display: inline-flex;
  align-items: center;
  gap: 4px;
  transition: opacity 0.2s ease, transform 0.2s ease;
  cursor: default;

  &:hover {
    opacity: 0.8;
    transform: translateY(-1px);
  }

  &.best {
    background: rgba(16, 185, 129, 0.2);
    color: #10b981;
    border: 1px solid #10b981;
  }

  &.analyzing {
    background: rgba(245, 158, 11, 0.2);
    color: #f59e0b;
    border: 1px solid #f59e0b;
  }

  &.success {
    background: rgba(16, 185, 129, 0.15);
    color: #10b981;
  }

  &.warning {
    background: rgba(245, 158, 11, 0.15);
    color: #f59e0b;
  }

  &.danger {
    background: rgba(239, 68, 68, 0.15);
    color: #ef4444;
  }

  &.info {
    background: rgba(59, 130, 246, 0.15);
    color: #3b82f6;
  }

  &.primary {
    background: rgba(99, 102, 241, 0.15);
    color: #6366f1;
  }

  &.small {
    padding: 2px 8px;
    font-size: 11px;
  }
}

.status-icon {
  font-size: 14px;
}
</style>
