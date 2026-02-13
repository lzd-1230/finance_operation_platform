<template>
  <div class="stat-card" :class="{ 'is-loading': isLoading, 'highlight-best': isBest }">
    <div class="stat-header">
      <span class="stat-label">{{ label }}</span>
      <el-icon v-if="trend === 'up'" class="trend-icon up">
        <CaretTop />
      </el-icon>
      <el-icon v-else-if="trend === 'down'" class="trend-icon down">
        <CaretBottom />
      </el-icon>
    </div>
    <div class="stat-body">
      <div v-if="isLoading" class="stat-skeleton"></div>
      <div v-else class="stat-value" :class="valueClass">
        {{ formattedValue }}
      </div>
      <el-tag v-if="isBest" type="success" size="small" class="best-tag">最佳</el-tag>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, watch, onMounted } from 'vue'
import { CaretTop, CaretBottom } from '@element-plus/icons-vue'

const props = defineProps({
  value: { type: Number, required: true },
  label: { type: String, required: true },
  unit: { type: String, default: '%' },
  trend: { type: String, default: 'neutral' }, // 'up' | 'down' | 'neutral'
  isLoading: { type: Boolean, default: false },
  isBest: { type: Boolean, default: false }
})

// 动画相关状态
const animatedValue = ref(props.value)
const prevValue = ref(props.value)

const valueClass = computed(() => {
  if (props.isBest) return 'best-score'
  if (props.value > 0) return 'positive'
  if (props.value < 0) return 'negative'
  return ''
})

const formattedValue = computed(() => {
  return `${animatedValue.value.toFixed(2)}${props.unit}`
})

// 数值计数动画
function animateValue(start, end, duration = 800) {
  const startTime = performance.now()
  const range = end - start

  function update(currentTime) {
    const elapsed = currentTime - startTime
    const progress = Math.min(elapsed / duration, 1)
    
    // 使用 easeOutQuart 缓动函数
    const easeProgress = 1 - Math.pow(1 - progress, 4)
    
    animatedValue.value = start + range * easeProgress

    if (progress < 1) {
      requestAnimationFrame(update)
    } else {
      animatedValue.value = end
    }
  }

  requestAnimationFrame(update)
}

// 监听 value 变化触发动画
watch(() => props.value, (newValue, oldValue) => {
  prevValue.value = oldValue ?? 0
  animateValue(prevValue.value, newValue)
}, { immediate: true })

onMounted(() => {
  // 初始动画
  animateValue(0, props.value)
})
</script>

<style scoped>
.stat-card {
  background: #1e293b;
  border-radius: 8px;
  padding: 20px;
  transition: all 0.3s ease;
  position: relative;
  overflow: hidden;
  border: 1px solid #334155;

  &:hover {
    transform: translateY(-4px);
    box-shadow: 0 8px 16px rgba(0, 0, 0, 0.3);
    border-color: rgba(99, 102, 241, 0.3);
  }

  &.highlight-best {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.1) 0%, rgba(16, 185, 129, 0.1) 100%);
    border-color: rgba(99, 102, 241, 0.3);
  }
}

.stat-header {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 12px;
}

.stat-label {
  font-size: 14px;
  color: #94a3b8;
  font-weight: 500;
}

.trend-icon {
  font-size: 18px;

  &.up {
    color: #10b981;
  }

  &.down {
    color: #ef4444;
  }
}

.stat-body {
  display: flex;
  align-items: center;
  gap: 12px;
}

.stat-value {
  font-size: 28px;
  font-weight: bold;
  color: #f8fafc;
  line-height: 1;

  &.positive {
    color: #10b981;
  }

  &.negative {
    color: #ef4444;
  }

  &.best-score {
    background: linear-gradient(135deg, #818cf8, #10b981);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    color: white;
    font-size: 32px;
    text-shadow: 0 2px 10px rgba(99, 102, 241, 0.3);
  }
}

.best-tag {
  position: absolute;
  top: 12px;
  right: 12px;
}

.stat-skeleton {
  height: 28px;
  width: 100px;
  background: linear-gradient(90deg, #1e293b 25%, #334155 50%, #1e293b 75%);
  animation: loading 1.5s infinite;
  border-radius: 4px;
}

@keyframes loading {
  0% {
    background-position: 200% 0;
  }
  100% {
    background-position: -200% 0;
  }
}
</style>
