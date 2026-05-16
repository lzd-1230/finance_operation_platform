<template>
  <div class="strategy-template-panel">
    <div v-if="loading" class="loading-state">
      <el-skeleton :rows="3" animated />
    </div>
    <div v-else-if="visibleTemplates.length === 0" class="empty-state">
      <el-empty description="暂无策略模板" :image-size="60" />
    </div>
    <div v-else class="template-list">
      <div
        v-for="tpl in visibleTemplates"
        :key="tpl.template_id"
        class="template-item"
        :class="{ active: currentId === tpl.template_id }"
        @click="selectTemplate(tpl)"
      >
        <div class="template-header">
          <div class="template-name">{{ tpl.name }}</div>
          <div class="template-actions">
            <el-icon v-if="currentId === tpl.template_id" class="check-icon"><CircleCheckFilled /></el-icon>
            <el-icon class="delete-icon" @click.stop="confirmDelete(tpl)"><Delete /></el-icon>
          </div>
        </div>
        <div class="template-desc">{{ tpl.description }}</div>
        <el-tag size="small" type="info" class="template-params-tag">
          {{ paramCount(tpl.param_schema) }} 个参数
        </el-tag>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import { CircleCheckFilled, Delete } from '@element-plus/icons-vue'
import { ElMessageBox, ElMessage } from 'element-plus'
import { ruleBacktestApi } from '../../api/index'

const HIDDEN_KEY = 'rule_backtest_hidden_templates'

const props = defineProps({
  currentId: {
    type: [String, Number],
    default: null
  }
})

const emit = defineEmits(['select', 'delete'])

const templates = ref([])
const loading = ref(true)

const hiddenIds = ref(loadHiddenIds())

const visibleTemplates = computed(() =>
  templates.value.filter(t => !hiddenIds.value.includes(t.template_id))
)

function loadHiddenIds() {
  try {
    return JSON.parse(localStorage.getItem(HIDDEN_KEY) || '[]')
  } catch {
    return []
  }
}

function saveHiddenIds() {
  localStorage.setItem(HIDDEN_KEY, JSON.stringify(hiddenIds.value))
}

async function loadTemplates() {
  loading.value = true
  try {
    const res = await ruleBacktestApi.listTemplates()
    templates.value = res.templates || []
  } catch (e) {
    console.error('加载策略模板失败:', e)
    templates.value = []
  } finally {
    loading.value = false
  }
}

function selectTemplate(tpl) {
  if (props.currentId === tpl.template_id) return
  emit('select', tpl)
}

function confirmDelete(tpl) {
  ElMessageBox.confirm(
    `确定移除策略 "${tpl.name}"？移除后可在策略面板底部恢复。`,
    '移除策略',
    { confirmButtonText: '移除', cancelButtonText: '取消', type: 'warning' }
  ).then(() => {
    hiddenIds.value.push(tpl.template_id)
    saveHiddenIds()
    emit('delete', tpl.template_id)
    if (props.currentId === tpl.template_id) {
      emit('select', null)
    }
    ElMessage.success(`已移除策略: ${tpl.name}`)
  }).catch(() => {})
}

function paramCount(schema) {
  if (Array.isArray(schema)) return schema.length
  if (schema && typeof schema === 'object') return Object.keys(schema).length
  return 0
}

onMounted(loadTemplates)
</script>

<style scoped lang="scss">
.template-list {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.template-item {
  padding: 14px 16px;
  background: rgba(0, 0, 0, 0.2);
  border: 2px solid #334155;
  border-left: 4px solid #334155;
  border-radius: 10px;
  cursor: pointer;
  transition: all 0.25s ease;

  &:hover {
    border-color: rgba(99, 102, 241, 0.5);
    border-left-color: rgba(99, 102, 241, 0.5);
    background: rgba(99, 102, 241, 0.05);

    .delete-icon {
      opacity: 1;
    }
  }

  &.active {
    border-color: #6366f1;
    border-left: 4px solid #6366f1;
    background: rgba(99, 102, 241, 0.2);
    box-shadow: 0 0 16px rgba(99, 102, 241, 0.3);
  }
}

.template-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 6px;
}

.template-name {
  font-size: 15px;
  font-weight: 600;
  color: #f8fafc;
}

.template-actions {
  display: flex;
  align-items: center;
  gap: 6px;
}

.check-icon {
  font-size: 22px;
  color: #6366f1;
  flex-shrink: 0;
}

.delete-icon {
  font-size: 15px;
  color: #64748b;
  flex-shrink: 0;
  opacity: 0;
  transition: all 0.2s ease;
  padding: 3px;
  border-radius: 4px;

  &:hover {
    color: #f87171;
    background: rgba(248, 113, 113, 0.1);
  }
}

.template-desc {
  font-size: 13px;
  color: #94a3b8;
  line-height: 1.5;
  margin-bottom: 8px;
}

.template-params-tag {
  margin-top: 4px;
}

.loading-state,
.empty-state {
  padding: 20px 0;
}
</style>
