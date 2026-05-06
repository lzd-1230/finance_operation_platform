<template>
  <div class="strategy-template-panel">
    <div v-if="loading" class="loading-state">
      <el-skeleton :rows="3" animated />
    </div>
    <div v-else-if="templates.length === 0" class="empty-state">
      <el-empty description="暂无策略模板" :image-size="60" />
    </div>
    <div v-else class="template-list">
      <div
        v-for="tpl in templates"
        :key="tpl.template_id"
        class="template-item"
        :class="{ active: selectedId === tpl.template_id }"
        @click="selectTemplate(tpl)"
      >
        <div class="template-name">{{ tpl.name }}</div>
        <div class="template-desc">{{ tpl.description }}</div>
        <el-tag size="small" type="info" class="template-params-tag">
          {{ tpl.param_schema?.length || 0 }} 个参数
        </el-tag>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { ruleBacktestApi } from '../../api/index'

const emit = defineEmits(['select'])

const templates = ref([])
const selectedId = ref(null)
const loading = ref(true)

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
  selectedId.value = tpl.template_id
  emit('select', tpl)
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
  border: 1px solid #334155;
  border-radius: 10px;
  cursor: pointer;
  transition: all 0.25s ease;

  &:hover {
    border-color: rgba(99, 102, 241, 0.4);
    background: rgba(99, 102, 241, 0.05);
  }

  &.active {
    border-color: #6366f1;
    background: rgba(99, 102, 241, 0.1);
    box-shadow: 0 0 12px rgba(99, 102, 241, 0.15);
  }
}

.template-name {
  font-size: 15px;
  font-weight: 600;
  color: #f8fafc;
  margin-bottom: 6px;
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
