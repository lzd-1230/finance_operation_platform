<template>
  <el-dialog
    :model-value="visible"
    :title="dialogTitle"
    width="550px"
    :close-on-click-modal="false"
    @update:model-value="$emit('update:visible', $event)"
    @open="onDialogOpen"
  >
    <el-form
      ref="formRef"
      :model="form"
      :rules="rules"
      label-width="120px"
      size="default"
    >
      <el-form-item label="配置名称" prop="name">
        <el-input
          v-model="form.name"
          placeholder="例如: 激进策略"
          maxlength="50"
          show-word-limit
        />
      </el-form-item>

      <el-form-item label="描述">
        <el-input
          v-model="form.description"
          type="textarea"
          :rows="2"
          placeholder="配置说明（可选）"
          maxlength="200"
        />
      </el-form-item>

      <el-divider />

      <el-form-item label="API Base URL" prop="api_base_url">
        <el-input
          v-model="form.api_base_url"
          placeholder="https://api.openai.com/v1"
        />
      </el-form-item>

      <el-form-item label="API Key" prop="api_key">
        <el-input
          v-model="form.api_key"
          type="password"
          :placeholder="hasExistingApiKey ? '已保存 (留空保持不变)' : '请输入API Key'"
          show-password
        />
      </el-form-item>

      <el-form-item label="模型" prop="model">
        <el-select
          v-model="form.model"
          placeholder="选择模型"
          style="width: 100%"
          filterable
          allow-create
        >
          <el-option
            v-for="model in availableModels"
            :key="model.id"
            :label="`${model.name} (${model.provider})`"
            :value="model.id"
          />
        </el-select>
      </el-form-item>

      <el-divider />

      <el-form-item label="Temperature">
        <el-slider
          v-model="form.temperature"
          :min="0"
          :max="2"
          :step="0.1"
          show-input
          :show-input-controls="false"
          input-size="small"
        />
        <div class="form-hint">控制输出随机性。0=确定性，2=高随机性</div>
      </el-form-item>

      <el-form-item label="历史天数">
        <el-input-number
          v-model="form.include_history_days"
          :min="5"
          :max="100"
          :step="5"
          style="width: 100%"
        />
        <div class="form-hint">包含在Prompt中的历史数据天数</div>
      </el-form-item>
    </el-form>

    <template #footer>
      <div class="dialog-footer">
        <div class="left-actions">
          <el-button
            type="success"
            :loading="testing"
            @click="testConnection"
          >
            测试连接
          </el-button>
          <el-button
            v-if="mode === 'edit' && profileId !== 'default'"
            type="danger"
            plain
            @click="confirmDelete"
          >
            删除
          </el-button>
        </div>
        <div class="right-actions">
          <el-button @click="$emit('update:visible', false)">取消</el-button>
          <el-button type="primary" :loading="saving" @click="saveProfile">
            {{ mode === 'create' ? '创建' : '保存' }}
          </el-button>
        </div>
      </div>
    </template>
  </el-dialog>
</template>

<script setup>
import { ref, computed, watch } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { llmApi } from '../api/index'

const props = defineProps({
  visible: {
    type: Boolean,
    default: false
  },
  profileId: {
    type: String,
    default: ''
  },
  mode: {
    type: String,
    default: 'create', // 'create' or 'edit'
    validator: (v) => ['create', 'edit'].includes(v)
  }
})

const emit = defineEmits(['update:visible', 'saved', 'deleted'])

// Form
const formRef = ref(null)
const form = ref({
  name: '',
  description: '',
  api_base_url: 'https://api.openai.com/v1',
  api_key: '',
  model: 'gpt-4o-mini',
  temperature: 0.1,
  include_history_days: 30
})

const rules = {
  name: [
    { required: true, message: '请输入配置名称', trigger: 'blur' },
    { min: 1, max: 50, message: '长度在 1 到 50 个字符', trigger: 'blur' }
  ],
  api_base_url: [
    { required: true, message: '请输入 API Base URL', trigger: 'blur' }
  ],
  model: [
    { required: true, message: '请选择或输入模型', trigger: 'change' }
  ]
}

// State
const loading = ref(false)
const saving = ref(false)
const testing = ref(false)
const hasExistingApiKey = ref(false)
const availableModels = ref([])

// Computed
const dialogTitle = computed(() => {
  if (props.mode === 'create') {
    return '新建 LLM 配置'
  }
  return `编辑配置: ${form.value.name || props.profileId}`
})

// Methods
const resetForm = () => {
  form.value = {
    name: '',
    description: '',
    api_base_url: 'https://api.openai.com/v1',
    api_key: '',
    model: 'gpt-4o-mini',
    temperature: 0.1,
    include_history_days: 30
  }
  hasExistingApiKey.value = false
}

const loadProfile = async () => {
  if (!props.profileId) return

  loading.value = true
  try {
    const profile = await llmApi.getProfile(props.profileId)
    form.value = {
      name: profile.name,
      description: profile.description || '',
      api_base_url: profile.api_base_url,
      api_key: '', // Don't populate
      model: profile.model,
      temperature: profile.temperature,
      include_history_days: profile.include_history_days
    }
    hasExistingApiKey.value = profile.has_api_key
  } catch (e) {
    ElMessage.error('加载配置失败: ' + (e.response?.data?.detail || e.message))
  } finally {
    loading.value = false
  }
}

const loadModels = async () => {
  try {
    const result = await llmApi.listModels()
    availableModels.value = result.models || []
  } catch (e) {
    console.error('Failed to load models:', e)
  }
}

const onDialogOpen = async () => {
  await loadModels()

  if (props.mode === 'edit' && props.profileId) {
    await loadProfile()
  } else {
    resetForm()
  }
}

const testConnection = async () => {
  testing.value = true
  try {
    // For new profiles or when API key is provided, test directly
    // For existing profiles without new key, test via profile endpoint
    if (props.mode === 'edit' && props.profileId && !form.value.api_key) {
      await llmApi.testProfileConnection(props.profileId)
    } else {
      await llmApi.testConnection({
        api_base_url: form.value.api_base_url,
        api_key: form.value.api_key || undefined,
        model: form.value.model
      })
    }
    ElMessage.success('连接成功!')
  } catch (e) {
    ElMessage.error('连接失败: ' + (e.response?.data?.detail || e.message))
  } finally {
    testing.value = false
  }
}

const saveProfile = async () => {
  // Validate form
  const valid = await formRef.value?.validate().catch(() => false)
  if (!valid) return

  // Check API key for new profiles
  if (props.mode === 'create' && !form.value.api_key) {
    ElMessage.warning('新建配置需要提供 API Key')
    return
  }

  saving.value = true
  try {
    if (props.mode === 'create') {
      const result = await llmApi.createProfile(form.value)
      ElMessage.success(`配置 "${form.value.name}" 创建成功`)
      emit('saved', result.profile)
    } else {
      const result = await llmApi.updateProfile(props.profileId, form.value)
      ElMessage.success(`配置 "${form.value.name}" 保存成功`)
      emit('saved', result.profile)
    }
    emit('update:visible', false)
  } catch (e) {
    ElMessage.error('保存失败: ' + (e.response?.data?.detail || e.message))
  } finally {
    saving.value = false
  }
}

const confirmDelete = async () => {
  try {
    await ElMessageBox.confirm(
      `确定要删除配置 "${form.value.name}" 吗？此操作不可恢复。`,
      '确认删除',
      {
        confirmButtonText: '删除',
        cancelButtonText: '取消',
        type: 'warning'
      }
    )

    await llmApi.deleteProfile(props.profileId)
    ElMessage.success('配置已删除')
    emit('deleted', props.profileId)
    emit('update:visible', false)
  } catch (e) {
    if (e !== 'cancel') {
      ElMessage.error('删除失败: ' + (e.response?.data?.detail || e.message))
    }
  }
}
</script>

<style scoped lang="scss">
.dialog-footer {
  display: flex;
  justify-content: space-between;
  align-items: center;

  .left-actions {
    display: flex;
    gap: 8px;
  }

  .right-actions {
    display: flex;
    gap: 8px;
  }
}

.form-hint {
  font-size: 11px;
  color: #94a3b8;
  margin-top: 4px;
}

:deep(.el-divider) {
  margin: 16px 0;
  border-color: #334155;
}
</style>
