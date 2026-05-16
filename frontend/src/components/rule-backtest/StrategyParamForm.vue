<template>
  <div class="strategy-param-form" v-if="fields.length > 0">
    <div class="form-title">策略参数</div>
    <el-form label-width="100px" label-position="left" size="default">
      <el-form-item
        v-for="field in fields"
        :key="field.name"
        :label="field.label || field.name"
      >
        <el-input-number
          v-if="field.type === 'int'"
          v-model="params[field.name]"
          :min="field.min"
          :max="field.max"
          :step="1"
          controls-position="right"
          style="width: 160px"
        />
        <el-input-number
          v-else-if="field.type === 'float'"
          v-model="params[field.name]"
          :min="field.min"
          :max="field.max"
          :step="field.step ?? 0.1"
          :precision="field.precision ?? 4"
          controls-position="right"
          style="width: 160px"
        />
        <el-select
          v-else-if="field.type === 'choice'"
          v-model="params[field.name]"
          style="width: 160px"
        >
          <el-option
            v-for="opt in field.choices"
            :key="opt.value"
            :label="opt.label || opt.value"
            :value="opt.value"
          />
        </el-select>
        <div v-if="field.description" class="field-desc">{{ field.description }}</div>
      </el-form-item>
    </el-form>
  </div>
</template>

<script setup>
import { computed, reactive, watch } from 'vue'

const props = defineProps({
  schema: { type: [Array, Object], default: () => [] },
  modelValue: { type: Object, default: () => ({}) }
})

const emit = defineEmits(['update:modelValue'])

const params = reactive({ ...props.modelValue })

const fields = computed(() => normalizeSchema(props.schema))

function isSameParams(a = {}, b = {}) {
  const aKeys = Object.keys(a)
  const bKeys = Object.keys(b || {})
  if (aKeys.length !== bKeys.length) return false
  return aKeys.every(key => a[key] === b[key])
}

function normalizeSchema(schema) {
  if (Array.isArray(schema)) return schema
  if (!schema || typeof schema !== 'object') return []
  return Object.entries(schema).map(([name, meta]) => ({
    name,
    ...(meta && typeof meta === 'object' ? meta : { default: meta })
  }))
}

// Initialize defaults from schema
for (const field of fields.value) {
  if (params[field.name] === undefined && field.default !== undefined) {
    params[field.name] = field.default
  }
}

watch(() => props.modelValue, (val) => {
  if (isSameParams(params, val || {})) return
  Object.keys(params).forEach(k => delete params[k])
  Object.assign(params, val)
  for (const field of fields.value) {
    if (params[field.name] === undefined && field.default !== undefined) {
      params[field.name] = field.default
    }
  }
}, { deep: true })

watch(fields, (nextFields) => {
  for (const field of nextFields) {
    if (params[field.name] === undefined && field.default !== undefined) {
      params[field.name] = field.default
    }
  }
}, { deep: true })

watch(params, (val) => {
  const next = { ...val }
  if (!isSameParams(next, props.modelValue || {})) {
    emit('update:modelValue', next)
  }
}, { deep: true })
</script>

<style scoped lang="scss">
.form-title {
  font-size: 14px;
  font-weight: 600;
  color: #f8fafc;
  margin-bottom: 16px;
  padding-bottom: 10px;
  border-bottom: 1px solid #334155;
}

.field-desc {
  font-size: 12px;
  color: #64748b;
  margin-top: 4px;
  line-height: 1.4;
}
</style>
