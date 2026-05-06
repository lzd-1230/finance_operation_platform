<template>
  <div class="strategy-param-form" v-if="schema && schema.length > 0">
    <div class="form-title">策略参数</div>
    <el-form label-width="100px" label-position="left" size="default">
      <el-form-item
        v-for="field in schema"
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
          :step="0.1"
          :precision="2"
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
import { reactive, watch } from 'vue'

const props = defineProps({
  schema: { type: Array, default: () => [] },
  modelValue: { type: Object, default: () => ({}) }
})

const emit = defineEmits(['update:modelValue'])

const params = reactive({ ...props.modelValue })

// Initialize defaults from schema
for (const field of props.schema) {
  if (params[field.name] === undefined && field.default !== undefined) {
    params[field.name] = field.default
  }
}

watch(() => props.modelValue, (val) => {
  Object.keys(params).forEach(k => delete params[k])
  Object.assign(params, val)
  for (const field of props.schema) {
    if (params[field.name] === undefined && field.default !== undefined) {
      params[field.name] = field.default
    }
  }
}, { deep: true })

watch(params, (val) => {
  emit('update:modelValue', { ...val })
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
