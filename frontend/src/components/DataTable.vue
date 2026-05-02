<template>
  <el-table
    :data="data"
    :stripe="true"
    :class="tableClass"
    v-bind="$attrs"
    size="small"
  >
    <el-table-column
      v-for="col in columns"
      :key="col.prop"
      :prop="col.prop"
      :label="col.label"
      :width="col.width"
      :align="col.align || 'left'"
    >
      <template #default="{ row }">
        <span
          v-if="col.isValueColumn"
          :class="getValueClass(getNestedValue(row, col.prop), row)"
        >
          {{ formatValue(getNestedValue(row, col.prop), col.formatter, row) }}
        </span>
        <span v-else>{{ formatValue(getNestedValue(row, col.prop), col.formatter, row) }}</span>
      </template>
    </el-table-column>
    <template #empty>
      <el-empty description="暂无数据" />
    </template>
  </el-table>
</template>

<script setup>
import { computed } from 'vue'

const props = defineProps({
  data: { type: Array, default: () => [] },
  columns: { type: Array, required: true },
  highlightRow: { type: String, default: '' }, // 基于哪个列判断是否高亮
  highlightValueColumn: { type: String, default: '' } // 哪个值列需要正负值着色
})

const tableClass = computed(() => ({
  'data-table-highlight': props.highlightRow
}))

function getNestedValue(obj, path) {
  if (!path || !obj) return undefined
  const keys = path.split('.')
  let value = obj
  for (const key of keys) {
    if (value === null || value === undefined) return undefined
    value = value[key]
  }
  return value
}

function getValueClass(value, row) {
  if (value === null || value === undefined) return ''
  if (props.highlightRow && row[props.highlightRow]) return 'is-best-row'
  if (props.highlightValueColumn) {
    if (value > 0) return 'positive'
    if (value < 0) return 'negative'
  }
  return ''
}

function formatValue(value, formatter, row) {
  if (value === null || value === undefined) return '-'
  if (formatter && typeof formatter === 'function') {
    return formatter(value, row)
  }
  return value
}
</script>

<style scoped>
:deep(.el-table) {
  font-size: 13px;
}

:deep(.el-table__header-wrapper) {
  background-color: #1e293b;
}

:deep(.el-table__header th) {
  background-color: #0f172a;
  color: #f8fafc;
  font-weight: 600;
}

:deep(.el-table__row) {
  background-color: #1e293b;

  &:hover {
    background-color: #334155;
  }
}

.data-table-highlight :deep(.is-best-row) {
  background: rgba(99, 102, 241, 0.1) !important;

  &:hover {
    background: rgba(99, 102, 241, 0.2) !important;
  }
}

:deep(.positive) {
  color: #10b981;
  font-weight: 500;
}

:deep(.negative) {
  color: #ef4444;
  font-weight: 500;
}

.excess-highlight {
  background: rgba(16, 185, 129, 0.15) !important;
}
</style>
