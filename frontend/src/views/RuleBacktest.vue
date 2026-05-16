<template>
  <div class="rule-backtest-page">
    <header class="page-header">
      <h1>策略回测</h1>
      <p class="subtitle">选择传统技术分析策略，一键回测查看收益表现</p>
    </header>

    <el-row :gutter="20">
      <!-- Left: Strategy Selection -->
      <el-col :span="8">
        <el-card>
          <template #header>
            <div class="card-header-title">策略选择</div>
          </template>
          <el-tabs v-model="strategyTab">
            <el-tab-pane label="模板策略" name="template">
              <StrategyTemplatePanel :current-id="selectedTemplate?.template_id" @select="onTemplateSelect" @delete="onTemplateDelete" />
              <div v-if="paramPresets.length > 0" class="preset-panel">
                <div class="preset-title">参数预设</div>
                <div class="preset-list">
                  <div
                    v-for="preset in paramPresets"
                    :key="preset.id"
                    class="preset-item"
                    :class="{ active: selectedPresetId === preset.id }"
                    @click="applyParamPreset(preset.id)"
                  >
                    <div class="preset-item-info">
                      <span class="preset-item-name">{{ preset.name }}</span>
                      <span v-if="preset.stock_code" class="preset-item-stock">{{ preset.stock_code }}</span>
                    </div>
                    <el-icon class="preset-delete-icon" @click.stop="deleteParamPreset(preset)"><Delete /></el-icon>
                  </div>
                </div>
                <div v-if="selectedPreset?.description" class="preset-desc">
                  {{ selectedPreset.description }}
                </div>
              </div>
              <StrategyParamForm
                v-if="selectedTemplate"
                :schema="selectedTemplate.param_schema || []"
                v-model="strategyParams"
                style="margin-top: 16px"
              />
            </el-tab-pane>
            <el-tab-pane label="自然语言" name="nl" disabled>
              <div style="padding: 40px 0; text-align: center; color: #94a3b8">
                <el-icon :size="40" style="margin-bottom: 12px; opacity: 0.3"><ChatDotRound /></el-icon>
                <div>自然语言策略生成开发中</div>
              </div>
            </el-tab-pane>
          </el-tabs>
        </el-card>
      </el-col>

      <!-- Right: Config + Results -->
      <el-col :span="16">
        <!-- Backtest Config -->
        <el-card style="margin-bottom: 20px">
          <template #header>
            <div class="card-header-title">
              回测配置
              <el-tag v-if="selectedTemplate" type="success" effect="dark" size="small" style="margin-left: 12px">
                当前策略: {{ selectedTemplate.name }}
              </el-tag>
            </div>
          </template>
          <el-form :model="config" label-width="80px" inline>
            <el-form-item label="股票代码">
              <el-input
                v-model="config.stock_code"
                placeholder="如 600019"
                style="width: 140px"
                @change="updateDefaultEndDate(config.stock_code)"
              />
            </el-form-item>
            <el-form-item label="开始日期">
              <el-date-picker
                v-model="config.start_date"
                type="date"
                value-format="YYYY-MM-DD"
                placeholder="选择日期"
                style="width: 160px"
              />
            </el-form-item>
            <el-form-item label="结束日期">
              <el-date-picker
                v-model="config.end_date"
                type="date"
                value-format="YYYY-MM-DD"
                placeholder="选择日期"
                style="width: 160px"
              />
            </el-form-item>
            <el-form-item label="初始资金">
              <el-input-number
                v-model="config.initial_balance"
                :min="10000" :step="10000"
                controls-position="right"
                style="width: 160px"
              />
            </el-form-item>
            <el-form-item>
              <el-button
                type="primary"
                @click="runBacktest"
                :loading="loading"
                :disabled="!canRun"
              >
                {{ loading ? '回测中...' : '运行回测' }}
              </el-button>
            </el-form-item>
          </el-form>

          <!-- Advanced execution config -->
          <el-collapse v-model="advancedOpen" style="margin-top: 8px">
            <el-collapse-item title="高级执行设置" name="exec">
              <el-form :model="config.execution" label-width="90px" inline size="small">
                <el-form-item label="价格模式">
                  <el-select v-model="config.execution.price_mode" style="width: 130px">
                    <el-option label="次日开盘价" value="next_open" />
                    <el-option label="当日收盘价" value="same_close" />
                  </el-select>
                </el-form-item>
                <el-form-item label="手续费率">
                  <el-input-number v-model="config.execution.fee_rate" :min="0" :max="0.01" :step="0.0001" :precision="4" controls-position="right" style="width: 130px" />
                </el-form-item>
                <el-form-item label="印花税率">
                  <el-input-number v-model="config.execution.stamp_tax_rate" :min="0" :max="0.01" :step="0.0001" :precision="4" controls-position="right" style="width: 130px" />
                </el-form-item>
                <el-form-item label="滑点率">
                  <el-input-number v-model="config.execution.slippage_rate" :min="0" :max="0.01" :step="0.0001" :precision="4" controls-position="right" style="width: 130px" />
                </el-form-item>
                <el-form-item label="仓位模式">
                  <el-select v-model="config.execution.position_mode" style="width: 130px">
                    <el-option label="全进全出" value="all_in_all_out" />
                    <el-option label="固定比例" value="fixed_ratio" />
                  </el-select>
                </el-form-item>
                <el-form-item label="手数">
                  <el-input-number v-model="config.execution.lot_size" :min="100" :step="100" controls-position="right" style="width: 130px" />
                </el-form-item>
              </el-form>
            </el-collapse-item>
          </el-collapse>
        </el-card>

        <!-- Error Alert -->
        <el-alert
          v-if="errorMsg"
          :title="errorMsg"
          type="error"
          show-icon
          closable
          @close="errorMsg = ''"
          style="margin-bottom: 20px"
        />

        <!-- Results -->
        <template v-if="result">
          <BacktestMetricCards :metrics="result.metrics" />

          <div class="result-stack">
            <el-card>
              <template #header>
                <div class="card-header-title">收益曲线</div>
              </template>
              <EquityCurveChart :data="result.equity_curve" />
            </el-card>

            <el-card>
              <template #header>
                <div class="card-header-title">K线信号（可执行信号 + 实际成交）</div>
              </template>
              <SignalKlineChart
                :kline="result.kline"
                :signals="result.signals"
                :trades="result.trades"
                :equity-curve="result.equity_curve"
                :initial-balance="config.initial_balance"
              />
            </el-card>

            <el-card>
              <template #header>
                <div class="card-header-title">交易盈亏（已平仓买卖配对）</div>
              </template>
              <TradePnlBarChart :trades="result.trades" />
            </el-card>
          </div>
        </template>

        <!-- Empty state -->
        <div v-else-if="!loading" class="empty-result">
          <el-icon :size="48" style="color: #334155; margin-bottom: 12px"><TrendCharts /></el-icon>
          <div style="color: #64748b; font-size: 15px">选择策略并配置参数后运行回测</div>
        </div>
      </el-col>
    </el-row>
  </div>
</template>

<script setup>
import { ref, reactive, computed, onMounted } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Delete } from '@element-plus/icons-vue'
import { dataApi, ruleBacktestApi } from '../api/index'
import StrategyTemplatePanel from '../components/rule-backtest/StrategyTemplatePanel.vue'
import StrategyParamForm from '../components/rule-backtest/StrategyParamForm.vue'
import BacktestMetricCards from '../components/rule-backtest/BacktestMetricCards.vue'
import TradePnlBarChart from '../components/rule-backtest/TradePnlBarChart.vue'
import EquityCurveChart from '../components/rule-backtest/EquityCurveChart.vue'
import SignalKlineChart from '../components/rule-backtest/SignalKlineChart.vue'

const strategyTab = ref('template')
const selectedTemplate = ref(null)
const strategyParams = ref({})
const selectedPresetId = ref('')
const loading = ref(false)
const errorMsg = ref('')
const result = ref(null)
const advancedOpen = ref([])

const config = reactive({
  stock_code: '600019',
  start_date: '2022-01-01',
  end_date: '',
  initial_balance: 100000,
  execution: {
    price_mode: 'next_open',
    fee_rate: 0.0003,
    stamp_tax_rate: 0.001,
    slippage_rate: 0.0005,
    position_mode: 'all_in_all_out',
    lot_size: 100
  }
})

const canRun = computed(() => {
  return selectedTemplate.value && config.stock_code && config.start_date && config.end_date
})

const paramPresets = computed(() => selectedTemplate.value?.param_presets || [])
const selectedPreset = computed(() => {
  return paramPresets.value.find(preset => preset.id === selectedPresetId.value) || null
})

const latestDateRequestId = ref(0)

function todayDateString() {
  const now = new Date()
  const year = now.getFullYear()
  const month = `${now.getMonth() + 1}`.padStart(2, '0')
  const day = `${now.getDate()}`.padStart(2, '0')
  return `${year}-${month}-${day}`
}

function normalizeDateValue(value) {
  if (!value) return ''
  const raw = String(value).trim()
  const compact = raw.match(/^(\d{4})(\d{2})(\d{2})$/)
  if (compact) return `${compact[1]}-${compact[2]}-${compact[3]}`
  const parsed = new Date(raw)
  if (!Number.isNaN(parsed.getTime())) {
    const year = parsed.getFullYear()
    const month = `${parsed.getMonth() + 1}`.padStart(2, '0')
    const day = `${parsed.getDate()}`.padStart(2, '0')
    return `${year}-${month}-${day}`
  }
  return raw.slice(0, 10)
}

async function updateDefaultEndDate(stockCode = config.stock_code) {
  const code = String(stockCode || '').trim()
  const requestId = latestDateRequestId.value + 1
  latestDateRequestId.value = requestId

  if (!code) {
    config.end_date = todayDateString()
    return
  }

  try {
    const res = await dataApi.getStockData(code, { dataset: 'raw', limit: 100000 })
    if (requestId !== latestDateRequestId.value) return

    const rows = Array.isArray(res?.data) ? res.data : []
    const dates = rows
      .map(row => normalizeDateValue(row['日期'] || row.date || row.Date))
      .filter(Boolean)
      .sort()

    config.end_date = dates[dates.length - 1] || todayDateString()
  } catch {
    if (requestId === latestDateRequestId.value) {
      config.end_date = todayDateString()
    }
  }
}

function normalizeSchema(schema) {
  if (Array.isArray(schema)) return schema
  if (!schema || typeof schema !== 'object') return []
  return Object.entries(schema).map(([name, meta]) => ({
    name,
    ...(meta && typeof meta === 'object' ? meta : { default: meta })
  }))
}

function buildDefaultParams(tpl) {
  const params = {}
  const fields = normalizeSchema(tpl.param_schema || [])
  for (const field of fields) {
    params[field.name] = field.default ?? (field.type === 'int' ? field.min ?? 5 : 0.1)
  }
  return params
}

function setParamsFromPreset(preset, { updateStock = true } = {}) {
  if (!preset) return
  strategyParams.value = { ...(preset.params || {}) }
  selectedPresetId.value = preset.id
  if (updateStock && preset.stock_code) {
    config.stock_code = preset.stock_code
    void updateDefaultEndDate(preset.stock_code)
  }
  result.value = null
  errorMsg.value = ''
}

function onTemplateSelect(tpl) {
  // 检测是否为切换操作（已有选中模板且不是同一个）
  const isSwitching = selectedTemplate.value !== null && selectedTemplate.value?.template_id !== tpl.template_id

  selectedTemplate.value = tpl
  const presets = tpl.param_presets || []
  if (presets.length > 0) {
    setParamsFromPreset(presets[0], { updateStock: true })
  } else {
    selectedPresetId.value = ''
    strategyParams.value = buildDefaultParams(tpl)
  }
  result.value = null
  errorMsg.value = ''

  if (isSwitching) {
    ElMessage.info(`已切换策略: ${tpl.name}，调整参数后点击"运行回测"`)
  }
}

function applyParamPreset(presetId) {
  const preset = paramPresets.value.find(item => item.id === presetId)
  if (!preset) return
  setParamsFromPreset(preset, { updateStock: true })
  ElMessage.success(`已应用参数预设: ${preset.name}`)
}

function onTemplateDelete(templateId) {
  if (selectedTemplate.value?.template_id === templateId) {
    selectedTemplate.value = null
    strategyParams.value = {}
    result.value = null
  }
}

function deleteParamPreset(preset) {
  ElMessageBox.confirm(
    `确定删除参数预设 "${preset.name}"？`,
    '删除预设',
    { confirmButtonText: '删除', cancelButtonText: '取消', type: 'warning' }
  ).then(() => {
    if (selectedTemplate.value && selectedTemplate.value.param_presets) {
      const idx = selectedTemplate.value.param_presets.findIndex(p => p.id === preset.id)
      if (idx >= 0) selectedTemplate.value.param_presets.splice(idx, 1)
    }
    if (selectedPresetId.value === preset.id) {
      selectedPresetId.value = ''
      strategyParams.value = buildDefaultParams(selectedTemplate.value)
    }
    ElMessage.success(`已删除预设: ${preset.name}`)
  }).catch(() => {})
}

async function runBacktest() {
  if (!canRun.value) {
    ElMessage.warning('请先选择策略模板并填写回测配置')
    return
  }

  loading.value = true
  errorMsg.value = ''
  result.value = null

  const payload = {
    stock_code: config.stock_code,
    start_date: config.start_date,
    end_date: config.end_date,
    initial_balance: config.initial_balance,
    execution: { ...config.execution },
    strategy: {
      source_type: 'template',
      template_id: selectedTemplate.value.template_id,
      params: { ...strategyParams.value }
    }
  }

  try {
    const res = await ruleBacktestApi.run(payload)
    if (res.status === 'success') {
      result.value = res
      ElMessage.success('回测完成')
    } else {
      errorMsg.value = res.message || '回测运行失败'
    }
  } catch (e) {
    const msg = e.response?.data?.detail || e.message || '回测请求失败'
    errorMsg.value = msg
  } finally {
    loading.value = false
  }
}

onMounted(() => {
  void updateDefaultEndDate(config.stock_code)
})
</script>

<style scoped lang="scss">
.rule-backtest-page {
  padding: 0;
}

.card-header-title {
  font-size: 16px;
  font-weight: 600;
  color: #f8fafc;
}

.empty-result {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 60px 0;
}

.result-stack {
  display: flex;
  flex-direction: column;
  gap: 20px;
}

.preset-panel {
  margin-top: 16px;
  padding: 14px 16px;
  border: 1px solid #334155;
  border-radius: 8px;
  background: rgba(15, 23, 42, 0.55);
}

.preset-title {
  font-size: 14px;
  font-weight: 600;
  color: #f8fafc;
  margin-bottom: 10px;
}

.preset-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.preset-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 10px 12px;
  border: 1px solid #334155;
  border-radius: 8px;
  cursor: pointer;
  transition: all 0.2s ease;

  &:hover {
    border-color: rgba(99, 102, 241, 0.4);
    background: rgba(99, 102, 241, 0.05);

    .preset-delete-icon {
      opacity: 1;
    }
  }

  &.active {
    border-color: #6366f1;
    background: rgba(99, 102, 241, 0.15);
  }
}

.preset-item-info {
  display: flex;
  align-items: center;
  gap: 8px;
}

.preset-item-name {
  font-size: 14px;
  font-weight: 500;
  color: #f8fafc;
}

.preset-item-stock {
  font-size: 12px;
  color: #94a3b8;
  background: rgba(148, 163, 184, 0.1);
  padding: 1px 6px;
  border-radius: 4px;
}

.preset-delete-icon {
  font-size: 14px;
  color: #64748b;
  opacity: 0;
  transition: all 0.2s ease;
  padding: 3px;
  border-radius: 4px;
  flex-shrink: 0;

  &:hover {
    color: #f87171;
    background: rgba(248, 113, 113, 0.1);
  }
}

.preset-desc {
  margin-top: 8px;
  font-size: 12px;
  line-height: 1.5;
  color: #94a3b8;
}
</style>
