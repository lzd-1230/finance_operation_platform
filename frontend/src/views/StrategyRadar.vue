<template>
  <div class="strategy-radar-page">
    <header class="page-header">
      <h1>策略雷达</h1>
      <p class="subtitle">用模板策略扫描指定交易日，找出当天触发买卖信号的股票</p>
    </header>

    <el-row :gutter="20">
      <el-col :span="7">
        <el-card>
          <template #header>
            <div class="card-header-title">扫描配置</div>
          </template>

          <el-form label-position="top">
            <el-form-item label="模板策略">
              <div
                ref="templatePickerRef"
                class="template-picker"
                :class="{ open: templatePickerOpen }"
              >
                <button
                  class="template-picker-trigger"
                  type="button"
                  @click="templatePickerOpen = !templatePickerOpen"
                >
                  <span class="template-picker-main">
                    <span class="template-picker-name">{{ selectedTemplate?.name || '选择策略' }}</span>
                    <span class="template-picker-desc">{{ selectedTemplate?.description || '请选择一个模板策略' }}</span>
                  </span>
                  <span class="template-picker-caret">⌄</span>
                </button>

                <div v-if="templatePickerOpen" class="template-picker-menu">
                  <button
                    v-for="tpl in templates"
                    :key="tpl.template_id"
                    type="button"
                    class="template-picker-option"
                    :class="{ active: tpl.template_id === selectedTemplateId }"
                    @click="selectTemplate(tpl.template_id)"
                  >
                    <span class="template-option-main">
                      <span class="template-option-name">{{ tpl.name }}</span>
                      <span class="template-param-count">{{ getTemplateParamCount(tpl) }} 参数</span>
                    </span>
                    <span class="template-option-desc">{{ tpl.description }}</span>
                  </button>
                </div>
              </div>
            </el-form-item>

            <StrategyParamForm
              v-if="selectedTemplate"
              :schema="selectedTemplate.param_schema || []"
              v-model="strategyParams"
            />

            <el-divider />

            <el-form-item label="扫描日期">
              <el-date-picker v-model="form.scan_date" type="date" value-format="YYYY-MM-DD" style="width: 100%" />
              <div class="form-help">默认今天；若当天无行情，后端使用不晚于该日期的最新交易日</div>
            </el-form-item>
            <el-form-item label="并发数">
              <el-input-number v-model="form.concurrency" :min="1" :max="8" style="width: 100%" />
            </el-form-item>
            <el-form-item label="最少历史K线数">
              <el-input-number v-model="form.min_trading_days" :min="30" :step="10" style="width: 100%" />
              <div class="form-help">用于剔除上市太短或数据不完整的股票；250 约等于扫描日前一年历史，不是回测天数</div>
            </el-form-item>
            <el-form-item label="扫描数量">
              <el-input-number v-model="form.max_stocks" :min="0" :step="100" style="width: 100%" />
              <div class="form-help">0 表示扫描全部已下载股票</div>
            </el-form-item>

            <div class="actions">
              <el-button type="primary" :loading="starting" :disabled="!canStart" @click="startScan">
                启动扫描
              </el-button>
              <el-button v-if="isRunning" @click="cancelScan">取消</el-button>
            </div>
          </el-form>
        </el-card>
      </el-col>

      <el-col :span="17">
        <el-card style="margin-bottom: 20px">
          <template #header>
            <div class="card-header-title">扫描进度</div>
          </template>
          <RadarProgressPanel :status="status" />
        </el-card>

        <template v-if="result">
          <el-card class="signal-summary-card">
            <div class="signal-summary">
              <div>
                <div class="summary-label">扫描日期</div>
                <div class="summary-value">{{ result.summary?.scan_date || status?.scan_date || form.scan_date }}</div>
              </div>
              <div>
                <div class="summary-label">触发买入</div>
                <div class="summary-value buy">{{ result.summary?.signal_counts?.BUY || 0 }}</div>
              </div>
              <div>
                <div class="summary-label">触发卖出</div>
                <div class="summary-value sell">{{ result.summary?.signal_counts?.SELL || 0 }}</div>
              </div>
              <div>
                <div class="summary-label">命中数量</div>
                <div class="summary-value">{{ result.summary?.matched_count ?? result.ranking?.length ?? 0 }}</div>
              </div>
              <div>
                <div class="summary-label">未触发</div>
                <div class="summary-value muted">{{ result.summary?.no_match_count ?? status?.no_match ?? 0 }}</div>
              </div>
            </div>
          </el-card>

          <el-card>
            <template #header>
              <div class="result-head">
                <div>
                  <div class="card-header-title">当日触发列表</div>
                  <div class="result-help">只展示扫描日最新K线触发 BUY/SELL 的股票；未触发 HOLD 不进入列表</div>
                </div>
                <el-button size="small" @click="refreshResult">刷新</el-button>
              </div>
            </template>
            <RadarRankingTable :items="result.ranking || []" mode="signal" />
          </el-card>
        </template>

        <el-card v-else>
          <el-empty description="启动策略雷达后展示当天触发买卖点的股票" :image-size="90" />
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup>
import { computed, onBeforeUnmount, onMounted, reactive, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { strategyRadarApi, ruleBacktestApi, dataApi } from '../api/index'
import StrategyParamForm from '../components/rule-backtest/StrategyParamForm.vue'
import RadarProgressPanel from '../components/rule-backtest/RadarProgressPanel.vue'
import RadarRankingTable from '../components/rule-backtest/RadarRankingTable.vue'

const templates = ref([])
const selectedTemplateId = ref('')
const selectedTemplate = ref(null)
const strategyParams = ref({})
const templatePickerOpen = ref(false)
const templatePickerRef = ref(null)
const status = ref(null)
const result = ref(null)
const starting = ref(false)
const stockNameMap = ref({})
let pollTimer = null
const RADAR_ACTIVE_SESSION_KEY = 'strategyRadarActiveSessionId'

function todayString() {
  const d = new Date()
  const y = d.getFullYear()
  const m = String(d.getMonth() + 1).padStart(2, '0')
  const day = String(d.getDate()).padStart(2, '0')
  return `${y}-${m}-${day}`
}

const form = reactive({
  scan_date: todayString(),
  concurrency: 4,
  min_trading_days: 250,
  max_stocks: 0,
})

const canStart = computed(() => Boolean(selectedTemplate.value && !starting.value))
const isRunning = computed(() => ['running', 'cancelling'].includes(status.value?.status))

async function loadTemplates() {
  const res = await ruleBacktestApi.listTemplates()
  templates.value = res.templates || []
  if (!selectedTemplateId.value && templates.value.length > 0) {
    selectedTemplateId.value = templates.value[0].template_id
    onTemplateChange(selectedTemplateId.value)
  }
}

function onTemplateChange(templateId) {
  selectedTemplate.value = templates.value.find(t => t.template_id === templateId) || null
  const params = {}
  const rawSchema = selectedTemplate.value?.param_schema || []
  const fields = Array.isArray(rawSchema)
    ? rawSchema
    : Object.entries(rawSchema).map(([name, meta]) => ({
        name,
        ...(meta && typeof meta === 'object' ? meta : { default: meta })
      }))
  for (const field of fields) {
    params[field.name] = field.default ?? (field.type === 'int' ? field.min ?? 5 : 0.1)
  }
  strategyParams.value = params
}

function selectTemplate(templateId) {
  if (selectedTemplateId.value === templateId) {
    templatePickerOpen.value = false
    return
  }
  selectedTemplateId.value = templateId
  onTemplateChange(templateId)
  templatePickerOpen.value = false
}

function getTemplateParamCount(template) {
  const schema = template?.param_schema || []
  if (Array.isArray(schema)) return schema.length
  if (schema && typeof schema === 'object') return Object.keys(schema).length
  return 0
}

async function startScan() {
  if (!selectedTemplate.value) return
  starting.value = true
  result.value = null
  try {
    const payload = {
      scan_mode: 'signal_scan',
      strategy: {
        source_type: 'template',
        template_id: selectedTemplate.value.template_id,
        params: { ...strategyParams.value }
      },
      universe: {
        stock_codes: [],
        min_trading_days: form.min_trading_days,
        max_stocks: form.max_stocks || null
      },
      date_range: {
        scan_date: form.scan_date
      },
      execution: {
        price_mode: 'next_open',
        fee_rate: 0.0003,
        stamp_tax_rate: 0.001,
        slippage_rate: 0.0005,
        position_mode: 'all_in_all_out',
        lot_size: 100
      },
      concurrency: form.concurrency
    }
    status.value = await strategyRadarApi.start(payload)
    rememberSession(status.value?.session_id)
    ElMessage.success('策略雷达已启动')
    startPolling()
  } catch (e) {
    ElMessage.error(e.response?.data?.detail || e.message || '启动失败')
  } finally {
    starting.value = false
  }
}

function startPolling() {
  stopPolling()
  pollTimer = window.setInterval(refreshStatus, 1500)
  refreshStatus()
}

function stopPolling() {
  if (pollTimer) {
    window.clearInterval(pollTimer)
    pollTimer = null
  }
}

async function refreshStatus() {
  if (!status.value?.session_id) return
  try {
    status.value = await strategyRadarApi.getStatus(status.value.session_id)
    rememberSession(status.value?.session_id)
    if (!isRunning.value) {
      stopPolling()
      await refreshResult()
    }
  } catch (e) {
    stopPolling()
  }
}

async function refreshResult() {
  if (!status.value?.session_id) return
  const nextResult = await strategyRadarApi.getResult(status.value.session_id)
  result.value = await hydrateRadarResultNames(nextResult)
}

async function hydrateRadarResultNames(rawResult) {
  const ranking = Array.isArray(rawResult?.ranking) ? rawResult.ranking : []
  const missingCodes = [...new Set(
    ranking
      .filter(row => row?.stock_code && !row?.stock_name)
      .map(row => String(row.stock_code).padStart(6, '0'))
  )]

  if (missingCodes.length > 0) {
    try {
      const res = await dataApi.getNames(missingCodes)
      stockNameMap.value = {
        ...stockNameMap.value,
        ...(res?.names || {})
      }
    } catch {
      // 名称只是展示增强，查询失败时保留代码兜底。
    }
  }

  if (!ranking.length) return rawResult
  return {
    ...rawResult,
    ranking: ranking.map(row => {
      const code = row?.stock_code ? String(row.stock_code).padStart(6, '0') : ''
      return {
        ...row,
        stock_name: row?.stock_name || stockNameMap.value[code] || row?.stock_code
      }
    })
  }
}

async function cancelScan() {
  if (!status.value?.session_id) return
  status.value = await strategyRadarApi.cancel(status.value.session_id)
  rememberSession(status.value?.session_id)
}

function rememberSession(sessionId) {
  if (!sessionId) return
  try {
    window.localStorage.setItem(RADAR_ACTIVE_SESSION_KEY, sessionId)
  } catch {
    // localStorage may be unavailable in restricted browser contexts.
  }
}

function forgetSession() {
  try {
    window.localStorage.removeItem(RADAR_ACTIVE_SESSION_KEY)
  } catch {
    // ignore
  }
}

async function restoreSessionById(sessionId) {
  if (!sessionId) return false
  status.value = await strategyRadarApi.getStatus(sessionId)
  rememberSession(status.value?.session_id)
  if (isRunning.value) {
    result.value = null
    startPolling()
  } else {
    await refreshResult()
  }
  return true
}

async function restoreRadarSession() {
  let storedId = ''
  try {
    storedId = window.localStorage.getItem(RADAR_ACTIVE_SESSION_KEY) || ''
  } catch {
    storedId = ''
  }
  if (storedId) {
    try {
      if (await restoreSessionById(storedId)) return
    } catch {
      forgetSession()
    }
  }

  try {
    const res = await strategyRadarApi.listSessions()
    const sessions = res.sessions || []
    const latest = sessions.find(s => ['running', 'cancelling'].includes(s.status)) || sessions[0]
    if (latest?.session_id) {
      await restoreSessionById(latest.session_id)
    }
  } catch {
    // No previous radar session to restore.
  }
}

function handleDocumentClick(event) {
  if (!templatePickerRef.value) return
  if (!templatePickerRef.value.contains(event.target)) {
    templatePickerOpen.value = false
  }
}

onMounted(async () => {
  document.addEventListener('click', handleDocumentClick)
  await loadTemplates()
  await restoreRadarSession()
})

onBeforeUnmount(() => {
  stopPolling()
  document.removeEventListener('click', handleDocumentClick)
})
</script>

<style scoped lang="scss">
.strategy-radar-page {
  padding: 0;
}

.card-header-title {
  font-size: 16px;
  font-weight: 600;
  color: #f8fafc;
}

.actions,
.result-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.form-help {
  margin-top: 6px;
  font-size: 12px;
  color: #64748b;
}

.signal-summary-card {
  margin-bottom: 20px;
}

.signal-summary {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 16px;
}

.summary-label {
  color: #94a3b8;
  font-size: 12px;
  margin-bottom: 6px;
}

.summary-value {
  color: #f8fafc;
  font-size: 22px;
  font-weight: 700;
}

.summary-value.buy {
  color: #ef4444;
}

.summary-value.sell {
  color: #10b981;
}

.summary-value.muted,
.result-help {
  color: #94a3b8;
}

.result-help {
  margin-top: 4px;
  font-size: 12px;
}

.template-picker {
  position: relative;
  width: 100%;
}

.template-picker-trigger {
  width: 100%;
  min-height: 56px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 12px;
  border: 1px solid #334155;
  border-radius: 6px;
  background: #0f172a;
  color: #f8fafc;
  cursor: pointer;
  text-align: left;
  transition: border-color 0.15s ease, background 0.15s ease;
}

.template-picker.open .template-picker-trigger,
.template-picker-trigger:hover {
  border-color: #3b82f6;
  background: #111c31;
}

.template-picker-main {
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 3px;
}

.template-picker-name {
  font-weight: 650;
  line-height: 1.2;
}

.template-picker-desc {
  color: #94a3b8;
  font-size: 12px;
  line-height: 1.35;
  white-space: normal;
}

.template-picker-caret {
  flex: 0 0 auto;
  color: #94a3b8;
  font-size: 18px;
  line-height: 1;
  transition: transform 0.15s ease;
}

.template-picker.open .template-picker-caret {
  transform: rotate(180deg);
}

.template-picker-menu {
  position: absolute;
  z-index: 20;
  left: 0;
  right: 0;
  top: calc(100% + 6px);
  max-height: 320px;
  overflow-y: auto;
  padding: 6px;
  border: 1px solid #334155;
  border-radius: 8px;
  background: #111827;
  box-shadow: 0 18px 40px rgba(0, 0, 0, 0.32);
}

.template-picker-option {
  width: 100%;
  display: block;
  padding: 9px 10px;
  border: 0;
  border-radius: 6px;
  background: transparent;
  color: #f8fafc;
  cursor: pointer;
  text-align: left;
}

.template-picker-option:hover,
.template-picker-option.active {
  background: #1e293b;
}

.template-option-main {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.template-option-name {
  color: #f8fafc;
  font-weight: 600;
}

.template-option-desc {
  display: block;
  margin-top: 3px;
  color: #94a3b8;
  font-size: 12px;
  white-space: normal;
  line-height: 1.4;
}

.template-picker-option.active .template-option-name {
  color: #60a5fa;
}

.template-param-count {
  flex: 0 0 auto;
  color: #93c5fd;
  font-size: 12px;
  padding: 2px 6px;
  border-radius: 999px;
  background: rgba(59, 130, 246, 0.14);
}
</style>
