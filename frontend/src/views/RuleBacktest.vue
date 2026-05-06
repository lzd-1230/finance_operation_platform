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
              <StrategyTemplatePanel @select="onTemplateSelect" />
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
            <div class="card-header-title">回测配置</div>
          </template>
          <el-form :model="config" label-width="80px" inline>
            <el-form-item label="股票代码">
              <el-input v-model="config.stock_code" placeholder="如 600019" style="width: 140px" />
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

          <el-card>
            <el-tabs v-model="resultTab">
              <el-tab-pane label="收益曲线" name="equity">
                <EquityCurveChart :data="result.equity_curve" />
              </el-tab-pane>
              <el-tab-pane label="K线信号" name="kline">
                <SignalKlineChart :kline="result.kline" :signals="result.signals" />
              </el-tab-pane>
              <el-tab-pane label="交易明细" name="trades">
                <TradeListTable :trades="result.trades" />
              </el-tab-pane>
            </el-tabs>
          </el-card>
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
import { ref, reactive, computed } from 'vue'
import { ElMessage } from 'element-plus'
import { ruleBacktestApi } from '../api/index'
import StrategyTemplatePanel from '../components/rule-backtest/StrategyTemplatePanel.vue'
import StrategyParamForm from '../components/rule-backtest/StrategyParamForm.vue'
import BacktestMetricCards from '../components/rule-backtest/BacktestMetricCards.vue'
import TradeListTable from '../components/rule-backtest/TradeListTable.vue'
import EquityCurveChart from '../components/rule-backtest/EquityCurveChart.vue'
import SignalKlineChart from '../components/rule-backtest/SignalKlineChart.vue'

const strategyTab = ref('template')
const selectedTemplate = ref(null)
const strategyParams = ref({})
const loading = ref(false)
const errorMsg = ref('')
const result = ref(null)
const resultTab = ref('equity')
const advancedOpen = ref([])

const config = reactive({
  stock_code: '600019',
  start_date: '2022-01-01',
  end_date: '2024-12-31',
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

function onTemplateSelect(tpl) {
  selectedTemplate.value = tpl
  // Initialize params from schema defaults
  const params = {}
  for (const field of (tpl.param_schema || [])) {
    params[field.name] = field.default ?? (field.type === 'int' ? field.min ?? 5 : 0.1)
  }
  strategyParams.value = params
  result.value = null
  errorMsg.value = ''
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
      resultTab.value = 'equity'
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
</style>
