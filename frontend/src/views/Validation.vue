<template>
  <div class="validation-page">
    <header class="page-header">
      <h1>模型验证</h1>
      <p>验证模型预测准确性与获取明日交易建议</p>
    </header>

    <div class="grid grid-2">
      <!-- Configuration -->
      <div class="card">
        <div class="card-header">
          <h3>验证配置</h3>
        </div>
        
        <el-form :model="config" label-width="100px">
          <el-form-item label="Agent类型">
            <el-radio-group v-model="config.agent_type">
              <el-radio-button value="ppo">PPO Agent</el-radio-button>
              <el-radio-button value="llm">LLM Agent</el-radio-button>
            </el-radio-group>
          </el-form-item>

          <el-divider />

          <template v-if="config.agent_type === 'ppo'">
          <el-form-item label="选择模型">
            <el-select 
              v-model="config.model_path" 
              placeholder="选择已训练的模型"
              style="width: 100%"
              :loading="loadingModels"
            >
              <el-option-group
                v-for="(models, envName) in groupedModels"
                :key="envName"
                :label="envName"
              >
                <el-option
                  v-for="model in models"
                  :key="model.path"
                  :label="model.name"
                  :value="model.path"
                />
              </el-option-group>
            </el-select>
          </el-form-item>
          
          <el-form-item label="股票代码">
            <el-select 
              v-model="config.stock_code" 
              placeholder="选择股票"
              style="width: 100%"
              :loading="loadingStocks"
            >
              <el-option
                v-for="stock in localStocks"
                :key="stock.code"
                :label="`${stock.code} (${stock.rows}条)`"
                :value="stock.code"
              />
            </el-select>
          </el-form-item>
          
          <el-form-item label="序列长度">
            <el-input-number v-model="config.seq_length" :min="5" :max="100" />
          </el-form-item>
          
          <el-form-item label="预测数量">
            <el-input-number v-model="config.num_predictions" :min="20" :max="500" :step="10" />
          </el-form-item>
          
          <el-divider content-position="left">持仓信息（用于明日预测）</el-divider>
          
          <el-form-item label="当前资金">
            <el-input-number v-model="config.current_balance" :min="0" :step="10000" style="width: 100%" />
          </el-form-item>
          
          <el-form-item label="当前持股">
            <el-input-number v-model="config.current_stock_owned" :min="0" :step="100" style="width: 100%" />
          </el-form-item>
          
          <el-form-item label="复权类型">
            <el-select v-model="config.adjust" style="width: 100%">
              <el-option label="前复权 (推荐)" value="qfq" />
              <el-option label="后复权" value="hfq" />
              <el-option label="不复权" value="" />
            </el-select>
            <div style="color: #94a3b8; font-size: 12px; margin-top: 4px;">
              请选择与模型训练时相同的复权类型
            </div>
          </el-form-item>
          
          <el-form-item label="策略模式">
            <div style="display: flex; align-items: center; justify-content: space-between; width: 100%;">
              <el-switch
                v-model="config.deterministic"
                active-text="确定性"
                inactive-text="随机性"
                inline-prompt
                style="--el-switch-on-color: #13ce66; --el-switch-off-color: #ff4949"
              />
              <el-tooltip content="确定性：使用均值输出（回测标准）。随机性：包含探索噪声（模拟训练）。" placement="top">
                <el-icon class="info-icon" style="margin-left: 8px; color: #94a3b8; cursor: pointer;"><InfoFilled /></el-icon>
              </el-tooltip>
            </div>
          </el-form-item>

          <el-form-item label="不确定性">
            <div style="display: flex; align-items: center; justify-content: space-between; width: 100%;">
              <el-switch
                v-model="config.uncertainty_enabled"
                active-text="启用"
                inactive-text="禁用"
                inline-prompt
                style="--el-switch-on-color: #6366f1; --el-switch-off-color: #94a3b8"
              />
              <el-tooltip content="启用不确定性估计：通过扰动输入评估模型置信度，高不确定性时自动缩减动作幅度。与回测页面逻辑一致。" placement="top">
                <el-icon class="info-icon" style="margin-left: 8px; color: #94a3b8; cursor: pointer;"><InfoFilled /></el-icon>
              </el-tooltip>
            </div>
          </el-form-item>

          <template v-if="config.uncertainty_enabled">
            <el-form-item label="惩罚系数">
              <div style="width: 100%;">
                <el-slider
                  v-model="config.uncertainty_shrink_factor"
                  :min="0"
                  :max="5"
                  :step="0.1"
                  show-input
                  :input-size="'small'"
                />
                <div style="font-size: 11px; color: #94a3b8; margin-top: 4px;">
                  调整动作 = 原动作 × (1 - {{ config.uncertainty_shrink_factor }} × 不确定度)
                </div>
              </div>
            </el-form-item>

            <el-collapse accordion style="margin-bottom: 12px;">
              <el-collapse-item title="高级参数" name="advanced">
                <el-form-item label="扰动比例" label-width="100px">
                  <el-input-number
                    v-model="config.uncertainty_perturbation_ratio"
                    :min="0.001"
                    :max="0.2"
                    :step="0.001"
                    :precision="3"
                    style="width: 100%"
                  />
                </el-form-item>

                <el-form-item label="扰动次数" label-width="100px">
                  <el-input-number
                    v-model="config.uncertainty_num_perturbations"
                    :min="5"
                    :max="100"
                    :step="5"
                    style="width: 100%"
                  />
                </el-form-item>
              </el-collapse-item>
            </el-collapse>
          </template>
          </template>

          <template v-else>
            <el-form-item label="LLM配置">
              <div style="display: flex; align-items: center; gap: 8px; width: 100%;">
                <el-select
                  v-model="config.llm_profile_id"
                  placeholder="选择配置"
                  style="flex: 1;"
                >
                  <el-option
                    v-for="profile in llmProfiles"
                    :key="profile.id"
                    :label="profile.name"
                    :value="profile.id"
                  />
                </el-select>
                <el-button
                  type="primary"
                  size="small"
                  @click="editProfile"
                >编辑</el-button>
                <el-button
                  type="success"
                  size="small"
                  @click="createProfile"
                >新建</el-button>
              </div>
            </el-form-item>

            <el-form-item label="故障策略">
              <el-radio-group v-model="config.llm_failure_policy">
                <el-radio-button value="fail_fast">快速失败</el-radio-button>
                <el-radio-button value="continue">继续运行</el-radio-button>
              </el-radio-group>
            </el-form-item>

            <el-form-item label="Debug模式">
              <el-switch v-model="config.debug_mode" />
            </el-form-item>
          </template>

          <el-form-item>
            <el-button
              v-if="config.agent_type === 'ppo'"
              type="primary"
              @click="runHistoryPrediction"
              :loading="predicting"
              :disabled="!config.model_path || !config.stock_code"
            >
              <el-icon><DataAnalysis /></el-icon>
              历史验证
            </el-button>
            <el-button
              v-if="config.agent_type === 'ppo'"
              type="success"
              @click="predictTomorrow"
              :loading="predictingNext"
              :disabled="!config.model_path || !config.stock_code"
            >
              <el-icon><TrendCharts /></el-icon>
              预测明日
            </el-button>
            <el-button
              v-if="config.agent_type === 'llm'"
              type="warning"
              @click="startLlmValidation"
              :loading="llmValidating"
              :disabled="!config.stock_code || !config.llm_profile_id"
            >
              <el-icon><DataAnalysis /></el-icon>
              开始LLM验证
            </el-button>
          </el-form-item>
        </el-form>

        <LlmProfileDialog
          v-model:visible="showProfileDialog"
          :profile-id="editingProfileId"
          :mode="profileDialogMode"
          @saved="onProfileSaved"
          @deleted="onProfileDeleted"
        />
      </div>

      <!-- Tomorrow Prediction Result -->
      <div class="card">
        <div class="card-header">
          <h3>明日交易建议</h3>
          <div style="display: flex; align-items: center; gap: 8px;">
            <el-tag v-if="tomorrowResult" :type="getActionTagType(tomorrowResult.action_type)">
              {{ tomorrowResult.action_description }}
            </el-tag>
            <el-tag v-if="tomorrowResult && tomorrowResult.confidence_level" :type="getConfidenceTagType(tomorrowResult.confidence_level)" size="small">
              {{ getConfidenceLabel(tomorrowResult.confidence_level) }}
            </el-tag>
          </div>
        </div>
        
        <div v-if="!tomorrowResult && !predictingNext" class="empty-state">
          <el-icon :size="48" color="#64748b"><TrendCharts /></el-icon>
          <p>点击"预测明日"获取交易建议</p>
        </div>
        
        <div v-else-if="predictingNext" class="loading-state">
          <el-icon :size="48" class="spinning"><Loading /></el-icon>
          <p>正在获取最新数据并预测...</p>
        </div>
        
        <div v-else class="tomorrow-result">
          <div class="result-header">
            <div class="stock-info">
              <span class="stock-code">{{ tomorrowResult.stock_code }}</span>
              <span class="price">¥{{ tomorrowResult.latest_price?.toFixed(2) }}</span>
            </div>
            <div class="update-time">
              数据更新至: {{ tomorrowResult.data_updated_to }}
              <el-tag size="small" type="info" style="margin-left: 8px;">{{ tomorrowResult.adjust_name }}</el-tag>
            </div>
          </div>
          
          <div class="action-card" :class="tomorrowResult.action_type">
            <div class="action-icon">
              <el-icon :size="48">
                <Top v-if="tomorrowResult.action_type === 'buy'" />
                <Bottom v-else-if="tomorrowResult.action_type === 'sell'" />
                <Minus v-else />
              </el-icon>
            </div>
            <div class="action-info">
              <h2>{{ tomorrowResult.action_description }}</h2>
              <div class="trade-detail" v-if="tomorrowResult.suggested_trade">
                <p v-if="tomorrowResult.suggested_trade.shares > 0">
                  建议{{ tomorrowResult.suggested_trade.action }}
                  <strong>{{ tomorrowResult.suggested_trade.shares }}</strong> 股
                </p>
                <p v-if="tomorrowResult.suggested_trade.estimated_cost">
                  预计花费: ¥{{ tomorrowResult.suggested_trade.estimated_cost.toLocaleString() }}
                </p>
                <p v-if="tomorrowResult.suggested_trade.estimated_value">
                  预计所得: ¥{{ tomorrowResult.suggested_trade.estimated_value.toLocaleString() }}
                </p>
                <p v-if="tomorrowResult.suggested_trade.reason">
                  {{ tomorrowResult.suggested_trade.reason }}
                </p>
              </div>
              <div class="uncertainty-info" v-if="tomorrowResult.uncertainty !== undefined && config.uncertainty_enabled">
                <el-progress
                  :percentage="Math.round((1 - tomorrowResult.uncertainty) * 100)"
                  :color="getConfidenceColor(tomorrowResult.confidence_level)"
                  :stroke-width="8"
                  style="width: 150px; display: inline-block;"
                />
                <span style="margin-left: 8px; font-size: 12px; color: #94a3b8;">
                  置信度 {{ Math.round((1 - tomorrowResult.uncertainty) * 100) }}%
                </span>
              </div>
            </div>
          </div>
          
          <div class="disclaimer">
            <el-icon><Warning /></el-icon>
            {{ tomorrowResult.confidence_note }}
          </div>
        </div>
      </div>
    </div>

    <!-- History Prediction Results -->
    <div v-if="historyResult" class="card" style="margin-top: 24px;">
      <div class="card-header">
        <h3>历史预测验证</h3>
        <div class="accuracy-badge" :class="historyResult.accuracy >= 50 ? 'good' : 'bad'">
          准确率: {{ historyResult.accuracy }}%
        </div>
      </div>

      <div class="grid grid-3" style="margin-bottom: 24px;">
        <div class="stat-card">
          <div class="stat-value">{{ historyResult.total_predictions }}</div>
          <div class="stat-label">预测次数</div>
        </div>
        <div class="stat-card" :class="historyResult.accuracy >= 50 ? 'positive' : 'negative'">
          <div class="stat-value">{{ historyResult.accuracy }}%</div>
          <div class="stat-label">准确率</div>
        </div>
        <div class="stat-card">
          <div class="stat-value">{{ actionStats.buyCount }}</div>
          <div class="stat-label">买入次数</div>
        </div>
      </div>

      <!-- Uncertainty Statistics -->
      <div v-if="historyResult.uncertainty_stats && historyResult.uncertainty_stats.enabled" class="uncertainty-stats" style="margin-bottom: 24px;">
        <div class="card-header" style="padding: 0 0 12px 0;">
          <h4 style="margin: 0; font-size: 14px; color: #94a3b8;">不确定性统计</h4>
        </div>
        <div class="grid grid-3">
          <div class="stat-card mini">
            <div class="stat-value" style="color: #10b981;">{{ historyResult.uncertainty_stats.high_confidence_count }}</div>
            <div class="stat-label">高置信度</div>
          </div>
          <div class="stat-card mini">
            <div class="stat-value" style="color: #f59e0b;">{{ historyResult.uncertainty_stats.medium_confidence_count }}</div>
            <div class="stat-label">中置信度</div>
          </div>
          <div class="stat-card mini">
            <div class="stat-value" style="color: #ef4444;">{{ historyResult.uncertainty_stats.low_confidence_count }}</div>
            <div class="stat-label">低置信度</div>
          </div>
        </div>
        <div style="margin-top: 12px; font-size: 12px; color: #64748b;">
          平均不确定性: {{ (historyResult.uncertainty_stats.avg_uncertainty * 100).toFixed(1) }}% |
          最大: {{ (historyResult.uncertainty_stats.max_uncertainty * 100).toFixed(1) }}% |
          最小: {{ (historyResult.uncertainty_stats.min_uncertainty * 100).toFixed(1) }}%
        </div>
      </div>
      
      <!-- Prediction Chart -->
      <div class="chart-container" style="height: 400px;">
        <v-chart :option="predictionChartOption" autoresize />
      </div>
    </div>

    <!-- LLM Validation Results -->
    <div v-if="llmValidationResult" class="card" style="margin-top: 24px;">
      <div class="card-header">
        <h3>LLM验证结果</h3>
        <el-tag :type="llmValidationResult.metrics?.directional_accuracy >= 50 ? 'success' : 'warning'">
          准确率: {{ llmValidationResult.metrics?.directional_accuracy?.toFixed(1) }}%
        </el-tag>
      </div>

      <div class="grid grid-4" style="margin-bottom: 24px;">
        <!-- 方向准确率 -->
        <div class="stat-card" :class="llmValidationResult.metrics?.directional_accuracy >= 50 ? 'positive' : 'negative'">
          <div class="stat-value">{{ llmValidationResult.metrics?.directional_accuracy?.toFixed(1) }}%</div>
          <div class="stat-label">方向准确率</div>
        </div>

        <!-- Action-Return相关性 -->
        <div class="stat-card">
          <div class="stat-value">{{ llmValidationResult.metrics?.action_return_correlation?.toFixed(3) || 'N/A' }}</div>
          <div class="stat-label">Action-Return相关性</div>
        </div>

        <!-- 假设收益率 -->
        <div class="stat-card" :class="(llmValidationResult.metrics?.hypothetical_return || 0) >= 0 ? 'positive' : 'negative'">
          <div class="stat-value">{{ (llmValidationResult.metrics?.hypothetical_return || 0).toFixed(2) }}%</div>
          <div class="stat-label">假设收益率</div>
        </div>

        <!-- Buy & Hold收益率 -->
        <div class="stat-card" :class="(llmValidationResult.metrics?.buy_hold_return || 0) >= 0 ? 'positive' : 'negative'">
          <div class="stat-value">{{ (llmValidationResult.metrics?.buy_hold_return || 0).toFixed(2) }}%</div>
          <div class="stat-label">Buy & Hold</div>
        </div>

        <!-- 买入次数 -->
        <div class="stat-card positive">
          <div class="stat-value">{{ llmValidationResult.metrics?.buy_count || 0 }}</div>
          <div class="stat-label">买入次数</div>
        </div>

        <!-- 卖出次数 -->
        <div class="stat-card negative">
          <div class="stat-value">{{ llmValidationResult.metrics?.sell_count || 0 }}</div>
          <div class="stat-label">卖出次数</div>
        </div>

        <!-- 持仓次数 -->
        <div class="stat-card">
          <div class="stat-value">{{ llmValidationResult.metrics?.hold_count || 0 }}</div>
          <div class="stat-label">持仓次数</div>
        </div>

        <!-- 总步数 -->
        <div class="stat-card">
          <div class="stat-value">{{ llmValidationResult.metrics?.total_steps || 0 }}</div>
          <div class="stat-label">总步数</div>
        </div>
      </div>

      <!-- LLM失败统计 -->
      <div v-if="llmValidationResult.metrics?.llm_failure_total > 0" class="llm-failure-stats" style="margin-bottom: 16px;">
        <div class="card-header" style="padding: 0 0 12px 0;">
          <h4 style="margin: 0; font-size: 14px; color: #94a3b8;">LLM调用统计</h4>
        </div>
        <div class="grid grid-3">
          <div class="stat-card mini">
            <div class="stat-value" style="color: #ef4444;">{{ llmValidationResult.metrics?.llm_failure_total || 0 }}</div>
            <div class="stat-label">总失败次数</div>
          </div>
          <div class="stat-card mini">
            <div class="stat-value" style="color: #f59e0b;">{{ llmValidationResult.metrics?.llm_fallback_hold_count || 0 }}</div>
            <div class="stat-label">降级Hold次数</div>
          </div>
          <div class="stat-card mini">
            <div class="stat-value" style="color: #10b981;">{{ llmValidationResult.metrics?.llm_success_count || 0 }}</div>
            <div class="stat-label">成功次数</div>
          </div>
        </div>
      </div>

      <!-- 动作分布图表 -->
      <div v-if="llmValidationResult.metrics?.action_distribution" class="action-distribution">
        <div class="card-header" style="padding: 0 0 12px 0;">
          <h4 style="margin: 0; font-size: 14px; color: #94a3b8;">动作分布</h4>
        </div>
        <div class="chart-container" style="height: 200px;">
          <v-chart :option="actionDistributionChartOption" autoresize />
        </div>
      </div>
    </div>

    <!-- Prediction Details Table -->
    <div v-if="historyResult" class="card" style="margin-top: 24px;">
      <div class="card-header">
        <h3>预测详情</h3>
        <span class="text-secondary">共 {{ historyResult.predictions.length }} 条记录</span>
      </div>
      
      <el-scrollbar height="400px">
        <table class="data-table">
          <thead>
            <tr>
              <th>日期</th>
              <th>价格</th>
              <th>预测动作</th>
              <th v-if="config.uncertainty_enabled">置信度</th>
              <th>实际涨跌</th>
              <th>结果</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="pred in [...historyResult.predictions].reverse()" :key="pred.index">
              <td>{{ pred.date }}</td>
              <td>
                <span v-if="getPredPrice(pred) !== null">¥{{ getPredPrice(pred).toFixed(2) }}</span>
                <span v-else>-</span>
              </td>
              <td>
                <el-tag :type="getActionTagType(pred.action_type)" size="small">
                  {{ getPredActionDescription(pred) }}
                </el-tag>
              </td>
              <td v-if="config.uncertainty_enabled">
                <el-tag v-if="pred.confidence_level" :type="getConfidenceTagType(pred.confidence_level)" size="small">
                  {{ getConfidenceLabel(pred.confidence_level) }}
                </el-tag>
                <span v-else>-</span>
              </td>
              <td :class="pred.actual_change >= 0 ? 'text-green' : 'text-red'">
                {{ pred.actual_change !== null ? (pred.actual_change >= 0 ? '+' : '') + pred.actual_change.toFixed(2) + '%' : '-' }}
              </td>
              <td>
                <el-icon v-if="isPredictionCorrect(pred)" color="#10b981"><SuccessFilled /></el-icon>
                <el-icon v-else color="#64748b"><CircleClose /></el-icon>
              </td>
            </tr>
          </tbody>
        </table>
      </el-scrollbar>
    </div>

    <!-- LLM Validation Progress Dialog -->
    <el-dialog
      v-model="showValidationProgress"
      title="LLM验证进度"
      width="1000px"
      :close-on-click-modal="false"
      :show-close="!llmValidating"
    >
      <div class="progress-content">
        <div class="progress-header">
          <el-tag type="warning">LLM Validation</el-tag>
          <span>{{ validationProgress.current_date }}</span>
          <span>{{ validationProgress.current_step }} / {{ validationProgress.total_steps }} 步</span>
        </div>

        <el-progress
          :percentage="validationProgress.progress_percent"
          :stroke-width="16"
        />

        <div class="progress-stats">
          <span>已用时间: {{ formatTime(validationProgress.elapsed_time) }}</span>
          <span>预计剩余: {{ formatTime(validationProgress.estimated_remaining) }}</span>
          <span>平均决策: {{ validationProgress.avg_step_time_ms.toFixed(1) }}ms</span>
        </div>

        <!-- Step Logs -->
        <div class="step-log-area" ref="validationLogContainerRef">
          <div v-for="step in validationStepLogs" :key="step.stepId" class="step-log-item">
            <div class="step-header" @click="toggleValidationStep(step.stepId)">
              <el-icon>
                <ArrowDown v-if="expandedValidationSteps.includes(step.stepId)" />
                <ArrowRight v-else />
              </el-icon>
              <span class="step-title">Step {{ step.stepId }}</span>
              <span class="step-timestamp">{{ step.timestamp }}</span>
              <el-tag v-if="step.actionType" :type="getActionTagType(step.actionType)" size="small">
                {{ step.actionType === 'buy' ? '买入' : step.actionType === 'sell' ? '卖出' : '持仓' }}
              </el-tag>
            </div>
            <div v-show="expandedValidationSteps.includes(step.stepId)" class="step-content">
              <div v-if="step.input" class="log-section">
                <div class="log-label">输入:</div>
                <pre class="log-content">{{ step.input }}</pre>
              </div>
              <div v-if="step.streaming" class="log-section">
                <div class="log-label">推理过程:</div>
                <pre class="log-content streaming">{{ step.streaming }}</pre>
              </div>
              <div v-if="step.output" class="log-section">
                <div class="log-label">输出:</div>
                <pre class="log-content">{{ step.output }}</pre>
              </div>
              <div v-if="step.action" class="log-section">
                <div class="log-label">决策:</div>
                <div class="action-result">{{ step.action }}</div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <template #footer>
        <el-button @click="closeValidationProgress">关闭</el-button>
        <el-button
          type="danger"
          @click="cancelValidation"
          :loading="cancellingValidation"
          :disabled="!llmValidating"
        >
          取消验证
        </el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, nextTick } from 'vue'
import { ElMessage } from 'element-plus'
import {
  DataAnalysis, TrendCharts, Loading, Warning,
  Top, Bottom, Minus, SuccessFilled, CircleClose, InfoFilled,
  ArrowDown, ArrowRight
} from '@element-plus/icons-vue'
import { validationApi, modelsApi, dataApi, llmApi, createValidationSSE } from '../api/index'
import LlmProfileDialog from '../components/LlmProfileDialog.vue'

// Configuration
const config = ref({
  model_path: '',
  stock_code: '',
  seq_length: 60,
  num_predictions: 100,
  current_balance: 10000,
  current_stock_owned: 5000,
  adjust: 'qfq',
  deterministic: true,
  uncertainty_enabled: true,
  uncertainty_shrink_factor: 1.0,
  uncertainty_perturbation_ratio: 0.02,
  uncertainty_num_perturbations: 10,
  agent_type: 'ppo',
  llm_profile_id: '',
  llm_failure_policy: 'fail_fast',
  debug_mode: false,
  compare_with_ppo: false
})

// LLM Profiles
const llmProfiles = ref([])
const loadingProfiles = ref(false)
const showProfileDialog = ref(false)
const editingProfileId = ref('')
const profileDialogMode = ref('create')

// Data
const models = ref([])
const localStocks = ref([])
const loadingModels = ref(false)
const loadingStocks = ref(false)

// Results
const predicting = ref(false)
const predictingNext = ref(false)
const historyResult = ref(null)
const tomorrowResult = ref(null)
const llmValidationResult = ref(null)

// LLM Validation
const llmValidating = ref(false)
const validationSessionId = ref('')
const validationWebSocket = ref(null)
const validationProgress = ref({
  current_step: 0,
  total_steps: 0,
  progress_percent: 0,
  current_date: '',
  elapsed_time: 0,
  estimated_remaining: 0,
  step_time_ms: 0,
  avg_step_time_ms: 0,
  llm_failure_total: 0,
  llm_failure_consecutive: 0,
  llm_fallback_hold_count: 0,
  llm_last_error: ''
})
const showValidationProgress = ref(false)
const cancellingValidation = ref(false)

// Step logs for LLM
const validationStepLogs = ref([])
const expandedValidationSteps = ref([])
const validationLogContainerRef = ref(null)

// Computed
const groupedModels = computed(() => {
  const groups = {}
  for (const model of models.value) {
    const envName = model.env_name || 'Default'
    if (!groups[envName]) {
      groups[envName] = []
    }
    groups[envName].push(model)
  }
  return groups
})

const actionStats = computed(() => {
  if (!historyResult.value?.predictions) return { buyCount: 0, sellCount: 0, holdCount: 0 }
  
  const preds = historyResult.value.predictions
  return {
    buyCount: preds.filter(p => p.action_type === 'buy').length,
    sellCount: preds.filter(p => p.action_type === 'sell').length,
    holdCount: preds.filter(p => p.action_type === 'hold').length
  }
})

const actionDistributionChartOption = computed(() => {
  if (!llmValidationResult.value?.metrics?.action_distribution) return {}

  const dist = llmValidationResult.value.metrics.action_distribution
  const data = [
    { value: dist.buy || 0, name: '买入', itemStyle: { color: '#10b981' } },
    { value: dist.sell || 0, name: '卖出', itemStyle: { color: '#ef4444' } },
    { value: dist.hold || 0, name: '持仓', itemStyle: { color: '#6366f1' } }
  ]

  return {
    tooltip: {
      trigger: 'item',
      formatter: '{b}: {c} ({d}%)'
    },
    legend: {
      orient: 'vertical',
      left: 'left',
      textStyle: { color: '#94a3b8' }
    },
    series: [
      {
        type: 'pie',
        radius: ['40%', '70%'],
        avoidLabelOverlap: false,
        itemStyle: {
          borderRadius: 10,
          borderColor: '#1e293b',
          borderWidth: 2
        },
        label: {
          show: true,
          formatter: '{b}: {c}'
        },
        data
      }
    ]
  }
})

const predictionChartOption = computed(() => {
  if (!historyResult.value?.predictions) return {}
  
  const preds = historyResult.value.predictions
  
  // Create a map for quick lookup of prediction by date
  const predMap = {}
  preds.forEach(p => { predMap[p.date] = p })
  
  return {
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      formatter: (params) => {
        if (!params || params.length === 0) return ''
        const date = params[0].axisValue
        const pred = predMap[date]
        if (!pred) return ''

        let html = `<div style="font-weight:bold">${date}</div>`
        const priceVal = getPredPrice(pred)
        html += priceVal !== null ? `<div>价格: ¥${priceVal.toFixed(2)}</div>` : `<div>价格: -</div>`

        const actionColor = pred.action_type === 'buy' ? '#10b981' :
                           pred.action_type === 'sell' ? '#ef4444' : '#94a3b8'
        html += `<div style="color:${actionColor}">${pred.action_description}</div>`

        // 显示不确定度/置信度
        if (pred.uncertainty !== undefined) {
          const confidence = Math.round((1 - pred.uncertainty) * 100)
          const confColor = confidence >= 80 ? '#10b981' : confidence >= 50 ? '#f59e0b' : '#ef4444'
          html += `<div style="color:${confColor}">置信度: ${confidence}%</div>`
        }

        if (pred.actual_change !== null) {
          const changeColor = pred.actual_change >= 0 ? '#10b981' : '#ef4444'
          const sign = pred.actual_change >= 0 ? '+' : ''
          html += `<div style="color:${changeColor}">次日: ${sign}${pred.actual_change.toFixed(2)}%</div>`
        }
        return html
      }
    },
    legend: {
      data: ['价格', '买入信号', '卖出信号'],
      textStyle: { color: '#94a3b8' }
    },
    xAxis: {
      type: 'category',
      data: preds.map(p => p.date),
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8', rotate: 45, interval: Math.floor(preds.length / 10) }
    },
    yAxis: {
      type: 'value',
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' },
      splitLine: { lineStyle: { color: '#334155' } }
    },
    series: [
      {
        name: '价格',
        type: 'line',
        data: preds.map(p => getPredPrice(p)),
        smooth: true,
        lineStyle: { color: '#6366f1', width: 2 },
        itemStyle: { color: '#6366f1' },
        symbol: 'none'
      },
      {
        name: '买入信号',
        type: 'scatter',
        data: preds.filter(p => p.action_type === 'buy').map(p => ({
          value: [p.date, p.price],
          name: p.action_description
        })),
        itemStyle: { color: '#10b981' },
        symbolSize: 12,
        symbol: 'triangle'
      },
      {
        name: '卖出信号',
        type: 'scatter',
        data: preds.filter(p => p.action_type === 'sell').map(p => ({
          value: [p.date, p.price],
          name: p.action_description
        })),
        itemStyle: { color: '#ef4444' },
        symbolSize: 12,
        symbol: 'pin'
      }
    ]
  }
})

// Methods
const loadModels = async () => {
  loadingModels.value = true
  try {
    models.value = await modelsApi.list() || []
  } catch (e) {
    console.error('Failed to load models:', e)
  } finally {
    loadingModels.value = false
  }
}

const loadStocks = async () => {
  loadingStocks.value = true
  try {
    const result = await validationApi.availableData()
    localStocks.value = result.stocks || []
    if (localStocks.value.length > 0 && !config.value.stock_code) {
      config.value.stock_code = localStocks.value[0].code
    }
  } catch (e) {
    console.error('Failed to load stocks:', e)
  } finally {
    loadingStocks.value = false
  }
}

// Load LLM Profiles
const loadLlmProfiles = async () => {
  loadingProfiles.value = true
  try {
    const result = await llmApi.listProfiles()
    llmProfiles.value = result.profiles || []
  } catch (e) {
    console.error('Failed to load LLM profiles:', e)
  } finally {
    loadingProfiles.value = false
  }
}

// Profile dialog handlers
const createProfile = () => {
  editingProfileId.value = ''
  profileDialogMode.value = 'create'
  showProfileDialog.value = true
}

const editProfile = () => {
  editingProfileId.value = config.value.llm_profile_id
  profileDialogMode.value = 'edit'
  showProfileDialog.value = true
}

const onProfileSaved = (profile) => {
  loadLlmProfiles()
  if (profileDialogMode.value === 'create') {
    config.value.llm_profile_id = profile.id
  }
}

const onProfileDeleted = () => {
  loadLlmProfiles()
  config.value.llm_profile_id = ''
}

const handleValidationComplete = (data) => {
  llmValidating.value = false
  if (data.metrics) {
    llmValidationResult.value = {
      status: data.status,
      metrics: data.metrics
    }
  }
  ElMessage.success('LLM验证完成')
}

const formatTime = (seconds) => {
  if (!seconds || seconds < 0) return '0s'
  const mins = Math.floor(seconds / 60)
  const secs = Math.floor(seconds % 60)
  if (mins > 0) {
    return `${mins}m ${secs}s`
  }
  return `${secs}s`
}

const startLlmValidation = async () => {
  if (!config.value.stock_code) {
    ElMessage.warning('请选择股票')
    return
  }
  if (!config.value.llm_profile_id) {
    ElMessage.warning('请选择LLM配置')
    return
  }

  llmValidating.value = true
  validationStepLogs.value = []
  expandedValidationSteps.value = []

  try {
    // 获取选中的profile配置
    const profile = llmProfiles.value.find(p => p.id === config.value.llm_profile_id)
    if (!profile) {
      throw new Error('LLM配置未找到')
    }

    const requestConfig = {
      stock_code: config.value.stock_code,
      seq_length: config.value.seq_length,
      initial_balance: config.value.current_balance,
      llm_config: {
        api_key: profile.api_key || '',
        api_base_url: profile.api_base_url,
        model: profile.model,
        temperature: profile.temperature,
        include_history_days: profile.include_history_days
      },
      llm_failure_policy: config.value.llm_failure_policy,
      debug_mode: config.value.debug_mode,
      compare_with_ppo: config.value.compare_with_ppo,
      model_path: config.value.compare_with_ppo ? config.value.model_path : null
    }

    const result = await validationApi.startLlmValidation(requestConfig)
    validationSessionId.value = result.session_id
    showValidationProgress.value = true

    // 连接SSE
    connectValidationSSE(result.session_id)

    ElMessage.success('LLM验证已启动')
  } catch (e) {
    ElMessage.error('启动验证失败: ' + (e.response?.data?.detail || e.message))
    llmValidating.value = false
  }
}

const connectValidationSSE = (sessionId) => {
  validationWebSocket.value = createValidationSSE(sessionId, {
    onProgress: (data) => {
      validationProgress.value = {
        ...validationProgress.value,
        current_step: data.current_step,
        total_steps: data.total_steps,
        progress_percent: data.progress_percent,
        current_date: data.current_date,
        elapsed_time: data.elapsed_time,
        estimated_remaining: data.estimated_remaining,
        step_time_ms: data.step_time_ms || 0,
        avg_step_time_ms: data.avg_step_time_ms || 0,
        llm_failure_total: data.validation_info?.llm_failure_total || 0,
        llm_failure_consecutive: data.validation_info?.llm_failure_consecutive || 0,
        llm_fallback_hold_count: data.validation_info?.llm_fallback_hold_count || 0,
        llm_last_error: data.validation_info?.llm_last_error || ''
      }

      // 处理日志
      if (data.logs && data.logs.length > 0) {
        updateValidationStepLogs(data.logs)
      }

      // 处理流式输出
      if (data.streaming_chunks && data.streaming_chunks.length > 0) {
        updateValidationStreamingChunks(data.streaming_chunks)
      }
    },
    onComplete: (data) => {
      llmValidating.value = false
      if (data.metrics) {
        llmValidationResult.value = {
          status: data.status,
          metrics: data.metrics
        }
      }
      ElMessage.success('LLM验证完成')
    },
    onError: (error) => {
      console.error('Validation SSE error:', error)
      ElMessage.error('SSE连接错误')
    },
    onClose: () => {
      llmValidating.value = false
    }
  })
}

const updateValidationStepLogs = (logs) => {
  for (const log of logs) {
    const stepId = log.step_id || log.step || 1
    let step = validationStepLogs.value.find(s => s.stepId === stepId)

    if (!step) {
      step = {
        stepId,
        timestamp: new Date().toLocaleTimeString(),
        input: '',
        output: '',
        streaming: '',
        action: '',
        actionType: ''
      }
      validationStepLogs.value.push(step)
      // 自动展开新步骤
      if (!expandedValidationSteps.value.includes(stepId)) {
        expandedValidationSteps.value.push(stepId)
      }
    }

    if (log.type === 'input') {
      step.input = log.content
    } else if (log.type === 'output') {
      step.output = log.content
    } else if (log.type === 'action') {
      step.action = log.content.action || log.content
      step.actionType = log.content.action_type || 'hold'
    }
  }

  // 限制日志数量
  if (validationStepLogs.value.length > 200) {
    validationStepLogs.value = validationStepLogs.value.slice(-200)
  }
}

const updateValidationStreamingChunks = (chunks) => {
  for (const chunk of chunks) {
    const stepId = chunk.step_id || chunk.step || 1
    let step = validationStepLogs.value.find(s => s.stepId === stepId)

    if (!step) {
      step = {
        stepId,
        timestamp: new Date().toLocaleTimeString(),
        input: '',
        output: '',
        streaming: '',
        action: '',
        actionType: ''
      }
      validationStepLogs.value.push(step)
    }

    step.streaming += chunk.content || ''
  }

  // Auto-scroll to bottom
  nextTick(() => {
    if (validationLogContainerRef.value) {
      validationLogContainerRef.value.scrollTop = validationLogContainerRef.value.scrollHeight
    }
  })
}

const cancelValidation = async () => {
  if (!validationSessionId.value) return

  cancellingValidation.value = true
  try {
    await validationApi.cancelValidation(validationSessionId.value)
    ElMessage.success('已请求取消验证')
  } catch (e) {
    ElMessage.error('取消失败: ' + (e.response?.data?.detail || e.message))
  } finally {
    cancellingValidation.value = false
  }
}

const closeValidationProgress = () => {
  showValidationProgress.value = false
  if (validationWebSocket.value) {
    validationWebSocket.value.close()
    validationWebSocket.value = null
  }
}

const toggleValidationStep = (stepId) => {
  const idx = expandedValidationSteps.value.indexOf(stepId)
  if (idx > -1) {
    expandedValidationSteps.value.splice(idx, 1)
  } else {
    expandedValidationSteps.value.push(stepId)
  }
}

const runHistoryPrediction = async () => {
  if (!config.value.model_path || !config.value.stock_code) {
    ElMessage.warning('请选择模型和股票')
    return
  }
  
  predicting.value = true
  historyResult.value = null
  
  try {
    const result = await validationApi.predictHistory({
      model_path: config.value.model_path,
      stock_code: config.value.stock_code,
      seq_length: config.value.seq_length,
      num_predictions: config.value.num_predictions,
      deterministic: config.value.deterministic,
      uncertainty_enabled: config.value.uncertainty_enabled,
      uncertainty_shrink_factor: config.value.uncertainty_shrink_factor,
      uncertainty_perturbation_ratio: config.value.uncertainty_perturbation_ratio,
      uncertainty_num_perturbations: config.value.uncertainty_num_perturbations
    })
    
    historyResult.value = result
    ElMessage.success(`验证完成，准确率: ${result.accuracy}%`)
  } catch (e) {
    ElMessage.error('验证失败: ' + (e.response?.data?.detail || e.message))
  } finally {
    predicting.value = false
  }
}

const predictTomorrow = async () => {
  if (!config.value.model_path || !config.value.stock_code) {
    ElMessage.warning('请选择模型和股票')
    return
  }
  
  predictingNext.value = true
  tomorrowResult.value = null
  
  try {
    const result = await validationApi.predictNext({
      model_path: config.value.model_path,
      stock_code: config.value.stock_code,
      seq_length: config.value.seq_length,
      current_balance: config.value.current_balance,
      current_stock_owned: config.value.current_stock_owned,
      adjust: config.value.adjust,
      deterministic: config.value.deterministic,
      uncertainty_enabled: config.value.uncertainty_enabled,
      uncertainty_shrink_factor: config.value.uncertainty_shrink_factor,
      uncertainty_perturbation_ratio: config.value.uncertainty_perturbation_ratio,
      uncertainty_num_perturbations: config.value.uncertainty_num_perturbations
    })
    
    tomorrowResult.value = result
    ElMessage.success('预测完成')
  } catch (e) {
    ElMessage.error('预测失败: ' + (e.response?.data?.detail || e.message))
  } finally {
    predictingNext.value = false
  }
}

const getActionTagType = (actionType) => {
  switch (actionType) {
    case 'buy': return 'success'
    case 'sell': return 'danger'
    default: return 'info'
  }
}

const getPredPrice = (pred) => {
  if (pred && pred.price !== undefined && pred.price !== null) return pred.price
  if (pred && pred.close !== undefined && pred.close !== null) return pred.close
  if (pred && pred.current_close !== undefined && pred.current_close !== null) return pred.current_close
  return null
}

const getPredActionDescription = (pred) => {
  if (pred && pred.action_description) return pred.action_description
  switch (pred?.action_type) {
    case 'buy': return '买入'
    case 'sell': return '卖出'
    default: return '持仓'
  }
}

const getConfidenceTagType = (level) => {
  switch (level) {
    case 'high': return 'success'
    case 'medium': return 'warning'
    case 'low': return 'danger'
    default: return 'info'
  }
}

const getConfidenceLabel = (level) => {
  switch (level) {
    case 'high': return '高置信度'
    case 'medium': return '中置信度'
    case 'low': return '低置信度'
    default: return level
  }
}

const getConfidenceColor = (level) => {
  switch (level) {
    case 'high': return '#10b981'
    case 'medium': return '#f59e0b'
    case 'low': return '#ef4444'
    default: return '#6366f1'
  }
}

const isPredictionCorrect = (pred) => {
  if (pred.actual_direction === null) return false
  if (pred.action_type === 'buy' && pred.actual_direction === 'up') return true
  if (pred.action_type === 'sell' && pred.actual_direction === 'down') return true
  if (pred.action_type === 'hold' && Math.abs(pred.actual_change) < 0.5) return true
  return false
}

onMounted(async () => {
  await Promise.all([loadModels(), loadStocks(), loadLlmProfiles()])
})
</script>

<style scoped lang="scss">
.empty-state, .loading-state {
  text-align: center;
  padding: 40px 20px;
  color: #94a3b8;
  
  .el-icon {
    margin-bottom: 12px;
  }
  
  .spinning {
    animation: spin 1s linear infinite;
  }
}

@keyframes spin {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}

.tomorrow-result {
  .result-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 20px;
    
    .stock-info {
      .stock-code {
        font-size: 18px;
        font-weight: 600;
        margin-right: 12px;
      }
      .price {
        font-size: 24px;
        font-weight: 700;
        color: #6366f1;
      }
    }
    
    .update-time {
      color: #64748b;
      font-size: 12px;
    }
  }
  
  .action-card {
    display: flex;
    align-items: center;
    padding: 24px;
    border-radius: 12px;
    margin-bottom: 16px;
    
    &.buy {
      background: linear-gradient(135deg, rgba(16, 185, 129, 0.2), rgba(16, 185, 129, 0.05));
      border: 1px solid rgba(16, 185, 129, 0.3);
      
      .action-icon { color: #10b981; }
    }
    
    &.sell {
      background: linear-gradient(135deg, rgba(239, 68, 68, 0.2), rgba(239, 68, 68, 0.05));
      border: 1px solid rgba(239, 68, 68, 0.3);
      
      .action-icon { color: #ef4444; }
    }
    
    &.hold {
      background: linear-gradient(135deg, rgba(99, 102, 241, 0.2), rgba(99, 102, 241, 0.05));
      border: 1px solid rgba(99, 102, 241, 0.3);
      
      .action-icon { color: #6366f1; }
    }
    
    .action-icon {
      margin-right: 20px;
    }
    
    .action-info {
      h2 {
        font-size: 20px;
        margin-bottom: 8px;
      }
      
      .trade-detail {
        color: #94a3b8;
        font-size: 14px;
        
        p { margin: 4px 0; }
        strong { color: #fff; }
      }
    }
  }
  
  .disclaimer {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 12px;
    background: rgba(234, 179, 8, 0.1);
    border: 1px solid rgba(234, 179, 8, 0.3);
    border-radius: 8px;
    color: #eab308;
    font-size: 12px;
  }
}

.accuracy-badge {
  padding: 4px 12px;
  border-radius: 20px;
  font-weight: 600;
  
  &.good {
    background: rgba(16, 185, 129, 0.2);
    color: #10b981;
  }
  
  &.bad {
    background: rgba(239, 68, 68, 0.2);
    color: #ef4444;
  }
}

.text-green { color: #10b981; }
.text-red { color: #ef4444; }
.text-secondary { color: #94a3b8; font-size: 14px; }

.uncertainty-info {
  margin-top: 12px;
  display: flex;
  align-items: center;
}

.uncertainty-stats {
  background: rgba(99, 102, 241, 0.1);
  border: 1px solid rgba(99, 102, 241, 0.2);
  border-radius: 8px;
  padding: 16px;
}

.llm-failure-stats {
  background: rgba(239, 68, 68, 0.05);
  border: 1px solid rgba(239, 68, 68, 0.2);
  border-radius: 8px;
  padding: 16px;
}

.action-distribution {
  background: rgba(99, 102, 241, 0.05);
  border: 1px solid rgba(99, 102, 241, 0.2);
  border-radius: 8px;
  padding: 16px;
}

.stat-card.mini {
  padding: 12px;

  .stat-value {
    font-size: 20px;
  }

  .stat-label {
    font-size: 11px;
  }
}

:deep(.el-divider__text) {
  background: #1e293b;
  color: #94a3b8;
  font-size: 12px;
}

// LLM Validation Progress Dialog Styles
.progress-content {
  .progress-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 16px;
    padding: 12px;
    background: rgba(99, 102, 241, 0.1);
    border-radius: 8px;

    span {
      color: #94a3b8;
      font-size: 14px;
    }
  }

  .progress-stats {
    display: flex;
    justify-content: space-between;
    margin-top: 12px;
    padding: 12px;
    background: rgba(30, 41, 59, 0.5);
    border-radius: 8px;

    span {
      color: #94a3b8;
      font-size: 13px;
    }
  }

  .step-log-area {
    margin-top: 16px;
    max-height: 400px;
    overflow-y: auto;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 12px;
    background: rgba(15, 23, 42, 0.5);

    .step-log-item {
      margin-bottom: 8px;
      border: 1px solid #334155;
      border-radius: 6px;
      overflow: hidden;

      .step-header {
        display: flex;
        align-items: center;
        gap: 8px;
        padding: 10px 12px;
        background: rgba(30, 41, 59, 0.8);
        cursor: pointer;
        transition: background 0.2s;

        &:hover {
          background: rgba(51, 65, 85, 0.8);
        }

        .step-title {
          font-weight: 600;
          color: #e2e8f0;
          flex: 1;
        }

        .step-timestamp {
          color: #64748b;
          font-size: 12px;
          margin-right: 8px;
        }
      }

      .step-content {
        padding: 12px;
        background: rgba(15, 23, 42, 0.3);

        .log-section {
          margin-bottom: 12px;

          &:last-child {
            margin-bottom: 0;
          }

          .log-label {
            color: #64748b;
            font-size: 11px;
            margin-bottom: 4px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
          }

          .log-content {
            background: rgba(30, 41, 59, 0.5);
            padding: 10px;
            border-radius: 4px;
            color: #e2e8f0;
            font-size: 12px;
            white-space: pre-wrap;
            word-break: break-word;
            max-height: 200px;
            overflow-y: auto;

            &.streaming {
              color: #10b981;
              border-left: 3px solid #10b981;
            }
          }

          .action-result {
            background: rgba(99, 102, 241, 0.2);
            padding: 10px;
            border-radius: 4px;
            color: #e2e8f0;
            font-size: 13px;
            font-weight: 500;
          }
        }
      }
    }
  }
}
</style>
