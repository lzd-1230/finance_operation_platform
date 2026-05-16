<template>
  <div class="backtest-page">
    <header class="page-header">
      <h1>交互式回测</h1>
      <p>在K线图上选择时间范围进行回测分析</p>
    </header>

    <div class="grid grid-3">
      <!-- Configuration -->
      <div class="card">
        <div class="card-header">
          <h3>回测配置</h3>
        </div>

        <!-- Running Backtests Recovery Section -->
        <div v-if="runningBacktests.length > 0" class="running-backtests-section">
          <div class="section-header">
            <el-icon><VideoPlay /></el-icon>
            <span>正在进行的回测 ({{ runningBacktests.length }})</span>
          </div>
          <el-collapse v-model="runningCollapseActive" class="running-collapse">
            <!-- PPO回测组 -->
            <el-collapse-item name="ppo" v-if="ppoRunningBacktests.length > 0">
              <template #title>
                <el-tag type="primary" size="small">PPO</el-tag>
                <span style="margin-left: 8px;">PPO回测 ({{ ppoRunningBacktests.length }})</span>
              </template>
              <div class="running-list">
                <div
                  v-for="bt in ppoRunningBacktests"
                  :key="bt.session_id"
                  class="running-item"
                  @click="restoreBacktest(bt)"
                >
                  <div class="running-item-header">
                    <el-tag type="primary" size="small">PPO</el-tag>
                    <span class="session-id">{{ bt.session_id }}</span>
                  </div>
                  <div class="running-item-progress">
                    <el-progress
                      :percentage="bt.progress_percent"
                      :stroke-width="8"
                      :show-text="false"
                    />
                  </div>
                  <div class="running-item-info">
                    <span>Step {{ bt.current_step }}/{{ bt.total_steps }}</span>
                    <span>{{ bt.current_date }}</span>
                  </div>
                </div>
              </div>
            </el-collapse-item>

            <!-- LLM回测组 -->
            <el-collapse-item name="llm" v-if="llmRunningBacktests.length > 0">
              <template #title>
                <el-tag type="warning" size="small">LLM</el-tag>
                <span style="margin-left: 8px;">LLM回测 ({{ llmRunningBacktests.length }})</span>
              </template>
              <div class="running-list">
                <div
                  v-for="bt in llmRunningBacktests"
                  :key="bt.session_id"
                  class="running-item"
                  @click="restoreBacktest(bt)"
                >
                  <div class="running-item-header">
                    <el-tag type="warning" size="small">LLM</el-tag>
                    <span class="session-id">{{ bt.session_id }}</span>
                    <el-button
                      v-if="bt.status === 'stale'"
                      size="small"
                      type="primary"
                      @click.stop="resumeBacktest(bt.session_id)"
                      class="resume-btn"
                    >
                      继续回测
                    </el-button>
                    <el-button
                      text
                      size="small"
                      type="primary"
                      @click.stop="viewSystemPrompt(bt)"
                      class="view-prompt-btn"
                    >
                      查看Prompt
                    </el-button>
                  </div>
                  <div class="running-item-progress">
                    <el-progress
                      :percentage="bt.progress_percent"
                      :stroke-width="8"
                      :show-text="false"
                    />
                  </div>
                  <div class="running-item-info">
                    <span>Step {{ bt.current_step }}/{{ bt.total_steps }}</span>
                    <span>{{ bt.current_date }}</span>
                  </div>
                </div>
              </div>
            </el-collapse-item>
          </el-collapse>
        </div>

        <!-- History Backtests Section -->
        <div v-if="backtestHistory.length > 0" class="history-backtests-section">
          <div class="section-header">
            <el-icon><Clock /></el-icon>
            <span>历史回测 ({{ backtestHistory.length }})</span>
            <el-button text size="small" @click="loadBacktestHistory(true)" :loading="loadingHistory">
              刷新
            </el-button>
          </div>
          <div class="history-list">
            <div
              v-for="bt in backtestHistory.slice(0, 5)"
              :key="bt.session_id"
              class="history-item"
              @click="viewHistoryBacktest(bt)"
            >
              <div class="history-item-header">
                <el-tag :type="bt.agent_type === 'llm' ? 'warning' : 'primary'" size="small">
                  {{ bt.agent_type === 'llm' ? 'LLM' : 'PPO' }}
                </el-tag>
                <span class="stock-code">{{ bt.stock_code }}</span>
                <span class="session-time">{{ formatDateTime(bt.end_time || bt.start_time) }}</span>
                <el-button
                  text
                  size="small"
                  type="danger"
                  class="history-delete-btn"
                  @click.stop="deleteHistoryBacktest(bt.session_id)"
                >
                  删除
                </el-button>
              </div>

              <!-- Session ID行 -->
              <div class="session-id-row">
                <span class="session-id-label">Session:</span>
                <span class="session-id-text" :title="bt.session_id">
                  {{ formatSessionId(bt.session_id) }}
                </span>
                <el-button
                  text
                  size="small"
                  :icon="DocumentCopy"
                  @click.stop="copySessionId(bt.session_id)"
                  class="copy-btn"
                  title="复制Session ID"
                >
                </el-button>

                <!-- LLM回测专属：查看System Prompt按钮 -->
                <el-button
                  v-if="bt.agent_type === 'llm'"
                  text
                  size="small"
                  type="primary"
                  @click.stop="viewSystemPrompt(bt)"
                  class="view-prompt-btn"
                >
                  查看Prompt
                </el-button>
              </div>

              <div class="history-item-metrics">
                <span :class="(bt.metrics?.total_return || 0) >= 0 ? 'positive' : 'negative'">
                  {{ (bt.metrics?.total_return || 0) >= 0 ? '+' : '' }}{{ bt.metrics?.total_return?.toFixed(2) || '0.00' }}%
                </span>
                <span class="trading-days">{{ bt.metrics?.trading_days || 0 }}天</span>
              </div>
            </div>
          </div>
        </div>

        <el-form :model="config" label-width="90px" size="small">
          <!-- Agent Type Selection (TOP PRIORITY) -->
          <el-form-item label="Agent类型">
            <el-radio-group v-model="config.agent_type" size="small">
              <el-radio-button value="ppo">PPO Agent</el-radio-button>
              <el-radio-button value="llm">LLM Agent</el-radio-button>
            </el-radio-group>
          </el-form-item>

          <!-- 回测配置预设 -->
          <el-form-item label="配置预设">
            <div style="display: flex; align-items: center; gap: 8px; width: 100%;">
              <el-select
                v-model="selectedPresetId"
                placeholder="选择预设快速填充..."
                style="flex: 1;"
                clearable
                @change="(val) => val && applyPreset(val)"
              >
                <el-option
                  v-for="preset in backtestPresets"
                  :key="preset.id"
                  :label="preset.name"
                  :value="preset.id"
                >
                  <div style="display: flex; justify-content: space-between; align-items: center; width: 100%;">
                    <span>{{ preset.name }}</span>
                    <el-button
                      v-if="!preset.builtin"
                      text
                      type="danger"
                      size="small"
                      :icon="Delete"
                      style="padding: 0 4px; margin-left: 8px;"
                      @click.stop="deletePreset(preset.id, $event)"
                    />
                  </div>
                </el-option>
              </el-select>
              <el-tooltip content="保存当前配置为预设" placement="top">
                <el-button
                  type="primary"
                  size="small"
                  :icon="FolderAdd"
                  circle
                  @click="saveCurrentAsPreset"
                />
              </el-tooltip>
            </div>
          </el-form-item>

          <el-divider />

          <!-- PPO-specific settings -->
          <template v-if="config.agent_type === 'ppo'">
            <el-form-item label="选择模型">
              <el-select
                v-model="config.model_path"
                placeholder="选择模型"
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
          </template>

          <!-- LLM-specific settings -->
          <template v-else>
            <el-form-item label="LLM配置">
              <div style="display: flex; align-items: center; gap: 8px; width: 100%;">
                <el-select
                  v-model="config.llm_profile_id"
                  placeholder="选择配置"
                  style="flex: 1;"
                  :loading="loadingProfiles"
                >
                  <el-option
                    v-for="profile in llmProfiles"
                    :key="profile.id"
                    :label="profile.name"
                    :value="profile.id"
                  >
                    <span>{{ profile.name }}</span>
                    <span style="float: right; color: #94a3b8; font-size: 11px;">
                      {{ profile.model }}
                    </span>
                  </el-option>
                </el-select>
                <el-button
                  v-if="config.llm_profile_id"
                  type="primary"
                  size="small"
                  :icon="Edit"
                  circle
                  @click="editProfile"
                />
                <el-button
                  type="success"
                  size="small"
                  :icon="Plus"
                  circle
                  @click="createProfile"
                />
              </div>
            </el-form-item>

            <el-alert
              v-if="selectedLlmProfile"
              :type="selectedLlmProfile.has_api_key ? 'info' : 'warning'"
              :closable="false"
              show-icon
              style="margin-bottom: 12px;"
            >
              <template #title>
                <span style="font-size: 12px;">{{ selectedLlmProfile.model }}</span>
              </template>
              <template #default>
                <span style="font-size: 11px; color: #94a3b8;">
                  {{ selectedLlmProfile.has_api_key ? '已配置API Key' : '需要配置API Key' }}
                  <span v-if="selectedLlmProfile.description"> - {{ selectedLlmProfile.description }}</span>
                </span>
              </template>
            </el-alert>

            <el-alert
              v-else-if="llmProfiles.length === 0"
              type="warning"
              :closable="false"
              show-icon
              style="margin-bottom: 12px;"
            >
              <template #title>
                <span style="font-size: 12px;">未找到LLM配置</span>
              </template>
              <template #default>
                <span style="font-size: 11px;">
                  点击 + 按钮创建新配置
                </span>
              </template>
            </el-alert>
          </template>

          <!-- LLM Debug模式开关 -->
          <template v-if="config.agent_type === 'llm'">
            <el-form-item label="Debug模式">
              <div style="display: flex; align-items: center; justify-content: space-between; width: 100%;">
                <el-switch
                  v-model="config.debug_mode"
                  active-text="开启"
                  inactive-text="关闭"
                  inline-prompt
                  :disabled="isRunning"
                  style="--el-switch-on-color: #13ce66; --el-switch-off-color: #94a3b8"
                />
                <el-tooltip content="开启后将保存完整的prompt、reasoning和技术指标，用于优化提示词" placement="top">
                  <el-icon class="info-icon" style="margin-left: 8px; color: #94a3b8; cursor: pointer;"><InfoFilled /></el-icon>
                </el-tooltip>
              </div>
            </el-form-item>

            <!-- System Prompt 编辑区域 -->
            <el-form-item label="System Prompt">
              <div class="system-prompt-editor">
                <el-input
                  v-model="customSystemPrompt"
                  type="textarea"
                  :rows="6"
                  placeholder="输入自定义 System Prompt，留空使用默认 Prompt"
                  :disabled="isRunning"
                  class="system-prompt-textarea"
                />
                <div class="system-prompt-actions">
                  <el-button
                    size="small"
                    type="primary"
                    :disabled="isRunning"
                    @click="saveSystemPromptToStorage"
                  >
                    保存
                  </el-button>
                  <el-button
                    size="small"
                    :disabled="isRunning || !customSystemPrompt"
                    @click="applyCustomSystemPrompt"
                  >
                    应用
                  </el-button>
                  <el-button
                    size="small"
                    :disabled="isRunning || !customSystemPrompt"
                    @click="clearCustomSystemPrompt"
                  >
                    清除
                  </el-button>
                </div>
              </div>
            </el-form-item>
          </template>

          <el-divider />

          <el-form-item label="股票代码">
            <el-select
              v-model="config.stock_code"
              placeholder="输入代码/名称搜索"
              filterable
              clearable
              :filter-method="filterStockOptions"
              style="width: 100%"
              @visible-change="onStockSelectVisibleChange"
              @change="onStockChange"
            >
              <el-option
                v-for="stock in displayedStockOptions"
                :key="stock.code"
                :label="stock.name ? `${stock.code} - ${stock.name}` : stock.code"
                :value="stock.code"
              />
            </el-select>
          </el-form-item>

          <template v-if="config.agent_type === 'ppo'">
            <el-form-item label="Rule策略">
              <el-select
                v-model="ruleCompareConfig.templateId"
                placeholder="选择对比策略"
                filterable
                :loading="ruleTemplatesLoading"
                style="width: 100%"
                @visible-change="visible => visible && getRuleTemplates()"
                @change="onRuleTemplateChange"
              >
                <el-option
                  v-for="template in ruleTemplates"
                  :key="template.template_id"
                  :label="template.name || template.template_id"
                  :value="template.template_id"
                />
              </el-select>
            </el-form-item>

            <el-form-item label="参数预设">
              <el-select
                v-model="ruleCompareConfig.presetId"
                placeholder="选择对比参数"
                filterable
                clearable
                :disabled="!selectedRuleTemplate"
                style="width: 100%"
                @change="onRulePresetChange"
              >
                <el-option
                  v-for="preset in ruleComparisonPresets"
                  :key="preset.id || preset.name"
                  :label="formatRulePresetLabel(preset)"
                  :value="preset.id"
                />
              </el-select>
            </el-form-item>
          </template>

          <!-- 数据集选择器已移除 - 统一使用 raw 数据 -->
          <el-form-item label="数据集">
            <el-tag type="info">全部数据 (raw)</el-tag>
          </el-form-item>

          <el-divider />
          
          <el-form-item label="初始资金">
            <el-input-number v-model="config.initial_balance" :min="10000" :step="10000" style="width: 100%" />
          </el-form-item>
          
          <el-form-item label="初始持仓">
            <el-input-number v-model="config.initial_stock_owned" :min="0" :step="100" style="width: 100%" />
          </el-form-item>
          
          <el-form-item label="序列长度">
            <el-input-number v-model="config.seq_length" :min="5" :max="100" style="width: 100%" />
          </el-form-item>
          
          <el-form-item label="超时(分钟)">
            <el-input-number v-model="config.timeout_minutes" :min="1" :max="30" :step="1" style="width: 100%" />
          </el-form-item>

          <!-- Uncertainty Parameters (PPO only) -->
          <template v-if="config.agent_type === 'ppo'">
            <el-divider>
              <span style="font-size: 12px; color: #94a3b8;">不确定性建模参数</span>
            </el-divider>

            <el-form-item label="启用不确定性">
              <el-switch v-model="config.uncertainty_enabled" />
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
        </el-form>
        
        <div class="range-info" v-if="selectedRange.start !== null">
          <div class="range-label">选中范围:</div>
          <div class="range-value">
            <template v-if="selectedRange.startDate && selectedRange.endDate">
              {{ selectedRange.startDate }} - {{ selectedRange.endDate }}
              <span class="range-days">({{ selectedRange.dayCount }} 天)</span>
            </template>
            <template v-else>
              第 {{ selectedRange.start }} - {{ selectedRange.end }} 条
              <span class="range-days">({{ selectedRange.end - selectedRange.start }} 天)</span>
            </template>
          </div>
        </div>
        
        <el-button 
          type="primary" 
          @click="runRangeBacktest"
          :loading="running"
          :disabled="!canRunBacktest"
          style="width: 100%; margin-top: 16px;"
        >
          <el-icon><VideoPlay /></el-icon>
          开始回测
        </el-button>
        <el-button
          type="success"
          plain
          @click="runMultiRangeBacktest"
          :loading="multiBacktestRunning"
          :disabled="!canRunMultiBacktest"
          style="width: 100%; margin-top: 10px; margin-left: 0;"
        >
          多区间回测
        </el-button>
        <div class="multi-range-hint" v-if="multiBacktestWindows.length">
          将当前范围拆分为 {{ multiBacktestWindows.length }} 个自然年区间综合评估
        </div>
      </div>

      <!-- Metrics -->
      <div class="card" style="grid-column: span 2;">
        <div class="card-header">
          <h3>回测结果</h3>
          <el-tag v-if="backtestResult" :type="backtestResult.metrics?.total_return >= 0 ? 'success' : 'danger'">
            {{ backtestResult.metrics?.total_return >= 0 ? '+' : '' }}{{ backtestResult.metrics?.total_return }}%
          </el-tag>
        </div>
        
        <div v-if="!backtestResult && !running" class="empty-state">
          <el-icon :size="48"><TrendCharts /></el-icon>
          <p>在下方K线图上拖动选择回测范围，然后点击"开始回测"</p>
        </div>

        <div v-else-if="running && !backtestResult?.metrics" class="loading-state">
          <el-icon :size="48" class="spinning"><Loading /></el-icon>
          <p>正在回测中...</p>
        </div>

        <div v-else class="grid grid-4">
          <div class="stat-card" :class="backtestResult.metrics?.total_return >= 0 ? 'positive' : 'negative'">
            <div class="stat-value">{{ backtestResult.metrics?.total_return }}%</div>
            <div class="stat-label">总收益率</div>
          </div>
          <div class="stat-card negative">
            <div class="stat-value">{{ backtestResult.metrics?.max_drawdown }}%</div>
            <div class="stat-label">最大回撤</div>
          </div>
          <div class="stat-card">
            <div class="stat-value">{{ formatNumber(backtestResult.metrics?.final_asset) }}</div>
            <div class="stat-label">最终资产</div>
          </div>
          <div class="stat-card">
            <div class="stat-value">{{ backtestResult.metrics?.trading_days }}</div>
            <div class="stat-label">交易天数</div>
          </div>
          <div class="stat-card positive">
            <div class="stat-value">{{ backtestResult.metrics?.buy_count }}</div>
            <div class="stat-label">买入次数</div>
          </div>
          <div class="stat-card negative">
            <div class="stat-value">{{ backtestResult.metrics?.sell_count }}</div>
            <div class="stat-label">卖出次数</div>
          </div>
          <div class="stat-card">
            <div class="stat-value" :style="{ color: backtestResult.metrics?.baseline_return >= 0 ? '#22c55e' : '#ef4444' }">
              {{ backtestResult.metrics?.baseline_return?.toFixed(2) }}%
            </div>
            <div class="stat-label">Buy & Hold</div>
          </div>
          <div class="stat-card">
            <div class="stat-value" :style="{ color: backtestResult.metrics?.excess_return >= 0 ? '#22c55e' : '#ef4444' }">
              {{ backtestResult.metrics?.excess_return?.toFixed(2) }}%
            </div>
            <div class="stat-label">超额收益</div>
          </div>
          <div class="stat-card">
            <div class="stat-value">{{ formatNumber(backtestResult.metrics?.initial_asset) }}</div>
            <div class="stat-label">初始资产</div>
          </div>
          <div class="stat-card">
            <div class="stat-value">{{ formatNumber(backtestResult.metrics?.final_asset - backtestResult.metrics?.initial_asset) }}</div>
            <div class="stat-label">盈亏金额</div>
          </div>
          <div v-if="running" class="running-indicator" style="grid-column: 1/-1; text-align:center; padding: 8px 0;">
            <el-icon class="spinning"><Loading /></el-icon>
            <span style="margin-left:6px; color:#909399; font-size:12px;">回测进行中，指标实时更新...</span>
          </div>
        </div>
      </div>

      <div v-if="backtestResult" class="card rl-rule-compare-card" style="grid-column: span 2;">
        <div class="card-header">
          <h3>RL vs Rule 对比</h3>
          <div class="header-controls">
            <el-tag v-if="ruleComparison?.ruleName" type="info" effect="plain">
              {{ ruleComparison.ruleName }}
            </el-tag>
            <el-button
              type="primary"
              size="small"
              :loading="ruleComparisonLoading"
              :disabled="!canRunRuleComparison"
              @click="runRuleComparison"
            >
              运行对比
            </el-button>
          </div>
        </div>

        <el-alert
          v-if="ruleComparisonError"
          :title="ruleComparisonError"
          type="warning"
          show-icon
          :closable="false"
          style="margin-bottom: 12px;"
        />

        <div class="rule-compare-controls">
          <el-select
            v-model="ruleCompareConfig.templateId"
            placeholder="选择Rule策略"
            filterable
            :loading="ruleTemplatesLoading"
            style="width: 260px;"
            @change="onRuleTemplateChange"
          >
            <el-option
              v-for="template in ruleTemplates"
              :key="template.template_id"
              :label="template.name || template.template_id"
              :value="template.template_id"
            />
          </el-select>
          <el-select
            v-model="ruleCompareConfig.presetId"
            placeholder="选择参数预设"
            filterable
            clearable
            :disabled="!selectedRuleTemplate"
            style="width: 300px;"
            @change="onRulePresetChange"
          >
            <el-option
              v-for="preset in ruleComparisonPresets"
              :key="preset.id || preset.name"
              :label="formatRulePresetLabel(preset)"
              :value="preset.id"
            />
          </el-select>
        </div>

        <div v-if="!ruleComparison" class="compare-empty">
          使用当前回测区间，对比 PPO/RL 策略和上方选择的规则策略。
        </div>

        <template v-else>
          <div class="comparison-table">
            <div class="comparison-row comparison-head">
              <span>指标</span>
              <span>RL 策略</span>
              <span>Rule 策略</span>
              <span>差值</span>
            </div>
            <div
              v-for="row in comparisonRows"
              :key="row.key"
              class="comparison-row"
            >
              <span>{{ row.label }}</span>
              <span :class="row.rlClass">{{ row.rl }}</span>
              <span :class="row.ruleClass">{{ row.rule }}</span>
              <span :class="row.deltaClass">{{ row.delta }}</span>
            </div>
          </div>

          <div class="chart-container comparison-chart">
            <v-chart :option="comparisonChartOption" autoresize />
          </div>
        </template>
      </div>

      <div v-if="multiBacktestRunning || multiBacktestResults.length || multiBacktestError" class="card multi-backtest-card" style="grid-column: span 2;">
        <div class="card-header">
          <h3>多区间回测结果</h3>
          <el-tag v-if="multiBacktestResults.length" type="info" effect="plain">
            {{ multiBacktestResults.length }}/{{ multiBacktestProgress.total || multiBacktestWindows.length }} 个区间
          </el-tag>
        </div>

        <el-alert
          v-if="multiBacktestRunning"
          :title="`正在运行 ${multiBacktestProgress.label || '多区间回测'} (${multiBacktestProgress.current}/${multiBacktestProgress.total})`"
          type="info"
          show-icon
          :closable="false"
          style="margin-bottom: 12px;"
        />
        <el-alert
          v-if="multiBacktestError"
          :title="multiBacktestError"
          type="warning"
          show-icon
          :closable="false"
          style="margin-bottom: 12px;"
        />

        <div v-if="multiBacktestSummary" class="multi-summary-grid">
          <div class="stat-card">
            <div class="stat-value">{{ multiBacktestSummary.totalWindows }}</div>
            <div class="stat-label">有效区间</div>
          </div>
          <div class="stat-card">
            <div class="stat-value" :class="metricClass(multiBacktestSummary.avgRlReturn)">
              {{ formatPercentValue(multiBacktestSummary.avgRlReturn) }}
            </div>
            <div class="stat-label">RL平均收益</div>
          </div>
          <div class="stat-card">
            <div class="stat-value" :class="metricClass(multiBacktestSummary.avgRuleReturn)">
              {{ formatPercentValue(multiBacktestSummary.avgRuleReturn) }}
            </div>
            <div class="stat-label">Rule平均收益</div>
          </div>
          <div class="stat-card">
            <div class="stat-value">{{ multiBacktestSummary.rlWins }} / {{ multiBacktestSummary.ruleWins }}</div>
            <div class="stat-label">RL/Rule胜出</div>
          </div>
        </div>

        <el-table
          :data="multiBacktestRows"
          size="small"
          stripe
          class="multi-result-table"
          empty-text="暂无多区间回测结果"
        >
          <el-table-column prop="label" label="时间段" min-width="160" />
          <el-table-column label="RL收益" width="100">
            <template #default="{ row }">
              <span :class="metricClass(row.rlReturn)">{{ formatPercentValue(row.rlReturn) }}</span>
            </template>
          </el-table-column>
          <el-table-column label="Rule收益" width="100">
            <template #default="{ row }">
              <span :class="metricClass(row.ruleReturn)">{{ formatPercentValue(row.ruleReturn) }}</span>
            </template>
          </el-table-column>
          <el-table-column label="Buy&Hold" width="100">
            <template #default="{ row }">
              <span :class="metricClass(row.buyHoldReturn)">{{ formatPercentValue(row.buyHoldReturn) }}</span>
            </template>
          </el-table-column>
          <el-table-column label="RL回撤" width="100">
            <template #default="{ row }">{{ formatPercentValue(row.rlDrawdown) }}</template>
          </el-table-column>
          <el-table-column label="Rule回撤" width="100">
            <template #default="{ row }">{{ formatPercentValue(row.ruleDrawdown) }}</template>
          </el-table-column>
          <el-table-column label="交易次数" width="110">
            <template #default="{ row }">{{ row.rlTradeCount }} / {{ row.ruleTradeCount }}</template>
          </el-table-column>
          <el-table-column prop="winner" label="结论" width="110">
            <template #default="{ row }">
              <el-tag :type="row.winner === 'RL' ? 'primary' : row.winner === 'Rule' ? 'success' : 'info'" size="small">
                {{ row.winner }}
              </el-tag>
            </template>
          </el-table-column>
          <el-table-column prop="sessionId" label="Session" min-width="130" show-overflow-tooltip />
        </el-table>
      </div>
    </div>

    <!-- K-Line Chart with Range Selection -->
    <div class="card" style="margin-top: 24px;">
      <div class="card-header">
        <h3>K线图 - 拖动选择回测范围</h3>
        <div class="header-controls">
          <el-checkbox-group v-model="selectedMAS" size="small">
            <el-checkbox-button v-for="ma in availableMAs" :key="ma.value" :value="ma.value">
              <span :style="{ color: ma.color }">{{ ma.label }}</span>
            </el-checkbox-button>
          </el-checkbox-group>
        </div>
        <div class="date-picker-controls">
          <el-date-picker
            v-model="datePickerStart"
            type="date"
            placeholder="开始日期"
            size="small"
            value-format="YYYY-MM-DD"
            :disabled-date="(time) => !klineData.length || time.getTime() > new Date(klineData[klineData.length-1].date).getTime()"
            @change="onDatePickerChange"
            style="width: 140px;"
          />
          <span style="margin: 0 8px; color: #94a3b8;">至</span>
          <el-date-picker
            v-model="datePickerEnd"
            type="date"
            placeholder="结束日期"
            size="small"
            value-format="YYYY-MM-DD"
            :disabled-date="(time) => !klineData.length || time.getTime() < new Date(klineData[0]?.date).getTime()"
            @change="onDatePickerChange"
            style="width: 140px;"
          />
        </div>
        <span class="data-info" v-if="klineData.length">共 {{ klineData.length }} 条数据</span>
      </div>
      
      <div v-if="loadingKline" class="loading-state">
        <el-icon :size="32" class="spinning"><Loading /></el-icon>
        <p>加载K线数据...</p>
      </div>
      
      <div v-else-if="klineData.length === 0" class="empty-state">
        <p>请选择股票加载K线数据</p>
      </div>
      
      <div v-else class="chart-container" style="height: 450px;">
        <v-chart ref="klineChartRef" :option="klineChartOption" autoresize @datazoom="onDataZoom" />
      </div>
    </div>

    <!-- Backtest Results on K-Line -->
    <div v-if="backtestResult" class="card" style="margin-top: 24px;">
      <div class="card-header">
        <h3>策略决策对比</h3>
      </div>
      <el-tabs v-model="decisionTab" class="decision-tabs">
        <el-tab-pane label="RL决策" name="rl">
          <!-- Position Status Panel -->
          <div class="position-status-panel">
            <div class="status-item">
              <span class="label">当前持仓</span>
              <span class="value highlight-blue">{{ currentPosition.stock_owned?.toLocaleString() }}</span>
              <span class="unit">股</span>
            </div>
            <div class="status-item">
              <span class="label">可用现金</span>
              <span class="value highlight-green">¥{{ currentPosition.balance?.toLocaleString() }}</span>
            </div>
            <div class="status-item">
              <span class="label">总资产</span>
              <span class="value">¥{{ currentPosition.asset?.toLocaleString() }}</span>
            </div>
          </div>
          <div class="chart-container" style="height: 500px;">
            <v-chart
              ref="backtestChartRef"
              :option="backtestChartOption"
              autoresize
              @click="onBacktestChartClick"
            />
          </div>
          <div class="decision-table-block">
            <div class="decision-table-title">RL 实际成交</div>
            <el-table :data="rlDecisionRows" size="small" stripe empty-text="该区间无实际成交">
              <el-table-column prop="date" label="日期" width="120" />
              <el-table-column label="动作" width="90">
                <template #default="{ row }">
                  <el-tag :type="row.action_type === 'buy' ? 'success' : 'danger'" size="small">
                    {{ formatActionLabel(row.action_type) }}
                  </el-tag>
                </template>
              </el-table-column>
              <el-table-column prop="price" label="价格" width="100">
                <template #default="{ row }">{{ formatDecisionPrice(row.price) }}</template>
              </el-table-column>
              <el-table-column prop="trade_shares" label="股数" width="100" />
              <el-table-column prop="stock_owned" label="成交后持仓" width="120" />
              <el-table-column prop="balance" label="现金" width="130">
                <template #default="{ row }">{{ formatDecisionMoney(row.balance) }}</template>
              </el-table-column>
              <el-table-column prop="asset" label="总资产" width="130">
                <template #default="{ row }">{{ formatDecisionMoney(row.asset) }}</template>
              </el-table-column>
              <el-table-column prop="action" label="动作值" min-width="90">
                <template #default="{ row }">{{ formatPlainNumber(row.action, 3) }}</template>
              </el-table-column>
            </el-table>
          </div>
        </el-tab-pane>

        <el-tab-pane label="Rule决策" name="rule">
          <div v-if="!ruleComparison" class="compare-empty">
            Rule 对比完成后会显示规则策略成交和非 HOLD 信号。当前会在 RL 回测完成后自动运行对比，也可以在上方点击“运行对比”。
          </div>
          <template v-else>
            <div class="position-status-panel rule-status-panel">
              <div class="status-item">
                <span class="label">Rule策略</span>
                <span class="value">{{ ruleComparison.ruleName }}</span>
              </div>
              <div class="status-item">
                <span class="label">交易次数</span>
                <span class="value highlight-blue">{{ ruleTradeRows.length }}</span>
              </div>
              <div class="status-item">
                <span class="label">最终资产</span>
                <span class="value highlight-green">{{ formatDecisionMoney(ruleComparison.ruleResult?.metrics?.final_value) }}</span>
              </div>
            </div>

            <div class="decision-table-block">
              <div class="decision-table-title">Rule 实际成交</div>
              <el-table :data="ruleTradeRows" size="small" stripe empty-text="该区间无实际成交">
                <el-table-column prop="trade_id" label="#" width="70" align="center" />
                <el-table-column prop="buy_date" label="买入日" width="120" />
                <el-table-column prop="buy_price" label="买入价" width="100">
                  <template #default="{ row }">{{ formatDecisionPrice(row.buy_price) }}</template>
                </el-table-column>
                <el-table-column prop="sell_date" label="卖出日" width="120">
                  <template #default="{ row }">{{ row.sell_date || '持有中' }}</template>
                </el-table-column>
                <el-table-column prop="sell_price" label="卖出价" width="100">
                  <template #default="{ row }">{{ formatDecisionPrice(row.sell_price) }}</template>
                </el-table-column>
                <el-table-column prop="shares" label="股数" width="100" />
                <el-table-column prop="holding_days" label="持仓天数" width="100">
                  <template #default="{ row }">{{ row.holding_days ?? '-' }}</template>
                </el-table-column>
                <el-table-column prop="pnl" label="盈亏" width="120">
                  <template #default="{ row }">
                    <span :class="Number(row.pnl || 0) >= 0 ? 'positive-text' : 'negative-text'">
                      {{ row.pnl == null ? '-' : formatDecisionMoney(row.pnl) }}
                    </span>
                  </template>
                </el-table-column>
                <el-table-column prop="return_pct" label="收益率" width="100">
                  <template #default="{ row }">{{ row.return_pct == null ? '-' : `${Number(row.return_pct).toFixed(2)}%` }}</template>
                </el-table-column>
                <el-table-column prop="status" label="状态" width="90" />
              </el-table>
            </div>

            <div class="decision-table-block">
              <div class="decision-table-title">Rule 非 HOLD 信号</div>
              <el-table :data="ruleSignalRows" size="small" stripe empty-text="该区间无买卖信号">
                <el-table-column prop="date" label="日期" width="120" />
                <el-table-column label="信号" width="90">
                  <template #default="{ row }">
                    <el-tag :type="row.signal === 'BUY' ? 'success' : 'danger'" size="small">
                      {{ row.signal === 'BUY' ? '买入' : '卖出' }}
                    </el-tag>
                  </template>
                </el-table-column>
                <el-table-column prop="price" label="信号价" width="100">
                  <template #default="{ row }">{{ formatDecisionPrice(row.price) }}</template>
                </el-table-column>
                <el-table-column prop="reason" label="规则原因" min-width="260" show-overflow-tooltip />
              </el-table>
            </div>
          </template>
        </el-tab-pane>
      </el-tabs>
    </div>

    <!-- Asset Curve -->
    <div v-if="backtestResult" class="card" style="margin-top: 24px;">
      <div class="card-header">
        <h3>资产曲线</h3>
      </div>
      <div class="chart-container" style="height: 300px;">
        <v-chart :option="assetChartOption" autoresize />
      </div>
    </div>

    <!-- LLM Profile Dialog -->
    <LlmProfileDialog
      v-model:visible="showProfileDialog"
      :profile-id="editingProfileId"
      :mode="profileDialogMode"
      @saved="onProfileSaved"
      @deleted="onProfileDeleted"
    />

    <!-- Progress Dialog -->
    <el-dialog
      v-model="showProgressDialog"
      :title="progressDialogTitle"
      width="1200px"
      :close-on-click-modal="false"
      :close-on-press-escape="false"
      :show-close="false"
      class="backtest-progress-dialog"
    >
      <div class="progress-content">
        <div class="progress-header">
          <el-tag :type="progress.agent_type === 'llm' ? 'warning' : 'primary'" size="small">
            {{ progress.agent_type === 'llm' ? 'LLM Agent' : 'PPO Agent' }}
          </el-tag>
          <el-tag
            v-if="isPotentiallyStale()"
            type="danger"
            size="small"
            effect="light"
          >
            <el-icon><Warning /></el-icon>
            {{ getSessionStatusText() }}
          </el-tag>
          <el-tag
            v-else-if="isPotentiallyUncertain()"
            type="warning"
            size="small"
            effect="light"
          >
            <el-icon><Warning /></el-icon>
            {{ getSessionStatusText() }}
          </el-tag>
          <span class="progress-date">{{ progress.current_date }}</span>
          <span class="progress-step">{{ progress.current_step }} / {{ progress.total_steps }} 步</span>
        </div>

        <el-progress
          :percentage="progress.progress_percent"
          :stroke-width="16"
          :format="(pct) => `${pct.toFixed(1)}%`"
          style="margin: 12px 0;"
        />

        <div class="progress-stats-row">
          <div class="stat-item">
            <span class="stat-label">已用时间</span>
            <span class="stat-value">{{ formatTime(progress.elapsed_time) }}</span>
          </div>
          <div class="stat-item">
            <span class="stat-label">预计剩余</span>
            <span class="stat-value">{{ formatTime(progress.estimated_remaining) }}</span>
          </div>
          <div class="stat-item" v-if="progress.avg_step_time_ms > 0">
            <span class="stat-label">平均决策</span>
            <span class="stat-value" :class="progress.avg_step_time_ms > 100 ? 'slow' : 'fast'">
              {{ progress.avg_step_time_ms.toFixed(1) }} ms
            </span>
          </div>
          <div class="stat-item">
            <span class="stat-label">当前步耗时</span>
            <span class="stat-value" :class="progress.step_time_ms > 100 ? 'slow' : 'fast'">
              {{ progress.step_time_ms.toFixed(1) }} ms
            </span>
          </div>
          <div class="stat-item" v-if="progress.agent_type === 'llm'">
            <span class="stat-label">连续失败</span>
            <span class="stat-value" :class="progress.llm_failure_consecutive > 0 ? 'slow' : 'fast'">
              {{ progress.llm_failure_consecutive || 0 }}
            </span>
          </div>
          <div class="stat-item" v-if="progress.agent_type === 'llm'">
            <span class="stat-label">累计失败</span>
            <span class="stat-value">{{ progress.llm_failure_total || 0 }}</span>
          </div>
          <div class="stat-item" v-if="progress.agent_type === 'llm'">
            <span class="stat-label">降级Hold</span>
            <span class="stat-value">{{ progress.llm_fallback_hold_count || 0 }}</span>
          </div>
        </div>
        <el-alert
          v-if="progress.agent_type === 'llm' && progress.llm_last_error"
          type="warning"
          :closable="false"
          show-icon
          style="margin-top: 10px;"
          :title="`最近错误: ${progress.llm_last_error}`"
        />
        <el-alert
          v-if="sessionLifecycle === 'cancelled'"
          type="info"
          :closable="false"
          show-icon
          style="margin-top: 10px;"
          title="回测已取消，可选择删除该会话。"
        />

        <!-- Step-based Debug Log Area -->
        <div class="step-log-area" v-if="progress.agent_type === 'llm'">
          <div class="log-header">
            <span>调试日志 (按决策步骤分组)</span>
            <div class="log-actions">
              <el-button
                v-if="hiddenStepLogCount > 0"
                size="small"
                text
                @click="loadMoreStepLogs"
              >
                加载更多 (剩余{{ hiddenStepLogCount }}步)
              </el-button>
              <el-button
                v-if="stepLogs.length > debugVisibleStepLimit"
                size="small"
                text
                @click="resetStepLogWindow"
              >
                仅看最近{{ debugVisibleStepLimitDefault }}步
              </el-button>
            </div>
            <el-button size="small" text @click="clearLogs">清空</el-button>
          </div>
          <div class="step-content" ref="logContainerRef">
            <div v-if="stepLogs.length === 0" class="log-empty">
              等待LLM决策...
            </div>
            <div
              v-for="step in visibleStepLogs"
              :key="step.stepId"
              :class="['step-block', { expanded: expandedSteps.includes(step.stepId) }]"
            >
              <!-- Step Header -->
              <div class="step-header" @click="toggleStep(step.stepId)">
                <span class="step-badge">Step {{ step.stepId }}</span>
                <span class="step-date">{{ progress.current_date }}</span>
                <span class="step-time">{{ step.timestamp }}</span>
                <el-icon :class="['expand-icon', { expanded: expandedSteps.includes(step.stepId) }]">
                  <ArrowDown />
                </el-icon>
              </div>

              <!-- Step Content (collapsible) -->
              <div class="step-body" v-show="expandedSteps.includes(step.stepId)">
                <!-- Input Section -->
                <div v-if="step.input" class="section input-section" :class="{ 'step0-input-section': step.stepId === 1 }">
                  <div class="section-header">[输入]</div>
                  <pre class="section-content">{{ step.input }}</pre>
                </div>

                <!-- Reasoning Section (merged output + streaming) -->
                <div v-if="step.output || step.streaming" class="section reasoning-section">
                  <div class="section-header">[推理结果]</div>
                  <pre class="section-content">{{ step.streaming || step.output }}</pre>
                </div>

                <!-- Action Section -->
                <div v-if="step.action" class="section action-section" :class="step.actionType">
                  <div class="section-header">[动作]</div>
                  <span class="action-badge" :class="step.actionType">{{ step.action }}</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <template #footer>
        <div class="progress-footer-wrapper">
          <div class="progress-footer-left">
          <el-tag
            v-if="isPotentiallyStale()"
            type="danger"
            size="small"
            effect="dark"
          >
            <el-icon><Warning /></el-icon>
            {{ getSessionStatusText() }}
          </el-tag>
          <el-tag
            v-else-if="isPotentiallyUncertain()"
            type="warning"
            size="small"
            effect="dark"
          >
            <el-icon><Warning /></el-icon>
            {{ getSessionStatusText() }} ({{ Math.floor((Date.now() - lastUpdateTime) / 1000) }}s)
          </el-tag>
          <el-button
            v-if="sessionLifecycle !== 'cancelled'"
            text
            type="info"
            @click="sendToBackground"
          >
            <el-icon><Bottom /></el-icon>
            放入后台
          </el-button>
          <el-button
            v-else
            text
            type="info"
            @click="showProgressDialog = false"
          >
            关闭
          </el-button>
        </div>
        <div class="progress-footer-right">
          <el-button type="warning" @click="deleteBacktest" :loading="deleting">
            {{ isSessionLifecycleActive ? '取消并删除' : '删除回测' }}
          </el-button>
          <el-button
            v-if="sessionLifecycle !== 'cancelled'"
            type="danger"
            @click="cancelBacktest"
            :loading="cancelling"
            :disabled="sessionLifecycle === 'cancelling'"
          >
            取消回测
          </el-button>
        </div>
        </div>
      </template>
    </el-dialog>

    <!-- System Prompt查看对话框 -->
    <el-dialog
      v-model="promptDialogVisible"
      title="System Prompt"
      width="70%"
      :close-on-click-modal="false"
    >
      <div class="prompt-dialog-content">
        <div class="prompt-header">
          <span class="session-info">Session: {{ currentPromptSession?.session_id }}</span>
          <el-button
            size="small"
            :icon="DocumentCopy"
            @click="copyPromptContent"
          >
            复制
          </el-button>
        </div>
        <el-input
          v-model="currentSystemPrompt"
          type="textarea"
          :rows="20"
          readonly
          class="prompt-textarea"
        />
      </div>
      <template #footer>
        <el-button @click="promptDialogVisible = false">关闭</el-button>
      </template>
    </el-dialog>

    <!-- Action Detail Dialog (Debug only) -->
    <el-dialog
      v-model="actionDetailDialogVisible"
      title="模型输出详情"
      width="720px"
      :close-on-click-modal="false"
    >
      <div v-if="actionDetailLoading" class="loading-state">
        <el-icon :size="28" class="spinning"><Loading /></el-icon>
        <p>加载模型输出...</p>
      </div>
      <div v-else-if="selectedActionDetail">
        <el-descriptions :column="2" border size="small">
          <el-descriptions-item label="日期">{{ selectedActionDate || selectedActionDetail.date || '-' }}</el-descriptions-item>
          <el-descriptions-item label="步骤">{{ selectedActionDetail.step }}</el-descriptions-item>
          <el-descriptions-item label="Action">{{ selectedActionDetail.action }}</el-descriptions-item>
          <el-descriptions-item label="类型">{{ selectedActionDetail.action_type }}</el-descriptions-item>
          <el-descriptions-item label="价格">{{ selectedActionDetail.price }}</el-descriptions-item>
        </el-descriptions>

        <div class="action-reasoning-block">
          <div class="section-title">Reasoning</div>
          <pre class="reasoning-text">{{ selectedActionDetail.reasoning || '无' }}</pre>
        </div>

        <el-collapse class="action-raw-collapse">
          <el-collapse-item title="原始 JSON" name="raw">
            <div class="raw-json-actions">
              <el-button size="small" @click="copyActionRaw">复制JSON</el-button>
            </div>
            <pre class="raw-json">{{ actionDetailRaw }}</pre>
          </el-collapse-item>
        </el-collapse>
      </div>
      <div v-else class="empty-state">
        <p>暂无数据</p>
      </div>
      <template #footer>
        <el-button @click="actionDetailDialogVisible = false">关闭</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, onUnmounted, watch, nextTick } from 'vue'
import { useRoute } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { VideoPlay, TrendCharts, Loading, InfoFilled, Edit, Plus, ArrowDown, Bottom, Clock, DocumentCopy, FolderAdd, Delete, Warning } from '@element-plus/icons-vue'
import { backtestApi, modelsApi, dataApi, llmApi, ruleBacktestApi, createBacktestSSE } from '../api/index'
import LlmProfileDialog from '../components/LlmProfileDialog.vue'

const route = useRoute()

// Configuration
const config = ref({
  model_path: '',
  stock_code: '',
  dataset: 'raw',
  start_date: '',
  end_date: '',
  initial_balance: 10000,
  initial_stock_owned: 0,
  seq_length: 60,
  timeout_minutes: 5,
  deterministic: true,
  agent_type: 'ppo',  // 'ppo' or 'llm'
  llm_profile_id: '',  // NEW: LLM profile ID
  debug_mode: false,   // NEW: Debug mode for LLM backtest

  // Uncertainty parameters (PPO only)
  uncertainty_enabled: true,
  uncertainty_shrink_factor: 1.5,
  uncertainty_perturbation_ratio: 0.01,
  uncertainty_num_perturbations: 10
})

// Data
const models = ref([])
const localStocks = ref([])
const stockSearchKeyword = ref('')
const MAX_STOCK_OPTIONS = 120
const loadingModels = ref(false)
const klineData = ref([])
const loadingKline = ref(false)

// Range selection
const selectedRange = ref({
  start: null,
  end: null,
  startDate: '',   // YYYY-MM-DD format
  endDate: '',     // YYYY-MM-DD format
  dayCount: 0
})
// DataZoom 百分比状态，防止 computed 重置用户选择
const dataZoomRange = ref({ start: 0, end: 100 })
const klineChartRef = ref(null)
const backtestChartRef = ref(null)

// 日期选择器
const datePickerStart = ref('')
const datePickerEnd = ref('')

// MA (Moving Average) selection
const selectedMAS = ref([5, 30])  // 默认选中5日和30日
const availableMAs = [
  { label: 'MA5', value: 5, color: '#f59e0b' },
  { label: 'MA30', value: 30, color: '#6366f1' },
  { label: 'MA60', value: 60, color: '#10b981' },
  { label: 'MA120', value: 120, color: '#ef4444' }
]

// Backtest
const running = ref(false)
const backtestResult = ref(null)
const ruleComparison = ref(null)
const ruleComparisonLoading = ref(false)
const ruleComparisonError = ref('')
const ruleTemplateCache = ref(null)
const ruleTemplatesLoading = ref(false)
const ruleCompareConfig = ref({
  templateId: 'pid_ma_control',
  presetId: 'cosco_601919_defensive_trend_plus'
})

// LLM Profiles
const llmProfiles = ref([])
const loadingProfiles = ref(false)
const showProfileDialog = ref(false)
const editingProfileId = ref('')
const profileDialogMode = ref('create')  // 'create' or 'edit'
let llmProfilesLoadingTask = null

// 回测配置预设
const backtestPresets = ref([])
const selectedPresetId = ref('')
const PRESETS_STORAGE_KEY = 'backtest_presets'
const BUILTIN_BACKTEST_PRESETS = [
  {
    id: 'builtin_cosco_601919_rl_rule_compare',
    name: '中远海控RL vs Rule全周期对比',
    stock_code: '601919',
    start_date: 'earliest',
    end_date: 'latest',
    initial_balance: 10000,
    initial_stock_owned: 0,
    seq_length: 60,
    agent_type: 'ppo',
    rule_template_id: 'pid_ma_control',
    rule_preset_id: 'cosco_601919_defensive_trend_plus',
    builtin: true
  }
]

  // Progress tracking
  const showProgressDialog = ref(false)
  const cancelling = ref(false)
  const deleting = ref(false)
  const currentSessionId = ref('')
  const sessionLifecycle = ref('idle') // idle | running | cancelling | cancelled | completed | failed
  const backtestWebSocket = ref(null)
  const progress = ref({
    current_step: 0,
    total_steps: 0,
    progress_percent: 0,
    current_date: '',
    agent_type: 'ppo',
    elapsed_time: 0,
    estimated_remaining: 0,
    step_time_ms: 0,
    avg_step_time_ms: 0,
    total_decision_time_ms: 0,
    llm_failure_total: 0,
    llm_failure_consecutive: 0,
    llm_fallback_hold_count: 0,
    llm_last_error: ''
  })

  // Computed: progress dialog title based on session lifecycle and stale status
   const progressDialogTitle = computed(() => {
    if (sessionLifecycle.value === 'failed') return '回测失败'
    if (sessionLifecycle.value === 'cancelled') return '回测已取消'
    if (sessionLifecycle.value === 'completed') return '回测完成'
    if (isPotentiallyStale() && sessionLifecycle.value === 'running') return '回测（连接中断）'
    return '回测进行中'
  })

// Running backtests for recovery
const runningBacktests = ref([])

// Computed properties for grouping running backtests by agent type
const ppoRunningBacktests = computed(() =>
  runningBacktests.value.filter(bt => bt.agent_type !== 'llm')
)
const llmRunningBacktests = computed(() =>
  runningBacktests.value.filter(bt => bt.agent_type === 'llm')
)
const runningCollapseActive = ref(['ppo', 'llm'])  // Default: both expanded

const isRlBacktestResult = computed(() => {
  const agentType = backtestResult.value?.agent_type || backtestResult.value?.config?.agent_type || config.value.agent_type
  return agentType !== 'llm'
})

const canRunRuleComparison = computed(() => (
  !!backtestResult.value &&
  isRlBacktestResult.value &&
  !running.value &&
  !ruleComparisonLoading.value
))

const multiBacktestRunning = ref(false)
const multiBacktestResults = ref([])
const multiBacktestError = ref('')
const multiBacktestProgress = ref({
  current: 0,
  total: 0,
  label: ''
})
const MULTI_BACKTEST_POLL_INTERVAL_MS = 1000
const MULTI_BACKTEST_MIN_TIMEOUT_MS = 15 * 60 * 1000

const canRunMultiBacktest = computed(() => (
  canRunBacktest.value &&
  config.value.agent_type === 'ppo' &&
  !running.value &&
  !multiBacktestRunning.value &&
  multiBacktestWindows.value.length > 0
))

const findDefaultPpoModel = () => (
  models.value.find(model => String(model.path || '').includes('/training_state/') || String(model.path || '').includes('training_state/')) ||
  models.value.find(model => String(model.name || '').includes('Checkpoint')) ||
  models.value[0] ||
  null
)

const ensurePpoModelSelected = () => {
  if (config.value.agent_type !== 'ppo' || config.value.model_path) return
  const defaultModel = findDefaultPpoModel()
  if (defaultModel?.path) {
    config.value.model_path = defaultModel.path
  }
}

const filteredLocalStocks = computed(() => {
  const keyword = stockSearchKeyword.value.trim().toLowerCase()
  if (!keyword) return localStocks.value
  return localStocks.value.filter(stock => {
    const code = String(stock.code || '').toLowerCase()
    const name = String(stock.name || '').toLowerCase()
    return code.includes(keyword) || name.includes(keyword)
  })
})

const displayedStockOptions = computed(() => {
  const limited = filteredLocalStocks.value.slice(0, MAX_STOCK_OPTIONS)
  const selectedCode = config.value.stock_code
  if (!selectedCode || limited.some(stock => stock.code === selectedCode)) {
    return limited
  }
  const selected = localStocks.value.find(stock => stock.code === selectedCode)
  return selected ? [selected, ...limited.slice(0, MAX_STOCK_OPTIONS - 1)] : limited
})

const ruleTemplates = computed(() => ruleTemplateCache.value || [])

const selectedRuleTemplate = computed(() =>
  ruleTemplates.value.find(item => item.template_id === ruleCompareConfig.value.templateId) || null
)

const ruleComparisonPresets = computed(() => selectedRuleTemplate.value?.param_presets || [])

// History backtests
const backtestHistory = ref([])
const loadingHistory = ref(false)
let historyRequestSeq = 0

// System Prompt查看相关
const promptDialogVisible = ref(false)
const currentPromptSession = ref(null)
const currentSystemPrompt = ref('')

// 自定义 System Prompt（用于覆盖默认 prompt）
const customSystemPrompt = ref('')
const CUSTOM_SYSTEM_PROMPT_KEY = 'backtest_custom_system_prompt'
const actionDetailDialogVisible = ref(false)
const actionDetailLoading = ref(false)
const selectedActionDetail = ref(null)
const selectedActionDate = ref('')
const decisionTab = ref('rl')

const INITIAL_DEBUG_STEP_WINDOW = 200
const INITIAL_CHART_STEP_LIMIT = 500
const DEBUG_BATCH_SIZE = 80

// Debug log for LLM - Step-based grouping
const stepLogs = ref([])  // [{ stepId, timestamp, input, output, streaming, action, actionType }]
const logContainerRef = ref(null)
const stepLogIndexMap = new Map()
const expandedSteps = ref([])  // Track expanded step blocks
const debugVisibleStepLimitDefault = INITIAL_DEBUG_STEP_WINDOW
const debugVisibleStepLimit = ref(INITIAL_DEBUG_STEP_WINDOW)
const visibleStepLogs = computed(() => {
  if (stepLogs.value.length <= debugVisibleStepLimit.value) return stepLogs.value
  return stepLogs.value.slice(-debugVisibleStepLimit.value)
})
const hiddenStepLogCount = computed(() => Math.max(0, stepLogs.value.length - visibleStepLogs.value.length))

const rlDecisionRows = computed(() => (
  (backtestResult.value?.results || [])
    .filter(row => ['buy', 'sell'].includes(row?.action_type) && Number(row?.trade_shares || 0) > 0)
    .map(row => ({
      ...row,
      price: row.action_type === 'buy'
        ? (row.open ?? row.close)
        : (row.open ?? row.close)
    }))
))

const ruleTradeRows = computed(() => ruleComparison.value?.ruleResult?.trades || [])
const ruleSignalRows = computed(() => (
  (ruleComparison.value?.ruleResult?.signals || []).filter(row => row?.signal && row.signal !== 'HOLD')
))

watch(
  () => backtestResult.value?.session_id || currentSessionId.value,
  () => {
    ruleComparison.value = null
    ruleComparisonError.value = ''
  }
)

const klineCache = new Map()
const backtestStepSet = new Set()

// Get timestamp string
const getTimestamp = () => {
  const now = new Date()
  return now.toLocaleTimeString('zh-CN', { hour12: false }) + '.' + now.getMilliseconds().toString().padStart(3, '0')
}

// 根据日期字符串查找对应索引
const getIndexByDate = (dateStr) => {
  if (!dateStr || !klineData.value.length) return 0
  const index = klineData.value.findIndex(d => d.date === dateStr)
  return index !== -1 ? index : 0
}

// 根据索引查找日期字符串
const getDateByIndex = (idx) => {
  if (idx >= 0 && idx < klineData.value.length) {
    return klineData.value[idx].date
  }
  return ''
}

// 处理日期选择器变化
const onDatePickerChange = () => {
  if (!datePickerStart.value || !datePickerEnd.value) {
    return
  }

  // 转换日期为索引
  const startIdx = getIndexByDate(datePickerStart.value)
  const endIdx = getIndexByDate(datePickerEnd.value) + 1 // end是exclusive

  if (endIdx <= startIdx) {
    ElMessage.warning('结束日期必须晚于开始日期')
    return
  }

  // 计算百分比
  const totalLen = klineData.value.length
  const startPct = (startIdx / totalLen) * 100
  const endPct = (endIdx / totalLen) * 100

  // 更新状态
  dataZoomRange.value = { start: startPct, end: endPct }
  selectedRange.value = {
    start: Math.max(config.value.seq_length, startIdx),
    end: endIdx,
    startDate: datePickerStart.value,
    endDate: datePickerEnd.value,
    dayCount: endIdx - Math.max(config.value.seq_length, startIdx)
  }
}

// Toggle step block expansion
const toggleStep = (stepId) => {
  const index = expandedSteps.value.indexOf(stepId)
  if (index === -1) {
    expandedSteps.value.push(stepId)
  } else {
    expandedSteps.value.splice(index, 1)
  }
}

const resetStepLogWindow = () => {
  debugVisibleStepLimit.value = debugVisibleStepLimitDefault
}

const loadMoreStepLogs = () => {
  debugVisibleStepLimit.value = Math.min(
    stepLogs.value.length,
    debugVisibleStepLimit.value + debugVisibleStepLimitDefault
  )
}

const ensureExpandedStep = (stepId, maxExpanded = 3) => {
  if (expandedSteps.value.includes(stepId)) return
  expandedSteps.value.push(stepId)
  if (expandedSteps.value.length > maxExpanded) {
    expandedSteps.value.splice(0, expandedSteps.value.length - maxExpanded)
  }
}

// Clear all logs
const clearLogs = () => {
  stepLogs.value = []
  stepLogIndexMap.clear()
  expandedSteps.value = []
  debugVisibleStepLimit.value = debugVisibleStepLimitDefault
}

// 截断Session ID显示（保留前缀和后缀）
const formatSessionId = (sessionId) => {
  if (!sessionId) return 'N/A'
  if (sessionId.length <= 25) return sessionId
  // 显示前18字符 + ... + 后5字符
  return `${sessionId.slice(0, 18)}...${sessionId.slice(-5)}`
}

// 复制Session ID到剪贴板
const copySessionId = async (sessionId) => {
  try {
    await navigator.clipboard.writeText(sessionId)
    ElMessage.success('Session ID已复制到剪贴板')
  } catch (err) {
    ElMessage.error('复制失败，请手动选择复制')
  }
}

// 查看System Prompt
const viewSystemPrompt = async (backtest) => {
  currentPromptSession.value = backtest

  // 如果backtest对象中已经有system_prompt（从API返回）
  if (backtest.system_prompt) {
    currentSystemPrompt.value = backtest.system_prompt
    promptDialogVisible.value = true
    return
  }

  // 否则从后端获取完整的session信息
  try {
    const response = await backtestApi.getSessionDetail(backtest.session_id)
    if (response && response.system_prompt) {
      currentSystemPrompt.value = response.system_prompt
      promptDialogVisible.value = true
    } else {
      ElMessage.warning('该回测未保存System Prompt')
    }
  } catch (err) {
    console.error('Failed to load system prompt:', err)
    ElMessage.error('加载System Prompt失败')
  }
}

// 复制Prompt内容
const copyPromptContent = async () => {
  try {
    await navigator.clipboard.writeText(currentSystemPrompt.value)
    ElMessage.success('System Prompt已复制')
  } catch (err) {
    ElMessage.error('复制失败')
  }
}

// 点击回测K线蜡烛，查看该日模型输出（仅Debug模式）
const extractClickedDate = (params) => {
  const coordDate = params?.data?.coord?.[0]
  if (typeof coordDate === 'string' && coordDate) {
    return coordDate
  }

  if (typeof params?.name === 'string' && params.name) {
    return params.name
  }

  if (typeof params?.axisValue === 'string' && params.axisValue) {
    return params.axisValue
  }

  return ''
}

const findStepDataFromClick = (params, results) => {
  const clickedDate = extractClickedDate(params)
  if (clickedDate) {
    const matchedByDate = results.find(r => r?.date === clickedDate)
    if (matchedByDate) {
      return {
        stepData: matchedByDate,
        clickedDate,
        resolvedBy: 'date'
      }
    }
  }

  const dataIndex = params?.dataIndex
  if (dataIndex !== undefined && dataIndex >= 0 && dataIndex < results.length) {
    return {
      stepData: results[dataIndex],
      clickedDate: clickedDate || results[dataIndex]?.date || '',
      resolvedBy: 'dataIndex'
    }
  }

  return {
    stepData: null,
    clickedDate,
    resolvedBy: 'none'
  }
}

const onBacktestChartClick = async (params) => {
  if (!params || params.seriesType !== 'candlestick') return
  if (!backtestResult.value?.results?.length) return

  const agentType = backtestResult.value.agent_type || config.value.agent_type
  if (agentType !== 'llm') return

  const debugMode = backtestResult.value?.config?.debug_mode !== undefined
    ? backtestResult.value.config.debug_mode
    : config.value.debug_mode
  if (!debugMode) {
    ElMessage.info('仅 Debug 模式可查看模型输出')
    return
  }

  const results = backtestResult.value.results
  const clickResolved = findStepDataFromClick(params, results)
  const stepData = clickResolved.stepData
  if (!stepData) {
    console.warn('[Backtest Click] Failed to resolve step data from click:', {
      componentType: params?.componentType,
      seriesType: params?.seriesType,
      seriesName: params?.seriesName,
      name: params?.name,
      axisValue: params?.axisValue,
      dataIndex: params?.dataIndex
    })
    return
  }

  if (clickResolved.resolvedBy === 'dataIndex') {
    console.warn('[Backtest Click] Fell back to dataIndex resolution:', {
      componentType: params?.componentType,
      seriesType: params?.seriesType,
      seriesName: params?.seriesName,
      name: params?.name,
      axisValue: params?.axisValue,
      dataIndex: params?.dataIndex,
      resolvedDate: stepData?.date
    })
  }

  const stepId = stepData?.step
  const sessionId = backtestResult.value.session_id || currentSessionId.value
  if (!sessionId || stepId === undefined || stepId === null) {
    ElMessage.warning('无法获取该步骤的模型输出')
    return
  }

  selectedActionDetail.value = null
  selectedActionDate.value = clickResolved.clickedDate || stepData.date || ''
  actionDetailLoading.value = true
  actionDetailDialogVisible.value = true

  try {
    const response = await backtestApi.getActionDetail(sessionId, { step: stepId })
    selectedActionDetail.value = response.action || response
  } catch (err) {
    console.error('Failed to load action detail:', err)
    ElMessage.error('加载模型输出失败')
    actionDetailDialogVisible.value = false
  } finally {
    actionDetailLoading.value = false
  }
}

const copyActionRaw = async () => {
  if (!actionDetailRaw.value) return
  try {
    await navigator.clipboard.writeText(actionDetailRaw.value)
    ElMessage.success('JSON已复制')
  } catch (err) {
    ElMessage.error('复制失败')
  }
}

const getOrCreateStepLog = (stepId) => {
  let stepIndex = stepLogIndexMap.get(stepId)
  if (stepIndex !== undefined) {
    return stepLogs.value[stepIndex]
  }

  const timestamp = getTimestamp()
  const step = {
    stepId,
    timestamp,
    input: '',
    output: '',
    streaming: '',
    action: '',
    actionType: ''
  }
  stepLogs.value.push(step)
  stepIndex = stepLogs.value.length - 1
  stepLogIndexMap.set(stepId, stepIndex)
  return step
}

// Add log entry grouped by step
const addStepLog = (type, content, stepId, actionType = '', options = {}) => {
  const { autoExpand = false } = options
  const step = getOrCreateStepLog(stepId)

  // Update based on log type
  switch (type) {
    case 'input':
      step.input = content
      break
    case 'output':
      step.output = content
      break
    case 'streaming':
      step.streaming += content
      break
    case 'action':
      step.action = content
      step.actionType = actionType
      break
    case 'error':
      step.action = content
      step.actionType = 'error'
      break
  }
  if (autoExpand) {
    ensureExpandedStep(stepId)
  }

  // Auto-scroll to bottom when new content is added
  nextTick(() => {
    if (logContainerRef.value) {
      logContainerRef.value.scrollTop = logContainerRef.value.scrollHeight
    }
  })
}

const yieldToBrowser = () => new Promise(resolve => {
  if (typeof window !== 'undefined' && typeof window.requestAnimationFrame === 'function') {
    window.requestAnimationFrame(() => resolve())
    return
  }
  setTimeout(resolve, 0)
})

const addStepLogsBatch = async (entries, options = {}) => {
  if (!Array.isArray(entries) || entries.length === 0) return
  const { autoExpand = false, batchSize = DEBUG_BATCH_SIZE } = options

  for (let i = 0; i < entries.length; i += batchSize) {
    const chunk = entries.slice(i, i + batchSize)
    for (const entry of chunk) {
      addStepLog(entry.type, entry.content, entry.stepId, entry.actionType || '', { autoExpand })
    }
    if (i + batchSize < entries.length) {
      await yieldToBrowser()
    }
  }
}

// Calculate partial metrics from step data (for running backtests)
const calculatePartialMetrics = (steps) => {
  if (!steps || steps.length === 0) return {}

  const firstStep = steps[0]
  const lastStep = steps[steps.length - 1]

  const initialAsset = firstStep.asset
  const currentAsset = lastStep.asset
  const totalReturn = ((currentAsset - initialAsset) / initialAsset) * 100

  // Calculate max drawdown
  let peak = initialAsset
  let maxDrawdown = 0
  for (const step of steps) {
    if (step.asset > peak) peak = step.asset
    const dd = ((peak - step.asset) / peak) * 100
    if (dd > maxDrawdown) maxDrawdown = dd
  }

  // Count trades
  const buyCount = steps.filter(s => s.action_type === 'buy').length
  const sellCount = steps.filter(s => s.action_type === 'sell').length

  const baselineInitial = firstStep.baseline_asset
  const baselineFinal = lastStep.baseline_asset
  const baselineReturn = ((baselineFinal - baselineInitial) / baselineInitial) * 100

  return {
    initial_asset: initialAsset,
    final_asset: currentAsset,
    total_return: parseFloat(totalReturn.toFixed(2)),
    max_drawdown: parseFloat(maxDrawdown.toFixed(2)),
    trading_days: steps.length,
    buy_count: buyCount,
    sell_count: sellCount,
    baseline_initial: baselineInitial,
    baseline_final: baselineFinal,
    baseline_return: parseFloat(baselineReturn.toFixed(2)),
    excess_return: parseFloat((totalReturn - baselineReturn).toFixed(2))
  }
}

const resetBacktestStepSet = (steps = []) => {
  backtestStepSet.clear()
  for (const step of steps) {
    if (step?.step !== undefined && step?.step !== null) {
      backtestStepSet.add(step.step)
    }
  }
}

const upsertLatestStepData = (stepData, context = {}) => {
  if (!stepData || stepData.step === undefined || stepData.step === null) return
  if (backtestStepSet.has(stepData.step)) return

  if (!backtestResult.value || !Array.isArray(backtestResult.value.results)) {
    backtestResult.value = {
      status: context.status || 'running',
      agent_type: context.agentType || progress.value.agent_type || config.value.agent_type,
      stock_code: context.stockCode || config.value.stock_code,
      session_id: context.sessionId || currentSessionId.value,
      config: context.config || {},
      results: [stepData],
      metrics: calculatePartialMetrics([stepData])
    }
    resetBacktestStepSet(backtestResult.value.results)
    return
  }

  backtestResult.value.results.push(stepData)
  backtestStepSet.add(stepData.step)
  backtestResult.value.metrics = calculatePartialMetrics(backtestResult.value.results)
}

// Legacy LLM Settings (keep for backward compatibility)
const llmConfig = ref({
  api_base_url: 'https://api.openai.com/v1',
  api_key_masked: '',
  model: 'gpt-4o-mini',
  temperature: 0.1,
  include_history_days: 30,
  has_api_key: false
})

// Calculate EMA (Exponential Moving Average)
const calculateEMA = (data, period) => {
  const k = 2 / (period + 1)
  let ema = data[0]
  for (let i = 1; i < data.length; i++) {
    ema = data[i] * k + ema * (1 - k)
  }
  return ema
}

// Calculate Simple Moving Average
const calculateSMA = (data, period) => {
  const result = []
  for (let i = 0; i < data.length; i++) {
    if (i < period - 1) {
      result.push(null)  // 前期数据不足
    } else {
      const slice = data.slice(i - period + 1, i + 1)
      const avg = slice.reduce((a, b) => a + b, 0) / period
      result.push(avg)
    }
  }
  return result
}

// Compute MACD data from kline data
const macdData = computed(() => {
  if (!klineData.value.length) return null

  const closes = klineData.value.map(d => d.close)

  // Calculate EMA12, EMA26
  const ema12 = []
  const ema26 = []
  let ema12_val = closes[0]
  let ema26_val = closes[0]
  for (let i = 0; i < closes.length; i++) {
    if (i < 12) {
      ema12_val = calculateEMA(closes.slice(0, i + 1), 12)
    } else {
      ema12_val = closes[i] * (2 / 13) + ema12_val * (11 / 13)
    }
    ema12.push(ema12_val)

    if (i < 26) {
      ema26_val = calculateEMA(closes.slice(0, i + 1), 26)
    } else {
      ema26_val = closes[i] * (2 / 27) + ema26_val * (25 / 27)
    }
    ema26.push(ema26_val)
  }

  // Calculate DIF (MACD fast line)
  const dif = ema12.map((v, i) => v - ema26[i])

  // Calculate DEA (MACD slow line)
  const dea = []
  let dea_val = dif[0]
  for (let i = 0; i < dif.length; i++) {
    if (i < 9) {
      dea_val = calculateEMA(dif.slice(0, i + 1), 9)
    } else {
      dea_val = dif[i] * (2 / 10) + dea_val * (8 / 10)
    }
    dea.push(dea_val)
  }

  // Calculate MACD histogram
  const macd = dif.map((v, i) => (v - dea[i]) * 2)

  return { dif, dea, macd }
})

// Compute MA data from kline data
const maData = computed(() => {
  if (!klineData.value.length) return {}

  const closes = klineData.value.map(d => d.close)
  const result = {}

  for (const period of selectedMAS.value) {
    result[`ma${period}`] = calculateSMA(closes, period)
  }

  return result
})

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

const isRunning = computed(() => running.value || showProgressDialog.value)
const isSessionLifecycleActive = computed(() => (
  sessionLifecycle.value === 'running' || sessionLifecycle.value === 'cancelling'
  ))
const canRunBacktest = computed(() => {
  const hasCommon = config.value.stock_code &&
                    selectedRange.value.start !== null &&
                    selectedRange.value.end !== null &&
                    selectedRange.value.end > selectedRange.value.start

  // 需要有效的日期范围或行号范围
  const hasDateRange = selectedRange.value.startDate && selectedRange.value.endDate
  const hasIndexRange = selectedRange.value.start !== null && selectedRange.value.end !== null
  const hasValidRange = hasDateRange || hasIndexRange

  if (!hasValidRange) return false

  if (config.value.agent_type === 'ppo') {
    return hasCommon && !!config.value.model_path
  } else {
    // LLM agent: need profile with API key
    return hasCommon && selectedLlmProfile.value?.has_api_key
  }
})

const getKlineDates = () => klineData.value.map(row => row?.date).filter(Boolean)

const findDateIndex = (dates, target, mode = 'start') => {
  if (!dates.length || !target) return -1
  if (mode === 'end') {
    for (let i = dates.length - 1; i >= 0; i--) {
      if (dates[i] <= target) return i
    }
    return -1
  }
  return dates.findIndex(date => date >= target)
}

const resolvePresetDateRange = (preset) => {
  const dates = getKlineDates()
  const firstDate = dates[0] || ''
  const lastDate = dates[dates.length - 1] || ''
  return {
    startDate: preset.start_date === 'earliest' ? firstDate : preset.start_date,
    endDate: preset.end_date === 'latest' ? lastDate : preset.end_date
  }
}

const multiBacktestWindows = computed(() => {
  const dates = getKlineDates()
  if (!dates.length || !selectedRange.value.startDate || !selectedRange.value.endDate) return []

  const startIdx = findDateIndex(dates, selectedRange.value.startDate, 'start')
  const endIdx = findDateIndex(dates, selectedRange.value.endDate, 'end')
  if (startIdx < 0 || endIdx < startIdx) return []

  const startYear = Number(dates[startIdx].slice(0, 4))
  const endYear = Number(dates[endIdx].slice(0, 4))
  if (!Number.isFinite(startYear) || !Number.isFinite(endYear)) return []

  const windows = []
  for (let year = startYear; year <= endYear; year++) {
    const rawStart = year === startYear ? dates[startIdx] : `${year}-01-01`
    const rawEnd = year === endYear ? dates[endIdx] : `${year}-12-31`
    const windowStartIdx = findDateIndex(dates, rawStart, 'start')
    const windowEndIdx = findDateIndex(dates, rawEnd, 'end')
    if (windowStartIdx < 0 || windowEndIdx <= windowStartIdx) continue
    windows.push({
      label: `${dates[windowStartIdx]} ~ ${dates[windowEndIdx]}`,
      startDate: dates[windowStartIdx],
      endDate: dates[windowEndIdx],
      startIndex: Math.max(config.value.seq_length || 60, windowStartIdx),
      endIndex: windowEndIdx,
      dayCount: Math.max(0, windowEndIdx - Math.max(config.value.seq_length || 60, windowStartIdx))
    })
  }

  return windows.filter(window => window.dayCount > 0)
})

const multiBacktestRows = computed(() => (
  multiBacktestResults.value.map(item => {
    const rlMetrics = item.rlMetrics || {}
    const ruleMetrics = item.ruleMetrics || {}
    const rlReturn = normalizePercent(rlMetrics.total_return)
    const ruleReturn = normalizePercent(ruleMetrics.total_return)
    const winner = rlReturn === null || ruleReturn === null
      ? '-'
      : (Math.abs(rlReturn - ruleReturn) < 0.01 ? '接近' : (rlReturn > ruleReturn ? 'RL' : 'Rule'))

    return {
      label: item.label,
      sessionId: item.sessionId,
      rlReturn,
      ruleReturn,
      buyHoldReturn: normalizePercent(rlMetrics.baseline_return ?? ruleMetrics.benchmark_return),
      rlDrawdown: normalizePercent(rlMetrics.max_drawdown),
      ruleDrawdown: normalizePercent(ruleMetrics.max_drawdown),
      rlTradeCount: Number(rlMetrics.buy_count || 0) + Number(rlMetrics.sell_count || 0),
      ruleTradeCount: Number(ruleMetrics.trade_count || 0),
      winner
    }
  })
))

const averageNumeric = (values) => {
  const valid = values.filter(value => value !== null && value !== undefined && !Number.isNaN(Number(value))).map(Number)
  if (!valid.length) return null
  return valid.reduce((sum, value) => sum + value, 0) / valid.length
}

const multiBacktestSummary = computed(() => {
  if (!multiBacktestRows.value.length) return null
  return {
    totalWindows: multiBacktestRows.value.length,
    avgRlReturn: averageNumeric(multiBacktestRows.value.map(row => row.rlReturn)),
    avgRuleReturn: averageNumeric(multiBacktestRows.value.map(row => row.ruleReturn)),
    rlWins: multiBacktestRows.value.filter(row => row.winner === 'RL').length,
    ruleWins: multiBacktestRows.value.filter(row => row.winner === 'Rule').length
  }
})

// Selected LLM profile details
const selectedLlmProfile = computed(() => {
  if (!config.value.llm_profile_id) return null
  return llmProfiles.value.find(p => p.id === config.value.llm_profile_id)
})

// Current position state (latest step data)
const currentPosition = computed(() => {
  if (!backtestResult.value?.results?.length) {
    return { stock_owned: 0, balance: 0, asset: 0 }
  }
  const latest = backtestResult.value.results[backtestResult.value.results.length - 1]
  return {
    stock_owned: latest.stock_owned,
    balance: latest.balance,
    asset: latest.asset
  }
})

const actionDetailRaw = computed(() => {
  if (!selectedActionDetail.value) return ''
  return JSON.stringify(selectedActionDetail.value, null, 2)
})

const klineChartOption = computed(() => {
  if (!klineData.value.length) return {}
  
  const dates = klineData.value.map(d => d.date)
  const ohlc = klineData.value.map(d => [d.open, d.close, d.low, d.high])
  const volumes = klineData.value.map(d => d.volume)
  
  return {
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'cross' }
    },
    legend: {
      data: ['K线', '成交量', 'DIF', 'DEA', 'MACD', 'MA5', 'MA30', 'MA60', 'MA120'],
      textStyle: { color: '#94a3b8' }
    },
    grid: [
      { left: '10%', right: '8%', top: 50, height: '45%' },
      { left: '10%', right: '8%', top: '60%', height: '15%' },
      { left: '10%', right: '8%', top: '80%', height: '15%' }
    ],
    xAxis: [
      {
        type: 'category',
        data: dates,
        axisLine: { lineStyle: { color: '#334155' } },
        axisLabel: { color: '#94a3b8' },
        gridIndex: 0
      },
      {
        type: 'category',
        data: dates,
        gridIndex: 1,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { show: false }
      },
      {
        type: 'category',
        data: dates,
        gridIndex: 2,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { show: false }
      }
    ],
    yAxis: [
      {
        type: 'value',
        scale: true,
        axisLine: { lineStyle: { color: '#334155' } },
        axisLabel: { color: '#94a3b8' },
        splitLine: { lineStyle: { color: '#334155' } },
        gridIndex: 0
      },
      {
        type: 'value',
        scale: true,
        gridIndex: 1,
        axisLabel: { show: false },
        splitLine: { show: false }
      },
      {
        type: 'value',
        scale: true,
        gridIndex: 2,
        axisLabel: { color: '#94a3b8' },
        splitLine: { show: false }
      }
    ],
    dataZoom: [
      {
        type: 'slider',
        xAxisIndex: [0, 1, 2],
        start: dataZoomRange.value.start,
        end: dataZoomRange.value.end,
        bottom: 10,
        height: 20,
        borderColor: '#334155',
        backgroundColor: 'rgba(0,0,0,0.3)',
        fillerColor: 'rgba(99, 102, 241, 0.3)',
        handleStyle: { color: '#6366f1' },
        textStyle: { color: '#94a3b8' }
      },
      {
        type: 'inside',
        xAxisIndex: [0, 1, 2],
        start: dataZoomRange.value.start,
        end: dataZoomRange.value.end
      }
    ],
    series: [
      {
        name: 'K线',
        type: 'candlestick',
        data: ohlc,
        xAxisIndex: 0,
        yAxisIndex: 0,
        itemStyle: {
          color: '#10b981',
          color0: '#ef4444',
          borderColor: '#10b981',
          borderColor0: '#ef4444'
        }
      },
      {
        name: '成交量',
        type: 'bar',
        data: volumes,
        xAxisIndex: 1,
        yAxisIndex: 1,
        itemStyle: {
          color: (params) => {
            const item = klineData.value[params.dataIndex]
            return item.close >= item.open ? '#10b981' : '#ef4444'
          }
        }
      },
      // MACD Series
      {
        name: 'DIF',
        type: 'line',
        data: macdData.value?.dif,
        xAxisIndex: 2,
        yAxisIndex: 2,
        lineStyle: { color: '#6366f1', width: 1.5 },
        symbol: 'none'
      },
      {
        name: 'DEA',
        type: 'line',
        data: macdData.value?.dea,
        xAxisIndex: 2,
        yAxisIndex: 2,
        lineStyle: { color: '#f59e0b', width: 1.5 },
        symbol: 'none'
      },
      {
        name: 'MACD',
        type: 'bar',
        data: macdData.value?.macd,
        xAxisIndex: 2,
        yAxisIndex: 2,
        itemStyle: {
          color: (params) => params.value >= 0 ? '#10b981' : '#ef4444'
        },
        barMaxWidth: 8
      },
      // MA Series (shown on main chart - gridIndex 0)
      ...selectedMAS.value.map(period => {
        const maInfo = availableMAs.find(m => m.value === period)
        return {
          name: `MA${period}`,
          type: 'line',
          data: maData.value[`ma${period}`],
          xAxisIndex: 0,
          yAxisIndex: 0,
          smooth: true,
          lineStyle: { color: maInfo?.color || '#94a3b8', width: 1.5 },
          symbol: 'none',
          emphasis: { focus: 'series' }
        }
      })
    ]
  }
})

const backtestChartOption = computed(() => {
  if (!backtestResult.value?.results?.length) return {}

  const results = backtestResult.value.results
  const dates = results.map(r => r.date)

  const klineMap = {}
  if (klineData.value && klineData.value.length > 0) {
    klineData.value.forEach(k => {
      if (k?.date) klineMap[k.date] = k
    })
  }

  const pickPriceFromResult = (resultPrice, klinePrice, fallbackPrice) => {
    if (resultPrice !== undefined && resultPrice !== null) return resultPrice
    if (klinePrice !== undefined && klinePrice !== null) return klinePrice
    return fallbackPrice
  }

  const ohlc = results.map(r => {
    const k = klineMap[r.date]
    const open = pickPriceFromResult(r.open, k?.open, r.close)
    const close = pickPriceFromResult(r.close, k?.close, r.close)
    const low = pickPriceFromResult(r.low, k?.low, r.close)
    const high = pickPriceFromResult(r.high, k?.high, r.close)
    return [open, close, low, high]
  })

  // Buy/Sell markers with reasoning
  const buyPoints = results.filter(r => r.action_type === 'buy').map(r => {
    const k = klineMap[r.date]
    const low = pickPriceFromResult(r.low, k?.low, r.close)
    return ({
    coord: [r.date, low * 0.995],
    value: r.trade_shares,
    itemStyle: { color: '#10b981' },
    reasoning: r.reasoning || ''
    })
  })

  const sellPoints = results.filter(r => r.action_type === 'sell').map(r => {
    const k = klineMap[r.date]
    const high = pickPriceFromResult(r.high, k?.high, r.close)
    return ({
    coord: [r.date, high * 1.005],
    value: r.trade_shares,
    itemStyle: { color: '#ef4444' },
    reasoning: r.reasoning || ''
    })
  })
  
  return {
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'cross' },
      confine: true,
      appendToBody: true,
      className: 'backtest-tooltip',
      extraCssText: 'max-width: 450px; white-space: normal; word-break: break-word; z-index: 9999;',
      formatter: (params) => {
        // Check if this is a markPoint (buy/sell signal)
        if (params[0]?.seriesName === '买入' || params[0]?.seriesName === '卖出') {
          const data = params[0].data
          if (data?.reasoning) {
            // 处理reasoning文本中的换行符，并添加自动换行样式
            const reasoningHtml = data.reasoning
              .replace(/\n/g, '<br/>')
              .replace(/(.{100})/g, '$1<br/>')  // 每100字符强制换行
            return `
              <div style="max-width: 400px; white-space: normal; padding: 8px; word-break: break-word; overflow-wrap: break-word;">
                <strong>${params[0].seriesName}信号</strong><br/>
                价格: ${data.coord[1]}<br/>
                数量: ${data.value}<br/>
                <hr style="margin: 8px 0; border-color: #334155;"/>
                <strong>模型推理:</strong><br/>
                <span style="word-break: break-word; overflow-wrap: break-word;">${reasoningHtml}</span>
              </div>
            `
          }
          return `${params[0].seriesName}: ${data?.value || ''}`
        }

        // Default axis tooltip
        const idx = params[0]?.dataIndex
        if (idx === undefined) return ''
        const r = results[idx]
        let html = `<strong>${r.date}</strong><br/>`
        html += `开: ${r.open?.toFixed(2)} 收: ${r.close?.toFixed(2)}<br/>`
        html += `高: ${r.high?.toFixed(2)} 低: ${r.low?.toFixed(2)}<br/>`
        html += `操作: <span style="color:${r.action_type === 'buy' ? '#10b981' : r.action_type === 'sell' ? '#ef4444' : '#94a3b8'}">${r.action_type === 'buy' ? '买入' : r.action_type === 'sell' ? '卖出' : '持仓'}</span>`
        if (r.trade_shares > 0) {
          html += ` ${r.trade_shares}股<br/>`
        } else {
          html += '<br/>'
        }
        html += `资产: ¥${r.asset?.toLocaleString()}<br/>`
        html += `持仓: ${r.stock_owned?.toLocaleString()} 股<br/>`
        html += `现金: ¥${r.balance?.toLocaleString()}`
        if (r.reasoning) {
          // 处理reasoning文本中的换行符，并添加自动换行样式
          const reasoningHtml = r.reasoning
            .replace(/\n/g, '<br/>')
            .replace(/(.{100})/g, '$1<br/>')
          html += `<hr style="margin: 8px 0; border-color: #334155;"/>`
          html += `<strong>模型推理:</strong><br/><span style="word-break: break-word; overflow-wrap: break-word;">${reasoningHtml}</span>`
        }
        return html
      }
    },
    legend: {
      data: ['K线', '买入', '卖出'],
      textStyle: { color: '#94a3b8' }
    },
    grid: { left: '10%', right: '8%', top: 60, bottom: 60 },
    xAxis: {
      type: 'category',
      data: dates,
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8', rotate: 45 }
    },
    yAxis: {
      type: 'value',
      scale: true,
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' },
      splitLine: { lineStyle: { color: '#334155' } }
    },
    series: [
      {
        name: 'K线',
        type: 'candlestick',
        data: ohlc,
        itemStyle: {
          color: '#10b981',
          color0: '#ef4444',
          borderColor: '#10b981',
          borderColor0: '#ef4444'
        },
        markPoint: {
          symbol: 'triangle',
          symbolSize: 15,
          data: buyPoints.map(p => ({
            ...p,
            symbolRotate: 0
          }))
        }
      },
      {
        name: '买入',
        type: 'scatter',
        data: buyPoints.map(p => [p.coord[0], p.coord[1]]),
        symbol: 'triangle',
        symbolSize: 12,
        itemStyle: { color: '#10b981' }
      },
      {
        name: '卖出',
        type: 'scatter',
        data: sellPoints.map(p => [p.coord[0], p.coord[1]]),
        symbol: 'pin',
        symbolSize: 15,
        itemStyle: { color: '#ef4444' }
      }
    ]
  }
})

const assetChartOption = computed(() => {
  if (!backtestResult.value?.results?.length) return {}

  const results = backtestResult.value.results
  const dates = results.map(r => r.date)
  const assets = results.map(r => r.asset)
  const baselineAssets = results.map(r => r.baseline_asset)

  return {
    backgroundColor: 'transparent',
    tooltip: { trigger: 'axis' },
    legend: {
      data: ['策略资产', 'Buy & Hold'],
      textStyle: { color: '#94a3b8' },
      top: 10
    },
    xAxis: {
      type: 'category',
      data: dates,
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8', show: false }
    },
    yAxis: {
      type: 'value',
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' },
      splitLine: { lineStyle: { color: '#334155' } }
    },
    series: [
      {
        name: '策略资产',
        type: 'line',
        data: assets,
        smooth: true,
        areaStyle: {
          color: {
            type: 'linear',
            x: 0, y: 0, x2: 0, y2: 1,
            colorStops: [
              { offset: 0, color: 'rgba(99, 102, 241, 0.4)' },
              { offset: 1, color: 'rgba(99, 102, 241, 0)' }
            ]
          }
        },
        lineStyle: { color: '#6366f1', width: 2 },
        itemStyle: { color: '#6366f1' }
      },
      {
        name: 'Buy & Hold',
        type: 'line',
        data: baselineAssets,
        smooth: true,
        lineStyle: { color: '#f59e0b', width: 2, type: 'dashed' },
        itemStyle: { color: '#f59e0b' }
      }
    ]
  }
})

const getComparisonRange = () => {
  const resultRows = backtestResult.value?.results || []
  const firstDate = resultRows[0]?.date || ''
  const lastDate = resultRows[resultRows.length - 1]?.date || ''
  return {
    startDate: selectedRange.value.startDate || backtestResult.value?.config?.start_date || firstDate,
    endDate: selectedRange.value.endDate || backtestResult.value?.config?.end_date || lastDate
  }
}

const normalizePercent = (value) => {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return null
  return Number(value)
}

const formatPercentValue = (value) => {
  const numeric = normalizePercent(value)
  if (numeric === null) return '-'
  return `${numeric >= 0 ? '+' : ''}${numeric.toFixed(2)}%`
}

const formatPlainNumber = (value, digits = 2) => {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '-'
  return Number(value).toFixed(digits)
}

const metricClass = (value, lowerIsBetter = false) => {
  const numeric = normalizePercent(value)
  if (numeric === null || numeric === 0) return ''
  const positive = lowerIsBetter ? numeric < 0 : numeric > 0
  return positive ? 'positive-text' : 'negative-text'
}

const buildComparisonRows = (rlMetrics = {}, ruleMetrics = {}) => {
  const rlTradeCount = (Number(rlMetrics.buy_count || 0) + Number(rlMetrics.sell_count || 0)) || null
  const rows = [
    {
      key: 'total_return',
      label: '总收益率',
      type: 'percent',
      rlValue: rlMetrics.total_return,
      ruleValue: ruleMetrics.total_return
    },
    {
      key: 'excess_return',
      label: '超额收益',
      type: 'percent',
      rlValue: rlMetrics.excess_return,
      ruleValue: ruleMetrics.excess_return
    },
    {
      key: 'max_drawdown',
      label: '最大回撤',
      type: 'percent',
      lowerIsBetter: true,
      rlValue: rlMetrics.max_drawdown,
      ruleValue: ruleMetrics.max_drawdown
    },
    {
      key: 'final_asset',
      label: '最终资产',
      type: 'money',
      rlValue: rlMetrics.final_asset,
      ruleValue: ruleMetrics.final_value
    },
    {
      key: 'trade_count',
      label: '交易次数',
      type: 'number',
      lowerIsBetter: true,
      rlValue: rlTradeCount,
      ruleValue: ruleMetrics.trade_count
    },
    {
      key: 'sharpe_ratio',
      label: '夏普',
      type: 'ratio',
      rlValue: null,
      ruleValue: ruleMetrics.sharpe_ratio
    },
    {
      key: 'win_rate',
      label: '胜率',
      type: 'percent',
      rlValue: null,
      ruleValue: ruleMetrics.win_rate
    }
  ]

  return rows.map(row => {
    const rlValue = row.rlValue === null || row.rlValue === undefined ? null : Number(row.rlValue)
    const ruleValue = row.ruleValue === null || row.ruleValue === undefined ? null : Number(row.ruleValue)
    const delta = rlValue !== null && ruleValue !== null ? rlValue - ruleValue : null
    const format = (value) => {
      if (row.type === 'percent') return formatPercentValue(value)
      if (row.type === 'money') return value === null || value === undefined ? '-' : formatNumber(Number(value))
      return formatPlainNumber(value, row.type === 'ratio' ? 3 : 0)
    }
    return {
      ...row,
      rl: format(rlValue),
      rule: format(ruleValue),
      delta: row.type === 'percent' ? formatPercentValue(delta) : (delta === null ? '-' : `${delta >= 0 ? '+' : ''}${format(delta)}`),
      rlClass: metricClass(rlValue, row.lowerIsBetter),
      ruleClass: metricClass(ruleValue, row.lowerIsBetter),
      deltaClass: metricClass(delta, row.lowerIsBetter)
    }
  })
}

const comparisonRows = computed(() => {
  if (!ruleComparison.value) return []
  return buildComparisonRows(
    ruleComparison.value.rlMetrics || {},
    ruleComparison.value.ruleResult?.metrics || {}
  )
})

const comparisonChartOption = computed(() => {
  if (!ruleComparison.value) return {}
  const rlRows = ruleComparison.value.rlResults || []
  const ruleRows = ruleComparison.value.ruleResult?.equity_curve || []
  const dates = Array.from(new Set([
    ...rlRows.map(row => row.date),
    ...ruleRows.map(row => row.date)
  ].filter(Boolean))).sort()

  const mapByDate = (rows, valueKey) => {
    const map = new Map()
    for (const row of rows) {
      if (row?.date && row[valueKey] !== undefined && row[valueKey] !== null) {
        map.set(row.date, Number(row[valueKey]))
      }
    }
    return map
  }
  const rlAsset = mapByDate(rlRows, 'asset')
  const ruleAsset = mapByDate(ruleRows, 'asset')
  const benchmarkAsset = mapByDate(ruleRows, 'benchmark_asset')

  return {
    backgroundColor: 'transparent',
    tooltip: { trigger: 'axis' },
    legend: {
      data: ['RL 策略', 'Rule 策略', 'Buy & Hold'],
      textStyle: { color: '#94a3b8' },
      top: 8
    },
    grid: { left: 48, right: 24, top: 52, bottom: 36 },
    xAxis: {
      type: 'category',
      data: dates,
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8', show: false }
    },
    yAxis: {
      type: 'value',
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' },
      splitLine: { lineStyle: { color: '#334155' } }
    },
    series: [
      {
        name: 'RL 策略',
        type: 'line',
        smooth: true,
        data: dates.map(date => rlAsset.get(date) ?? null),
        lineStyle: { color: '#60a5fa', width: 2 },
        itemStyle: { color: '#60a5fa' }
      },
      {
        name: 'Rule 策略',
        type: 'line',
        smooth: true,
        data: dates.map(date => ruleAsset.get(date) ?? null),
        lineStyle: { color: '#22c55e', width: 2 },
        itemStyle: { color: '#22c55e' }
      },
      {
        name: 'Buy & Hold',
        type: 'line',
        smooth: true,
        data: dates.map(date => benchmarkAsset.get(date) ?? null),
        lineStyle: { color: '#f59e0b', width: 2, type: 'dashed' },
        itemStyle: { color: '#f59e0b' }
      }
    ]
  }
})

// Methods
const formatNumber = (num) => {
  if (!num) return '0'
  return num.toLocaleString('zh-CN', { maximumFractionDigits: 0 })
}

const formatDecisionMoney = (value) => {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '-'
  return `¥${Number(value).toLocaleString('zh-CN', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2
  })}`
}

const formatDecisionPrice = (value) => {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '-'
  return Number(value).toFixed(2)
}

const formatActionLabel = (actionType) => {
  if (actionType === 'buy') return '买入'
  if (actionType === 'sell') return '卖出'
  return '持有'
}

const filterStockOptions = (keyword = '') => {
  stockSearchKeyword.value = keyword
}

const onStockSelectVisibleChange = (visible) => {
  if (!visible) {
    stockSearchKeyword.value = ''
  }
}

const onStockChange = () => {
  stockSearchKeyword.value = ''
  if (!config.value.stock_code) {
    klineData.value = []
    backtestResult.value = null
    ruleComparison.value = null
    ruleComparisonError.value = ''
    return
  }
  loadKlineData()
}

const formatRulePresetLabel = (preset) => {
  const stockCode = preset.stock_code ? ` · ${preset.stock_code}` : ''
  return `${preset.name || preset.id}${stockCode}`
}

const pickDefaultRulePreset = (template) => {
  const presets = template?.param_presets || []
  return presets.find(item => item.id === 'cosco_601919_defensive_trend_plus') ||
    presets.find(item => item.stock_code === config.value.stock_code) ||
    presets[0] ||
    null
}

const getRuleTemplates = async () => {
  if (ruleTemplateCache.value) return ruleTemplateCache.value
  ruleTemplatesLoading.value = true
  try {
    const response = await ruleBacktestApi.listTemplates()
    ruleTemplateCache.value = response.templates || []
    const currentTemplate = ruleTemplateCache.value.find(item => item.template_id === ruleCompareConfig.value.templateId)
    const template = currentTemplate ||
      ruleTemplateCache.value.find(item => item.template_id === 'pid_ma_control') ||
      ruleTemplateCache.value[0]

    if (template) {
      ruleCompareConfig.value.templateId = template.template_id
      const preset = (template.param_presets || []).find(item => item.id === ruleCompareConfig.value.presetId) ||
        pickDefaultRulePreset(template)
      ruleCompareConfig.value.presetId = preset?.id || ''
    }
    return ruleTemplateCache.value
  } finally {
    ruleTemplatesLoading.value = false
  }
}

const onRuleTemplateChange = () => {
  const preset = pickDefaultRulePreset(selectedRuleTemplate.value)
  ruleCompareConfig.value.presetId = preset?.id || ''
  ruleComparison.value = null
  ruleComparisonError.value = ''
}

const onRulePresetChange = () => {
  ruleComparison.value = null
  ruleComparisonError.value = ''
}

const resolveRuleComparisonStrategy = async () => {
  const templates = await getRuleTemplates()
  const template = templates.find(item => item.template_id === ruleCompareConfig.value.templateId) ||
    templates.find(item => item.template_id === 'pid_ma_control') ||
    templates[0]
  if (!template) {
    throw new Error('未找到可用规则策略模板')
  }

  const presets = template.param_presets || []
  const preset = presets.find(item => item.id === ruleCompareConfig.value.presetId) || null

  return {
    templateId: template.template_id,
    templateName: template.name,
    presetName: preset?.name || '默认参数',
    params: preset?.params || template.defaults || {}
  }
}

const runRuleComparison = async (options = {}) => {
  const { silent = false } = options
  if (!backtestResult.value) {
    if (!silent) ElMessage.warning('请先完成一次RL回测')
    return
  }
  if (!isRlBacktestResult.value) {
    if (!silent) ElMessage.warning('当前结果不是RL/PPO回测，不能作为RL策略对比基准')
    return
  }

  const { startDate, endDate } = getComparisonRange()
  if (!startDate || !endDate) {
    if (!silent) ElMessage.warning('缺少可对齐的回测日期区间')
    return
  }

  ruleComparisonLoading.value = true
  ruleComparisonError.value = ''

  try {
    ruleComparison.value = await runRuleComparisonForResult(backtestResult.value, { startDate, endDate })
    if (!silent) ElMessage.success('规则策略对比完成')
  } catch (error) {
    const detail = error.response?.data?.detail
    ruleComparisonError.value = typeof detail === 'string'
      ? detail
      : (detail?.warnings?.join('；') || error.message || '规则策略对比失败')
  } finally {
    ruleComparisonLoading.value = false
  }
}

const runRuleComparisonForResult = async (rlResult, range = {}) => {
  const strategy = await resolveRuleComparisonStrategy()
  const rlMetrics = rlResult.metrics || calculatePartialMetrics(rlResult.results || [])
  const startDate = range.startDate || rlResult.config?.start_date || rlResult.results?.[0]?.date
  const endDate = range.endDate || rlResult.config?.end_date || rlResult.results?.[rlResult.results.length - 1]?.date
  const payload = {
    stock_code: config.value.stock_code || rlResult.stock_code,
    start_date: startDate,
    end_date: endDate,
    dataset: config.value.dataset || rlResult.config?.dataset || 'raw',
    initial_balance: Number(rlMetrics.initial_asset || config.value.initial_balance || 100000),
    initial_stock_owned: 0,
    execution: {
      price_mode: 'next_open',
      fee_rate: 0.0003,
      stamp_tax_rate: 0.001,
      slippage_rate: 0.0005,
      position_mode: 'all_in_all_out',
      lot_size: 100
    },
    strategy: {
      source_type: 'template',
      template_id: strategy.templateId,
      params: strategy.params
    }
  }

  const ruleResult = await ruleBacktestApi.run(payload)
  if (ruleResult.status !== 'success') {
    throw new Error(ruleResult.message || '规则策略回测失败')
  }

  return {
    ruleName: `${strategy.templateName} / ${strategy.presetName}`,
    payload,
    rlMetrics,
    rlResults: rlResult.results || [],
    ruleResult
  }
}

let autoRuleComparisonToken = 0
const scheduleAutoRuleComparison = async () => {
  const token = ++autoRuleComparisonToken
  await nextTick()
  if (
    token !== autoRuleComparisonToken ||
    !backtestResult.value ||
    !isRlBacktestResult.value ||
    running.value ||
    ruleComparison.value ||
    ruleComparisonLoading.value
  ) {
    return
  }
  await runRuleComparison({ silent: true })
}

watch(backtestResult, () => {
  if (backtestResult.value) {
    void scheduleAutoRuleComparison()
  }
}, { flush: 'post' })

const formatTime = (seconds) => {
  if (!seconds || seconds <= 0) return '--'
  if (seconds < 60) return `${Math.round(seconds)}秒`
  const mins = Math.floor(seconds / 60)
  const secs = Math.round(seconds % 60)
  return `${mins}分${secs}秒`
}

const estimateRemaining = (elapsedTime, progressPercent) => {
  const elapsed = Number(elapsedTime || 0)
  const percent = Number(progressPercent || 0)
  if (elapsed > 0 && percent > 0 && percent < 100) {
    return elapsed * ((100 - percent) / percent)
  }
  return 0
}

const mergeProgressUpdate = (payload = {}) => {
  const nextProgressPercent = payload.progress_percent ?? progress.value.progress_percent ?? 0
  const nextElapsedTime = payload.elapsed_time ?? progress.value.elapsed_time ?? 0
  const estimatedRemaining = payload.estimated_remaining ?? estimateRemaining(nextElapsedTime, nextProgressPercent)

  progress.value = {
    ...progress.value,
    current_step: payload.current_step ?? progress.value.current_step,
    total_steps: payload.total_steps ?? progress.value.total_steps,
    progress_percent: nextProgressPercent,
    current_date: payload.current_date ?? progress.value.current_date,
    agent_type: payload.agent_type ?? progress.value.agent_type,
    elapsed_time: nextElapsedTime,
    estimated_remaining: estimatedRemaining,
    step_time_ms: payload.step_time_ms ?? progress.value.step_time_ms,
    avg_step_time_ms: payload.avg_step_time_ms ?? progress.value.avg_step_time_ms,
    total_decision_time_ms: payload.total_decision_time_ms ?? progress.value.total_decision_time_ms,
    llm_failure_total: payload.llm_failure_total ?? progress.value.llm_failure_total,
    llm_failure_consecutive: payload.llm_failure_consecutive ?? progress.value.llm_failure_consecutive,
    llm_fallback_hold_count: payload.llm_fallback_hold_count ?? progress.value.llm_fallback_hold_count,
    llm_last_error: payload.llm_last_error ?? progress.value.llm_last_error
  }
}

const applySessionProgressSnapshot = (sessionInfo = {}, fallbackAgentType = 'ppo') => {
  mergeProgressUpdate({
    current_step: sessionInfo.current_step ?? 0,
    total_steps: sessionInfo.total_steps ?? 100,
    progress_percent: sessionInfo.progress_percent ?? 0,
    current_date: sessionInfo.current_date ?? '',
    agent_type: sessionInfo.agent_type || fallbackAgentType,
    elapsed_time: sessionInfo.elapsed_time ?? 0,
    step_time_ms: sessionInfo.step_time_ms ?? 0,
    avg_step_time_ms: sessionInfo.avg_step_time_ms ?? 0,
    total_decision_time_ms: sessionInfo.total_decision_time_ms ?? 0,
    llm_failure_total: sessionInfo.llm_failure_total ?? 0,
    llm_failure_consecutive: sessionInfo.llm_failure_consecutive ?? 0,
    llm_fallback_hold_count: sessionInfo.llm_fallback_hold_count ?? 0,
    llm_last_error: sessionInfo.llm_last_error ?? ''
  })
}

const handleBacktestProgressUpdate = (data = {}, context = {}) => {
  if (sessionLifecycle.value === 'cancelled' || sessionLifecycle.value === 'cancelling') return

  resetStaleDetection()
  adjustPollingInterval()
  mergeProgressUpdate(data)

  const sessionId = context.sessionId || currentSessionId.value
  if (sessionId && data.current_step !== undefined) {
    saveCursorState(sessionId, data.current_step, data.timestamp || Date.now())
  }

  const stepId = data.current_step ?? progress.value.current_step
  if (data.logs && data.logs.length > 0) {
    const entries = data.logs.map(log => ({
      type: log.type,
      content: log.content,
      stepId: log.step_id !== undefined ? log.step_id : stepId,
      actionType: log.action_type || ''
    }))
    void addStepLogsBatch(entries, { autoExpand: true })
  } else if (data.log) {
    addStepLog(data.log.type, data.log.content, stepId, data.log.action_type, { autoExpand: true })
  }

  if (data.streaming_chunks && data.streaming_chunks.length > 0) {
    const streamEntries = data.streaming_chunks.map(chunk => ({
      type: 'streaming',
      content: chunk.chunk,
      stepId: chunk.step_id !== undefined ? chunk.step_id : stepId,
      actionType: ''
    }))
    void addStepLogsBatch(streamEntries, { autoExpand: true })
  }

  if (data.latest_step_data) {
    upsertLatestStepData(data.latest_step_data, {
      status: 'running',
      agentType: data.agent_type || progress.value.agent_type || 'ppo',
      stockCode: context.stockCode || config.value.stock_code,
      sessionId,
      config: context.config || {}
    })
  }
}

const loadModels = async () => {
  loadingModels.value = true
  try {
    models.value = await modelsApi.list() || []
    ensurePpoModelSelected()
  } catch (e) {
    console.error('Failed to load models:', e)
  } finally {
    loadingModels.value = false
  }
}

const loadStocks = async () => {
  try {
    const result = await dataApi.listFiles()
    localStocks.value = result.files || []
    if (localStocks.value.length > 0 && !config.value.stock_code) {
      config.value.stock_code = localStocks.value[0].code
    }
  } catch (e) {
    console.error('Failed to load stocks:', e)
  }
}

const loadKlineData = async (startDate = null, endDate = null, options = {}) => {
  if (!config.value.stock_code) return
  const { resetBacktestResult = true } = options

  loadingKline.value = true
  klineData.value = []
  if (resetBacktestResult) {
    backtestResult.value = null
    resetBacktestStepSet([])
  }
  selectedRange.value = { start: null, end: null, startDate: '', endDate: '', dayCount: 0 }
  dataZoomRange.value = { start: 0, end: 100 }  // 重置为全量范围

  try {
    const cacheKey = [
      config.value.stock_code,
      config.value.dataset,
      startDate || '',
      endDate || ''
    ].join('|')

    let result = klineCache.get(cacheKey)
    if (!result) {
      result = await backtestApi.getKlineData(
        config.value.stock_code,
        config.value.dataset,
        startDate,
        endDate
      )
      klineCache.set(cacheKey, result)
    }

    klineData.value = result.data || []

    // Set default range to full data
    if (klineData.value.length > 0) {
      const totalRows = klineData.value.length
      selectedRange.value = {
        start: config.value.seq_length,
        end: totalRows,
        startDate: result.date_range?.start || klineData.value[config.value.seq_length]?.date || '',
        endDate: result.date_range?.end || klineData.value[totalRows - 1]?.date || '',
        dayCount: totalRows - config.value.seq_length
      }
    }
  } catch (e) {
    ElMessage.error('加载K线失败: ' + (e.response?.data?.detail || e.message))
  } finally {
    loadingKline.value = false
  }
}

// LLM Profile Management
const loadLlmProfiles = async (force = false) => {
  if (!force && llmProfilesLoadingTask) {
    return llmProfilesLoadingTask
  }

  if (!force && llmProfiles.value.length > 0) {
    return llmProfiles.value
  }

  loadingProfiles.value = true
  const requestTask = (async () => {
    try {
      const result = await llmApi.listProfiles({ force })
      llmProfiles.value = result.profiles || []

      // Auto-select first profile with API key if none selected
      if (!config.value.llm_profile_id && llmProfiles.value.length > 0) {
        const profileWithKey = llmProfiles.value.find(p => p.has_api_key)
        if (profileWithKey) {
          config.value.llm_profile_id = profileWithKey.id
        } else {
          config.value.llm_profile_id = llmProfiles.value[0].id
        }
      }
      return llmProfiles.value
    } catch (e) {
      console.error('Failed to load LLM profiles:', e)
      return []
    } finally {
      loadingProfiles.value = false
    }
  })()

  llmProfilesLoadingTask = requestTask
  try {
    return await requestTask
  } finally {
    if (llmProfilesLoadingTask === requestTask) {
      llmProfilesLoadingTask = null
    }
  }
}

const editProfile = () => {
  if (!config.value.llm_profile_id) return
  editingProfileId.value = config.value.llm_profile_id
  profileDialogMode.value = 'edit'
  showProfileDialog.value = true
}

const createProfile = () => {
  editingProfileId.value = ''
  profileDialogMode.value = 'create'
  showProfileDialog.value = true
}

const onProfileSaved = async (profile) => {
  // Reload profiles and select the saved one
  await loadLlmProfiles(true)
  config.value.llm_profile_id = profile.id
}

const onProfileDeleted = async (profileId) => {
  // Reload profiles
  await loadLlmProfiles(true)
  // Clear selection if deleted profile was selected
  if (config.value.llm_profile_id === profileId) {
    config.value.llm_profile_id = llmProfiles.value[0]?.id || ''
  }
}

// ===== 回测配置预设 =====
const loadPresets = () => {
  try {
    const raw = localStorage.getItem(PRESETS_STORAGE_KEY)
    const savedPresets = raw ? JSON.parse(raw) : []
    backtestPresets.value = [
      ...BUILTIN_BACKTEST_PRESETS,
      ...savedPresets.filter(preset =>
        !preset.builtin &&
        !BUILTIN_BACKTEST_PRESETS.some(builtin => builtin.id === preset.id)
      )
    ]
  } catch (e) {
    console.error('Failed to load presets:', e)
    backtestPresets.value = [...BUILTIN_BACKTEST_PRESETS]
  }
}

const savePresets = () => {
  localStorage.setItem(
    PRESETS_STORAGE_KEY,
    JSON.stringify(backtestPresets.value.filter(preset => !preset.builtin))
  )
}

const saveCurrentAsPreset = async () => {
  // 验证必填字段
  if (!config.value.stock_code || !selectedRange.value.startDate || !selectedRange.value.endDate) {
    ElMessage.warning('请先选择股票和回测日期范围')
    return
  }

  try {
    const { value: name } = await ElMessageBox.prompt(
      '为当前回测配置命名',
      '保存预设',
      {
        inputValue: `${config.value.stock_code} ${selectedRange.value.startDate}~${selectedRange.value.endDate}`,
        inputPattern: /.+/,
        inputErrorMessage: '名称不能为空',
        confirmButtonText: '保存',
        cancelButtonText: '取消'
      }
    )
    if (!name) return

    const preset = {
      id: crypto.randomUUID(),
      name: name.trim(),
      stock_code: config.value.stock_code,
      start_date: selectedRange.value.startDate,
      end_date: selectedRange.value.endDate,
      initial_balance: config.value.initial_balance,
      initial_stock_owned: config.value.initial_stock_owned,
      seq_length: config.value.seq_length,
      agent_type: config.value.agent_type,
      rule_template_id: ruleCompareConfig.value.templateId,
      rule_preset_id: ruleCompareConfig.value.presetId,
      created_at: new Date().toISOString()
    }
    backtestPresets.value.push(preset)
    savePresets()
    selectedPresetId.value = preset.id
    ElMessage.success(`预设 "${name}" 已保存`)
  } catch {
    // 用户取消
  }
}

const applyPreset = async (presetId) => {
  const preset = backtestPresets.value.find(p => p.id === presetId)
  if (!preset) return

  // 清除旧回测状态，确保可以开始新回测
  if (running.value) {
    ElMessage.warning('请等待当前回测完成或取消后再切换预设')
    return
  }
  backtestResult.value = null
  ruleComparison.value = null
  ruleComparisonError.value = ''
  resetBacktestStepSet([])
  clearLogs()

  // 填充 config
  config.value.agent_type = preset.agent_type || config.value.agent_type || 'ppo'
  config.value.stock_code = preset.stock_code
  config.value.initial_balance = preset.initial_balance
  config.value.initial_stock_owned = preset.initial_stock_owned
  config.value.seq_length = preset.seq_length
  if (preset.rule_template_id) {
    ruleCompareConfig.value.templateId = preset.rule_template_id
  }
  if (preset.rule_preset_id) {
    ruleCompareConfig.value.presetId = preset.rule_preset_id
  }
  if (config.value.agent_type === 'ppo' && !models.value.length) {
    await loadModels()
  }
  ensurePpoModelSelected()

  // 保存旧的 selectedRange，以便失败时回退
  const prevRange = { ...selectedRange.value }

  // 加载全量K线后再定位日期范围，避免日期过滤后行号从0开始导致 seq_length > 区间长度。
  await loadKlineData()

  // 定位 date picker 和 selectedRange
  await nextTick()

  if (klineData.value.length > 0) {
    const dates = klineData.value.map(d => d.date)
    const { startDate, endDate } = resolvePresetDateRange(preset)
    datePickerStart.value = startDate
    datePickerEnd.value = endDate

    const startIdx = findDateIndex(dates, startDate, 'start')
    const endIdx = findDateIndex(dates, endDate, 'end')
    if (startIdx >= 0 && endIdx >= startIdx) {
      const rangeStart = Math.max(config.value.seq_length || 30, startIdx)
      const rangeEnd = endIdx + 1
      selectedRange.value = {
        start: rangeStart,
        end: rangeEnd,
        startDate: dates[startIdx] || startDate,
        endDate: dates[endIdx] || endDate,
        dayCount: Math.max(0, rangeEnd - rangeStart)
      }
      const startPercent = (startIdx / dates.length) * 100
      const endPercent = ((endIdx + 1) / dates.length) * 100
      dataZoomRange.value = { start: startPercent, end: endPercent }

      // 应用到图表
      await nextTick()
      if (klineChartRef.value) {
        klineChartRef.value.dispatchAction({ type: 'dataZoom', start: startPercent, end: endPercent })
      }
      if (backtestChartRef.value) {
        backtestChartRef.value.dispatchAction({ type: 'dataZoom', start: startPercent, end: endPercent })
      }
      ElMessage.success(`已加载预设: ${preset.name}`)
    } else {
      ElMessage.warning(`预设日期范围(${startDate}~${endDate})不在K线数据范围内`)
    }
  } else {
    ElMessage.error(`加载 ${preset.stock_code} K线数据失败，请确认该股票数据已下载`)
  }
}

const deletePreset = async (presetId, event) => {
  event?.stopPropagation()
  const preset = backtestPresets.value.find(p => p.id === presetId)
  if (!preset) return
  if (preset.builtin) {
    ElMessage.info('内置预设不能删除')
    return
  }

  try {
    await ElMessageBox.confirm(
      `确定删除预设 "${preset.name}"？`,
      '删除预设',
      { type: 'warning', confirmButtonText: '删除', cancelButtonText: '取消' }
    )
    backtestPresets.value = backtestPresets.value.filter(p => p.id !== presetId)
    savePresets()
    if (selectedPresetId.value === presetId) selectedPresetId.value = ''
    ElMessage.success('预设已删除')
  } catch {
    // 用户取消
  }
}

// Legacy LLM config loading (for backward compatibility)
const loadLlmConfig = async () => {
  try {
    const result = await llmApi.getConfig()
    llmConfig.value = result
  } catch (e) {
    console.error('Failed to load LLM config:', e)
  }
}

// System Prompt 管理函数
const loadSystemPromptFromStorage = () => {
  try {
    const saved = localStorage.getItem(CUSTOM_SYSTEM_PROMPT_KEY)
    if (saved) {
      customSystemPrompt.value = saved
    }
  } catch (e) {
    console.error('Failed to load system prompt from storage:', e)
  }
}

const saveSystemPromptToStorage = () => {
  try {
    localStorage.setItem(CUSTOM_SYSTEM_PROMPT_KEY, customSystemPrompt.value)
    ElMessage.success('System Prompt 已保存')
  } catch (e) {
    console.error('Failed to save system prompt to storage:', e)
    ElMessage.error('保存失败')
  }
}

const applyCustomSystemPrompt = () => {
  if (!customSystemPrompt.value) {
    ElMessage.warning('请先输入 System Prompt')
    return
  }
  // 应用后，对话框中会显示当前的 customSystemPrompt
  ElMessage.success('System Prompt 已应用，回测时将使用此 Prompt')
}

const clearCustomSystemPrompt = () => {
  customSystemPrompt.value = ''
  localStorage.removeItem(CUSTOM_SYSTEM_PROMPT_KEY)
  ElMessage.info('已清除自定义 System Prompt')
}

const onDataZoom = (params) => {
  // Update selected range based on dataZoom
  const totalLen = klineData.value.length
  let startPct, endPct

  if (params.batch) {
    startPct = params.batch[0].start
    endPct = params.batch[0].end
  } else {
    startPct = params.start
    endPct = params.end
  }

  // 同步保存 dataZoom 百分比，防止 computed 重置用户选择
  dataZoomRange.value = { start: startPct, end: endPct }

  const startIdx = Math.floor(totalLen * startPct / 100)
  const endIdx = Math.ceil(totalLen * endPct / 100)

  // Get date info from klineData
  const startDate = klineData.value[startIdx]?.date || ''
  const endDate = klineData.value[endIdx - 1]?.date || ''

  selectedRange.value = {
    start: Math.max(config.value.seq_length, startIdx),
    end: endIdx,
    startDate: startDate,
    endDate: endDate,
    dayCount: endIdx - Math.max(config.value.seq_length, startIdx)
  }

  // 同步日期选择器
  datePickerStart.value = startDate
  datePickerEnd.value = endDate
}

const runRangeBacktest = async () => {
  if (!canRunBacktest.value) {
    if (config.value.agent_type === 'ppo') {
      ElMessage.warning('请先选择模型和回测范围')
    } else {
      ElMessage.warning('请先选择LLM配置和回测范围')
    }
    return
  }

  // Validate LLM config if using LLM agent
  if (config.value.agent_type === 'llm' && !selectedLlmProfile.value?.has_api_key) {
    ElMessage.warning('请先配置LLM API Key')
    editProfile()
    return
  }

  running.value = true
  sessionLifecycle.value = 'running'
  resetStaleDetection()
  startStaleDetection()
  backtestResult.value = null
  ruleComparison.value = null
  ruleComparisonError.value = ''
  resetBacktestStepSet([])
  clearLogs()  // Clear step logs

  // Reset progress
  progress.value = {
    current_step: 0,
    total_steps: selectedRange.value.end - selectedRange.value.start,
    progress_percent: 0,
    current_date: '',
    agent_type: config.value.agent_type,
    elapsed_time: 0,
    estimated_remaining: 0,
    step_time_ms: 0,
    avg_step_time_ms: 0,
    total_decision_time_ms: 0,
    llm_failure_total: 0,
    llm_failure_consecutive: 0,
    llm_fallback_hold_count: 0,
    llm_last_error: ''
  }

  try {
    const requestData = {
      stock_code: config.value.stock_code,
      // 使用日期索引（推荐）或行号索引（兼容旧版本）
      start_date: selectedRange.value.startDate || undefined,
      end_date: selectedRange.value.endDate || undefined,
      // 保留行号索引作为后备
      start_index: selectedRange.value.start,
      end_index: selectedRange.value.end,
      seq_length: config.value.seq_length,
      initial_balance: config.value.initial_balance,
      initial_stock_owned: config.value.initial_stock_owned,
      dataset: config.value.dataset,
      agent_type: config.value.agent_type
    }

    // Add agent-specific options
    if (config.value.agent_type === 'ppo') {
      requestData.model_path = config.value.model_path
      requestData.deterministic = config.value.deterministic
    } else {
      // LLM agent: use profile ID and debug mode
      requestData.llm_profile_id = config.value.llm_profile_id
      requestData.debug_mode = config.value.debug_mode
      // 添加自定义 System Prompt
      if (customSystemPrompt.value) {
        requestData.system_prompt = customSystemPrompt.value
      }
    }

    // Start async backtest
    const startResult = await backtestApi.startAsync(requestData)
    currentSessionId.value = startResult.session_id
    sessionLifecycle.value = 'running'

    // Show progress dialog
    showProgressDialog.value = true

    // Connect SSE for progress updates
    backtestWebSocket.value = createBacktestSSE(startResult.session_id, {
      onOpen: () => {
        console.log('[Backtest SSE] Connection established, session_id:', startResult.session_id)
        resetStaleDetection()
      },
      onProgress: (data) => {
        handleBacktestProgressUpdate(data, {
          sessionId: startResult.session_id,
          stockCode: requestData.stock_code,
          config: requestData
        })
      },
      onComplete: (data) => {
        console.log('[Backtest SSE] Complete:', { type: data.type, status: data.status, has_result: !!data.result })
        running.value = false
        stopStaleDetection()
        stopBackgroundPolling()

        // 后端发送 type: "completed" 和 status: "completed"，两者都需要检查
        if (data.status === 'completed' && data.result) {
          sessionLifecycle.value = 'completed'
          showProgressDialog.value = false
          backtestResult.value = data.result
          resetBacktestStepSet(data.result.results || [])
          ElMessage.success(`回测完成! 收益率: ${data.result.metrics?.total_return}%`)
        } else if (data.status === 'cancelled') {
          sessionLifecycle.value = 'cancelled'
          showProgressDialog.value = true
          ElMessage.info('回测已取消')
        } else if (data.status === 'failed') {
          sessionLifecycle.value = 'failed'
          showProgressDialog.value = false
          ElMessage.error('回测失败: ' + (data.error || '未知错误'))
        } else {
          // 备用检查：如果 type 字段存在
          console.log('[Backtest SSE] 未匹配的状态，使用备用检查:', data)
          if (data.type === 'completed' && data.result) {
            sessionLifecycle.value = 'completed'
            showProgressDialog.value = false
            backtestResult.value = data.result
            resetBacktestStepSet(data.result.results || [])
            ElMessage.success(`回测完成! 收益率: ${data.result.metrics?.total_return}%`)
          } else if (data.type === 'cancelled') {
            sessionLifecycle.value = 'cancelled'
            showProgressDialog.value = true
            ElMessage.info('回测已取消')
          } else if (data.type === 'failed') {
            sessionLifecycle.value = 'failed'
            showProgressDialog.value = false
            ElMessage.error('回测失败: ' + (data.error || '未知错误'))
          }
        }

        // Clean up WebSocket
        if (backtestWebSocket.value) {
          backtestWebSocket.value.close()
          backtestWebSocket.value = null
        }
      },
      onError: (error) => {
        console.error('[Backtest SSE] Error:', error)
      },
      onReconnect: ({ attempt, maxAttempts }) => {
        console.log(`[Backtest SSE] Reconnecting (${attempt}/${maxAttempts})`)
      },
      onClose: (event) => {
        console.log('[Backtest SSE] Closed:', { code: event.code, reason: event.reason })
        // 【新增】检查是否是用户主动取消
        // 如果sessionLifecycle是cancelled/cancelling，说明是用户取消操作
        if (sessionLifecycle.value === 'cancelling' || sessionLifecycle.value === 'cancelled') {
          // 用户已取消，不需要额外处理
          return
        }
        // 如果是意外的断开，尝试检查状态
        if (currentSessionId.value && running.value) {
          // WebSocket意外断开，检查后端状态
          backtestApi.getStatus(currentSessionId.value).then(status => {
            const backendStatus = status?.status || status?.type || ''
            console.log('[Backtest SSE] Backend status after close:', backendStatus)

            if (backendStatus === 'cancelled' || backendStatus === 'completed' || backendStatus === 'failed') {
              // 后端已完成，清理状态
              stopStaleDetection()
              stopBackgroundPolling()
              running.value = false
              showProgressDialog.value = false
              if (backendStatus === 'completed') {
                sessionLifecycle.value = 'completed'
                // 需要获取完整结果
                backtestApi.getResult(currentSessionId.value).then(result => {
                  backtestResult.value = result
                  resetBacktestStepSet(result?.results || [])
                  ElMessage.success(`回测完成! 收益率: ${result?.metrics?.total_return}%`)
                }).catch(() => {
                  ElMessage.success('回测完成')
                })
              } else if (backendStatus === 'cancelled') {
                sessionLifecycle.value = 'cancelled'
                ElMessage.info('回测已取消')
              } else {
                sessionLifecycle.value = 'failed'
                const errorMsg = status?.error || '未知错误'
                ElMessage.error('回测失败: ' + errorMsg)
              }
            } else if (backendStatus === 'running' || backendStatus === 'pending') {
              // 【关键修复】后端仍在运行中，WebSocket可能是临时断开
              // 不要标记为失败，而是尝试重新连接
              console.log('[Backtest SSE] Backend still running, attempting to reconnect...')
              ElMessage.info('连接中断，正在重连...')
              // 延迟后尝试重新建立WebSocket连接
              setTimeout(() => {
                if (running.value && currentSessionId.value) {
                  console.log('[Backtest SSE] Reconnecting...')
                  // 清理旧的WebSocket连接
                  if (backtestWebSocket.value) {
                    backtestWebSocket.value = null
                  }
                  // 重新连接（不改变running状态）
                  connectBacktestWebSocket(currentSessionId.value)
                }
              }, 2000)
            } else {
              // 未知状态，保守处理：不改变状态，只提示用户
              console.warn('[Backtest SSE] Unknown backend status:', backendStatus)
              ElMessage.warning('连接已断开，请检查后端状态')
            }
          }).catch(error => {
            // 【关键修复】API调用失败时的处理
            console.error('[Backtest SSE] Failed to get backend status:', error)
            // 如果API调用失败，可能是：
            // 1. 后端崩溃/重启（无法连接）
            // 2. Session已清理（404）
            // 3. 网络问题
            // 安全恢复：重置 running 状态，避免按钮永久 disabled
            console.warn('[Backtest SSE] Auto-recovering from stuck running state')
            running.value = false
            showProgressDialog.value = false
            sessionLifecycle.value = 'failed'
            stopStaleDetection()
            stopBackgroundPolling()
            ElMessage.warning('连接已断开，回测状态已重置，可重新开始回测')
          })
        }
      }
    })

  } catch (e) {
    showProgressDialog.value = false
    running.value = false
    sessionLifecycle.value = 'failed'
    stopStaleDetection()
    ElMessage.error('回测启动失败: ' + (e.response?.data?.detail || e.message))
  }
}

const sleep = (ms) => new Promise(resolve => setTimeout(resolve, ms))

const buildPpoBacktestRequest = (range) => ({
  stock_code: config.value.stock_code,
  start_date: range.startDate,
  end_date: range.endDate,
  start_index: range.startIndex ?? range.start,
  end_index: range.endIndex ?? range.end,
  seq_length: config.value.seq_length,
  initial_balance: config.value.initial_balance,
  initial_stock_owned: config.value.initial_stock_owned,
  dataset: config.value.dataset,
  agent_type: 'ppo',
  model_path: config.value.model_path,
  deterministic: config.value.deterministic,
  uncertainty_enabled: config.value.uncertainty_enabled,
  uncertainty_shrink_factor: config.value.uncertainty_shrink_factor,
  uncertainty_perturbation_ratio: config.value.uncertainty_perturbation_ratio,
  uncertainty_num_perturbations: config.value.uncertainty_num_perturbations
})

const waitForBacktestResult = async (sessionId, label) => {
  const timeoutMs = Math.max(Number(config.value.timeout_minutes || 5) * 60 * 1000, MULTI_BACKTEST_MIN_TIMEOUT_MS)
  const startedAt = Date.now()

  while (Date.now() - startedAt < timeoutMs) {
    const status = await backtestApi.getStatus(sessionId)
    const backendStatus = status?.status || status?.type || ''
    if (status?.progress_percent !== undefined) {
      multiBacktestProgress.value = {
        ...multiBacktestProgress.value,
        label: `${label} ${Math.round(Number(status.progress_percent || 0))}%`
      }
    }

    if (backendStatus === 'completed') {
      try {
        const fullResult = await backtestApi.getFullResult(sessionId)
        return {
          ...fullResult,
          session_id: fullResult?.session_id || sessionId
        }
      } catch (error) {
        if (status?.result) {
          return {
            ...status.result,
            session_id: sessionId
          }
        }
        throw error
      }
    }
    if (backendStatus === 'failed') {
      throw new Error(status?.error || `${label} 回测失败`)
    }
    if (backendStatus === 'cancelled') {
      throw new Error(`${label} 回测被取消`)
    }

    await sleep(MULTI_BACKTEST_POLL_INTERVAL_MS)
  }

  throw new Error(`${label} 回测超时`)
}

const runMultiRangeBacktest = async () => {
  if (!canRunMultiBacktest.value) {
    ElMessage.warning('请先选择PPO模型、股票和有效日期范围')
    return
  }

  const windows = [...multiBacktestWindows.value]
  if (!windows.length) {
    ElMessage.warning('当前日期范围无法拆分为有效多区间')
    return
  }

  multiBacktestRunning.value = true
  multiBacktestResults.value = []
  multiBacktestError.value = ''
  multiBacktestProgress.value = {
    current: 0,
    total: windows.length,
    label: ''
  }

  try {
    await getRuleTemplates()
    for (let index = 0; index < windows.length; index++) {
      const window = windows[index]
      multiBacktestProgress.value = {
        current: index + 1,
        total: windows.length,
        label: window.label
      }

      const startResult = await backtestApi.startAsync(buildPpoBacktestRequest(window))
      const rlResult = await waitForBacktestResult(startResult.session_id, window.label)
      const normalizedRlResult = {
        ...rlResult,
        stock_code: rlResult.stock_code || config.value.stock_code,
        agent_type: rlResult.agent_type || 'ppo',
        config: {
          ...(rlResult.config || {}),
          start_date: window.startDate,
          end_date: window.endDate,
          dataset: config.value.dataset
        },
        metrics: rlResult.metrics || calculatePartialMetrics(rlResult.results || [])
      }
      const comparison = await runRuleComparisonForResult(normalizedRlResult, {
        startDate: window.startDate,
        endDate: window.endDate
      })

      multiBacktestResults.value.push({
        label: window.label,
        startDate: window.startDate,
        endDate: window.endDate,
        sessionId: startResult.session_id,
        rlMetrics: comparison.rlMetrics,
        ruleMetrics: comparison.ruleResult?.metrics || {},
        ruleName: comparison.ruleName
      })
    }
    ElMessage.success('多区间回测完成')
  } catch (error) {
    const detail = error.response?.data?.detail
    multiBacktestError.value = typeof detail === 'string'
      ? detail
      : (detail?.warnings?.join('；') || error.message || '多区间回测失败')
    ElMessage.warning(multiBacktestError.value)
  } finally {
    multiBacktestRunning.value = false
  }
}

const cancelBacktest = async () => {
  if (!currentSessionId.value || sessionLifecycle.value === 'cancelled') return

  cancelling.value = true
  sessionLifecycle.value = 'cancelling'

  try {
    // 发送取消请求到后端
    await backtestApi.cancel(currentSessionId.value)

    // 【关键修复】立即断开WebSocket连接，防止继续接收消息
    if (backtestWebSocket.value) {
      backtestWebSocket.value.close()
      backtestWebSocket.value = null
    }

    // 停止后台轮询
    stopBackgroundPolling()

    // 【修复】立即更新UI状态为 cancelled，而不是等待8秒
    // 由于后端可能需要一点时间才能真正停止，设置一个较短的超时来确认状态
    sessionLifecycle.value = 'cancelled'
    running.value = false
    showProgressDialog.value = true

    // 简短延迟后检查后端状态，确保UI状态与后端一致
    setTimeout(async () => {
      try {
        const status = await backtestApi.getStatus(currentSessionId.value)
        const backendStatus = status?.status || status?.type || ''
        if (backendStatus === 'cancelled') {
          sessionLifecycle.value = 'cancelled'
          ElMessage.info('回测已取消')
        } else if (backendStatus === 'completed') {
          // 后端已经完成，可能cancel请求晚了一步
          sessionLifecycle.value = 'completed'
          ElMessage.info('回测已完成')
        } else {
          // 仍然在运行，设置为 cancelled 并保持显示
          sessionLifecycle.value = 'cancelled'
          ElMessage.info('取消请求已发送')
        }
      } catch {
        // 后端可能已经清理了会话状态，这通常意味着已经取消
        sessionLifecycle.value = 'cancelled'
        ElMessage.info('回测已取消')
      }
    }, 2000)

  } catch (e) {
    sessionLifecycle.value = 'running'
    ElMessage.error('取消失败: ' + (e.response?.data?.detail || e.message))
  } finally {
    cancelling.value = false
  }
}

const deleteBacktest = async () => {
  if (!currentSessionId.value) return

  try {
    await ElMessageBox.confirm('确定要删除此回测及其所有数据吗？此操作不可恢复。', '确认删除', {
      confirmButtonText: '确定删除',
      cancelButtonText: '取消',
      type: 'warning'
    })
  } catch {
    return // User cancelled
  }

  deleting.value = true
  const sessionIdToDelete = currentSessionId.value
  const wasActiveSession = isSessionLifecycleActive.value

  // 清理本地状态的辅助函数
  const cleanupLocalState = () => {
    showProgressDialog.value = false
    running.value = false
    sessionLifecycle.value = 'idle'
    currentSessionId.value = ''

    // Remove from running list
    const index = runningBacktests.value.findIndex(b => b.session_id === sessionIdToDelete)
    if (index !== -1) {
      runningBacktests.value.splice(index, 1)
    }

    // Keep history list and current view in sync
    backtestHistory.value = backtestHistory.value.filter(b => b.session_id !== sessionIdToDelete)
    if (backtestResult.value?.session_id === sessionIdToDelete) {
      backtestResult.value = null
      resetBacktestStepSet([])
    }
  }

  try {
    if (isSessionLifecycleActive.value) {
      const result = await backtestApi.cancelAndDelete(sessionIdToDelete)
      if (result?.status === 'cancel_requested') {
        sessionLifecycle.value = 'cancelling'
        ElMessage.info('已发送取消请求，当前会话尚未完全结束，请稍后重试删除')
        return
      }
    } else {
      await backtestApi.delete(sessionIdToDelete)
    }

    cleanupLocalState()
    ElMessage.success(wasActiveSession ? '回测已取消并删除' : '回测已删除')
  } catch (e) {
    // 即使后端返回404，也应该清理本地状态
    // （session可能已被其他方式删除，或子进程结束后状态已清理）
    if (e.response?.status === 404) {
      cleanupLocalState()
      ElMessage.warning('会话已不存在，已清理本地状态')
    } else if (e.response?.status === 409) {
      ElMessage.warning('回测仍在运行，正在尝试取消。请稍后再删除')
    } else {
      ElMessage.error('删除失败: ' + (e.response?.data?.detail || e.message))
    }
  } finally {
    deleting.value = false
  }
}

// Check for running backtests on page load
const checkRunningBacktests = async () => {
  try {
    const result = await backtestApi.getRunning()
    const runningList = result.running || []

    // 合并localStorage中的running sessions（用于页面刷新后的恢复）
    const localRunningSessions = loadRunningSessions()
    if (localRunningSessions.length > 0) {
      console.log('[RunningBacktests] Found local running sessions:', localRunningSessions.length)

      // 检查是否有local sessions不在服务器返回的列表中
      const serverIds = new Set(runningList.map(s => s.session_id))
      const orphanedSessions = localRunningSessions.filter(s => !serverIds.has(s.session_id))

      if (orphanedSessions.length > 0) {
        console.log('[RunningBacktests] Orphaned sessions found:', orphanedSessions.length)
        // 添加 orphaned sessions 到列表（服务器可能暂时没更新）
        orphanedSessions.forEach(session => {
          // 标记为可能stale
          session.status = 'stale'
          session.isLocalRestore = true
        })
        runningList.push(...orphanedSessions)
      }
    }

    runningBacktests.value = runningList

    // 保存到localStorage
    saveRunningSessions(runningList)

    return runningList
  } catch (e) {
    console.error('Failed to check running backtests:', e)
    return []
  }
}

// Load backtest history
const loadBacktestHistory = async (force = false, agentType = config.value.agent_type) => {
  const requestedAgentType = agentType === 'llm' ? 'llm' : 'ppo'
  const requestSeq = ++historyRequestSeq
  loadingHistory.value = true
  try {
    const [runningResult, historyResult] = await Promise.all([
      backtestApi.getRunning(),
      backtestApi.listHistory(
        { limit: 20, terminal_only: true, agent_type: requestedAgentType },
        { force }
      )
    ])
    if (requestSeq !== historyRequestSeq || requestedAgentType !== config.value.agent_type) {
      return
    }
    const runningList = runningResult.running || []
    runningBacktests.value = runningList

    const sessions = historyResult.sessions || []
    // 过滤掉正在运行的会话，避免重复显示
    const runningIds = new Set(runningList.map(bt => bt.session_id))
    backtestHistory.value = sessions.filter(bt =>
      !runningIds.has(bt.session_id) && bt.status !== 'running'
    )
  } catch (e) {
    console.error('Failed to load backtest history:', e)
  } finally {
    if (requestSeq === historyRequestSeq) {
      loadingHistory.value = false
    }
  }
}

const deleteHistoryBacktest = async (sessionId) => {
  if (!sessionId) return

  try {
    await ElMessageBox.confirm('确定要删除此历史回测吗？此操作不可恢复。', '确认删除', {
      confirmButtonText: '确定删除',
      cancelButtonText: '取消',
      type: 'warning'
    })
  } catch {
    return
  }

  try {
    await backtestApi.delete(sessionId)
    backtestHistory.value = backtestHistory.value.filter(b => b.session_id !== sessionId)
    runningBacktests.value = runningBacktests.value.filter(b => b.session_id !== sessionId)

    if (currentSessionId.value === sessionId) {
      showProgressDialog.value = false
      running.value = false
      sessionLifecycle.value = 'idle'
      currentSessionId.value = ''
    }
    if (backtestResult.value?.session_id === sessionId) {
      backtestResult.value = null
      resetBacktestStepSet([])
    }

    ElMessage.success('历史回测已删除')
  } catch (e) {
    // Treat 404 as already deleted to keep UI consistent
    if (e.response?.status === 404) {
      backtestHistory.value = backtestHistory.value.filter(b => b.session_id !== sessionId)
      runningBacktests.value = runningBacktests.value.filter(b => b.session_id !== sessionId)
      ElMessage.warning('会话已不存在，已从列表移除')
    } else if (e.response?.status === 409) {
      ElMessage.warning('会话仍在运行，请先取消后再删除')
      await loadBacktestHistory(true)
    } else {
      ElMessage.error('删除失败: ' + (e.response?.data?.detail || e.message))
    }
  }
}

const getDateRangeFromResults = (results) => {
  if (!Array.isArray(results) || results.length === 0) {
    return { startDate: '', endDate: '' }
  }

  let minDate = ''
  let maxDate = ''

  for (const row of results) {
    const date = row?.date
    if (!date) continue
    if (!minDate || date < minDate) minDate = date
    if (!maxDate || date > maxDate) maxDate = date
  }

  return { startDate: minDate, endDate: maxDate }
}

const resolveHistoryViewContext = (result) => {
  const resultConfig = (result?.config && typeof result.config === 'object') ? result.config : {}
  const fallbackRange = getDateRangeFromResults(result?.results || [])

  return {
    stockCode: resultConfig.stock_code || result?.stock_code || '',
    dataset: resultConfig.dataset || config.value.dataset || 'raw',
    startDate: resultConfig.start_date || fallbackRange.startDate || '',
    endDate: resultConfig.end_date || fallbackRange.endDate || ''
  }
}

// View a historical backtest result
const viewHistoryBacktest = async (bt) => {
  // 如果是正在运行或未完成的回测，改用restoreBacktest
  if (bt.status === 'running' || bt.status === 'incomplete') {
    // 尝试从running列表找到完整信息
    const runningBt = runningBacktests.value.find(r => r.session_id === bt.session_id)
    if (runningBt) {
      restoreBacktest(runningBt)
      return
    }
    // 如果不在running列表，尝试恢复
    await restoreBacktest(bt)
    return
  }

  try {
    // Load full result with step data
    const result = await backtestApi.getFullResult(bt.session_id)
    const resultConfig = (result?.config && typeof result.config === 'object') ? result.config : {}
    // 优先使用result中的config，其次使用history列表项中的config
    const btConfig = (bt?.config && typeof bt.config === 'object') ? bt.config : {}

    const stockCode = resultConfig.stock_code || result?.stock_code || bt.stock_code || btConfig.stock_code || ''
    const dataset = resultConfig.dataset || config.value.dataset || 'raw'
    // 优先使用result中的日期，其次使用history列表项中的config
    const startDate = resultConfig.start_date || btConfig.start_date || ''
    const endDate = resultConfig.end_date || btConfig.end_date || ''

    if (stockCode && config.value.stock_code && config.value.stock_code !== stockCode) {
      console.warn(`[History View] Stock context switched for session ${bt.session_id}: ${config.value.stock_code} -> ${stockCode}`)
    }

    if (stockCode) config.value.stock_code = stockCode
    if (dataset) config.value.dataset = dataset
    if (startDate) config.value.start_date = startDate
    if (endDate) config.value.end_date = endDate

    // Keep K-line panel consistent with the selected historical session.
    if (stockCode) {
      await loadKlineData(startDate || null, endDate || null)

      // Restore dataZoom range for K-line chart
      if (startDate && endDate && klineData.value.length > 0) {
        await nextTick()
        const dates = klineData.value.map(d => d.date)
        const startIdx = dates.findIndex(d => d >= startDate)
        const endIdx = dates.findLastIndex(d => d <= endDate)
        if (startIdx >= 0 && endIdx >= startIdx) {
          const startPercent = (startIdx / dates.length) * 100
          const endPercent = ((endIdx + 1) / dates.length) * 100

          if (klineChartRef.value) {
            klineChartRef.value.dispatchAction({ type: 'dataZoom', start: startPercent, end: endPercent })
          }
          if (backtestChartRef.value) {
            backtestChartRef.value.dispatchAction({ type: 'dataZoom', start: startPercent, end: endPercent })
          }
        }
      }
    }

    backtestResult.value = result
    resetBacktestStepSet(result.results || [])

    // Show success message
    if (result.results && result.results.length > 0) {
      const displayStockCode = stockCode || result.stock_code || bt.stock_code || '-'
      ElMessage.success(`已加载历史回测: ${displayStockCode}, 收益率: ${result.metrics?.total_return}%`)
    } else {
      ElMessage.info('已加载历史回测（无步骤数据）')
    }
  } catch (e) {
    console.error('Failed to load history backtest:', e)
    ElMessage.error('加载历史回测失败: ' + (e.response?.data?.detail || e.message))
  }
}

// Format datetime for display
const formatDateTime = (isoString) => {
  if (!isoString) return ''
  const date = new Date(isoString)
  return date.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit'
  })
}

// Polling timer for background backtests
let backgroundPollingTimer = null

// ===== Stale Session Detection =====
const STALE_TIMEOUT_MS = 60000 // 60 seconds without update = stale
const ACTIVE_TIMEOUT_MS = 30000 // 30 seconds = active, 30-60s = uncertain, >60s = stale
let lastUpdateTime = 0
let staleCheckTimer = null

// Session状态枚举
const SessionStatus = {
  ACTIVE: 'active',      // < 30秒无更新
  UNCERTAIN: 'uncertain', // 30-60秒无更新
  STALE: 'stale'         // > 60秒无更新
}

/**
 * 获取当前session状态
 */
const getSessionStatus = () => {
  if (!running.value) return null
  const timeSinceUpdate = Date.now() - lastUpdateTime
  if (timeSinceUpdate < ACTIVE_TIMEOUT_MS) return SessionStatus.ACTIVE
  if (timeSinceUpdate < STALE_TIMEOUT_MS) return SessionStatus.UNCERTAIN
  return SessionStatus.STALE
}

/**
 * Start stale detection timer
 * Checks periodically if we've received updates recently
 */
const startStaleDetection = () => {
  stopStaleDetection()
  lastUpdateTime = Date.now()
  staleCheckTimer = setInterval(() => {
    const status = getSessionStatus()
    if (status === SessionStatus.STALE && running.value) {
      console.log(`[StaleDetection] Session is STALE: ${Date.now() - lastUpdateTime}ms since last update`)
      // Emit stale event or update UI
    } else if (status === SessionStatus.UNCERTAIN && running.value) {
      console.log(`[StaleDetection] Session is UNCERTAIN: ${Date.now() - lastUpdateTime}ms since last update`)
    }
  }, 5000) // Check every 5 seconds
}

/**
 * Stop stale detection timer
 */
const stopStaleDetection = () => {
  if (staleCheckTimer) {
    clearInterval(staleCheckTimer)
    staleCheckTimer = null
  }
}

/**
 * Reset stale detection timer (call when receiving any update)
 */
const resetStaleDetection = () => {
  lastUpdateTime = Date.now()
}

/**
 * Check if session is potentially stale (frontend perspective)
 */
const isPotentiallyStale = () => {
  if (!running.value) return false
  const status = getSessionStatus()
  return status === SessionStatus.STALE
}

/**
 * 检查session是否处于uncertain状态（需要关注但还未stale）
 */
const isPotentiallyUncertain = () => {
  if (!running.value) return false
  const status = getSessionStatus()
  return status === SessionStatus.UNCERTAIN
}

/**
 * 获取状态描述文本
 */
const getSessionStatusText = () => {
  const status = getSessionStatus()
  if (status === SessionStatus.ACTIVE) return '正常运行'
  if (status === SessionStatus.UNCERTAIN) return '连接不稳定'
  if (status === SessionStatus.STALE) return '连接中断'
  return ''
}

/**
 * 获取状态对应的类型标签
 */
const getSessionStatusType = () => {
  const status = getSessionStatus()
  if (status === SessionStatus.ACTIVE) return 'success'
  if (status === SessionStatus.UNCERTAIN) return 'warning'
  return 'danger'
}

// ===== localStorage Cursor Persistence =====
const CURSOR_STORAGE_KEY = 'backtest_cursor_v1'
const RUNNING_SESSIONS_KEY = 'backtest_running_sessions_v1'

/**
 * 保存运行中的session列表到localStorage
 */
const saveRunningSessions = (sessions) => {
  try {
    const data = {
      sessions,
      savedAt: Date.now()
    }
    localStorage.setItem(RUNNING_SESSIONS_KEY, JSON.stringify(data))
    console.log('[RunningSessions] Saved:', sessions.length, 'sessions')
  } catch (e) {
    console.error('[RunningSessions] Failed to save:', e)
  }
}

/**
 * 加载运行中的session列表
 */
const loadRunningSessions = () => {
  try {
    const raw = localStorage.getItem(RUNNING_SESSIONS_KEY)
    if (!raw) return []
    const data = JSON.parse(raw)
    // 24小时内有效
    if (Date.now() - data.savedAt > 24 * 60 * 60 * 1000) {
      localStorage.removeItem(RUNNING_SESSIONS_KEY)
      return []
    }
    console.log('[RunningSessions] Loaded:', data.sessions.length, 'sessions')
    return data.sessions || []
  } catch (e) {
    console.error('[RunningSessions] Failed to load:', e)
    return []
  }
}

/**
 * 清空运行中的session列表
 */
const clearRunningSessions = () => {
  localStorage.removeItem(RUNNING_SESSIONS_KEY)
  console.log('[RunningSessions] Cleared')
}

/**
 * Save cursor state to localStorage with incremental request support
 */
const saveCursorState = (sessionId, stepId, timestamp) => {
  try {
    const state = {
      sessionId,
      stepId,
      timestamp,
      savedAt: Date.now()
    }
    localStorage.setItem(CURSOR_STORAGE_KEY, JSON.stringify(state))
    console.log('[CursorPersistence] Saved:', state)
  } catch (e) {
    console.error('[CursorPersistence] Failed to save:', e)
  }
}

/**
 * Load cursor state from localStorage
 */
const loadCursorState = () => {
  try {
    const raw = localStorage.getItem(CURSOR_STORAGE_KEY)
    if (!raw) return null
    const state = JSON.parse(raw)
    // Check if cursor is still valid (within 24 hours)
    if (Date.now() - state.savedAt > 24 * 60 * 60 * 1000) {
      localStorage.removeItem(CURSOR_STORAGE_KEY)
      return null
    }
    console.log('[CursorPersistence] Loaded:', state)
    return state
  } catch (e) {
    console.error('[CursorPersistence] Failed to load:', e)
    return null
  }
}

/**
 * 获取增量请求所需的信息
 * 页面刷新后调用此函数获取从哪个step开始请求数据
 */
const getIncrementalRequestInfo = () => {
  const cursor = loadCursorState()
  if (!cursor) return null
  return {
    sinceStep: cursor.stepId,
    sinceTimestamp: cursor.timestamp,
    cursorSavedAt: cursor.savedAt
  }
}

/**
 * Clear cursor state from localStorage
 */
const clearCursorState = () => {
  localStorage.removeItem(CURSOR_STORAGE_KEY)
  console.log('[CursorPersistence] Cleared')
}

/**
 * Apply cursor state to WebSocket manager for recovery
 */
const applyCursorToWebSocket = (wsManager) => {
  const cursor = loadCursorState()
  if (cursor && cursor.sessionId === currentSessionId.value) {
    wsManager.lastStepId = cursor.stepId || 0
    wsManager.lastTimestamp = cursor.timestamp || 0
    console.log('[CursorPersistence] Applied to WebSocket:', { stepId: cursor.stepId, timestamp: cursor.timestamp })
  }
}

// ===== Visibility Change Detection =====
let visibilityChangeHandler = null
let isPageVisible = true

// 轮询间隔配置 (毫秒)
const POLLING_INTERVAL_FOREGROUND = 2000  // 前台: 2秒
const POLLING_INTERVAL_BACKGROUND = 5000   // 后台: 5秒
const POLLING_INTERVAL_STALE = 3000        // 不稳定状态: 3秒
let currentPollingInterval = POLLING_INTERVAL_FOREGROUND

/**
 * 根据session状态调整轮询间隔
 */
const adjustPollingInterval = () => {
  const status = getSessionStatus()
  let newInterval = POLLING_INTERVAL_FOREGROUND

  if (!isPageVisible) {
    // 后台时使用较长的间隔
    newInterval = POLLING_INTERVAL_BACKGROUND
  } else if (status === SessionStatus.STALE) {
    // Stale状态时缩短间隔以便快速恢复
    newInterval = POLLING_INTERVAL_STALE
  } else if (status === SessionStatus.UNCERTAIN) {
    // 不确定状态时也缩短间隔
    newInterval = POLLING_INTERVAL_STALE
  }

  if (newInterval !== currentPollingInterval && backgroundPollingTimer) {
    console.log(`[Polling] Adjusting interval: ${currentPollingInterval}ms -> ${newInterval}ms (status: ${status}, visible: ${isPageVisible})`)
    stopBackgroundPolling()
    startBackgroundPolling()
    currentPollingInterval = newInterval
  }
}

/**
 * Setup visibility change handler for automatic polling/WebSocket management
 */
const setupVisibilityHandler = () => {
  // Remove existing handler if any
  if (visibilityChangeHandler) {
    document.removeEventListener('visibilitychange', visibilityChangeHandler)
  }

  visibilityChangeHandler = () => {
    isPageVisible = !document.hidden
    if (isPageVisible) {
      console.log('[Visibility] Page visible')
      // Page is visible, ensure WebSocket is connected
      if (running.value && !backtestWebSocket.value?.isConnected?.()) {
        console.log('[Visibility] Reconnecting WebSocket...')
        connectBacktestWebSocket(currentSessionId.value)
      }
      // Adjust polling interval for foreground
      adjustPollingInterval()
    } else {
      console.log('[Visibility] Page hidden - switching to background polling mode')
      // Adjust polling interval for background
      adjustPollingInterval()
    }
  }

  // Initialize visibility state
  isPageVisible = !document.hidden

  document.addEventListener('visibilitychange', visibilityChangeHandler)
}

/**
 * Cleanup visibility change handler
 */
const cleanupVisibilityHandler = () => {
  if (visibilityChangeHandler) {
    document.removeEventListener('visibilitychange', visibilityChangeHandler)
    visibilityChangeHandler = null
  }
}

/**
 * Connect to backtest WebSocket with all enhancements
 */
const connectBacktestWebSocket = (sessionId) => {
  if (backtestWebSocket.value) {
    backtestWebSocket.value.close()
    backtestWebSocket.value = null
  }

  // Apply cursor state for recovery
  const ws = createBacktestSSE(sessionId, {
    onOpen: () => {
      console.log('[Backtest SSE] Connected, session:', sessionId)
      resetStaleDetection()
      currentPollingInterval = POLLING_INTERVAL_FOREGROUND
    },
    onProgress: (data) => {
      handleBacktestProgressUpdate(data, {
        sessionId,
        stockCode: config.value.stock_code,
        config: config.value
      })
    },
    onComplete: (data) => {
      resetStaleDetection()
      clearCursorState()
      stopStaleDetection()
      running.value = false
      stopBackgroundPolling()

      const index = runningBacktests.value.findIndex(b => b.session_id === sessionId)
      if (index !== -1) {
        runningBacktests.value.splice(index, 1)
      }
      saveRunningSessions(runningBacktests.value)

      if (data.status === 'completed' && data.result) {
        sessionLifecycle.value = 'completed'
        showProgressDialog.value = false
        backtestResult.value = data.result
        resetBacktestStepSet(data.result.results || [])
        ElMessage.success(`回测完成! 收益率: ${data.result.metrics?.total_return}%`)
      } else if (data.status === 'cancelled') {
        sessionLifecycle.value = 'cancelled'
        showProgressDialog.value = true
        ElMessage.info('回测已取消')
      } else if (data.status === 'failed') {
        sessionLifecycle.value = 'failed'
        showProgressDialog.value = false
        ElMessage.error('回测失败: ' + (data.error || '未知错误'))
      } else if (data.type === 'completed' && data.result) {
        sessionLifecycle.value = 'completed'
        showProgressDialog.value = false
        backtestResult.value = data.result
        resetBacktestStepSet(data.result.results || [])
        ElMessage.success(`回测完成! 收益率: ${data.result.metrics?.total_return}%`)
      }
    },
    onClose: () => {
      clearCursorState()
      adjustPollingInterval()
    }
  })

  backtestWebSocket.value = ws
  applyCursorToWebSocket(ws)
}

const startBackgroundPolling = () => {
  if (backgroundPollingTimer) return

  // Determine initial interval based on state
  adjustPollingInterval()
  const interval = currentPollingInterval

  backgroundPollingTimer = setInterval(async () => {
    if (!currentSessionId.value) {
      stopBackgroundPolling()
      return
    }
    try {
      const status = await backtestApi.getStatus(currentSessionId.value)
      if (status.type === 'completed') {
        // Backtest completed
        stopBackgroundPolling()
        running.value = false

        // Update running list
        await checkRunningBacktests()

        if (status.status === 'completed' && status.result) {
          sessionLifecycle.value = 'completed'
          backtestResult.value = status.result
          resetBacktestStepSet(status.result.results || [])
          ElMessage.success(`回测完成! 收益率: ${status.result.metrics?.total_return}%`)
        } else if (status.status === 'cancelled') {
          sessionLifecycle.value = 'cancelled'
          ElMessage.info('回测已取消')
        } else if (status.status === 'failed') {
          sessionLifecycle.value = 'failed'
          ElMessage.error('回测失败: ' + (status.error || '未知错误'))
        }

        // Remove from running list
        const index = runningBacktests.value.findIndex(b => b.session_id === currentSessionId.value)
        if (index !== -1) {
          runningBacktests.value.splice(index, 1)
        }

        // Clear from localStorage
        saveRunningSessions(runningBacktests.value)

        currentSessionId.value = ''
      } else {
        // 【关键修复】检查用户是否已经取消了会话，如果是则停止轮询
        if (sessionLifecycle.value === 'cancelled' || sessionLifecycle.value === 'cancelling') {
          stopBackgroundPolling()
          return
        }
        sessionLifecycle.value = 'running'
        handleBacktestProgressUpdate(status, {
          sessionId: currentSessionId.value,
          stockCode: config.value.stock_code,
          config: config.value
        })
      }
    } catch (e) {
      console.error('Failed to poll backtest status:', e)
    }
  }, interval)
}

const stopBackgroundPolling = () => {
  if (backgroundPollingTimer) {
    clearInterval(backgroundPollingTimer)
    backgroundPollingTimer = null
  }
}

// Send current backtest to background (close dialog, keep running)
const sendToBackground = () => {
  if (!currentSessionId.value) return
  if (sessionLifecycle.value === 'cancelled') return

  // Close the dialog
  showProgressDialog.value = false
  sessionLifecycle.value = 'running'

  // Close WebSocket connection
  if (backtestWebSocket.value) {
    backtestWebSocket.value.close()
    backtestWebSocket.value = null
  }

  // Start polling for progress updates
  startBackgroundPolling()

  // Add to running list if not already there
  const exists = runningBacktests.value.find(b => b.session_id === currentSessionId.value)
  if (!exists) {
    const newEntry = {
      session_id: currentSessionId.value,
      agent_type: progress.value.agent_type,
      progress_percent: progress.value.progress_percent,
      current_step: progress.value.current_step,
      total_steps: progress.value.total_steps,
      current_date: progress.value.current_date,
      // 保存时间信息用于恢复
      elapsed_time: progress.value.elapsed_time,
      step_time_ms: progress.value.step_time_ms,
      avg_step_time_ms: progress.value.avg_step_time_ms,
      // 保存cursor信息用于增量恢复
      cursorStep: loadCursorState()?.stepId || 0
    }
    runningBacktests.value.unshift(newEntry)
  }

  // 保存到localStorage用于页面刷新恢复
  saveRunningSessions(runningBacktests.value)

  ElMessage.info('回测已放入后台，继续运行中...')
}

const applyRestoredConfig = (backtestInfo) => {
  const restoredConfig = backtestInfo.config || {}
  if (restoredConfig.start_date) config.value.start_date = restoredConfig.start_date
  if (restoredConfig.end_date) config.value.end_date = restoredConfig.end_date
  if (restoredConfig.stock_code) config.value.stock_code = restoredConfig.stock_code
  if (restoredConfig.dataset) config.value.dataset = restoredConfig.dataset
  if (restoredConfig.debug_mode !== undefined) config.value.debug_mode = restoredConfig.debug_mode
  if (restoredConfig.llm_failure_policy) config.value.llm_failure_policy = restoredConfig.llm_failure_policy
  if (restoredConfig.llm_failure_consecutive_threshold !== undefined) {
    config.value.llm_failure_consecutive_threshold = restoredConfig.llm_failure_consecutive_threshold
  }
  if (restoredConfig.llm_retry_per_step !== undefined) {
    config.value.llm_retry_per_step = restoredConfig.llm_retry_per_step
  }
  if (restoredConfig.agent_type) config.value.agent_type = restoredConfig.agent_type

  // 同步 date picker
  if (restoredConfig.start_date) datePickerStart.value = restoredConfig.start_date
  if (restoredConfig.end_date) datePickerEnd.value = restoredConfig.end_date
}

const restoreKlineContext = async (backtestInfo) => {
  const restoredConfig = backtestInfo.config || {}
  if (!restoredConfig.start_date || !restoredConfig.end_date) return

  // 确保 stock_code 正确后再加载K线
  if (restoredConfig.stock_code && config.value.stock_code !== restoredConfig.stock_code) {
    console.log(`[restoreKlineContext] 更新 stock_code: ${config.value.stock_code} -> ${restoredConfig.stock_code}`)
    config.value.stock_code = restoredConfig.stock_code
  }

  const loadWithRetry = async (retryCount = 0, maxRetries = 3) => {
    try {
      await loadKlineData(restoredConfig.start_date, restoredConfig.end_date, { resetBacktestResult: false })
      if (klineData.value.length === 0) {
        console.warn(`[restoreKlineContext] K线数据为空，重试次数: ${retryCount}`)
        if (retryCount < maxRetries) {
          await new Promise(resolve => setTimeout(resolve, 500 * (retryCount + 1)))
          return loadWithRetry(retryCount + 1, maxRetries)
        }
        return
      }

      const dates = klineData.value.map(d => d.date)
      const startIdx = dates.findIndex(d => d >= restoredConfig.start_date)
      const endIdx = dates.findLastIndex(d => d <= restoredConfig.end_date)
      if (startIdx < 0 || endIdx < startIdx) {
        console.warn(`[restoreKlineContext] 日期索引无效: startIdx=${startIdx}, endIdx=${endIdx}`)
        return
      }

      const startPercent = (startIdx / dates.length) * 100
      const endPercent = ((endIdx + 1) / dates.length) * 100

      // 同步 date picker 和 selectedRange（确保K线图自动定位可靠工作）
      datePickerStart.value = restoredConfig.start_date
      datePickerEnd.value = restoredConfig.end_date
      selectedRange.value = {
        start: Math.max(config.value.seq_length || 30, startIdx),
        end: endIdx + 1,
        startDate: restoredConfig.start_date,
        endDate: restoredConfig.end_date,
        dayCount: endIdx + 1 - Math.max(config.value.seq_length || 30, startIdx)
      }
      dataZoomRange.value = { start: startPercent, end: endPercent }

      // 添加图表引用的重试机制
      const applyZoomWithRetry = async (chartRetryCount = 0, maxChartRetries = 5) => {
        try {
          await nextTick()
          let applied = false
          if (klineChartRef.value) {
            klineChartRef.value.dispatchAction({ type: 'dataZoom', start: startPercent, end: endPercent })
            console.log(`[restoreKlineContext] K线图表缩放已应用: ${startPercent.toFixed(2)}% - ${endPercent.toFixed(2)}%`)
            applied = true
          }
          if (backtestChartRef.value) {
            backtestChartRef.value.dispatchAction({ type: 'dataZoom', start: startPercent, end: endPercent })
            console.log(`[restoreKlineContext] 回测图表缩放已应用`)
            applied = true
          }
          if (!applied && chartRetryCount < maxChartRetries) {
            console.warn(`[restoreKlineContext] 图表引用未就绪，重试次数: ${chartRetryCount}`)
            await new Promise(resolve => setTimeout(resolve, 200 * (chartRetryCount + 1)))
            return applyZoomWithRetry(chartRetryCount + 1, maxChartRetries)
          }
        } catch (e) {
          console.error('[restoreKlineContext] 应用缩放失败:', e)
          if (chartRetryCount < maxChartRetries) {
            await new Promise(resolve => setTimeout(resolve, 200 * (chartRetryCount + 1)))
            return applyZoomWithRetry(chartRetryCount + 1, maxChartRetries)
          }
        }
      }

      await applyZoomWithRetry()
      console.log(`[restoreKlineContext] K线上下文恢复完成，共 ${klineData.value.length} 条数据`)
    } catch (e) {
      console.error('[restoreKlineContext] 加载K线数据失败:', e)
      if (retryCount < maxRetries) {
        await new Promise(resolve => setTimeout(resolve, 500 * (retryCount + 1)))
        return loadWithRetry(retryCount + 1, maxRetries)
      }
    }
  }

  await loadWithRetry()
}

const restoreStepDataPreview = async (backtestInfo) => {
  try {
    const stepDataResponse = await backtestApi.getStepData(
      backtestInfo.session_id,
      { start: 0, limit: INITIAL_CHART_STEP_LIMIT }
    )
    if (stepDataResponse.steps && stepDataResponse.steps.length > 0) {
      // 合并而不是替换，保留已有字段（如从 latest_step_data 构建的初始数据）
      const newMetrics = calculatePartialMetrics(stepDataResponse.steps)
      backtestResult.value = {
        ...(backtestResult.value || {}),  // 保留已有字段
        status: 'running',
        agent_type: backtestInfo.agent_type,
        stock_code: backtestInfo.config?.stock_code || '',
        session_id: backtestInfo.session_id,
        config: backtestInfo.config || {},
        results: stepDataResponse.steps,
        metrics: {
          ...(backtestResult.value?.metrics || {}),  // 保留已有指标
          ...newMetrics  // 用完整数据覆盖
        }
      }
      resetBacktestStepSet(stepDataResponse.steps)
      console.log(`Loaded ${stepDataResponse.steps.length} preview steps for chart rendering`)
    }
  } catch (e) {
    console.error('Failed to load step data preview:', e)
    // 出错时不清空已有的 backtestResult，保留之前设置的即时指标
  }
}

const restoreLlmDebugWindow = async (backtestInfo) => {
  if (backtestInfo.agent_type !== 'llm') return

  const currentStep = Number(backtestInfo.current_step || 0)
  const sinceStep = Math.max(0, currentStep - INITIAL_DEBUG_STEP_WINDOW)
  const includeFirstPrompt = sinceStep === 0

  try {
    const llmData = await backtestApi.getLlmData(backtestInfo.session_id, {
      since_step: sinceStep,
      limit: INITIAL_DEBUG_STEP_WINDOW,
      include_first_prompt: includeFirstPrompt
    })

    const entries = []
    if (llmData.first_prompt) {
      entries.push({
        type: 'input',
        content: `[Step 0] ${llmData.first_prompt}`,
        stepId: 0,
        actionType: ''
      })
    }

    if (Array.isArray(llmData.actions)) {
      for (const actionData of llmData.actions) {
        entries.push({
          type: 'action',
          content: `Action: ${actionData.action} (${
            actionData.action_type === 'buy' ? '买入' :
            actionData.action_type === 'sell' ? '卖出' : '持有'
          })`,
          stepId: actionData.step,
          actionType: actionData.action_type || ''
        })
      }
    }

    await addStepLogsBatch(entries, { autoExpand: false })
    if (entries.length > 0) {
      ElMessage.info(`已恢复最近 ${Math.min(INITIAL_DEBUG_STEP_WINDOW, entries.length)} 条 LLM 调试记录`)
    }
  } catch (e) {
    console.error('Failed to restore LLM action window:', e)
  }

  try {
    const missedData = await backtestApi.getStreamingHistory(
      backtestInfo.session_id,
      { since_step: sinceStep }
    )

    const streamEntries = []
    if (missedData?.chunks?.length > 0) {
      for (const chunk of missedData.chunks) {
        streamEntries.push({
          type: 'streaming',
          content: chunk.chunk,
          stepId: chunk.step_id,
          actionType: ''
        })
      }
    }
    if (missedData?.logs?.length > 0) {
      for (const log of missedData.logs) {
        streamEntries.push({
          type: log.type,
          content: log.content,
          stepId: log.step_id,
          actionType: log.action_type || ''
        })
      }
    }
    await addStepLogsBatch(streamEntries, { autoExpand: false })
  } catch (e) {
    console.error('Failed to restore streaming history window:', e)
  }
}

// Restore a running backtest
// Resume a stale LLM backtest
const resumeBacktest = async (sessionId) => {
  try {
    // Call resume API
    await backtestApi.resume(sessionId)
    ElMessage.success('回测已恢复，正在继续执行...')

    // Find the backtest info from running list
    const backtestInfo = runningBacktests.value.find(bt => bt.session_id === sessionId)
    if (!backtestInfo) {
      ElMessage.warning('未找到回测信息，请刷新列表')
      await loadBacktestHistory(true)
      return
    }

    // Connect WebSocket and show progress dialog
    currentSessionId.value = sessionId
    running.value = true
    sessionLifecycle.value = 'running'
    showProgressDialog.value = true

    // Restore progress from backtest info
    applySessionProgressSnapshot(backtestInfo, 'llm')

    // Connect WebSocket
    if (backtestWebSocket.value) {
      backtestWebSocket.value.close()
      backtestWebSocket.value = null
    }

    connectBacktestWebSocket(sessionId)
  } catch (error) {
    console.error('Resume backtest failed:', error)
    ElMessage.error('恢复回测失败: ' + (error.response?.data?.detail || error.message))
  }
}

const restoreBacktest = async (backtestInfo) => {
  currentSessionId.value = backtestInfo.session_id
  running.value = true
  sessionLifecycle.value = 'running'
  stopBackgroundPolling()
  clearLogs()
  applyRestoredConfig(backtestInfo)

  applySessionProgressSnapshot(backtestInfo, 'ppo')

  showProgressDialog.value = true

  if (backtestWebSocket.value) {
    backtestWebSocket.value.close()
    backtestWebSocket.value = null
  }

  backtestWebSocket.value = createBacktestSSE(backtestInfo.session_id, {
    onOpen: () => {
      console.log('[Backtest SSE] 连接已建立 (restore), session_id:', backtestInfo.session_id)
    },
    onProgress: (data) => {
      // 【关键修复】如果用户已取消，忽略进度更新
      if (sessionLifecycle.value === 'cancelled' || sessionLifecycle.value === 'cancelling') {
        return
      }
      // 调试日志
      console.log('[Backtest SSE] Progress (restore):', {
        current_step: data.current_step,
        total_steps: data.total_steps,
        has_logs: !!(data.logs && data.logs.length > 0),
        has_streaming: !!(data.streaming_chunks && data.streaming_chunks.length > 0),
        type: data.type,
        agent_type: data.agent_type,
        has_latest_step_data: !!data.latest_step_data
      })
      handleBacktestProgressUpdate(data, {
        sessionId: backtestInfo.session_id,
        stockCode: backtestInfo.config?.stock_code || config.value.stock_code,
        config: backtestInfo.config || {}
      })
    },
    onComplete: (data) => {
      console.log('[Backtest SSE] Complete (restore):', { type: data.type, status: data.status, has_result: !!data.result })
      running.value = false
      stopBackgroundPolling()

      const index = runningBacktests.value.findIndex(b => b.session_id === backtestInfo.session_id)
      if (index !== -1) {
        runningBacktests.value.splice(index, 1)
      }

      // 后端发送 type: "completed" 和 status: "completed"，两者都需要检查
      if (data.status === 'completed' && data.result) {
        sessionLifecycle.value = 'completed'
        showProgressDialog.value = false
        backtestResult.value = data.result
        resetBacktestStepSet(data.result.results || [])
        ElMessage.success(`回测完成! 收益率: ${data.result.metrics?.total_return}%`)
      } else if (data.status === 'cancelled') {
        sessionLifecycle.value = 'cancelled'
        showProgressDialog.value = true
        ElMessage.info('回测已取消')
      } else if (data.status === 'failed') {
        sessionLifecycle.value = 'failed'
        showProgressDialog.value = false
        ElMessage.error('回测失败: ' + (data.error || '未知错误'))
      } else {
        // 备用检查：如果 type 字段存在
        console.log('[Backtest SSE] 未匹配的状态，使用备用检查:', data)
        if (data.type === 'completed' && data.result) {
          sessionLifecycle.value = 'completed'
          showProgressDialog.value = false
          backtestResult.value = data.result
          resetBacktestStepSet(data.result.results || [])
          ElMessage.success(`回测完成! 收益率: ${data.result.metrics?.total_return}%`)
        } else if (data.type === 'cancelled') {
          sessionLifecycle.value = 'cancelled'
          showProgressDialog.value = true
          ElMessage.info('回测已取消')
        } else if (data.type === 'failed') {
          sessionLifecycle.value = 'failed'
          showProgressDialog.value = false
          ElMessage.error('回测失败: ' + (data.error || '未知错误'))
        }
      }

      if (backtestWebSocket.value) {
        backtestWebSocket.value.close()
        backtestWebSocket.value = null
      }
    },
    onError: (error) => {
      console.error('[Backtest SSE] Error (restore):', error)
    },
    onClose: (event) => {
      console.log('[Backtest SSE] Closed (restore):', { code: event.code, reason: event.reason })
    }
  })

  // 如果有 latest_step_data，立即构建并显示部分指标（不需要等待 WebSocket 第一条消息）
  if (backtestInfo.latest_step_data) {
    console.log(`[restoreBacktest] 立即显示 latest_step_data，step=${backtestInfo.latest_step_data.step}`)
    const latestStep = backtestInfo.latest_step_data
    const initialBalance = backtestInfo.config?.initial_balance || 100000
    const currentAsset = latestStep.asset || initialBalance
    const totalReturn = ((currentAsset - initialBalance) / initialBalance) * 100

    // 立即构建 backtestResult 以显示指标（即使 restoreStepDataPreview 稍后才完成）
    backtestResult.value = {
      status: 'running',
      agent_type: backtestInfo.agent_type || 'llm',
      stock_code: backtestInfo.config?.stock_code || '',
      session_id: backtestInfo.session_id,
      config: backtestInfo.config || {},
      results: [latestStep],
      metrics: {
        initial_asset: initialBalance,
        final_asset: currentAsset,
        total_return: parseFloat(totalReturn.toFixed(2)),
        trading_days: backtestInfo.current_step || 0,
        max_drawdown: null,  // 后续 restoreStepDataPreview 会补全
        buy_count: null,
        sell_count: null,
        baseline_return: null,
        excess_return: null
      }
    }
    resetBacktestStepSet([latestStep])

    // 同时调用 upsertLatestStepData 以保持一致性
    upsertLatestStepData(backtestInfo.latest_step_data, {
      status: 'running',
      agentType: backtestInfo.agent_type || 'llm',
      stockCode: backtestInfo.config?.stock_code || config.value.stock_code,
      sessionId: backtestInfo.session_id,
      config: backtestInfo.config || {}
    })
  }

  // Fast path: show UI and streaming immediately, hydrate historical data in background.
  void restoreKlineContext(backtestInfo)
  void restoreStepDataPreview(backtestInfo)
  void restoreLlmDebugWindow(backtestInfo)

  ElMessage.info(`正在恢复回测 ${backtestInfo.session_id}...`)
}

// Watch for agent type change - load profiles when switching to LLM
watch(() => config.value.agent_type, (newType) => {
  if (newType === 'llm' && llmProfiles.value.length === 0) {
    loadLlmProfiles()
  }
  void loadBacktestHistory(false, newType)
})

onMounted(async () => {
  // 加载回测配置预设
  loadPresets()

  // 加载自定义 System Prompt
  loadSystemPromptFromStorage()

  const initTasks = [
    loadModels(),
    loadStocks(),
    getRuleTemplates().catch(error => {
      console.error('Failed to load rule templates:', error)
    })
  ]
  if (config.value.agent_type === 'llm') {
    initTasks.push(loadLlmProfiles())
  }
  await Promise.all(initTasks)

  // Handle query params from router (e.g. from Training page)
  if (route.query.stockCode) {
    config.value.stock_code = route.query.stockCode
  }

  if (route.query.modelPath) {
    // Check if modelPath is in our loaded models
    const path = route.query.modelPath
    const exists = models.value.some(m => m.path === path)

    // If it exists in list, just select it
    // If not (e.g. it's a checkpoint path), we still set it
    // But we might want to verify if we need to add a temporary option for it to display nicely
    config.value.model_path = path

    // If model is not in list (e.g. checkpoint), add a temporary entry so Select can display it
    if (!exists) {
      // Look for session ID in path to make a nice label
      // e.g. training_state/c4005d95_checkpoint.pth -> c4005d95 (Checkpoint)
      const match = path.match(/([a-f0-9]{8})/)
      const label = match ? `Session ${match[1]} (Checkpoint)` : path

      models.value.push({
        name: label,
        path: path,
        env_name: 'Resumed Sessions' // Group execution
      })
    }
  }

  const lazyTasks = [loadBacktestHistory(false, config.value.agent_type)]
  if (config.value.stock_code) {
    lazyTasks.push(loadKlineData())
  }
  await Promise.all(lazyTasks)

  // 安全恢复：如果页面加载时没有正在运行的回测，重置 running 状态
  // 防止上次页面异常关闭导致 running 永远为 true
  if (running.value && runningBacktests.value.length === 0) {
    console.warn('[Backtest] Recovering stuck running state on mount')
    running.value = false
    showProgressDialog.value = false
    sessionLifecycle.value = 'idle'
  }
})

// Cleanup on unmount
onUnmounted(() => {
  stopBackgroundPolling()
  // Clean up WebSocket connection
  if (backtestWebSocket.value) {
    backtestWebSocket.value.close()
    backtestWebSocket.value = null
  }
})
</script>

<style scoped lang="scss">
.empty-state, .loading-state {
  text-align: center;
  padding: 40px 20px;
  color: #94a3b8;
  
  .el-icon { margin-bottom: 12px; }
  .spinning { animation: spin 1s linear infinite; }
}

@keyframes spin {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}

.range-info {
  margin-top: 16px;
  padding: 12px;
  background: rgba(99, 102, 241, 0.1);
  border: 1px solid rgba(99, 102, 241, 0.3);
  border-radius: 8px;
  
  .range-label {
    font-size: 12px;
    color: #94a3b8;
    margin-bottom: 4px;
  }
  
  .range-value {
    font-size: 14px;
    font-weight: 600;
    color: #6366f1;
    
    .range-days {
      font-weight: normal;
      color: #94a3b8;
    }
  }
}

.data-info {
  font-size: 12px;
  color: #94a3b8;
}

.header-controls {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-left: auto;
}

.date-picker-controls {
  display: flex;
  align-items: center;
  gap: 4px;
  margin-left: 16px;
}

.card-header {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px;

  > h3 {
    margin: 0;
    margin-right: auto;
  }
}

:deep(.el-checkbox-button__inner) {
  background-color: rgba(30, 41, 59, 0.8);
  border-color: #334155;
  color: #94a3b8;
}

:deep(.el-checkbox-button__inner:hover) {
  color: #e2e8f0;
}

:deep(.el-checkbox-button.is-checked .el-checkbox-button__inner) {
  background-color: rgba(99, 102, 241, 0.2);
  border-color: #6366f1;
  color: #e2e8f0;
}

// Progress dialog styles
.progress-content {
  .progress-header {
    display: flex;
    align-items: center;
    gap: 16px;
    margin-bottom: 8px;

    .progress-date {
      font-size: 14px;
      color: #94a3b8;
    }

    .progress-step {
      font-size: 14px;
      color: #e2e8f0;
      margin-left: auto;
    }
  }

  .progress-stats-row {
    display: flex;
    gap: 24px;
    padding: 12px 16px;
    background: rgba(0, 0, 0, 0.2);
    border-radius: 8px;
    margin-bottom: 16px;

    .stat-item {
      display: flex;
      flex-direction: column;
      gap: 4px;

      .stat-label {
        font-size: 12px;
        color: #94a3b8;
      }

      .stat-value {
        font-size: 16px;
        font-weight: 600;
        color: #e2e8f0;

        &.fast {
          color: #22c55e;
        }

        &.slow {
          color: #f59e0b;
        }
      }
    }
  }

  // Step-based log area
  .step-log-area {
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 8px;
    overflow: hidden;
    margin-top: 16px;

    .log-header {
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 8px 12px;
      background: rgba(99, 102, 241, 0.15);
      border-bottom: 1px solid rgba(255, 255, 255, 0.1);

      span {
        font-size: 13px;
        font-weight: 500;
        color: #a5b4fc;
      }

      .log-actions {
        margin-left: auto;
        display: flex;
        align-items: center;
        gap: 4px;
      }
    }

    .step-content {
      max-height: 500px;
      overflow-y: auto;
      overflow-x: hidden;
      background: rgba(0, 0, 0, 0.3);
      padding: 8px;

      .log-empty {
        padding: 20px;
        text-align: center;
        color: #64748b;
        font-size: 13px;
      }

      .step-block {
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 6px;
        margin-bottom: 8px;
        overflow: hidden;
        background: rgba(0, 0, 0, 0.2);

        &.expanded {
          border-color: rgba(99, 102, 241, 0.3);
        }

        .step-header {
          display: flex;
          align-items: center;
          gap: 8px;
          padding: 8px 12px;
          background: rgba(99, 102, 241, 0.1);
          cursor: pointer;
          user-select: none;

          &:hover {
            background: rgba(99, 102, 241, 0.15);
          }

          .step-badge {
            background: #6366f1;
            color: white;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 11px;
            font-weight: 600;
          }

          .step-date {
            color: #94a3b8;
            font-size: 12px;
          }

          .step-time {
            margin-left: auto;
            color: #64748b;
            font-size: 11px;
            font-family: 'SF Mono', Monaco, Consolas, monospace;
          }

          .expand-icon {
            color: #64748b;
            font-size: 14px;
            transition: transform 0.2s ease;

            &.expanded {
              transform: rotate(180deg);
            }
          }
        }

        .step-body {
          .section {
            padding: 10px 14px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.08);

            &:last-child {
              border-bottom: none;
            }

            .section-header {
              font-weight: 600;
              font-size: 12px;
              margin-bottom: 6px;
              text-transform: uppercase;
              letter-spacing: 0.5px;
            }

            .section-content {
              margin: 0;
              white-space: pre;
              word-wrap: break-word;
              font-family: 'SF Mono', Monaco, Consolas, monospace;
              font-size: 12px;
              color: #f1f5f9;
              max-height: 400px;
              overflow-x: auto;
              overflow-y: auto;
              line-height: 1.6;
              background: rgba(0, 0, 0, 0.3);
              padding: 10px;
              border-radius: 4px;

              &.streaming {
                color: #c4b5fd;
              }
            }

            // Step0输入区域不限制高度
            &.step0-input-section {
              .section-content {
                max-height: none;
              }
            }

            .action-badge {
              display: inline-block;
              padding: 6px 14px;
              border-radius: 4px;
              font-weight: 600;
              font-size: 14px;
              background: rgba(0, 0, 0, 0.4);

              &.buy {
                border: 1px solid #10b981;
                color: #10b981;
              }

              &.sell {
                border: 1px solid #ef4444;
                color: #ef4444;
              }

              &.error {
                border: 1px solid #ef4444;
                color: #ef4444;
              }

              &.hold {
                border: 1px solid #94a3b8;
                color: #94a3b8;
              }
            }
          }

          .input-section {
            background: rgba(30, 41, 59, 0.6);

            .section-header {
              color: #60a5fa;
            }
          }

          .streaming-section {
            background: rgba(49, 46, 129, 0.4);

            .section-header {
              color: #a78bfa;
            }
          }

          .output-section {
            background: rgba(34, 197, 94, 0.1);

            .section-header {
              color: #22c55e;
            }
          }

          .action-section {
            background: rgba(49, 46, 34, 0.6);

            .section-header {
              color: #fbbf24;
            }
          }
        }
      }
    }
  }
}

:deep(.el-divider) {
  margin: 12px 0;
  border-color: #334155;
}

// Progress dialog footer styles
.progress-footer-wrapper {
  display: flex;
  justify-content: space-between;
  align-items: center;
  width: 100%;
}

.progress-footer-left {
  display: flex;
  align-items: center;
  gap: 8px;
}

.progress-footer-right {
  display: flex;
  align-items: center;
  gap: 8px;
}

:deep(.el-tag) {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  white-space: nowrap;
  flex-shrink: 0;

  .el-icon {
    font-size: 14px;
  }
}

// Running backtests section styles
.running-backtests-section {
  margin-bottom: 16px;
  padding: 12px;
  background: rgba(99, 102, 241, 0.08);
  border: 1px solid rgba(99, 102, 241, 0.2);
  border-radius: 8px;

  .section-header {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 12px;
    font-size: 13px;
    font-weight: 500;
    color: #a5b4fc;

    .el-icon {
      font-size: 16px;
    }
  }

  // Collapse styles for PPO/LLM grouping
  .running-collapse {
    border: none;
    background: transparent;

    :deep(.el-collapse-item) {
      margin-bottom: 8px;
      border: 1px solid rgba(255, 255, 255, 0.1);
      border-radius: 6px;
      overflow: hidden;

      .el-collapse-item__header {
        background: rgba(0, 0, 0, 0.2);
        border-bottom: none;
        padding: 8px 12px;
        height: auto;
        line-height: 1.5;
        color: #e2e8f0;
        font-size: 13px;

        &:hover {
          background: rgba(99, 102, 241, 0.15);
        }

        .el-tag {
          margin-right: 4px;
        }
      }

      .el-collapse-item__wrap {
        background: transparent;
        border-top: 1px solid rgba(255, 255, 255, 0.05);
      }

      .el-collapse-item__content {
        padding: 8px;
        background: rgba(0, 0, 0, 0.1);
      }
    }
  }

  .running-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .running-item {
    padding: 10px;
    background: rgba(0, 0, 0, 0.2);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 6px;
    cursor: pointer;
    transition: all 0.2s ease;

    &:hover {
      background: rgba(99, 102, 241, 0.15);
      border-color: rgba(99, 102, 241, 0.4);
    }

    .running-item-header {
      display: flex;
      align-items: center;
      gap: 8px;
      margin-bottom: 6px;

      .session-id {
        font-family: 'SF Mono', Monaco, Consolas, monospace;
        font-size: 12px;
        color: #e2e8f0;
      }
    }

    .running-item-progress {
      margin-bottom: 6px;
    }

    .running-item-info {
      display: flex;
      justify-content: space-between;
      font-size: 11px;
      color: #94a3b8;
    }
  }
}

// History backtests section styles
.history-backtests-section {
  margin-bottom: 16px;
  padding: 12px;
  background: rgba(16, 185, 129, 0.08);
  border: 1px solid rgba(16, 185, 129, 0.2);
  border-radius: 8px;

  .section-header {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 12px;
    font-size: 13px;
    font-weight: 500;
    color: #6ee7b7;

    .el-icon {
      font-size: 16px;
    }

    .el-button {
      margin-left: auto;
    }
  }

  .history-list {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }

  .history-item {
    padding: 8px 10px;
    background: rgba(0, 0, 0, 0.2);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 6px;
    cursor: pointer;
    transition: all 0.2s ease;

    &:hover {
      background: rgba(16, 185, 129, 0.15);
      border-color: rgba(16, 185, 129, 0.4);
    }

    .history-item-header {
      display: flex;
      align-items: center;
      gap: 8px;
      margin-bottom: 4px;

      .stock-code {
        font-weight: 500;
        color: #e2e8f0;
        font-size: 12px;
      }

      .session-time {
        margin-left: auto;
        font-size: 11px;
        color: #94a3b8;
      }

      .history-delete-btn {
        margin-left: 6px;
        padding: 0 4px;
        font-size: 11px;
      }
    }

    .history-item-metrics {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 12px;

      .positive {
        color: #10b981;
        font-weight: 600;
      }

      .negative {
        color: #ef4444;
        font-weight: 600;
      }

      .trading-days {
        color: #94a3b8;
        font-size: 11px;
      }
    }
  }
}

// Position Status Panel
.position-status-panel {
  display: flex;
  gap: 24px;
  padding: 12px 16px;
  background: rgba(15, 23, 42, 0.6);
  border-radius: 8px;
  margin-bottom: 16px;
  border: 1px solid rgba(99, 102, 241, 0.2);

  .status-item {
    display: flex;
    align-items: baseline;
    gap: 8px;

    .label {
      color: #94a3b8;
      font-size: 13px;
    }

    .value {
      color: #f1f5f9;
      font-size: 18px;
      font-weight: 600;
      font-family: 'SF Mono', 'Consolas', monospace;
    }

    .unit {
      color: #64748b;
      font-size: 12px;
    }

    .highlight-blue {
      color: #6366f1 !important;
    }

    .highlight-green {
      color: #10b981 !important;
    }
  }
}

// Backtest chart tooltip styles
:deep(.backtest-tooltip) {
  max-width: 450px !important;
  white-space: normal !important;
  word-break: break-word !important;
  overflow-wrap: break-word !important;
  background-color: rgba(15, 23, 42, 0.95) !important;
  border: 1px solid rgba(99, 102, 241, 0.3) !important;
  border-radius: 8px !important;
  box-shadow: 0 4px 20px rgba(0, 0, 0, 0.5) !important;
  padding: 12px !important;
}

:deep(.backtest-tooltip .echarts-tooltip-content) {
  max-width: 100%;
  word-break: break-word;
  overflow-wrap: break-word;
}

/* Session ID行样式 */
.session-id-row {
  display: flex;
  align-items: center;
  gap: 6px;
  margin: 4px 0;
  font-size: 12px;
  color: #909399;
}

.session-id-label {
  font-weight: 500;
  color: #606266;
}

.session-id-text {
  font-family: 'Consolas', 'Monaco', 'Courier New', monospace;
  background: #f5f7fa;
  padding: 2px 8px;
  border-radius: 4px;
  cursor: pointer;
  user-select: all;
  transition: background 0.2s;
  flex: 1;
}

.session-id-text:hover {
  background: #e4e7ed;
}

.session-id-row .copy-btn,
.session-id-row .view-prompt-btn {
  padding: 2px 8px;
  margin-left: 4px;
}

.session-id-row .copy-btn:hover {
  color: #409eff;
}

/* System Prompt Dialog样式 */
.prompt-dialog-content {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

/* System Prompt 编辑器样式 */
.system-prompt-editor {
  display: flex;
  flex-direction: column;
  gap: 8px;
  width: 100%;
}

.system-prompt-textarea {
  width: 100%;
}

.system-prompt-textarea :deep(textarea) {
  font-family: 'Consolas', 'Monaco', 'Courier New', monospace;
  font-size: 12px;
  line-height: 1.5;
}

.system-prompt-actions {
  display: flex;
  gap: 8px;
  justify-content: flex-end;
}

.prompt-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 8px 0;
  border-bottom: 1px solid #ebeef5;
}

.session-info {
  font-family: 'Consolas', 'Monaco', monospace;
  font-size: 13px;
  color: #606266;
}

.prompt-textarea {
  font-family: 'Consolas', 'Monaco', 'Courier New', monospace;
  font-size: 13px;
  line-height: 1.6;
}

.prompt-textarea :deep(textarea) {
  background: #f5f7fa;
  border: 1px solid #dcdfe6;
  resize: vertical;
}

/* Action Detail Dialog styles */
.action-reasoning-block {
  margin-top: 12px;
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 6px;
  padding: 10px;
}

.action-reasoning-block .section-title {
  font-size: 12px;
  color: #64748b;
  margin-bottom: 6px;
}

.reasoning-text {
  margin: 0;
  font-family: 'Consolas', 'Monaco', 'Courier New', monospace;
  font-size: 12px;
  line-height: 1.6;
  white-space: pre-wrap;
  word-break: break-word;
  color: #334155;
}

.action-raw-collapse {
  margin-top: 12px;
}

.raw-json-actions {
  display: flex;
  justify-content: flex-end;
  margin-bottom: 6px;
}

.raw-json {
  margin: 0;
  padding: 10px;
  background: #0f172a;
  color: #e2e8f0;
  border-radius: 6px;
  font-size: 12px;
  line-height: 1.6;
  white-space: pre-wrap;
  word-break: break-word;
}

.rl-rule-compare-card .header-controls {
  display: flex;
  align-items: center;
  gap: 8px;
}

.rule-compare-controls {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-bottom: 12px;
}

.decision-tabs {
  margin-top: 4px;
}

.decision-table-block {
  margin-top: 14px;
}

.decision-table-title {
  color: #e2e8f0;
  font-size: 13px;
  font-weight: 600;
  margin-bottom: 8px;
}

.rule-status-panel .status-item:first-child {
  flex: 2;
}

.compare-empty {
  color: #94a3b8;
  font-size: 13px;
  padding: 8px 0;
}

.multi-range-hint {
  margin-top: 8px;
  color: #94a3b8;
  font-size: 12px;
  text-align: center;
}

.multi-backtest-card {
  margin-top: 0;
}

.multi-summary-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 14px;
}

.multi-result-table {
  margin-top: 8px;
}

.comparison-table {
  display: grid;
  gap: 1px;
  overflow: hidden;
  border: 1px solid #334155;
  border-radius: 8px;
  background: #334155;
}

.comparison-row {
  display: grid;
  grid-template-columns: minmax(120px, 1.2fr) repeat(3, minmax(90px, 1fr));
  gap: 10px;
  align-items: center;
  padding: 10px 12px;
  background: rgba(15, 23, 42, 0.92);
  color: #cbd5e1;
  font-size: 13px;
}

.comparison-head {
  background: rgba(30, 41, 59, 0.98);
  color: #f8fafc;
  font-weight: 600;
}

.positive-text {
  color: #22c55e;
}

.negative-text {
  color: #ef4444;
}

.comparison-chart {
  height: 280px;
  margin-top: 16px;
}

</style>
