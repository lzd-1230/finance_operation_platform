<template>
  <Transition name="page-fade" appear>
    <div class="prompt-tuning-page">
    <!-- Page Header with Gradient -->
    <header class="page-header">
      <h1>LLM System Prompt 自动调优</h1>
      <p class="subtitle">通过多轮回测-评估-优化循环，自动寻找最优交易提示词</p>
    </header>

    <!-- 核心指标卡片区 -->
    <section v-if="currentSession && currentSession.best_round >= 0 && currentSession.rounds?.[currentSession.best_round]" class="stats-section">
      <PromptTuningStats
        :avg-score="currentSession.best_score || 0"
        :excess-return="currentSession.rounds[currentSession.best_round]?.avg_excess_return || 0"
        :absolute-return="currentSession.rounds[currentSession.best_round]?.avg_absolute_return || 0"
        :max-drawdown="currentSession.rounds[currentSession.best_round]?.avg_max_drawdown || 0"
        :is-loading="!currentSession"
      />
    </section>

    <!-- 快速测试面板 -->
    <section class="quick-test-panel">
      <el-card class="quick-test-card">
        <template #header>
          <div class="card-header">
            <span>快速测试 (Quick Test)</span>
          </div>
        </template>
        <el-form :inline="true">
          <el-form-item label="回测Profile">
            <el-select v-model="quickTest.backtest_profile_id" placeholder="选择回测Profile" style="width: 300px">
              <el-option
                v-for="p in profiles"
                :key="p.id"
                :label="`${p.name} (${p.model})`"
                :value="p.id"
              />
            </el-select>
          </el-form-item>
          <el-form-item label="Judge Profile">
            <el-select v-model="quickTest.judge_profile_id" placeholder="选择Judge Profile" style="width: 300px">
              <el-option
                v-for="p in profiles"
                :key="p.id"
                :label="`${p.name} (${p.model})`"
                :value="p.id"
              />
            </el-select>
          </el-form-item>
          <el-form-item>
            <el-button type="primary" @click="startQuickTest" :loading="isStartingQuickTest" :disabled="!quickTest.backtest_profile_id || !quickTest.judge_profile_id">
              启动快速测试 (2用例×4轮)
            </el-button>
          </el-form-item>
        </el-form>
        <el-alert type="info" :closable="false" style="margin-top: 12px">
          使用预设配置：2个短测试用例，4轮迭代，用于快速验证调优流程
        </el-alert>
      </el-card>
    </section>

    <!-- 快速测试结果 -->
    <section v-if="quickTestResults.length > 0 || isStartingQuickTest || (quickTestSessionId && isRunning)" class="quick-test-results-panel">
      <el-card>
        <template #header>
          <div class="card-header">
            <span>
              快速测试结果
              <el-tag v-if="isStartingQuickTest || (quickTestSessionId && isRunning)" type="primary" size="small" style="margin-left: 8px">
                <template v-if="isStartingQuickTest">启动中...</template>
                <template v-else>进行中</template>
              </el-tag>
            </span>
            <div>
              <el-tag v-if="quickTestBestRound !== null" type="success">
                最佳轮次: 第 {{ quickTestBestRound + 1 }} 轮
              </el-tag>
            </div>
          </div>
        </template>
        <!-- 加载状态指示 -->
        <el-skeleton v-if="isStartingQuickTest || (quickTestSessionId && isRunning && quickTestResults.length === 0)" :rows="5" animated />
        <el-collapse v-else v-model="activeQuickTestRounds">
          <el-collapse-item
            v-for="(result, idx) in quickTestResults"
            :key="idx"
            :name="idx"
          >
            <template #title>
              <div class="quick-test-round-title">
                <span>第 {{ idx + 1 }} 轮</span>
                <StatusBadge v-if="quickTestBestRound === idx" text="最佳" type="best" />
                <span v-if="result.avg_composite_score" style="margin-left: 12px; color: #409EFF">
                  评分: {{ result.avg_composite_score?.toFixed(4) }}
                </span>
              </div>
            </template>
            <div class="quick-test-round-detail">
              <!-- 当前 Prompt -->
              <div class="detail-section">
                <h4>当前 System Prompt</h4>
                <el-input
                  type="textarea"
                  :model-value="result.system_prompt"
                  :rows="4"
                  readonly
                  class="prompt-textarea"
                />
              </div>

                  <!-- 回测结果表格 -->
                  <div class="detail-section" v-if="result.backtest_results?.length > 0">
                    <h4>回测结果</h4>
                    <DataTable :data="result.backtest_results" :columns="quickTestResultColumns" size="small" />
                  </div>

                  <!-- Judge 分析 -->
                  <div class="detail-section" v-if="result.judge_analysis">
                    <h4>Judge 分析</h4>
                    <el-input type="textarea" :model-value="result.judge_analysis" :rows="4" readonly class="prompt-textarea" />
                  </div>

                  <!-- 新 Prompt -->
                  <div class="detail-section" v-if="result.new_prompt">
                    <h4>优化后的 Prompt</h4>
                    <el-input type="textarea" :model-value="result.new_prompt" :rows="4" readonly class="prompt-textarea" />
                  </div>

                  <!-- 与上一轮对比 -->
                  <div class="detail-section" v-if="idx > 0 && result.avg_composite_score">
                    <h4>与上一轮对比</h4>
                    <div class="comparison-stats">
                      <span>上一轮评分: {{ quickTestResults[idx - 1].avg_composite_score?.toFixed(4) }}</span>
                      <span :class="{ positive: result.avg_composite_score > quickTestResults[idx - 1].avg_composite_score, negative: result.avg_composite_score < quickTestResults[idx - 1].avg_composite_score }">
                        变化: {{ (result.avg_composite_score - quickTestResults[idx - 1].avg_composite_score).toFixed(4) }}
                      </span>
                      <span>超额收益: {{ result.avg_excess_return?.toFixed(2) }}%</span>
                      <span>绝对收益: {{ result.avg_absolute_return?.toFixed(2) }}%</span>
                      <span>最大回撤: {{ result.avg_max_drawdown?.toFixed(2) }}%</span>
                    </div>
                  </div>
            </div>
          </el-collapse-item>
        </el-collapse>
      </el-card>
    </section>

    <!-- 配置面板 -->
    <section class="config-panel">
      <el-card>
        <template #header>
          <div class="card-header">
            <span>
              快速测试结果
              <el-tag v-if="isStartingQuickTest || (quickTestSessionId && isRunning)" type="primary" size="small" style="margin-left: 8px">
                <template v-if="isStartingQuickTest">启动中...</template>
                <template v-else>进行中</template>
              </el-tag>
            </span>
            <div>
              <el-tag v-if="quickTestBestRound !== null" type="success">
                最佳轮次: 第 {{ quickTestBestRound + 1 }} 轮
              </el-tag>
            </div>
          </div>
        </template>
        <!-- 加载状态指示 -->
        <div v-if="isStartingQuickTest || (quickTestSessionId && isRunning && quickTestResults.length === 0)" class="quick-test-loading">
          <el-icon class="is-loading"><loading /></el-icon>
          <span>快速测试正在初始化，请稍候...</span>
        </div>
        <el-collapse v-else v-model="activeQuickTestRounds">
          <el-collapse-item
            v-for="(result, idx) in quickTestResults"
            :key="idx"
            :name="idx"
          >
            <template #title>
              <div class="quick-test-round-title">
                <span>第 {{ idx + 1 }} 轮</span>
                <el-tag v-if="quickTestBestRound === idx" type="success" size="small" style="margin-left: 8px">最佳</el-tag>
                <span v-if="result.avg_composite_score" style="margin-left: 12px; color: #409EFF">
                  评分: {{ result.avg_composite_score?.toFixed(4) }}
                </span>
              </div>
            </template>
            <div class="quick-test-round-detail">
              <!-- 当前 Prompt -->
              <div class="detail-section">
                <h4>当前 System Prompt</h4>
                <el-input
                  type="textarea"
                  :model-value="result.system_prompt"
                  :rows="4"
                  readonly
                  class="prompt-textarea"
                />
              </div>

              <!-- 回测结果表格 -->
              <div class="detail-section" v-if="result.backtest_results?.length > 0">
                <h4>回测结果</h4>
                <el-table :data="result.backtest_results" size="small" border>
                  <el-table-column prop="test_case.stock_code" label="股票" width="100" />
                  <el-table-column prop="test_case.label" label="标签" width="100" />
                  <el-table-column prop="status" label="状态" width="80">
                    <template #default="{ row }">
                      <el-tag size="small" :type="getBacktestStatusType(row.status)">
                        {{ getBacktestStatusText(row.status) }}
                      </el-tag>
                    </template>
                  </el-table-column>
                  <el-table-column prop="total_return" label="收益%" width="90">
                    <template #default="{ row }">
                      <span :class="{ positive: row.total_return > 0, negative: row.total_return < 0 }">
                        {{ row.status === 'completed' ? row.total_return?.toFixed(2) : '-' }}
                      </span>
                    </template>
                  </el-table-column>
                  <el-table-column prop="buy_and_hold_return" label="Buy&Hold%" width="100">
                    <template #default="{ row }">
                      {{ row.status === 'completed' ? row.buy_and_hold_return?.toFixed(2) : '-' }}
                    </template>
                  </el-table-column>
                  <el-table-column prop="excess_return" label="超额%" width="90">
                    <template #default="{ row }">
                      <span :class="{ positive: row.excess_return > 0, negative: row.excess_return < 0 }">
                        {{ row.status === 'completed' ? row.excess_return?.toFixed(2) : '-' }}
                      </span>
                    </template>
                  </el-table-column>
                  <el-table-column prop="composite_score" label="评分" width="90">
                    <template #default="{ row }">
                      {{ row.status === 'completed' ? row.composite_score?.toFixed(4) : '-' }}
                    </template>
                  </el-table-column>
                </el-table>
              </div>

              <!-- Judge 分析 -->
              <div class="detail-section" v-if="result.judge_analysis">
                <h4>Judge 分析</h4>
                <el-input
                  type="textarea"
                  :model-value="result.judge_analysis"
                  :rows="4"
                  readonly
                  class="prompt-textarea"
                />
              </div>

              <!-- 新 Prompt -->
              <div class="detail-section" v-if="result.new_prompt">
                <h4>优化后的 Prompt</h4>
                <el-input
                  type="textarea"
                  :model-value="result.new_prompt"
                  :rows="4"
                  readonly
                  class="prompt-textarea"
                />
              </div>

              <!-- 与上一轮对比 -->
              <div class="detail-section" v-if="idx > 0 && result.avg_composite_score">
                <h4>与上一轮对比</h4>
                <div class="comparison-stats">
                  <span>上一轮评分: {{ quickTestResults[idx - 1].avg_composite_score?.toFixed(4) }}</span>
                  <span :class="{ positive: result.avg_composite_score > quickTestResults[idx - 1].avg_composite_score, negative: result.avg_composite_score < quickTestResults[idx - 1].avg_composite_score }">
                    变化: {{ (result.avg_composite_score - quickTestResults[idx - 1].avg_composite_score).toFixed(4) }}
                  </span>
                  <span>超额收益: {{ result.avg_excess_return?.toFixed(2) }}%</span>
                  <span>绝对收益: {{ result.avg_absolute_return?.toFixed(2) }}%</span>
                  <span>最大回撤: {{ result.avg_max_drawdown?.toFixed(2) }}%</span>
                </div>
              </div>
            </div>
          </el-collapse-item>
        </el-collapse>
      </el-card>
    </section>

    <!-- 配置面板 -->
    <section class="config-panel">
      <el-card>
        <template #header>
          <div class="card-header">
            <span>调优配置</span>
            <div class="config-actions">
              <el-button v-if="!isRunning" type="primary" @click="startTuning" :loading="isStarting">
                开始调优
              </el-button>
              <el-button v-else type="danger" @click="stopTuning" :loading="isStopping">
                停止调优
              </el-button>
            </div>
          </div>
        </template>

        <el-form :model="configForm" label-width="140px" :rules="formRules" ref="formRef">
          <!-- 测试用例 -->
          <el-form-item label="测试用例" prop="testCases">
            <div class="test-cases-container">
              <!-- 快速添加区域 -->
              <div class="quick-add-section">
                <div class="quick-add-row">
                  <el-select
                    v-model="selectedPresetId"
                    placeholder="选择回测预设快速添加测试用例"
                    clearable
                    @change="handlePresetSelect"
                    style="width: 400px"
                  >
                    <el-option
                      v-for="preset in backtestPresets"
                      :key="preset.id"
                      :label="preset.name"
                      :value="preset.id"
                    >
                      <span>{{ preset.name }}</span>
                      <span style="float: right; color: #8492a6; font-size: 12px">
                        {{ preset.stock_code }} | {{ preset.start_date }} ~ {{ preset.end_date }}
                      </span>
                    </el-option>
                  </el-select>
                  <el-button
                    type="primary"
                    plain
                    size="small"
                    @click="showImportPresetsDialog = true"
                  >
                    从回测预设批量导入
                  </el-button>
                </div>
              </div>
              <el-table :data="configForm.testCases" border style="width: 100%">
                <el-table-column prop="stockCode" label="股票代码" width="120">
                  <template #default="{ row, $index }">
                    <el-input v-model="row.stockCode" placeholder="如: 600019" size="small" />
                  </template>
                </el-table-column>
                <el-table-column prop="startDate" label="起始日期" width="150">
                  <template #default="{ row, $index }">
                    <el-date-picker
                      v-model="row.startDate"
                      type="date"
                      placeholder="开始日期"
                      size="small"
                      value-format="YYYY-MM-DD"
                      style="width: 100%"
                    />
                  </template>
                </el-table-column>
                <el-table-column prop="endDate" label="结束日期" width="150">
                  <template #default="{ row, $index }">
                    <el-date-picker
                      v-model="row.endDate"
                      type="date"
                      placeholder="结束日期"
                      size="small"
                      value-format="YYYY-MM-DD"
                      style="width: 100%"
                    />
                  </template>
                </el-table-column>
                <el-table-column prop="label" label="标签" width="120">
                  <template #default="{ row, $index }">
                    <el-input v-model="row.label" placeholder="如: 牛市" size="small" />
                  </template>
                </el-table-column>
                <el-table-column label="操作" width="80">
                  <template #default="{ row, $index }">
                    <el-button type="danger" size="small" @click="removeTestCase($index)">
                      删除
                    </el-button>
                  </template>
                </el-table-column>
              </el-table>
              <el-button type="primary" plain size="small" @click="addTestCase" style="margin-top: 10px">
                + 添加测试用例
              </el-button>
            </div>
          </el-form-item>

          <!-- LLM Profile 选择 -->
          <el-form-item label="被调优的 Profile" prop="profileId">
            <el-select v-model="configForm.profileId" placeholder="选择要调优的 LLM Profile" style="width: 100%">
              <el-option
                v-for="p in profiles"
                :key="p.id"
                :label="`${p.name} (${p.model})`"
                :value="p.id"
              />
            </el-select>
          </el-form-item>

          <!-- 初始 Prompt -->
          <el-form-item label="初始 System Prompt">
            <el-input
              v-model="configForm.initialPrompt"
              type="textarea"
              :rows="6"
              placeholder="留空则使用 Profile 中的 Prompt"
            />
            <div class="form-tip">留空将使用所选 Profile 中的当前 System Prompt 作为初始值</div>
          </el-form-item>

          <!-- Judge LLM 配置 -->
          <el-divider content-position="left">Judge LLM 配置</el-divider>

          <el-form-item label="Judge 来源">
            <el-radio-group v-model="configForm.judgeSource">
              <el-radio value="profile">复用已有 Profile</el-radio>
              <el-radio value="custom">自定义配置</el-radio>
            </el-radio-group>
          </el-form-item>

          <template v-if="configForm.judgeSource === 'profile'">
            <el-form-item label="Judge Profile">
              <el-select v-model="configForm.judgeProfileId" placeholder="选择 Judge LLM Profile" style="width: 100%">
                <el-option
                  v-for="p in profiles"
                  :key="p.id"
                  :label="`${p.name} (${p.model})`"
                  :value="p.id"
                />
              </el-select>
            </el-form-item>
          </template>

          <template v-else>
            <el-row :gutter="20">
              <el-col :span="12">
                <el-form-item label="API Base URL">
                  <el-input v-model="configForm.judgeApiBaseUrl" placeholder="https://api.openai.com/v1" />
                </el-form-item>
              </el-col>
              <el-col :span="12">
                <el-form-item label="API Key">
                  <el-input v-model="configForm.judgeApiKey" type="password" placeholder="sk-..." show-password />
                </el-form-item>
              </el-col>
            </el-row>
            <el-row :gutter="20">
              <el-col :span="8">
                <el-form-item label="模型">
                  <el-input v-model="configForm.judgeModel" placeholder="gpt-4o" />
                </el-form-item>
              </el-col>
              <el-col :span="8">
                <el-form-item label="Temperature">
                  <el-input-number v-model="configForm.judgeTemperature" :min="0" :max="2" :step="0.1" />
                </el-form-item>
              </el-col>
              <el-col :span="8">
                <el-form-item label="Max Tokens">
                  <el-input-number v-model="configForm.judgeMaxTokens" :min="256" :max="32768" :step="256" />
                </el-form-item>
              </el-col>
            </el-row>
          </template>

          <!-- 调优参数 -->
          <el-divider content-position="left">调优参数</el-divider>

          <el-row :gutter="20">
            <el-col :span="8">
              <el-form-item label="最大轮数">
                <el-input-number v-model="configForm.maxRounds" :min="1" :max="100" />
              </el-form-item>
            </el-col>
            <el-col :span="8">
              <el-form-item label="序列长度">
                <el-input-number v-model="configForm.seqLength" :min="1" :max="100" />
              </el-form-item>
            </el-col>
            <el-col :span="8">
              <el-form-item label="初始资金">
                <el-input-number v-model="configForm.initialBalance" :min="10000" :step="10000" />
              </el-form-item>
            </el-col>
            <el-col :span="8">
              <el-form-item label="回滚阈值">
                <el-input-number v-model="configForm.rollbackThreshold" :min="1" :max="20" />
                <div class="form-tip">连续下降N轮后回滚到最佳Prompt</div>
              </el-form-item>
            </el-col>
          </el-row>

          <!-- 评分权重 -->
          <el-form-item label="评分权重">
            <div class="weight-sliders">
              <div class="weight-item">
                <span>超额收益 (w1)</span>
                <el-slider v-model="configForm.wExcess" :min="0" :max="1" :step="0.1" :format-tooltip="v => v.toFixed(1)" />
                <span class="weight-value">{{ configForm.wExcess.toFixed(1) }}</span>
              </div>
              <div class="weight-item">
                <span>绝对收益 (w2)</span>
                <el-slider v-model="configForm.wAbsolute" :min="0" :max="1" :step="0.1" :format-tooltip="v => v.toFixed(1)" />
                <span class="weight-value">{{ configForm.wAbsolute.toFixed(1) }}</span>
              </div>
              <div class="weight-item">
                <span>最大回撤 (w3)</span>
                <el-slider v-model="configForm.wDrawdown" :min="0" :max="1" :step="0.1" :format-tooltip="v => v.toFixed(1)" />
                <span class="weight-value">{{ configForm.wDrawdown.toFixed(1) }}</span>
              </div>
              <div class="weight-summary">
                归一化权重: w1={{ normalizedWeights.w1.toFixed(2) }}, w2={{ normalizedWeights.w2.toFixed(2) }}, w3={{ normalizedWeights.w3.toFixed(2) }}
              </div>
            </div>
          </el-form-item>
        </el-form>
      </el-card>
    </section>

    <!-- 实时进度 -->
    <section v-if="currentSession" class="progress-panel">
      <el-card>
        <template #header>
          <div class="card-header">
            <div class="session-info">
              <span>调优进度</span>
              <el-tag v-if="currentSession.session_id" size="small" type="info" class="session-id-tag">
                {{ currentSession.session_id.slice(0, 8) }}...
              </el-tag>
              <el-tag v-if="isRestoringSession" size="small" type="warning" class="restoring-tag">
                恢复中...
              </el-tag>
            </div>
            <div class="status-tags">
              <el-tag :type="statusType">{{ statusText }}</el-tag>
              <!-- 心跳状态显示 -->
              <el-tag v-if="isWsConnecting" type="warning" size="small">
                连接中...
              </el-tag>
              <el-tag v-else :type="heartbeatStatus.isConnected ? (heartbeatStatus.isStale ? 'warning' : 'success') : 'info'" size="small">
                <template v-if="heartbeatStatus.isConnected">
                  {{ heartbeatStatus.isStale ? '连接可能断开' : '已连接' }}
                </template>
                <template v-else>未连接</template>
              </el-tag>
              <span v-if="heartbeatStatus.lastMessageTime" class="heartbeat-time">
                最后活动: {{ formatHeartbeatTime(heartbeatStatus.lastMessageTime) }}
              </span>
            </div>
          </div>
        </template>

        <!-- WebSocket 连接错误提示 -->
        <el-alert
          v-if="wsConnectionError"
          type="error"
          :closable="true"
          @close="wsConnectionError = null"
          class="ws-error-alert"
        >
          <template #title>
            <div class="ws-error-content">
              <span>{{ wsConnectionError }}</span>
              <el-button
                size="small"
                type="primary"
                @click="retryWebSocketConnection"
                :loading="isRetryingWs"
              >
                重试连接
              </el-button>
            </div>
          </template>
        </el-alert>

        <!-- 总进度条 -->
        <div class="overall-progress">
          <div class="progress-info">
            <span>{{ currentSession.progress_detail || '准备中...' }}</span>
            <span>{{ currentSession.overall_progress_percent?.toFixed(1) || 0 }}%</span>
          </div>
          <el-progress :percentage="currentSession.overall_progress_percent || 0" :stroke-width="20" />

          <!-- 详细进度信息（来自 WebSocket progress 消息） -->
          <div v-if="currentProgress.detail" class="detail-progress">
            <el-alert type="info" :closable="false">
              <template #title>
                <div class="progress-detail-content">
                  <span v-if="currentProgress.totalRounds > 0">
                    第 {{ currentProgress.round + 1 }} / {{ currentProgress.totalRounds }} 轮
                  </span>
                  <span v-if="currentProgress.totalCases > 0" style="margin-left: 12px">
                    用例 {{ currentProgress.caseIndex + 1 }} / {{ currentProgress.totalCases }}
                  </span>
                  <span v-if="currentProgress.percent > 0" style="margin-left: 12px">
                    {{ currentProgress.percent.toFixed(1) }}%
                  </span>
                </div>
              </template>
              <Transition name="progress-text" mode="out-in">
                <div v-if="currentProgress.detail" :key="currentProgress.detail" class="progress-detail-text">
                  {{ currentProgress.detail }}
                </div>
              </Transition>
            </el-alert>
          </div>
        </div>

        <!-- 轮次时间线 -->
        <div class="round-timeline" v-if="currentSession.rounds?.length > 0">
          <el-timeline>
            <el-timeline-item
              v-for="(round, idx) in currentSession.rounds"
              :key="idx"
              :type="round.status === 'completed' ? 'success' : (round.status === 'running' || round.status === 'running_backtests' ? 'primary' : 'info')"
              :timestamp="`第 ${idx + 1} 轮`"
              placement="top"
              :class="{ 'active-round': idx === currentSession.current_round, 'current-running': round.status === 'running_backtests' || round.status === 'judging' }"
            >
              <el-card shadow="hover" :class="{ 'active-round-card': idx === currentSession.current_round }">
                <div class="round-header">
                  <span class="round-title">
                    第 {{ idx + 1 }} 轮
                    <StatusBadge v-if="idx === currentSession.current_round && isRunning" text="进行中" type="primary" />
                    <StatusBadge v-if="idx === currentSession.best_round && currentSession.best_round !== currentSession.current_round" text="最佳" type="best" />
                  </span>
                  <StatusBadge :text="roundStatusText(round.status)" :type="roundStatusType(round.status)" />
                </div>
                <div class="round-stats" v-if="round.avg_composite_score > 0">
                  <span>平均评分: <strong>{{ round.avg_composite_score?.toFixed(4) }}</strong></span>
                  <span>超额收益: {{ round.avg_excess_return?.toFixed(2) }}%</span>
                  <span>绝对收益: {{ round.avg_absolute_return?.toFixed(2) }}%</span>
                  <span>最大回撤: {{ round.avg_max_drawdown?.toFixed(2) }}%</span>
                </div>
                <div class="round-results" v-if="round.backtest_results?.length > 0">
                  <el-collapse>
                    <el-collapse-item title="查看各用例回测结果" name="idx">
                      <DataTable :data="round.backtest_results" :columns="quickTestResultColumns" size="small" />
                    </el-collapse-item>
                  </el-collapse>
                </div>

                <!-- Judge 分析内容 - 默认折叠 -->
                <div v-if="round.judge_analysis || round.status === 'judging' || (round.judge_tool_calls?.length > 0) || (round.judge_case_analyses?.length > 0) || (round.judge_tool_timeline?.length > 0)" class="judge-analysis-section">
                  <el-collapse v-model="activeRoundDetails">
                    <el-collapse-item :name="`judge-${idx}`">
                      <template #title>
                        <span class="collapse-title">
                          <el-icon><ChatDotRound /></el-icon>
                          Judge 评价
                        </span>
                      </template>
                      <div v-if="round.judge_analysis" class="judge-analysis-text">
                        {{ round.judge_analysis }}
                      </div>
                      <div v-else-if="round.status === 'judging'" class="judge-analysis-pending">
                        Judge 正在分析中，工具调用记录会实时显示在下方。
                      </div>

                      <div v-if="round.judge_case_analyses?.length > 0" class="judge-case-analyses-inline">
                        <div class="judge-tool-calls-inline-header">
                          <span>分用例缺陷总结</span>
                          <el-tag type="warning" size="small">{{ round.judge_case_analyses.length }} 条</el-tag>
                        </div>
                        <el-table :data="round.judge_case_analyses" size="small" stripe>
                          <el-table-column label="#" width="56">
                            <template #default="{ row }">
                              {{ (row.case_index ?? 0) + 1 }}
                            </template>
                          </el-table-column>
                          <el-table-column label="用例" width="200">
                            <template #default="{ row }">
                              <div>{{ row.stock_code || '-' }}</div>
                              <div class="case-meta-text">{{ row.case_label || '-' }}</div>
                            </template>
                          </el-table-column>
                          <el-table-column label="状态" width="90">
                            <template #default="{ row }">
                              <el-tag
                                :type="row.status === 'completed' ? 'success' : 'primary'"
                                size="small"
                              >
                                {{ row.status === 'completed' ? '成功' : '运行中' }}
                              </el-tag>
                            </template>
                          </el-table-column>
                          <el-table-column label="严重度/置信度" width="130">
                            <template #default="{ row }">
                              <div>{{ row.case_summary?.severity || '-' }}</div>
                              <div class="case-meta-text">{{ formatCaseConfidence(row.case_summary) }}</div>
                            </template>
                          </el-table-column>
                          <el-table-column label="主要缺陷" min-width="260">
                            <template #default="{ row }">
                              <div class="case-summary-text">
                                <div
                                  v-for="(line, lineIdx) in formatCaseSummaryLines(row.case_summary?.main_defects, row.analysis || '-')"
                                  :key="`defect-${lineIdx}`"
                                  class="case-summary-line"
                                >
                                  <template v-for="(seg, segIdx) in splitStateSegments(line)" :key="`defect-${lineIdx}-${segIdx}`">
                                    <span v-if="seg.type === 'state'" class="state-chip">{{ seg.text }}</span>
                                    <span v-else>{{ seg.text }}</span>
                                  </template>
                                </div>
                              </div>
                            </template>
                          </el-table-column>
                          <el-table-column label="修复方向" min-width="240">
                            <template #default="{ row }">
                              <div class="case-summary-text">
                                <div
                                  v-for="(line, lineIdx) in formatCaseSummaryLines(row.case_summary?.fix_directions, '-')"
                                  :key="`fix-${lineIdx}`"
                                  class="case-summary-line"
                                >
                                  <template v-for="(seg, segIdx) in splitStateSegments(line)" :key="`fix-${lineIdx}-${segIdx}`">
                                    <span v-if="seg.type === 'state'" class="state-chip">{{ seg.text }}</span>
                                    <span v-else>{{ seg.text }}</span>
                                  </template>
                                </div>
                              </div>
                            </template>
                          </el-table-column>
                          <el-table-column label="函数调用" min-width="280">
                            <template #default="{ row }">
                              <div v-if="Array.isArray(row.judge_tool_calls) && row.judge_tool_calls.length > 0" class="case-tool-call-list">
                                <div
                                  v-for="(callItem, callIdx) in row.judge_tool_calls"
                                  :key="`case-tool-${row.case_index}-${callIdx}`"
                                  class="case-tool-call-line"
                                >
                                  <el-tag type="primary" size="small">{{ formatToolName(callItem.tool) }}</el-tag>
                                  <span
                                    v-if="formatImportantToolArguments(callItem.arguments)"
                                    class="case-tool-args"
                                  >
                                    {{ formatImportantToolArguments(callItem.arguments) }}
                                  </span>
                                </div>
                              </div>
                              <span v-else>-</span>
                            </template>
                          </el-table-column>
                        </el-table>
                      </div>

                      <div v-if="round.judge_tool_calls?.length > 0" class="judge-tool-calls-inline">
                        <div class="judge-tool-calls-inline-header">
                          <span>工具调用记录</span>
                          <el-tag type="success" size="small">{{ round.judge_tool_calls.length }} 次</el-tag>
                          <el-tag
                            v-if="round.judge_tool_calls_summary"
                            type="info"
                            size="small"
                          >
                            成功 {{ round.judge_tool_calls_summary.success_calls }} / 失败 {{ round.judge_tool_calls_summary.failed_calls }}
                          </el-tag>
                          <el-tag
                            v-if="resolveStepDetailsReason(round)"
                            :type="resolveStepDetailsReason(round) === 'called' ? 'success' : 'warning'"
                            size="small"
                          >
                            step详情: {{ formatStepDetailsReason(resolveStepDetailsReason(round)) }}
                          </el-tag>
                        </div>
                        <el-table :data="round.judge_tool_calls" size="small" stripe>
                          <el-table-column label="#" width="56">
                            <template #default="{ $index }">
                              {{ $index + 1 }}
                            </template>
                          </el-table-column>
                          <el-table-column prop="tool" label="工具名称" width="180">
                            <template #default="{ row }">
                              <el-tag type="primary" size="small">{{ formatToolName(row.tool) }}</el-tag>
                            </template>
                          </el-table-column>
                          <el-table-column prop="arguments" label="调用参数" min-width="220">
                            <template #default="{ row }">
                              <div class="tool-arguments">{{ formatToolArguments(row.arguments) }}</div>
                            </template>
                          </el-table-column>
                          <el-table-column label="结果摘要" min-width="260">
                            <template #default="{ row }">
                              <div class="tool-result-summary" :class="{ error: row.has_error }">
                                {{ formatToolResultSummary(row) }}
                              </div>
                            </template>
                          </el-table-column>
                          <el-table-column label="状态" width="84">
                            <template #default="{ row }">
                              <el-tag :type="row.has_error ? 'danger' : 'success'" size="small">
                                {{ row.has_error ? '失败' : '成功' }}
                              </el-tag>
                            </template>
                          </el-table-column>
                          <el-table-column prop="timestamp" label="时间" width="170">
                            <template #default="{ row }">
                              {{ formatDateTime(row.timestamp) }}
                            </template>
                          </el-table-column>
                        </el-table>
                      </div>

                      <div v-if="round.judge_tool_timeline?.length > 0" class="judge-tool-calls-inline">
                        <div class="judge-tool-calls-inline-header">
                          <span>函数调用时间线</span>
                          <el-tag type="info" size="small">{{ round.judge_tool_timeline.length }} 条</el-tag>
                        </div>
                        <el-table :data="round.judge_tool_timeline" size="small" stripe>
                          <el-table-column prop="type" label="阶段" width="130">
                            <template #default="{ row }">
                              <el-tag size="small" :type="timelineType(row.type)">
                                {{ formatTimelineType(row.type) }}
                              </el-tag>
                            </template>
                          </el-table-column>
                          <el-table-column label="迭代" width="80">
                            <template #default="{ row }">
                              {{ row.iteration ?? '-' }}
                            </template>
                          </el-table-column>
                          <el-table-column label="内容" min-width="360">
                            <template #default="{ row }">
                              <div v-if="row.type === 'intent'" class="tool-result-summary">
                                {{ row.assistant_pre_tool_text || '模型未输出可见文本，直接发起 function call。' }}
                              </div>
                              <div v-else-if="row.type === 'tool_call'" class="tool-result-summary" :class="{ error: row.has_error }">
                                {{ formatToolName(row.tool) }} | {{ formatToolResultSummary(row) }}
                              </div>
                              <div v-else-if="row.type === 'tool_calls_complete'" class="tool-result-summary">
                                {{ formatDecisionSummary(row.decision_summary) }}
                              </div>
                              <div v-else class="tool-result-summary">
                                {{ row.type || '-' }}
                              </div>
                            </template>
                          </el-table-column>
                          <el-table-column label="时间" width="170">
                            <template #default="{ row }">
                              {{ formatDateTime(row.timestamp) }}
                            </template>
                          </el-table-column>
                        </el-table>
                      </div>
                    </el-collapse-item>
                  </el-collapse>
                </div>

                <!-- Prompt Diff 对比 - 默认折叠 -->
                <div v-if="round.judge_suggested_prompt" class="prompt-diff-section">
                  <el-collapse v-model="activeRoundDetails">
                    <el-collapse-item :name="`prompt-${idx}`">
                      <template #title>
                        <span class="collapse-title">
                          <el-icon><Document /></el-icon>
                          Prompt 变更
                        </span>
                      </template>
                        <!-- Git Diff 风格的统一视图 -->
                        <div v-if="idx > 0 && round.system_prompt" class="git-diff-view">
                    <div class="diff-header">
                      <span class="diff-title">Prompt Diff (第 {{ idx }} 轮 → 第 {{ idx + 1 }} 轮)</span>
                      <div class="diff-stats">
                        <span class="stat-item added">
                          <el-icon><Plus /></el-icon> +{{ getRoundDiff(idx).added.length }}
                        </span>
                        <span class="stat-item removed">
                          <el-icon><Minus /></el-icon> -{{ getRoundDiff(idx).removed.length }}
                        </span>
                      </div>
                    </div>
                    <div class="diff-lines">
                      <div
                        v-for="(line, lineIdx) in getRoundDiffLines(idx)"
                        :key="lineIdx"
                        :class="['diff-line', line.type]"
                      >
                        <span class="line-num old">{{ line.oldLineNum || '' }}</span>
                        <span class="line-num new">{{ line.newLineNum || '' }}</span>
                        <span class="line-prefix">{{ line.type === 'added' ? '+' : line.type === 'removed' ? '-' : ' ' }}</span>
                        <span class="line-content">{{ line.content }}</span>
                      </div>
                    </div>
                  </div>
                  <!-- 完整 Prompt 对比内容 -->
                  <div class="prompt-diff-container">
                        <!-- 原始 Prompt -->
                        <div class="diff-panel original">
                          <div class="diff-header">
                            <span class="diff-title">原始 Prompt</span>
                            <span class="diff-meta">第 {{ idx + 1 }} 轮开始</span>
                          </div>
                          <div class="diff-content">
                            <pre>{{ round.system_prompt }}</pre>
                          </div>
                        </div>
                        <!-- 优化后 Prompt -->
                        <div class="diff-panel optimized">
                          <div class="diff-header">
                            <span class="diff-title">优化后 Prompt</span>
                            <el-tag type="success" size="small">第 {{ idx + 1 }} 轮结束</el-tag>
                          </div>
                          <div class="diff-content">
                            <pre>{{ round.judge_suggested_prompt }}</pre>
                          </div>
                        </div>
                      </div>
                      <!-- 变更摘要 -->
                      <div v-if="idx > 0 && round.system_prompt" class="diff-summary">
                        <el-alert type="info" :closable="false">
                          <template #title>
                            <div class="diff-stats">
                              <span class="stat-item added">
                                <el-icon><Plus /></el-icon> 添加 {{ getRoundDiff(idx).added.length }} 行
                              </span>
                              <span class="stat-item removed">
                                <el-icon><Minus /></el-icon> 删除 {{ getRoundDiff(idx).removed.length }} 行
                              </span>
                              <span class="stat-item modified">
                                <el-icon><Edit /></el-icon> 修改 {{ getRoundDiff(idx).modified.length }} 行
                              </span>
                            </div>
                          </template>
                        </el-alert>
                      </div>
                    </el-collapse-item>
                  </el-collapse>
                </div>
              </el-card>
            </el-timeline-item>
          </el-timeline>
        </div>
      </el-card>
    </section>

    <!-- Judge 评价面板 -->
    <section v-if="judgeResults.length > 0" class="judge-results-panel">
      <el-card>
        <template #header>
          <div class="card-header">
            <span>Judge 评价分析</span>
            <el-tag type="info">{{ judgeResults.length }} 条评价</el-tag>
          </div>
        </template>
        <el-collapse v-model="activeJudgeResults">
          <el-collapse-item
            v-for="(result, idx) in judgeResults"
            :key="idx"
            :name="idx"
          >
            <template #title>
              <div class="judge-result-title">
                <span>第 {{ result.round + 1 }} 轮 Judge 分析</span>
                <el-tag
                  v-if="result.scoreChange !== undefined"
                  :type="result.scoreChange > 0 ? 'success' : (result.scoreChange < 0 ? 'danger' : 'info')"
                  size="small"
                  style="margin-left: 8px"
                >
                  {{ result.scoreChange > 0 ? '+' : '' }}{{ result.scoreChange?.toFixed(4) }}
                </el-tag>
              </div>
            </template>
            <div class="judge-analysis-content">
              <el-input
                type="textarea"
                :model-value="result.analysis"
                :rows="6"
                readonly
                class="judge-textarea"
              />
              <div class="judge-timestamp">
                {{ formatDateTime(result.timestamp) }}
              </div>
            </div>
          </el-collapse-item>
        </el-collapse>
      </el-card>
    </section>

    <!-- 回测结果表格 -->
    <section v-if="roundResults.length > 0" class="round-results-panel">
      <el-card>
        <template #header>
          <div class="card-header">
            <span>回测结果汇总</span>
            <el-tag type="info">{{ roundResults.length }} 条结果</el-tag>
          </div>
        </template>
        <DataTable
          :data="roundResults"
          :columns="roundResultsColumns"
          :highlight-row="'isBest'"
          :highlight-value-column="'excess_return'"
        />
      </el-card>
    </section>

    <!-- 结果展示 -->
    <section v-if="sessions.length > 0" class="results-panel">
      <!-- 评分趋势图 - 使用全宽显示 -->
      <el-row :gutter="20">
        <el-col :span="24">
          <ChartContainer title="评分趋势" height="420px">
            <div ref="scoreChartRef" class="chart-container"></div>
          </ChartContainer>
        </el-col>
      </el-row>

      <!-- 轮次对比表 -->
      <el-row :gutter="20" style="margin-top: 20px">
        <el-col :span="24">
          <el-card>
            <template #header>轮次对比</template>
            <DataTable
              :data="roundComparisonData"
              :columns="roundComparisonColumns"
              :highlight-row="'isBest'"
            />
          </el-card>
        </el-col>
      </el-row>

      <!-- 最佳 Prompt -->
      <el-card v-if="bestPromptData" style="margin-top: 20px">
        <template #header>
          <div class="card-header">
            <span>最佳 Prompt (第 {{ bestPromptData.bestRound + 1 }} 轮)</span>
            <div class="best-prompt-actions">
              <el-button type="primary" size="small" @click="copyBestPrompt">
                复制到剪贴板
              </el-button>
              <el-button type="success" size="small" @click="showApplyDialog">
                应用到 Profile
              </el-button>
            </div>
          </div>
        </template>
        <div class="best-prompt-info">
          <span class="score">最佳评分: <strong>{{ bestPromptData.bestScore?.toFixed(4) }}</strong></span>
        </div>
        <el-input
          type="textarea"
          :value="bestPromptData.bestPrompt"
          :rows="10"
          readonly
          class="best-prompt-text"
        />
      </el-card>

      <!-- 历史会话列表 (总是显示，包括空列表) -->
      <el-card style="margin-top: 20px">
        <template #header>
          <div class="card-header">
            <span>历史调优会话</span>
            <div class="session-actions">
              <el-button
                v-if="selectedSessionIds.length > 0"
                size="small"
                type="danger"
                @click="batchDeleteSessions"
                :loading="isBatchDeleting"
              >
                批量删除 ({{ selectedSessionIds.length }})
              </el-button>
              <el-button
                v-if="failedSessionIds.length > 0"
                size="small"
                type="danger"
                plain
                @click="deleteFailedSessions"
                :loading="isBatchDeleting"
              >
                一键删除失败 ({{ failedSessionIds.length }})
              </el-button>
              <el-button size="small" @click="recoverZombieSessions" :loading="isRecoveringSessions" type="warning" plain>
                恢复中断会话
              </el-button>
              <el-button size="small" @click="loadSessions" :loading="isLoadingSessions">
                刷新
              </el-button>
            </div>
          </div>
        </template>
        <el-alert
          v-if="hasZombieSessions"
          type="warning"
          :closable="false"
          style="margin-bottom: 15px"
        >
          <template #default>
            <div style="display: flex; align-items: center; gap: 10px">
              <span>{{ zombieSessionMessage }}</span>
            </div>
          </template>
        </el-alert>
        <el-skeleton v-if="isLoadingSessions" :rows="5" animated />
        <el-table
          v-else-if="sessions.length > 0"
          :data="sessions"
          stripe
          @selection-change="handleSessionSelectionChange"
        >
          <el-table-column type="selection" width="55" />
          <el-table-column prop="session_id" label="会话ID" width="100" />
          <el-table-column prop="status" label="状态" width="100">
            <template #default="{ row }">
              <StatusBadge :text="getStatusText(row.status)" :type="getStatusType(row.status)" />
            </template>
          </el-table-column>
          <el-table-column prop="current_round" label="当前轮次" width="100">
            <template #default="{ row }">
              {{ row.current_round + 1 }} / {{ row.total_rounds || row.config?.max_rounds || '-' }}
            </template>
          </el-table-column>
          <el-table-column prop="best_score" label="最佳评分" width="120">
            <template #default="{ row }">
              {{ (row.best_score !== null && row.best_score !== undefined && row.best_score > -Infinity) ? row.best_score.toFixed(4) : '-' }}
            </template>
          </el-table-column>
          <el-table-column prop="overall_progress_percent" label="进度%" width="100">
            <template #default="{ row }">
              {{ row.overall_progress_percent?.toFixed(1) }}%
            </template>
          </el-table-column>
          <el-table-column prop="created_at" label="创建时间" width="180">
            <template #default="{ row }">
              {{ formatDateTime(row.created_at) }}
            </template>
          </el-table-column>
          <el-table-column label="操作" width="200">
            <template #default="{ row }">
              <el-button size="small" @click="loadSession(row.session_id)">查看</el-button>
              <el-button
                size="small"
                type="danger"
                @click="deleteSession(row.session_id, row.status)"
              >
                删除
              </el-button>
            </template>
          </el-table-column>
        </el-table>
        <el-empty v-else description="暂无历史会话" />
        <el-alert v-if="hasZombieSessions" type="warning" :closable="false" style="margin-top: 16px">
          <template #title>
            <div class="zombie-alert">
              <span>检测到 {{ zombieSessionCount }} 个中断的会话（服务器重启后任务丢失）</span>
              <el-button size="small" type="warning" @click="recoverZombieSessions">立即恢复</el-button>
            </div>
          </template>
          <div>{{ zombieSessionMessage }}</div>
        </el-alert>
      </el-card>
    </section>

    <!-- 应用到 Profile 对话框 -->
    <el-dialog v-model="applyDialogVisible" title="应用最佳 Prompt" width="500px">
      <el-form :model="applyForm" label-width="120px">
        <el-form-item label="目标 Profile">
          <el-select v-model="applyForm.profileId" placeholder="选择目标 Profile" style="width: 100%">
            <el-option
              v-for="p in profiles"
              :key="p.id"
              :label="`${p.name} (${p.model})`"
              :value="p.id"
            />
          </el-select>
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="applyDialogVisible = false">取消</el-button>
        <el-button type="primary" @click="applyBestPromptToProfile">确认应用</el-button>
      </template>
    </el-dialog>

    <!-- 批量导入回测预设对话框 -->
    <el-dialog v-model="showImportPresetsDialog" title="从回测预设批量导入" width="600px">
      <div class="import-presets-content">
        <el-checkbox-group v-model="selectedPresetsForImport">
          <div v-for="preset in backtestPresets" :key="preset.id" class="preset-checkbox-item">
            <el-checkbox :label="preset.id">
              <div class="preset-item-info">
                <span class="preset-name">{{ preset.name }}</span>
                <span class="preset-detail">{{ preset.stock_code }} | {{ preset.start_date }} ~ {{ preset.end_date }}</span>
              </div>
            </el-checkbox>
          </div>
        </el-checkbox-group>
        <div v-if="backtestPresets.length === 0" class="no-presets-tip">
          暂无回测预设，请先在回测页面创建预设
        </div>
      </div>
      <template #footer>
        <el-button @click="showImportPresetsDialog = false">取消</el-button>
        <el-button type="primary" @click="importSelectedPresets" :disabled="selectedPresetsForImport.length === 0">
          导入 ({{ selectedPresetsForImport.length }})
        </el-button>
      </template>
    </el-dialog>

    </div>
  </Transition>
</template>

<script setup>
import { ref, reactive, computed, watch, onMounted, nextTick, onUnmounted } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Loading, Plus, Minus, Edit, ChatDotRound, Document } from '@element-plus/icons-vue'
import * as echarts from 'echarts'
import { tuningApi, createTuningSSE } from '../api/tuning'
import { llmApi } from '../api/index'

// 组件引用
import StatCard from '../components/StatCard.vue'
import StatusBadge from '../components/StatusBadge.vue'
import DataTable from '../components/DataTable.vue'
import ChartContainer from '../components/ChartContainer.vue'
import PromptTuningStats from '../components/PromptTuningStats.vue'

// --- 响应式数据 ---

const formRef = ref(null)
const scoreChartRef = ref(null)
let scoreChart = null

const profiles = ref([])
const backtestPresets = ref([])
const selectedPresetId = ref('')
const showImportPresetsDialog = ref(false)
const selectedPresetsForImport = ref([])
const sessions = ref([])
const currentSession = ref(null)
const currentWs = ref(null)
const isStarting = ref(false)
const isStopping = ref(false)
const isRunning = ref(false)
const isLoadingSessions = ref(false)
const isRecoveringSessions = ref(false)
const isRestoringSession = ref(false)  // 是否正在恢复会话
const hasZombieSessions = ref(false)
const zombieSessionCount = ref(0)
const zombieSessionMessage = ref('')
const wsConnectionError = ref(null)  // WebSocket 连接错误信息
const isRetryingWs = ref(false)  // 是否正在重试 WebSocket 连接
const isWsConnecting = ref(false)  // WebSocket 是否正在连接
const applyDialogVisible = ref(false)

// 批量删除相关
const selectedSessionIds = ref([])
const isBatchDeleting = ref(false)

const applyForm = reactive({
  profileId: ''
})

// 快速测试相关
const quickTest = reactive({
  backtest_profile_id: '5169d286',  // 默认选中 Qwen3-Coder-Next
  judge_profile_id: '5169d286'  // 默认选中 Qwen3-Coder-Next
})
const isStartingQuickTest = ref(false)
const quickTestResults = ref([])
const activeQuickTestRounds = ref([])
const quickTestBestRound = ref(null)
const quickTestSessionId = ref(null)

// Judge 评价结果
const judgeResults = ref([])
const activeJudgeResults = ref([])

// 轮次详情折叠状态 - 用于控制每个轮次的 Judge 评价和 Prompt 变更折叠
const collapsedRounds = ref(new Set())

// 轮次详情展开状态 - 控制哪些轮次的详情区域展开（默认全部折叠）
const activeRoundDetails = ref([])

// 当前进度信息（从 WebSocket progress 消息获取）
const currentProgress = ref({
  round: 0,
  totalRounds: 0,
  caseIndex: 0,
  totalCases: 0,
  detail: '',
  percent: 0
})

// 心跳状态
const heartbeatStatus = reactive({
  isConnected: false,
  lastMessageTime: null,
  isStale: false,
  lastStaleTime: null,
  reconnectAttempts: 0
})

// 回测结果表格数据（聚合所有轮次的回测结果）
const roundResults = ref([])

const configForm = reactive({
  testCases: [
    { stockCode: '', startDate: '', endDate: '', label: '' }
  ],
  profileId: '5169d286',  // 默认选中 Qwen3-Coder-Next
  initialPrompt: '',
  judgeSource: 'profile',
  judgeProfileId: '5169d286',  // 默认选中 Qwen3-Coder-Next
  judgeApiBaseUrl: '',
  judgeApiKey: '',
  judgeModel: 'gpt-4o',
  judgeTemperature: 0.3,
  judgeMaxTokens: 8192,
  maxRounds: 100,
  seqLength: 10,
  initialBalance: 100000,
  wExcess: 0.4,
  wAbsolute: 0.3,
  wDrawdown: 0.3,
  rollbackThreshold: 5
})

const formRules = {
  testCases: [
    {
      validator: (rule, value, callback) => {
        if (!value || value.length === 0) {
          callback(new Error('请添加至少一个测试用例'))
        } else if (value.some(tc => !tc.stockCode || !tc.startDate || !tc.endDate)) {
          callback(new Error('请填写完整的测试用例信息'))
        } else {
          callback()
        }
      },
      trigger: 'change'
    }
  ],
  profileId: [
    { required: true, message: '请选择被调优的 Profile', trigger: 'change' }
  ]
}

// --- 计算属性 ---

const normalizedWeights = computed(() => {
  const total = configForm.wExcess + configForm.wAbsolute + configForm.wDrawdown
  if (total === 0) return { w1: 0, w2: 0, w3: 0 }
  return {
    w1: configForm.wExcess / total,
    w2: configForm.wAbsolute / total,
    w3: configForm.wDrawdown / total
  }
})

// 回测用例状态helper函数
function getBacktestStatusType(status) {
  if (status === 'completed') return 'success'
  if (status === 'running') return 'primary'
  if (status === 'running_backtests') return 'primary'
  if (status === 'judging') return 'warning'
  if (status === 'pending') return 'info'
  if (status === 'failed') return 'danger'
  if (status === 'cancelled') return 'warning'
  return 'info'
}

function getBacktestStatusText(status) {
  const statusMap = {
    pending: '等待中',
    running: '运行中',
    running_backtests: '回测中',
    judging: 'Judge分析中',
    completed: '完成',
    failed: '失败'
  }
  return statusMap[status] || status
}

const statusType = computed(() => {
  const status = currentSession.value?.status
  if (status === 'running') return 'primary'
  if (status === 'cancelling') return 'warning'
  if (status === 'completed') return 'success'
  if (status === 'failed') return 'danger'
  if (status === 'cancelled') return 'warning'
  return 'info'
})

const statusText = computed(() => {
  const statusMap = {
    pending: '等待中',
    running: '运行中',
    cancelling: '停止中',
    completed: '已完成',
    failed: '失败',
    cancelled: '已取消'
  }
  return statusMap[currentSession.value?.status] || currentSession.value?.status || '-'
})

const roundComparisonData = computed(() => {
  if (!currentSession.value?.rounds) return []
  return currentSession.value.rounds.map((r, idx) => ({
    round: idx + 1,
    avgScore: r.avg_composite_score,
    avgExcess: r.avg_excess_return,
    avgAbsolute: r.avg_absolute_return,
    avgDrawdown: r.avg_max_drawdown,
    status: r.status,
    isBest: currentSession.value.best_round === idx
  }))
})

const bestPromptData = computed(() => {
  if (!currentSession.value || currentSession.value.best_round < 0) return null
  const bestRound = currentSession.value.rounds[currentSession.value.best_round]
  if (!bestRound) return null
  return {
    bestRound: currentSession.value.best_round,
    bestScore: currentSession.value.best_score,
    bestPrompt: currentSession.value.best_prompt || bestRound.system_prompt
  }
})

// 回测结果表格列配置
const roundResultsColumns = computed(() => [
  { prop: 'round', label: '轮次', width: 80 },
  { prop: 'test_case.stock_code', label: '股票代码', width: 100 },
  { prop: 'test_case.label', label: '标签', width: 100 },
  { prop: 'status', label: '状态', width: 90, formatter: (v) => getBacktestStatusText(v) },
  { prop: 'total_return', label: '策略收益%', width: 100, isValueColumn: true, formatter: (v, row) => row.status === 'completed' ? v?.toFixed(2) : '-' },
  { prop: 'buy_and_hold_return', label: '基准收益%', width: 110, formatter: (v, row) => row.status === 'completed' ? v?.toFixed(2) : '-' },
  { prop: 'excess_return', label: '超额收益%', width: 110, isValueColumn: true, formatter: (v, row) => row.status === 'completed' ? v?.toFixed(2) : '-' },
  { prop: 'composite_score', label: '综合评分', width: 100, formatter: (v, row) => row.status === 'completed' ? v?.toFixed(4) : '-' }
])

// 轮次对比表列配置
const roundComparisonColumns = computed(() => [
  { prop: 'round', label: '轮次', width: 80, formatter: (v) => `第 ${v} 轮` },
  { prop: 'avgScore', label: '平均评分', width: 100, formatter: (v) => v?.toFixed(4) },
  { prop: 'avgExcess', label: '超额收益%', width: 100, formatter: (v) => v?.toFixed(2) },
  { prop: 'avgAbsolute', label: '绝对收益%', width: 100, formatter: (v) => v?.toFixed(2) },
  { prop: 'avgDrawdown', label: '最大回撤%', width: 100, formatter: (v) => v?.toFixed(2) },
  { prop: 'status', label: '状态', width: 80, formatter: (v) => getBacktestStatusText(v) }
])

// 失败的会话ID列表
const failedSessionIds = computed(() => {
  return sessions.value
    .filter(s => s.status === 'failed')
    .map(s => s.session_id)
})

// 快速测试结果表格列配置
const quickTestResultColumns = [
  { prop: 'test_case.stock_code', label: '股票', width: 100 },
  { prop: 'test_case.label', label: '标签', width: 100 },
  { prop: 'status', label: '状态', width: 80, formatter: (v) => {
    if (v === 'completed') return '完成';
    if (v === 'running') return '运行中';
    if (v === 'running_backtests') return '运行中';
    if (v === 'pending') return '等待中';
    if (v === 'failed') return '失败';
    if (v === 'cancelled') return '已取消';
    // 【修复】如果状态是空值或其他未知状态，返回"未知"
    return v || '未知';
  } },
  { prop: 'total_return', label: '收益%', width: 90, isValueColumn: true, formatter: (v, row) => row.status === 'completed' ? v?.toFixed(2) : '-' },
  { prop: 'buy_and_hold_return', label: 'Buy&Hold%', width: 100, formatter: (v, row) => row.status === 'completed' ? v?.toFixed(2) : '-' },
  { prop: 'excess_return', label: '超额%', width: 90, isValueColumn: true, formatter: (v, row) => row.status === 'completed' ? v?.toFixed(2) : '-' },
  { prop: 'composite_score', label: '评分', width: 90, formatter: (v, row) => row.status === 'completed' ? v?.toFixed(4) : '-' }
]

// 计算两个 prompt 之间的差异，返回添加、删除、修改的部分
function computePromptDiff(oldPrompt, newPrompt) {
  if (!oldPrompt || !newPrompt) return null

  const oldLines = oldPrompt.split('\n')
  const newLines = newPrompt.split('\n')

  const added = []
  const removed = []
  const modified = []

  // 简单的行比较
  const oldSet = new Set(oldLines)
  const newSet = new Set(newLines)

  newLines.forEach((line, idx) => {
    if (!oldSet.has(line)) {
      // 检查是否是修改的行
      const similarIdx = oldLines.findIndex(oldLine =>
        oldLine.trim() && line.trim() &&
        (oldLine.trim() === line.trim() ||
         Math.abs(oldLine.length - line.length) < 10 && computeLineSimilarity(oldLine, line) > 0.7)
      )
      if (similarIdx >= 0 && !modified.some(m => m.oldLine === oldLines[similarIdx])) {
        modified.push({
          oldLine: oldLines[similarIdx],
          newLine: line,
          lineNum: idx + 1
        })
      } else if (similarIdx < 0) {
        added.push({ line: line, lineNum: idx + 1 })
      }
    }
  })

  oldLines.forEach((line, idx) => {
    if (!newSet.has(line) && !modified.some(m => m.oldLine === line)) {
      removed.push({ line: line, lineNum: idx + 1 })
    }
  })

  return { added, removed, modified }
}

// 计算两个 prompt 之间的差异，返回带有类型的行列表（用于 git diff 风格的显示）
function computePromptDiffLines(oldPrompt, newPrompt) {
  if (!oldPrompt || !newPrompt) return []

  const oldLines = oldPrompt.split('\n')
  const newLines = newPrompt.split('\n')
  const result = []

  // 使用改进的 LCS 算法，考虑相似行
  const lcs = computeImprovedLCS(oldLines, newLines)

  let oldIdx = 0
  let newIdx = 0
  let lcsIdx = 0

  while (oldIdx < oldLines.length || newIdx < newLines.length) {
    if (lcsIdx < lcs.length && oldIdx < oldLines.length && newIdx < newLines.length) {
      const oldLine = oldLines[oldIdx]
      const newLine = newLines[newIdx]
      const lcsItem = lcs[lcsIdx]

      if (lcsItem.type === 'exact' && oldLine === newLine && oldLine === lcsItem.content) {
        // 相同的行
        result.push({
          type: 'unchanged',
          content: oldLine,
          oldLineNum: oldIdx + 1,
          newLineNum: newIdx + 1
        })
        oldIdx++
        newIdx++
        lcsIdx++
      } else if (lcsItem.type === 'similar' && isSimilarLine(oldLine, newLine) && oldLine === lcsItem.oldLine && newLine === lcsItem.newLine) {
        // 相似行 - 显示为删除旧行+新增新行
        result.push({
          type: 'removed',
          content: oldLine,
          oldLineNum: oldIdx + 1,
          newLineNum: null
        })
        result.push({
          type: 'added',
          content: newLine,
          oldLineNum: null,
          newLineNum: newIdx + 1
        })
        oldIdx++
        newIdx++
        lcsIdx++
      } else {
        // 尝试向前查找
        let foundMatch = false
        // 先尝试在新行中查找
        for (let lookAhead = 1; lookAhead <= 3 && newIdx + lookAhead < newLines.length; lookAhead++) {
          const nextNew = newLines[newIdx + lookAhead]
          if (lcsItem.type === 'exact' && nextNew === lcsItem.content) {
            // 添加中间的新行
            for (let i = 0; i < lookAhead; i++) {
              result.push({
                type: 'added',
                content: newLines[newIdx + i],
                oldLineNum: null,
                newLineNum: newIdx + i + 1
              })
            }
            newIdx += lookAhead
            foundMatch = true
            break
          }
        }
        if (!foundMatch) {
          // 再尝试在旧行中查找
          for (let lookAhead = 1; lookAhead <= 3 && oldIdx + lookAhead < oldLines.length; lookAhead++) {
            const nextOld = oldLines[oldIdx + lookAhead]
            if (lcsItem.type === 'exact' && nextOld === lcsItem.content) {
              // 添加中间的旧行
              for (let i = 0; i < lookAhead; i++) {
                result.push({
                  type: 'removed',
                  content: oldLines[oldIdx + i],
                  oldLineNum: oldIdx + i + 1,
                  newLineNum: null
                })
              }
              oldIdx += lookAhead
              foundMatch = true
              break
            }
          }
        }
        if (!foundMatch) {
          // 没有匹配，按正常流程处理
          if (newIdx < newLines.length) {
            result.push({
              type: 'added',
              content: newLines[newIdx],
              oldLineNum: null,
              newLineNum: newIdx + 1
            })
            newIdx++
          } else if (oldIdx < oldLines.length) {
            result.push({
              type: 'removed',
              content: oldLines[oldIdx],
              oldLineNum: oldIdx + 1,
              newLineNum: null
            })
            oldIdx++
          }
        }
      }
    } else {
      // 没有更多 LCS 项
      if (newIdx < newLines.length) {
        result.push({
          type: 'added',
          content: newLines[newIdx],
          oldLineNum: null,
          newLineNum: newIdx + 1
        })
        newIdx++
      }
      if (oldIdx < oldLines.length) {
        result.push({
          type: 'removed',
          content: oldLines[oldIdx],
          oldLineNum: oldIdx + 1,
          newLineNum: null
        })
        oldIdx++
      }
    }
  }

  return result
}

// 判断两行是否相似
function isSimilarLine(line1, line2) {
  if (!line1 || !line2) return false
  const words1 = line1.split(/\s+/)
  const words2 = line2.split(/\s+/)
  if (words1.length === 0 || words2.length === 0) return false
  const intersection = words1.filter(w => words2.includes(w))
  return intersection.length >= Math.min(words1.length, words2.length) * 0.6
}

// 计算改进的 LCS（包含精确匹配和相似匹配）
function computeImprovedLCS(arr1, arr2) {
  const m = arr1.length
  const n = arr2.length
  const dp = Array(m + 1).fill(null).map(() => Array(n + 1).fill(0))

  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      if (arr1[i - 1] === arr2[j - 1]) {
        dp[i][j] = dp[i - 1][j - 1] + 1
      } else if (isSimilarLine(arr1[i - 1], arr2[j - 1])) {
        dp[i][j] = Math.max(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1] + 0.8)
      } else {
        dp[i][j] = Math.max(dp[i - 1][j], dp[i][j - 1])
      }
    }
  }

  // 回溯得到 LCS
  const lcs = []
  let i = m, j = n
  while (i > 0 && j > 0) {
    if (arr1[i - 1] === arr2[j - 1]) {
      lcs.unshift({ type: 'exact', content: arr1[i - 1] })
      i--
      j--
    } else if (isSimilarLine(arr1[i - 1], arr2[j - 1]) && dp[i][j] === dp[i - 1][j - 1] + 0.8) {
      lcs.unshift({ type: 'similar', oldLine: arr1[i - 1], newLine: arr2[j - 1] })
      i--
      j--
    } else if (dp[i - 1][j] > dp[i][j - 1]) {
      i--
    } else {
      j--
    }
  }

  return lcs
}

// 获取指定轮次的 Prompt 变更（行级别）
function getRoundDiffLines(roundIdx) {
  if (!currentSession.value?.rounds) return []
  const currentRound = currentSession.value.rounds[roundIdx]
  const prevRound = roundIdx > 0 ? currentSession.value.rounds[roundIdx - 1] : null

  if (!currentRound?.system_prompt || !prevRound?.system_prompt) {
    return []
  }

  return computePromptDiffLines(prevRound.system_prompt, currentRound.system_prompt)
}

// 计算两行文本的相似度
function computeLineSimilarity(str1, str2) {
  if (!str1 || !str2) return 0
  const words1 = new Set(str1.split(/\s+/))
  const words2 = new Set(str2.split(/\s+/))
  if (words1.size === 0 || words2.size === 0) return 0
  const intersection = new Set([...words1].filter(x => words2.has(x)))
  return intersection.size / Math.max(words1.size, words2.size)
}

// 获取指定轮次的 Prompt 变更统计
function getRoundDiff(roundIdx) {
  if (!currentSession.value?.rounds) return { added: [], removed: [], modified: [] }
  const currentRound = currentSession.value.rounds[roundIdx]
  const prevRound = roundIdx > 0 ? currentSession.value.rounds[roundIdx - 1] : null

  if (!currentRound?.system_prompt || !prevRound?.system_prompt) {
    return { added: [], removed: [], modified: [] }
  }

  return computePromptDiff(prevRound.system_prompt, currentRound.system_prompt)
}

// --- 方法 ---

async function loadProfiles() {
  try {
    const result = await llmApi.listProfiles()  // 返回 {profiles: [...]}
    profiles.value = result.profiles || []       // ✅ 正确：提取profiles数组
  } catch (e) {
    console.error('Failed to load profiles:', e)
    ElMessage.error('加载 Profile 列表失败')
  }
}

function loadBacktestPresets() {
  try {
    const raw = localStorage.getItem('backtest_presets')
    backtestPresets.value = raw ? JSON.parse(raw) : []
  } catch (e) {
    console.error('Failed to load backtest presets:', e)
    backtestPresets.value = []
  }
}

function handlePresetSelect(presetId) {
  if (!presetId) return

  const preset = backtestPresets.value.find(p => p.id === presetId)
  if (!preset) return

  // 添加新的测试用例
  configForm.testCases.push({
    stockCode: preset.stock_code,
    startDate: preset.start_date,
    endDate: preset.end_date,
    label: preset.name  // 使用预设名称作为标签
  })

  // 同时同步调优配置中的相关字段
  configForm.initialBalance = preset.initial_balance
  configForm.seqLength = preset.seq_length

  // 清空选择，方便继续添加
  selectedPresetId.value = ''

  ElMessage.success(`已从预设 "${preset.name}" 添加测试用例`)
}

function importSelectedPresets() {
  if (selectedPresetsForImport.value.length === 0) {
    ElMessage.warning('请至少选择一个预设')
    return
  }

  let count = 0
  for (const presetId of selectedPresetsForImport.value) {
    const preset = backtestPresets.value.find(p => p.id === presetId)
    if (preset) {
      configForm.testCases.push({
        stockCode: preset.stock_code,
        startDate: preset.start_date,
        endDate: preset.end_date,
        label: preset.name
      })
      count++
    }
  }

  // 使用最后一个预设的配置
  if (count > 0) {
    const lastPreset = backtestPresets.value.find(p => p.id === selectedPresetsForImport.value[selectedPresetsForImport.value.length - 1])
    if (lastPreset) {
      configForm.initialBalance = lastPreset.initial_balance
      configForm.seqLength = lastPreset.seq_length
    }
  }

  selectedPresetsForImport.value = []
  showImportPresetsDialog.value = false
  ElMessage.success(`已导入 ${count} 个测试用例`)
}

// localStorage 键名
const CURRENT_SESSION_KEY = 'prompt_tuning_current_session'

function saveCurrentSessionId(sessionId) {
  try {
    localStorage.setItem(CURRENT_SESSION_KEY, sessionId)
  } catch (e) {
    console.error('Failed to save current session ID:', e)
  }
}

function getSavedSessionId() {
  try {
    return localStorage.getItem(CURRENT_SESSION_KEY)
  } catch (e) {
    console.error('Failed to get saved session ID:', e)
    return null
  }
}

function clearSavedSessionId() {
  try {
    localStorage.removeItem(CURRENT_SESSION_KEY)
  } catch (e) {
    console.error('Failed to clear saved session ID:', e)
  }
}

async function loadSessions() {
  isLoadingSessions.value = true
  try {
    const res = await tuningApi.listSessions()
    const data = res.data || res
    sessions.value = data.sessions || []

    // 优先加载之前保存的会话（支持刷新恢复）
    const savedSessionId = getSavedSessionId()
    if (savedSessionId) {
      const savedSession = sessions.value.find(s => s.session_id === savedSessionId)
      if (savedSession && (savedSession.status === 'running' || savedSession.status === 'pending')) {
        console.log('[Session] Restoring saved session:', savedSessionId)
        // 显示恢复状态
        isRestoringSession.value = true
        // 预初始化 session 以立即显示进度面板
        currentSession.value = {
          session_id: savedSessionId,
          status: 'running',
          current_round: 0,
          progress_detail: '正在恢复会话...',
          overall_progress_percent: 0,
          rounds: []
        }
        isRunning.value = true
        // 加载完整会话数据
        loadSession(savedSessionId)
        isLoadingSessions.value = false
        return
      } else if (savedSession && savedSession.status !== 'running' && savedSession.status !== 'pending') {
        // 会话已完成，清除保存的 ID
        console.log('[Session] Saved session completed, clearing:', savedSessionId)
        clearSavedSessionId()
      }
    }

    // 如果没有保存的会话或会话已完成，查找正在运行的会话
    const running = sessions.value.find(s => s.status === 'running')
    if (running) {
      loadSession(running.session_id)
    } else {
      // 如果没有正在运行的会话，清除保存的会话ID
      clearSavedSessionId()
    }
  } catch (e) {
    console.error('Failed to load sessions:', e)
  } finally {
    isLoadingSessions.value = false
  }

  // 检测zombie会话
  checkZombieSessions()
}

async function checkZombieSessions() {
  const zombies = sessions.value.filter(s => s.status === 'running' && s.error_message)
  if (zombies.length > 0) {
    hasZombieSessions.value = true
    zombieSessionMessage.value = `检测到 ${zombies.length} 个中断的会话，请刷新页面后重新开始`
    console.warn('[Zombie] Detected zombie sessions:', zombies.map(s => s.session_id))
  } else {
    hasZombieSessions.value = false
    zombieSessionMessage.value = ''
  }
}

async function recoverZombieSessions() {
  isRecoveringSessions.value = true
  try {
    const res = await tuningApi.recoverSessions()
    const data = res.data || res
    ElMessage.success(data.message || `已恢复 ${data.recovered_count} 个中断的会话`)
    await loadSessions()
  } catch (e) {
    console.error('Failed to recover sessions:', e)
    ElMessage.error('恢复会话失败')
  } finally {
    isRecoveringSessions.value = false
  }
}

async function loadSession(sessionId) {
  if (!sessionId) {
    console.error('loadSession: sessionId is undefined')
    return
  }
  try {
    const res = await tuningApi.getSession(sessionId)
    const data = res.data || res
    currentSession.value = data

    // Debug: Log backtest results status
    if (data.rounds) {
      data.rounds.forEach((round, idx) => {
        if (round.backtest_results) {
          // Check each backtest result status
        }
      })
    }

    // 检测所有轮次是否实际已完成（修复中断会话状态显示问题）
    if (currentSession.value.rounds && currentSession.value.rounds.length > 0) {
      // Fix stale "judging" status for rounds that have backtest results
      currentSession.value.rounds.forEach(round => {
        if (
          currentSession.value.status !== 'running' &&
          round.status === 'judging' &&
          round.backtest_results?.length > 0
        ) {
          round.status = 'completed'
        }

        // 【修复】如果会话已停止但回测状态仍是中间状态，保持中间状态显示
        // 不要将 running/running_backtests/pending/judging 状态的回测误判为 failed
        if (currentSession.value.status !== 'running' && round.backtest_results) {
          round.backtest_results.forEach(result => {
            // 保持所有中间状态不变，让用户知道这个回测正在进行中
            const intermediateStatuses = ['running', 'running_backtests', 'pending', 'judging']
            if (intermediateStatuses.includes(result.status)) {
              // 保持中间状态，不修改
              console.log(`[loadSession] Keeping ${result.status} status for backtest: ${result.test_case?.stock_code}`)
            }
          })
        }
      })
      const allRoundsCompleted = currentSession.value.rounds.every(round => {
        if (!round.backtest_results || round.backtest_results.length === 0) return false
        // 只有当所有回测都是终态（completed 或 failed）时，才认为轮次完成
        return round.backtest_results.every(r => r.status === 'completed' || r.status === 'failed')
      })
      // 只有所有轮次都完成，且会话状态不是 running 时，才标记为 completed
      if (allRoundsCompleted && currentSession.value.status !== 'running') {
        currentSession.value.status = 'completed'
      }
    }

    isRunning.value = data.status === 'running'
    // 清除恢复状态
    isRestoringSession.value = false

    // 保存当前会话 ID 用于页面刷新后恢复
    saveCurrentSessionId(sessionId)

    // 连接 WebSocket
    connectWebSocket(sessionId)
    // 更新评分趋势图
    nextTick(() => updateScoreChart())
  } catch (e) {
    console.error('Failed to load session:', e)
    ElMessage.error('加载会话失败')
    isRestoringSession.value = false
    // 如果加载失败，清除保存的会话 ID
    clearSavedSessionId()
  }
}

function connectWebSocket(sessionId) {
  if (!sessionId) {
    console.error('connectWebSocket: sessionId is undefined')
    return
  }
  if (currentWs.value) {
    currentWs.value.close()
  }
  currentWs.value = createTuningSSE(sessionId, {
    onBacktestStart: (data) => {
      console.log('[WS] onBacktestStart received:', data)

      // Update currentSession.rounds to show backtest is running
      if (!currentSession.value) {
        console.warn('[WS] currentSession is null on backtest_start')
        return
      }

      if (data.round !== undefined) {
        // Ensure rounds array exists
        if (!currentSession.value.rounds) {
          currentSession.value.rounds = []
        }

        // Ensure current round exists
        const roundIdx = data.round
        while (currentSession.value.rounds.length <= roundIdx) {
          currentSession.value.rounds.push({})
        }

        const roundEntry = currentSession.value.rounds[roundIdx]
        if (!roundEntry.round_number) {
          roundEntry.round_number = roundIdx
        }
        if (!roundEntry.backtest_results) {
          roundEntry.backtest_results = []
        }

        // Add/update backtest result with running status
        if (data.case_index !== undefined) {
          while (roundEntry.backtest_results.length <= data.case_index) {
            roundEntry.backtest_results.push({
              status: 'pending',
              test_case: {}
            })
          }

          const result = roundEntry.backtest_results[data.case_index]
          result.status = data.status || 'running'
          if (data.stock_code && !result.test_case) {
            result.test_case = { stock_code: data.stock_code }
          } else if (data.stock_code && result.test_case) {
            result.test_case.stock_code = data.stock_code
          }
        }
      }
    },
    onBacktestComplete: (data) => {
      console.log('[WS] onBacktestComplete received:', data)

      // Update currentSession.rounds with individual backtest result
      if (!currentSession.value) {
        console.warn('[WS] currentSession is null on backtest_complete')
        return
      }

      if (data.round !== undefined) {
        // Ensure rounds array exists
        if (!currentSession.value.rounds) {
          currentSession.value.rounds = []
        }

        // Ensure current round exists
        const roundIdx = data.round
        while (currentSession.value.rounds.length <= roundIdx) {
          currentSession.value.rounds.push({})
        }

        const roundEntry = currentSession.value.rounds[roundIdx]
        if (!roundEntry.round_number) {
          roundEntry.round_number = roundIdx
        }
        if (!roundEntry.backtest_results) {
          roundEntry.backtest_results = []
        }

        // Update individual backtest result
        if (data.case_index !== undefined) {
          while (roundEntry.backtest_results.length <= data.case_index) {
            roundEntry.backtest_results.push({
              status: 'pending'
            })
          }

          const result = roundEntry.backtest_results[data.case_index]
          // Update status from backend (running/completed/failed)
          if (data.status) {
            result.status = data.status
          }
          if (data.metrics) {
            result.metrics = data.metrics
            result.total_return = data.metrics.total_return
            result.buy_and_hold_return = data.metrics.buy_and_hold_return
            result.excess_return = data.metrics.total_return - data.metrics.buy_and_hold_return
            result.max_drawdown = data.metrics.max_drawdown
            result.composite_score = data.metrics.composite_score
          }
          if (data.error) {
            result.error = data.error
          }
        }

        // Update round status if all backtests are completed
        if (data.total_cases !== undefined && roundEntry.backtest_results.length >= data.total_cases) {
          const allCompleted = roundEntry.backtest_results.slice(0, data.total_cases).every(r => r.status === 'completed' || r.status === 'failed')
          if (allCompleted) {
            roundEntry.status = 'completed'
          }
        }
      }
    },
    onProgress: (data) => {
      console.log('[WS] onProgress received:', JSON.stringify(data).substring(0, 200))
      console.log('[WS] Expected sessionId:', sessionId, 'Received session_id:', data.session_id)

      // 更新心跳状态
      heartbeatStatus.isConnected = true
      heartbeatStatus.isStale = false
      heartbeatStatus.lastMessageTime = Date.now()

      if (!currentSession.value) {
        console.warn('[WS] currentSession is null, initializing...')
        currentSession.value = {
          session_id: data.session_id || sessionId,
          status: 'running',
          current_round: data.round ?? data.current_round ?? 0,
          progress_detail: data.progress_detail || '',
          overall_progress_percent: data.overall_progress_percent || 0,
          rounds: []
        }
      }

      // 更新 session 状态 - 使用严格的 session_id 检查
      // 只有当 data.session_id 存在且匹配，或者明确属于当前会话时才更新
      const sessionIdMatch = data.session_id && String(data.session_id) === String(sessionId)
      console.log('[WS] sessionIdMatch:', sessionIdMatch, 'data.session_id:', data.session_id, 'sessionId:', sessionId)
      if (sessionIdMatch) {
        currentSession.value.progress_detail = data.progress_detail ?? data.detail ?? currentSession.value.progress_detail
        currentSession.value.overall_progress_percent = data.overall_progress_percent ?? data.percent ?? currentSession.value.overall_progress_percent
        currentSession.value.current_round = data.round ?? data.current_round ?? currentSession.value.current_round
        currentSession.value.status = data.status === 'completed' || data.status === 'failed' ? data.status : 'running'
        // 确保 rounds 数组存在
        if (!currentSession.value.rounds) {
          currentSession.value.rounds = []
        }
        // 确保当前轮次存在
        const roundIdx = data.round ?? currentSession.value.current_round
        while (currentSession.value.rounds.length <= roundIdx) {
          currentSession.value.rounds.push({})
        }
      // 更新详细进度信息（用于显示轮次/用例详情）
        // 注意：后端发送 progress_detail，前端之前用 data.detail 读取，导致永远为 undefined
        const progressDetail = data.detail ?? data.progress_detail ?? currentProgress.value.detail
        currentProgress.value = {
          round: data.round ?? currentProgress.value.round,
          totalRounds: data.total_rounds ?? currentSession.value?.config?.max_rounds ?? currentProgress.value.totalRounds,
          caseIndex: data.case_index ?? currentProgress.value.caseIndex,
          totalCases: data.total_cases ?? currentProgress.value.totalCases,
          detail: progressDetail,
          percent: data.percent ?? data.overall_progress_percent ?? currentProgress.value.percent
        }
        console.log('[WS] Updated currentProgress:', currentProgress.value)
      }
    },
    onRoundComplete: (data) => {
      console.log('[WS] onRoundComplete received:', data.type, data)
      if (!currentSession.value) {
        console.warn('[WS] currentSession is null on round_complete')
        return
      }

      const idx = data.round

      // 确保 rounds 数组存在
      if (!currentSession.value.rounds) {
        currentSession.value.rounds = []
      }
      // 确保当前轮次存在
      while (currentSession.value.rounds.length <= idx) {
        currentSession.value.rounds.push({})
      }

      if (currentSession.value.rounds[idx]) {
        Object.assign(currentSession.value.rounds[idx], data)
        // Ensure round status is set to completed on round_complete
        currentSession.value.rounds[idx].status = 'completed'
      }

      // 更新最佳分数
      const newScore = data.avg_score || data.avg_composite_score || 0
      if (newScore > currentSession.value.best_score) {
        currentSession.value.best_score = newScore
        currentSession.value.best_round = idx
      }

      // 更新回测结果表格数据
      if (data.backtest_results?.length > 0) {
        data.backtest_results.forEach((result) => {
          const existingIdx = roundResults.value.findIndex(
            r => r.round === idx && r.stock_code === result.test_case?.stock_code
          )
          if (existingIdx >= 0) {
            roundResults.value[existingIdx] = {
              ...roundResults.value[existingIdx],
              ...result,
              round: idx
            }
          } else {
            roundResults.value.push({
              round: idx,
              ...result
            })
          }
        })
      }

      // round_complete 仅表示某一轮完成，不修改 session 总体状态
      // session 总体状态由 onComplete 回调处理

      updateScoreChart()
    },
    onRoundDetail: (data) => {
      console.log('[WS] onRoundDetail received:', data)
      const idx = data.round

      // 快速测试轮次详情
      if (sessionId === quickTestSessionId.value) {
        while (quickTestResults.value.length <= idx) {
          quickTestResults.value.push({})
        }
        Object.assign(quickTestResults.value[idx], data)
        updateQuickTestBestRound()
        // 自动展开最新轮次，而非累积展开所有轮次
        if (!activeQuickTestRounds.value.includes(idx)) {
          activeQuickTestRounds.value = [idx]  // 只展开最新轮
        }
      }

      // 正常调优会话轮次详情 - 更新 currentSession
      if (currentSession.value?.rounds && currentSession.value.rounds[idx]) {
        Object.assign(currentSession.value.rounds[idx], data)
      }
    },
    onJudging: (data) => {
      // Judge 正在分析 - 更新轮次状态为 judging
      if (currentSession.value && data.round !== undefined) {
        if (!currentSession.value.rounds) {
          currentSession.value.rounds = []
        }
        while (currentSession.value.rounds.length <= data.round) {
          currentSession.value.rounds.push({})
        }
        currentSession.value.rounds[data.round].status = 'judging'
        currentSession.value.rounds[data.round].judging_phase = data.phase || 'final'
      }
    },
    onJudgingCaseStart: (data) => {
      if (!currentSession.value || data.round === undefined) return
      if (!currentSession.value.rounds) {
        currentSession.value.rounds = []
      }
      while (currentSession.value.rounds.length <= data.round) {
        currentSession.value.rounds.push({})
      }
      const roundEntry = currentSession.value.rounds[data.round]
      roundEntry.status = 'judging'
      roundEntry.judging_phase = 'case'
      if (!Array.isArray(roundEntry.judge_case_analyses)) {
        roundEntry.judge_case_analyses = []
      }
      if (data.case_index !== undefined) {
        const idx = roundEntry.judge_case_analyses.findIndex(
          c => c.case_index === data.case_index
        )
        const base = {
          case_index: data.case_index,
          stock_code: data.stock_code || '',
          case_label: data.label || '',
          status: 'running',
          analysis: '',
          case_summary: {},
          judge_tool_calls: []
        }
        if (idx >= 0) {
          roundEntry.judge_case_analyses[idx] = { ...base, ...roundEntry.judge_case_analyses[idx] }
        } else {
          roundEntry.judge_case_analyses.push(base)
        }
      }
    },
    onJudgingCaseResult: (data) => {
      if (!currentSession.value || data.round === undefined) return
      if (!currentSession.value.rounds) {
        currentSession.value.rounds = []
      }
      while (currentSession.value.rounds.length <= data.round) {
        currentSession.value.rounds.push({})
      }
      const roundEntry = currentSession.value.rounds[data.round]
      if (!Array.isArray(roundEntry.judge_case_analyses)) {
        roundEntry.judge_case_analyses = []
      }
      const idx = roundEntry.judge_case_analyses.findIndex(
        c => c.case_index === data.case_index
      )
      const patch = {
        case_index: data.case_index,
        stock_code: data.stock_code || '',
        case_label: data.label || '',
        status: data.status || (data.has_error ? 'failed' : 'completed'),
        analysis: data.analysis || '',
        case_summary: data.case_summary || {},
        error: data.error || null
      }
      if (idx >= 0) {
        roundEntry.judge_case_analyses[idx] = {
          ...roundEntry.judge_case_analyses[idx],
          ...patch
        }
      } else {
        roundEntry.judge_case_analyses.push(patch)
      }
    },
    onJudgingFinal: (data) => {
      if (!currentSession.value || data.round === undefined) return
      if (!currentSession.value.rounds) {
        currentSession.value.rounds = []
      }
      while (currentSession.value.rounds.length <= data.round) {
        currentSession.value.rounds.push({})
      }
      currentSession.value.rounds[data.round].status = 'judging'
      currentSession.value.rounds[data.round].judging_phase = 'final'
    },
    onJudgeResult: (data) => {
      // 存储 Judge 评价结果
      judgeResults.value.push({
        round: data.round,
        analysis: data.analysis,
        timestamp: new Date().toISOString()
      })
      // 同时更新 currentSession - 恢复状态为 completed
      if (currentSession.value?.rounds[data.round]) {
        const roundEntry = currentSession.value.rounds[data.round]
        roundEntry.judge_analysis = data.analysis
        roundEntry.judge_suggested_prompt = data.new_prompt || roundEntry.judge_suggested_prompt || ''
        roundEntry.judge_new_prompt_length = data.new_prompt_length || roundEntry.judge_new_prompt_length || 0
        roundEntry.status = 'completed'
        roundEntry.judging_phase = null
        roundEntry.judge_debug_summary = data.judge_debug_summary || roundEntry.judge_debug_summary || null
        if (!Array.isArray(roundEntry.judge_tool_timeline)) {
          roundEntry.judge_tool_timeline = []
        }
        roundEntry.judge_tool_timeline.push({
          type: 'judge_result',
          phase: data.phase || 'final',
          analysis: data.analysis,
          decision_summary: data.judge_debug_summary || null,
          timestamp: new Date().toISOString()
        })
      }
      // 对于快速测试结果，也更新对应轮次
      if (sessionId === quickTestSessionId.value && quickTestResults.value[data.round]) {
        quickTestResults.value[data.round].judge_analysis = data.analysis
        quickTestResults.value[data.round].judge_suggested_prompt = data.new_prompt || quickTestResults.value[data.round].judge_suggested_prompt || ''
      }
    },
    onJudgeToolIntent: (data) => {
      console.log('[WS] onJudgeToolIntent received:', data)
      if (!currentSession.value || data.round === undefined) {
        return
      }
      if (!currentSession.value.rounds) {
        currentSession.value.rounds = []
      }
      while (currentSession.value.rounds.length <= data.round) {
        currentSession.value.rounds.push({})
      }
      const roundEntry = currentSession.value.rounds[data.round]
      if (!Array.isArray(roundEntry.judge_tool_timeline)) {
        roundEntry.judge_tool_timeline = []
      }
      roundEntry.judge_tool_timeline.push({
        type: 'intent',
        phase: data.phase || 'final',
        case_index: data.case_index,
        stock_code: data.stock_code,
        iteration: data.iteration,
        assistant_pre_tool_text: data.assistant_pre_tool_text || '',
        planned_tools: data.planned_tools || [],
        timestamp: data.timestamp || new Date().toISOString()
      })
    },
    onJudgeToolCall: (data) => {
      // 记录 Judge 工具调用
      console.log('[WS] onJudgeToolCall received:', data)
      if (!currentSession.value || data.round === undefined) {
        return
      }
      if (!currentSession.value.rounds) {
        currentSession.value.rounds = []
      }
      while (currentSession.value.rounds.length <= data.round) {
        currentSession.value.rounds.push({})
      }
      const roundEntry = currentSession.value.rounds[data.round]
      const toolRecord = {
        tool: data.tool,
        arguments: data.arguments,
        result_summary: data.result_summary,
        has_error: data.has_error,
        error: data.error,
        timestamp: data.timestamp || new Date().toISOString(),
        phase: data.phase || 'final',
        iteration: data.iteration,
        tool_call_id: data.tool_call_id,
        latency_ms: data.latency_ms,
        result_size_bytes: data.result_size_bytes,
        candidate_steps: data.candidate_steps || [],
        called_get_step_details: data.called_get_step_details === true,
        assistant_pre_tool_text: data.assistant_pre_tool_text || ''
      }
      if (!Array.isArray(roundEntry.judge_tool_timeline)) {
        roundEntry.judge_tool_timeline = []
      }
      roundEntry.judge_tool_timeline.push({
        type: 'tool_call',
        phase: data.phase || 'final',
        case_index: data.case_index,
        stock_code: data.stock_code,
        tool: data.tool,
        arguments: data.arguments,
        result_summary: data.result_summary,
        has_error: data.has_error,
        error: data.error,
        iteration: data.iteration,
        tool_call_id: data.tool_call_id,
        latency_ms: data.latency_ms,
        result_size_bytes: data.result_size_bytes,
        candidate_steps: data.candidate_steps || [],
        called_get_step_details: data.called_get_step_details === true,
        timestamp: data.timestamp || new Date().toISOString()
      })
      if (data.phase === 'case' && data.case_index !== undefined) {
        if (!Array.isArray(roundEntry.judge_case_analyses)) {
          roundEntry.judge_case_analyses = []
        }
        const caseIdx = roundEntry.judge_case_analyses.findIndex(
          c => c.case_index === data.case_index
        )
        if (caseIdx >= 0) {
          if (!Array.isArray(roundEntry.judge_case_analyses[caseIdx].judge_tool_calls)) {
            roundEntry.judge_case_analyses[caseIdx].judge_tool_calls = []
          }
          roundEntry.judge_case_analyses[caseIdx].judge_tool_calls.push(toolRecord)
        }
        return
      }
      if (!Array.isArray(roundEntry.judge_tool_calls)) {
        roundEntry.judge_tool_calls = []
      }
      roundEntry.judge_tool_calls.push(toolRecord)
    },
    onJudgeToolCallsComplete: (data) => {
      // Judge 工具调用完成
      console.log('[WS] onJudgeToolCallsComplete received:', data)
      // 更新当前轮次的工具调用信息
      if (currentSession.value && data.round !== undefined) {
        if (!currentSession.value.rounds) {
          currentSession.value.rounds = []
        }
        while (currentSession.value.rounds.length <= data.round) {
          currentSession.value.rounds.push({})
        }
        const roundEntry = currentSession.value.rounds[data.round]
        if (data.phase === 'case' && data.case_index !== undefined) {
          if (!Array.isArray(roundEntry.judge_case_analyses)) {
            roundEntry.judge_case_analyses = []
          }
          const caseIdx = roundEntry.judge_case_analyses.findIndex(
            c => c.case_index === data.case_index
          )
          if (caseIdx >= 0) {
            roundEntry.judge_case_analyses[caseIdx].judge_tool_calls = data.tool_calls || []
            roundEntry.judge_case_analyses[caseIdx].judge_tool_calls_count = data.total_calls
            roundEntry.judge_case_analyses[caseIdx].judge_tool_calls_summary = data.summary || null
          }
          if (!Array.isArray(roundEntry.judge_tool_timeline)) {
            roundEntry.judge_tool_timeline = []
          }
          roundEntry.judge_tool_timeline.push({
            type: 'tool_calls_complete',
            phase: data.phase || 'case',
            case_index: data.case_index,
            stock_code: data.stock_code,
            total_calls: data.total_calls,
            summary: data.summary || null,
            decision_summary: data.decision_summary || null,
            timestamp: new Date().toISOString()
          })
          return
        }
        roundEntry.judge_tool_calls = data.tool_calls || []
        roundEntry.judge_tool_calls_count = data.total_calls
        roundEntry.judge_tool_calls_summary = data.summary || null
        roundEntry.judge_debug_summary = data.decision_summary || roundEntry.judge_debug_summary || null
        if (!Array.isArray(roundEntry.judge_tool_timeline)) {
          roundEntry.judge_tool_timeline = []
        }
        roundEntry.judge_tool_timeline.push({
          type: 'tool_calls_complete',
          phase: data.phase || 'final',
          total_calls: data.total_calls,
          summary: data.summary || null,
          decision_summary: data.decision_summary || null,
          timestamp: new Date().toISOString()
        })
      }
    },
    onComplete: (data) => {
      currentSession.value.status = 'completed'
      currentSession.value.best_score = data.best_score
      currentSession.value.best_round = data.best_round
      currentSession.value.best_prompt = data.best_prompt
      currentSession.value.overall_progress_percent = 100
      isRunning.value = false
      heartbeatStatus.isConnected = false
      updateScoreChart()

      // 完成后清除保存的会话 ID
      clearSavedSessionId()

      // 如果是快速测试，完成后也清除快速测试状态
      if (sessionId === quickTestSessionId.value) {
        clearQuickTestSession()
      }

      loadSessions()
      ElMessage.success('调优完成！')
    },
    onCancelled: (data) => {
      console.log('[WS] onCancelled received:', data)
      currentSession.value.status = 'cancelled'
      currentSession.value.is_running = false
      isRunning.value = false
      heartbeatStatus.isConnected = false

      // 清除保存的会话 ID
      clearSavedSessionId()

      // 如果是快速测试，取消后也清除快速测试状态
      if (sessionId === quickTestSessionId.value) {
        clearQuickTestSession()
      }

      loadSessions()
      ElMessage.warning('调优已停止')
    },
    onError: (data) => {
      console.error('[WS] Error:', data)
      wsConnectionError.value = data?.message || data?.error || 'WebSocket 连接失败，请检查网络连接'
      heartbeatStatus.isConnected = false
      isWsConnecting.value = false
    },
    onClose: (event) => {
      heartbeatStatus.isConnected = false
      isWsConnecting.value = false
      // 如果不是正常关闭（1000）且会话还在运行，显示错误提示
      if (event.code !== 1000 && isRunning.value && !wsConnectionError.value) {
        wsConnectionError.value = 'WebSocket 连接已断开，请点击重试或刷新页面'
      }
    },
    onConnecting: () => {
      isWsConnecting.value = true
      wsConnectionError.value = null
      console.log('[WS] Connecting...')
    },
    onReconnecting: (attempt, maxAttempts) => {
      isWsConnecting.value = true
      heartbeatStatus.reconnectAttempts = attempt
      heartbeatStatus.isConnected = false
      console.log(`[WS] Reconnecting ${attempt}/${maxAttempts}`)
    },
    onMaxReconnectAttemptsReached: (maxAttempts) => {
      isWsConnecting.value = false
      wsConnectionError.value = `连接失败，已尝试重连 ${maxAttempts} 次。请检查网络后点击重试按钮手动重连。`
      heartbeatStatus.isConnected = false
      ElMessage.error('WebSocket 连接失败，请点击重试按钮重新连接')
    },
    onStale: (timeSinceLastMessage) => {
      heartbeatStatus.isStale = true
      heartbeatStatus.lastStaleTime = Date.now()
      console.log(`[WS] Connection may be stale: ${timeSinceLastMessage}ms without message`)
      // 显示警告但不自动重连，让用户知道连接可能有问题
      ElMessage.warning(`连接可能已断开 (${Math.floor(timeSinceLastMessage / 1000)}秒无活动)`)
    },
    onOpen: () => {
      heartbeatStatus.isConnected = true
      heartbeatStatus.isStale = false
      heartbeatStatus.lastMessageTime = Date.now()
      heartbeatStatus.reconnectAttempts = 0
      // 连接成功时清除错误状态
      wsConnectionError.value = null
      isWsConnecting.value = false
      isRestoringSession.value = false
    },
    onMessage: (data) => {
      // 任何消息都更新心跳状态
      heartbeatStatus.isConnected = true
      heartbeatStatus.isStale = false
      heartbeatStatus.lastMessageTime = Date.now()
    }
  })
}

// 重试 WebSocket 连接
async function retryWebSocketConnection() {
  if (!currentSession.value?.session_id) {
    ElMessage.warning('没有活动的会话，无法重试连接')
    return
  }

  isRetryingWs.value = true
  wsConnectionError.value = null

  try {
    // 断开现有连接
    if (currentWs.value) {
      currentWs.value.close()
      currentWs.value = null
    }

    // 重新连接
    await new Promise(resolve => setTimeout(resolve, 500)) // 短暂延迟
    connectWebSocket(currentSession.value.session_id)
    ElMessage.success('正在重新连接...')
  } catch (e) {
    console.error('[WS] Retry failed:', e)
    wsConnectionError.value = '重试连接失败：' + (e.message || '未知错误')
  } finally {
    isRetryingWs.value = false
  }
}

// 快速测试函数
async function startQuickTest() {
  if (!quickTest.backtest_profile_id || !quickTest.judge_profile_id) {
    ElMessage.warning('请选择回测Profile和Judge Profile')
    return
  }

  isStartingQuickTest.value = true
  try {
    const res = await tuningApi.startQuickTest(quickTest.backtest_profile_id, quickTest.judge_profile_id)
    // tuningApi 使用自己的 axios 实例，返回的是响应对象，需要取 data
    const data = res.data || res
    console.log('[QuickTest] 启动响应:', data)

    if (!data.session_id) {
      ElMessage.error('服务器返回的会话ID无效: ' + JSON.stringify(data))
      return
    }
    quickTestSessionId.value = data.session_id

    // 保存当前会话 ID 用于页面刷新后恢复
    saveCurrentSessionId(data.session_id)

    // 初始化当前会话用于显示进度面板
    currentSession.value = {
      session_id: data.session_id,
      status: 'pending',
      current_round: 0,
      progress_detail: '准备启动快速测试...',
      overall_progress_percent: 0,
      rounds: []
    }

    quickTestResults.value = []
    activeQuickTestRounds.value = []
    quickTestBestRound.value = null
    ElMessage.success('快速测试已启动')

    // 连接 WebSocket 接收详细结果
    connectWebSocket(data.session_id)
  } catch (e) {
    console.error('[QuickTest] 启动失败:', e)

    // 处理 409 冲突响应 - 已有会话在运行
    if (e.response?.status === 409) {
      const runningSessionId = e.response.data?.running_session_id || e.response.data?.data?.running_session_id
      if (runningSessionId) {
        ElMessageBox.confirm(
          `已有调优会话正在运行 (ID: ${runningSessionId})。是否取消该会话并启动新的测试？`,
          '会话冲突',
          {
            confirmButtonText: '取消当前会话并重启',
            cancelButtonText: '保持现状',
            type: 'warning'
          }
        ).then(async () => {
          // 用户选择取消并重启
          ElMessage.info('正在取消当前会话...')
          try {
            const stopResponse = await tuningApi.stop(runningSessionId)
            const stopData = stopResponse?.data || stopResponse
            if (stopData?.status === 'cancelled' || stopData?.status === 'not_running') {
              ElMessage.success('当前会话已停止，正在启动新的测试...')
            } else {
              ElMessage.info('当前会话停止中，稍后将尝试重新启动...')
              await new Promise(r => setTimeout(r, 1000))
            }
            // 重新调用自己
            await startQuickTest()
          } catch (stopError) {
            console.error('取消会话失败:', stopError)
            ElMessage.error('取消会话失败: ' + (stopError.message || '未知错误'))
          }
        }).catch(() => {
          // 用户选择保持现状
          ElMessage.info('保持当前会话运行')
          // 尝试加载运行中的会话
          loadSession(runningSessionId)
        })
        return
      }
    }

    ElMessage.error(e.response?.data?.message || e.response?.data?.error || e.message || '启动快速测试失败')
  } finally {
    isStartingQuickTest.value = false
  }
}

function updateQuickTestBestRound() {
  let bestIdx = null
  let bestScore = -Infinity
  quickTestResults.value.forEach((r, idx) => {
    if (r.avg_composite_score && r.avg_composite_score > bestScore) {
      bestScore = r.avg_composite_score
      bestIdx = idx
    }
  })
  quickTestBestRound.value = bestIdx
}

// 清除快速测试会话状态
function clearQuickTestSession() {
  quickTestSessionId.value = null
  quickTestResults.value = []
  activeQuickTestRounds.value = []
  quickTestBestRound.value = null
  clearSavedSessionId()
}

async function startTuning() {
  try {
    await formRef.value.validate()
  } catch (e) {
    return
  }

  isStarting.value = true
  // 清除之前的状态
  isRestoringSession.value = false
  wsConnectionError.value = null

  try {
    const config = {
      test_cases: configForm.testCases.map(tc => ({
        stock_code: tc.stockCode,
        start_date: tc.startDate,
        end_date: tc.endDate,
        label: tc.label
      })),
      backtest_profile_id: configForm.profileId,
      initial_system_prompt: configForm.initialPrompt || undefined,
      max_rounds: configForm.maxRounds,
      seq_length: configForm.seqLength,
      initial_balance: configForm.initialBalance,
      rollback_threshold: configForm.rollbackThreshold,
      scoring_weights: {
        w_excess_return: normalizedWeights.value.w1,
        w_absolute_return: normalizedWeights.value.w2,
        w_max_drawdown: normalizedWeights.value.w3
      },
      judge_config: configForm.judgeSource === 'profile' ? {
        profile_id: configForm.judgeProfileId
      } : {
        api_base_url: configForm.judgeApiBaseUrl,
        api_key: configForm.judgeApiKey,
        model: configForm.judgeModel,
        temperature: configForm.judgeTemperature,
        max_tokens: configForm.judgeMaxTokens
      }
    }

    const res = await tuningApi.start(config)
    const data = res.data || res
    ElMessage.success('调优任务已启动')

    // 立即设置运行状态，不等待 loadSession 返回
    // 因为后台任务刚启动时 session status 可能还是 "pending"
    isRunning.value = true

    // 预初始化 currentSession，确保 UI 立即显示进度面板
    currentSession.value = {
      session_id: data.session_id,
      status: 'running',
      current_round: 0,
      progress_detail: '准备启动...',
      overall_progress_percent: 0,
      best_round: -1,
      best_score: null,
      best_prompt: '',
      rounds: [],
      config: data.config || config
    }

    // 先连接 WebSocket，再加载完整 session 数据
    connectWebSocket(data.session_id)
    saveCurrentSessionId(data.session_id)

    // 延迟加载完整 session 数据（此时后台任务应该已经开始）
    setTimeout(async () => {
      try {
        const sessionRes = await tuningApi.getSession(data.session_id)
        const sessionData = sessionRes.data || sessionRes
        // 合并数据，但保留 running 状态
        if (sessionData) {
          const mergedStatus = sessionData.status === 'pending' ? 'running' : sessionData.status
          currentSession.value = {
            ...sessionData,
            status: mergedStatus
          }
          isRunning.value = mergedStatus === 'running'
        }
      } catch (e) {
        console.warn('延迟加载 session 失败，继续使用预设数据:', e)
      }
    }, 1000)
  } catch (e) {
    console.error('Failed to start tuning:', e)
    ElMessage.error(e.response?.data?.message || '启动调优失败')
  } finally {
    isStarting.value = false
  }
}

async function stopTuning() {
  if (!currentSession.value || isStopping.value) return

  // 保存当前状态用于可能的回滚
  const previousStatus = currentSession.value.status
  const previousIsRunning = isRunning.value

  // 进入停止中状态，等待后端确认真正终止
  isStopping.value = true
  if (currentSession.value) {
    currentSession.value.status = 'cancelling'
  }

  try {
    const response = await tuningApi.stop(currentSession.value.session_id)
    const data = response?.data || response

    if (data?.status === 'cancelled') {
      if (currentSession.value) {
        currentSession.value.status = 'cancelled'
        currentSession.value.is_running = false
      }
      isRunning.value = false
      heartbeatStatus.isConnected = false
      clearSavedSessionId()
      ElMessage.success('调优已停止')
      loadSessions()
    } else if (data?.status === 'not_running') {
      isRunning.value = false
      ElMessage.info(data?.message || '会话当前不在运行状态')
      loadSessions()
    } else {
      ElMessage.info('停止请求已发送，正在等待后端终止...')
    }
  } catch (e) {
    console.error('Failed to stop tuning:', e)
    // 回滚状态
    if (currentSession.value) {
      currentSession.value.status = previousStatus
    }
    isRunning.value = previousIsRunning
    ElMessage.error(e.response?.data?.message || '停止失败')
  } finally {
    isStopping.value = false
  }
}

async function deleteSession(sessionId, sessionStatus) {
  try {
    // 验证 sessionId 是否有效
    if (!sessionId || sessionId === 'undefined' || sessionId === 'null') {
      ElMessage.error(`无效的会话ID: "${sessionId}"，无法删除`)
      return
    }

    let forceDelete = false

    if (sessionStatus === 'running') {
      // 对 running 状态的会话，提示可能是僵尸会话
      await ElMessageBox.confirm(
        '该会话状态为"运行中"。如果实际已停止运行（僵尸会话），可以强制删除。确定要强制删除吗？',
        '强制删除确认',
        {
          type: 'warning',
          confirmButtonText: '强制删除',
          cancelButtonText: '取消',
          confirmButtonClass: 'el-button--danger'
        }
      )
      forceDelete = true
    } else {
      await ElMessageBox.confirm('确定要删除这个会话吗？', '确认', { type: 'warning' })
    }

    await tuningApi.delete(sessionId, forceDelete)
    ElMessage.success('删除成功')

    // 如果删除的是当前会话，清除相关状态
    if (currentSession.value?.session_id === sessionId) {
      currentSession.value = null
      isRunning.value = false
      clearSavedSessionId()
      if (currentWs.value) {
        currentWs.value.close()
        currentWs.value = null
      }
    }

    // 如果删除的是快速测试会话，也清除
    if (quickTestSessionId.value === sessionId) {
      quickTestSessionId.value = null
    }

    loadSessions()
  } catch (e) {
    if (e !== 'cancel') {
      console.error('Failed to delete session:', e)
      // 更好的错误提示
      const errorMsg = e.response?.data?.message || e.response?.data?.detail || '删除失败'
      ElMessage.error(errorMsg)
    }
  }
}

// 表格选择变化处理
function handleSessionSelectionChange(selectedRows) {
  selectedSessionIds.value = selectedRows.map(row => row.session_id).filter(id => id && id !== 'undefined' && id !== 'null')
}

// 批量删除会话
async function batchDeleteSessions() {
  if (selectedSessionIds.value.length === 0) {
    ElMessage.warning('请先选择要删除的会话')
    return
  }

  // 检查是否有 running 状态的会话
  const selectedSessions = sessions.value.filter(s => selectedSessionIds.value.includes(s.session_id))
  const runningCount = selectedSessions.filter(s => s.status === 'running' || s.status === 'pending').length

  let forceDelete = false
  let confirmMessage = `确定要删除选中的 ${selectedSessionIds.value.length} 个会话吗？`

  if (runningCount > 0) {
    confirmMessage = `选中的 ${selectedSessionIds.value.length} 个会话中有 ${runningCount} 个状态为"运行中"。\n如果这些会话实际已停止运行（僵尸会话），可以强制删除。\n\n确定要继续吗？`
    await ElMessageBox.confirm(confirmMessage, '批量删除确认', {
      type: 'warning',
      confirmButtonText: '强制删除',
      cancelButtonText: '取消',
      confirmButtonClass: 'el-button--danger'
    })
    forceDelete = true
  } else {
    await ElMessageBox.confirm(confirmMessage, '批量删除确认', { type: 'warning' })
  }

  isBatchDeleting.value = true
  try {
    const result = await tuningApi.batchDelete(selectedSessionIds.value, forceDelete)
    const data = result.data || result

    // 显示结果
    if (data.success_count > 0) {
      ElMessage.success(`成功删除 ${data.success_count} 个会话`)
    }

    if (data.failed_count > 0) {
      const failedDetails = data.results
        .filter(r => !r.success)
        .map(r => `${r.session_id}: ${r.error}`)
        .join('\n')
      ElMessage.warning(`${data.failed_count} 个会话删除失败:\n${failedDetails}`)
    }

    // 清除选中状态
    selectedSessionIds.value = []

    // 如果删除的会话包含当前会话，清除相关状态
    if (currentSession.value && selectedSessionIds.value.includes(currentSession.value.session_id)) {
      currentSession.value = null
      isRunning.value = false
      clearSavedSessionId()
      if (currentWs.value) {
        currentWs.value.close()
        currentWs.value = null
      }
    }

    // 如果删除的会话包含快速测试会话，也清除
    if (quickTestSessionId.value && selectedSessionIds.value.includes(quickTestSessionId.value)) {
      quickTestSessionId.value = null
    }

    // 刷新列表
    loadSessions()
  } catch (e) {
    if (e !== 'cancel') {
      console.error('Failed to batch delete sessions:', e)
      const errorMsg = e.response?.data?.message || e.response?.data?.detail || '批量删除失败'
      ElMessage.error(errorMsg)
    }
  } finally {
    isBatchDeleting.value = false
  }
}

// 一键删除所有失败会话
async function deleteFailedSessions() {
  const failedIds = failedSessionIds.value
  if (failedIds.length === 0) {
    ElMessage.info('没有失败的会话需要删除')
    return
  }

  try {
    await ElMessageBox.confirm(
      `确定要删除所有 ${failedIds.length} 个失败会话吗？此操作不可恢复。`,
      '确认删除',
      {
        confirmButtonText: '确定删除',
        cancelButtonText: '取消',
        type: 'warning',
      }
    )

    isBatchDeleting.value = true

    // 使用批量删除API
    const data = await tuningApi.batchDelete(failedIds, true)

    ElMessage.success(`成功删除 ${data.deleted_count} 个失败会话`)

    // 刷新列表
    loadSessions()
  } catch (e) {
    if (e !== 'cancel') {
      console.error('Delete failed sessions error:', e)
      const errorMsg = e.response?.data?.message || e.response?.data?.detail || '删除失败'
      ElMessage.error(errorMsg)
    }
  } finally {
    isBatchDeleting.value = false
  }
}

function addTestCase() {
  configForm.testCases.push({ stockCode: '', startDate: '', endDate: '', label: '' })
}

function removeTestCase(index) {
  if (configForm.testCases.length > 1) {
    configForm.testCases.splice(index, 1)
  }
}

function roundStatusType(status) {
  const map = {
    pending: 'info',
    running: 'primary',
    running_backtests: 'primary',
    judging: 'warning',
    completed: 'success',
    failed: 'danger'
  }
  return map[status] || 'info'
}

function roundStatusText(status) {
  const map = {
    pending: '等待',
    running: '运行中',
    running_backtests: '回测中',
    judging: '分析中',
    completed: '完成',
    failed: '失败'
  }
  return map[status] || status || '未知'
}

function getStatusType(status) {
  const map = {
    pending: 'info',
    running: 'primary',
    cancelling: 'warning',
    completed: 'success',
    failed: 'danger',
    cancelled: 'warning'
  }
  return map[status] || 'info'
}

function getStatusText(status) {
  const map = {
    pending: '等待中',
    running: '运行中',
    cancelling: '停止中',
    completed: '已完成',
    failed: '失败',
    cancelled: '已取消'
  }
  return map[status] || status
}

function formatDateTime(str) {
  if (!str) return '-'
  return new Date(str).toLocaleString('zh-CN')
}

// 格式化工具名称为中文
function formatToolName(toolName) {
  const toolNames = {
    'get_underperform_dates': '获取跑输日期',
    'get_full_metrics': '获取完整指标',
    'get_key_failure_steps': '获取关键失败步骤',
    'get_step_details': '获取步骤详情',
    'compare_with_best': '对比历史最佳'
  }
  return toolNames[toolName] || toolName
}

// 格式化工具参数
function formatToolArguments(args) {
  if (!args) return '-'
  try {
    const parsed = typeof args === 'string' ? JSON.parse(args) : args
    // 过滤掉 session_id 和 round_num，只显示业务相关参数
    const filtered = { ...parsed }
    delete filtered.session_id
    delete filtered.round_num
    if (Object.keys(filtered).length === 0) return '-'
    return JSON.stringify(filtered)
  } catch {
    return String(args).substring(0, 100)
  }
}

function parseToolArguments(args) {
  if (!args) return null
  try {
    return typeof args === 'string' ? JSON.parse(args) : args
  } catch {
    return null
  }
}

function formatImportantToolArguments(args) {
  const parsed = parseToolArguments(args)
  if (!parsed || typeof parsed !== 'object') return ''
  const importantKeys = [
    'date',
    'target_date',
    'start_date',
    'end_date',
    'step',
    'step_idx',
    'step_index',
    'stock_code',
    'case_index',
    'top_k',
    'limit'
  ]
  const pairs = []
  importantKeys.forEach((key) => {
    const value = parsed[key]
    if (value === undefined || value === null || value === '') return
    pairs.push(`${key}=${value}`)
  })
  return pairs.join(', ')
}

function formatToolResultSummary(callItem) {
  if (!callItem) return '-'
  if (callItem.result_summary) return callItem.result_summary
  if (callItem.error) return `ERROR: ${callItem.error}`
  if (callItem.result === undefined || callItem.result === null) return '-'
  try {
    const text = typeof callItem.result === 'string' ? callItem.result : JSON.stringify(callItem.result)
    return text.length > 240 ? `${text.slice(0, 240)}...` : text
  } catch {
    return String(callItem.result)
  }
}

function resolveStepDetailsReason(round) {
  if (!round) return ''
  return (
    round.judge_debug_summary?.skipped_step_details_reason_code ||
    round.judge_debug?.tool_trace_summary?.skipped_step_details_reason_code ||
    ''
  )
}

function formatStepDetailsReason(reasonCode) {
  const reasonMap = {
    called: '已调用',
    no_tool_call_executed: '未发生函数调用',
    model_chose_summary_only: '模型选择摘要信息',
    no_key_steps_returned: '无可用关键step',
    iteration_budget_pressure: '迭代预算受限',
    tool_error_blocked: '工具报错阻塞',
    unknown: '原因未知'
  }
  return reasonMap[reasonCode] || reasonCode || '-'
}

function timelineType(type) {
  const map = {
    intent: 'warning',
    tool_call: 'primary',
    tool_calls_complete: 'success',
    judge_result: 'info'
  }
  return map[type] || 'info'
}

function formatTimelineType(type) {
  const map = {
    intent: '调用前意图',
    tool_call: '工具调用',
    tool_calls_complete: '调用批次完成',
    judge_result: 'Judge结果'
  }
  return map[type] || type || '-'
}

function formatDecisionSummary(summary) {
  if (!summary) return '-'
  const reason = formatStepDetailsReason(summary.skipped_step_details_reason_code)
  const called = summary.called_get_step_details ? '是' : '否'
  const steps = Array.isArray(summary.candidate_steps) && summary.candidate_steps.length > 0
    ? summary.candidate_steps.join(', ')
    : '-'
  return `step详情调用: ${called} | 原因: ${reason} | 候选step: ${steps}`
}

function formatCaseSummaryLines(lines, fallback = '-') {
  const result = []
  if (Array.isArray(lines)) {
    lines.forEach((item) => {
      const text = String(item ?? '').trim()
      if (text) result.push(text)
    })
  } else if (lines !== undefined && lines !== null) {
    const text = String(lines).trim()
    if (text) result.push(text)
  }
  if (result.length === 0) {
    const fallbackText = String(fallback ?? '-').trim()
    if (fallbackText) result.push(fallbackText)
  }
  return result
}

function splitStateSegments(text) {
  const raw = String(text ?? '')
  if (!raw) return [{ type: 'text', text: '-' }]

  const segments = []
  const regex = /State\s+[A-Z]/g
  let cursor = 0
  let match = regex.exec(raw)
  while (match) {
    if (match.index > cursor) {
      segments.push({ type: 'text', text: raw.slice(cursor, match.index) })
    }
    segments.push({ type: 'state', text: match[0] })
    cursor = regex.lastIndex
    match = regex.exec(raw)
  }
  if (cursor < raw.length) {
    segments.push({ type: 'text', text: raw.slice(cursor) })
  }
  return segments.length > 0 ? segments : [{ type: 'text', text: raw }]
}

function formatCaseConfidence(caseSummary) {
  const value = caseSummary?.confidence
  const num = Number(value)
  if (Number.isFinite(num)) return num.toFixed(2)
  return value ?? '-'
}

function formatHeartbeatTime(timestamp) {
  if (!timestamp) return '-'
  const diff = Date.now() - timestamp
  if (diff < 60000) {
    return `${Math.floor(diff / 1000)}秒前`
  } else if (diff < 3600000) {
    return `${Math.floor(diff / 60000)}分钟前`
  } else {
    return formatDateTime(timestamp)
  }
}

function updateScoreChart() {
  if (!scoreChartRef.value || !currentSession.value?.rounds) return

  if (!scoreChart) {
    scoreChart = echarts.init(scoreChartRef.value)
  }

  const rounds = currentSession.value.rounds

  // Helper to safely get numeric score value
  const getScore = (r) => {
    // Handle both avg_score (WebSocket) and avg_composite_score (API)
    const score = r.avg_composite_score ?? r.avg_score ?? 0
    // Validate: return null for invalid values (NaN, Infinity, -Infinity)
    if (!Number.isFinite(score)) return null
    return score
  }

  const getReturn = (r, field) => {
    const value = r[field] ?? 0
    if (!Number.isFinite(value)) return null
    return value
  }

  // Map rounds to chart data, filtering out invalid entries
  const data = rounds
    .map((r, idx) => ({
      round: idx + 1,
      score: getScore(r),
      excess: getReturn(r, 'avg_excess_return'),
      absolute: getReturn(r, 'avg_absolute_return')
    }))
    .filter(d => d.score !== null) // Only include rounds with valid scores

  const option = {
    title: {
      text: '评分趋势图',
      subtext: '综合评分与收益对比',
      left: 'center',
      top: 5,
      textStyle: {
        color: '#303133',
        fontSize: 16,
        fontWeight: 'bold'
      },
      subtextStyle: {
        color: '#909399',
        fontSize: 12
      }
    },
    grid: {
      top: '28%',
      right: '8%',
      bottom: '12%',
      left: '8%',
      containLabel: true
    },
    tooltip: {
      trigger: 'axis',
      formatter: (params) => {
        const p = params[0]
        const score = p.data.score ?? '-'
        const excess = p.data.excess ?? '-'
        const absolute = p.data.absolute ?? '-'
        return `第 ${p.axisValue}轮<br/>
          评分: <strong>${typeof score === 'number' ? score.toFixed(4) : score}</strong><br/>
          超额收益: ${typeof excess === 'number' ? excess.toFixed(2) + '%' : excess}<br/>
          绝对收益: ${typeof absolute === 'number' ? absolute.toFixed(2) + '%' : absolute}`
      }
    },
    legend: {
      data: ['综合评分', '超额收益%', '绝对收益%'],
      top: 60,
      orient: 'horizontal',
      textStyle: {
        color: '#1a1a1a',
        fontSize: 14,
        fontWeight: 'bold'
      },
      backgroundColor: 'rgba(255, 255, 255, 0.95)',
      borderColor: '#409EFF',
      borderWidth: 1,
      padding: [10, 15],
      itemGap: 25,
      itemWidth: 22,
      itemHeight: 14,
      borderRadius: 4,
      shadowBlur: 3,
      shadowColor: 'rgba(0, 0, 0, 0.2)'
    },
    xAxis: {
      type: 'category',
      data: data.map(d => `第 ${d.round} 轮`)
    },
    yAxis: [
      {
        type: 'value',
        name: '评分',
        position: 'left'
      },
      {
        type: 'value',
        name: '收益%',
        position: 'right',
        axisLabel: { formatter: '{value}%' }
      }
    ],
    series: [
      {
        name: '综合评分',
        type: 'line',
        data: data.map(d => ({ value: [d.round - 1, d.score ?? 0], score: d.score, excess: d.excess, absolute: d.absolute })),
        smooth: true,
        lineStyle: { width: 3 },
        itemStyle: { color: '#409EFF' }
      },
      {
        name: '超额收益%',
        type: 'line',
        yAxisIndex: 1,
        data: data.map(d => ({ value: [d.round - 1, d.excess ?? null], excess: d.excess })),
        smooth: true,
        lineStyle: { width: 2, type: 'dashed' },
        itemStyle: { color: '#67C23A' }
      },
      {
        name: '绝对收益%',
        type: 'line',
        yAxisIndex: 1,
        data: data.map(d => ({ value: [d.round - 1, d.absolute ?? null], absolute: d.absolute })),
        smooth: true,
        lineStyle: { width: 2, type: 'dashed' },
        itemStyle: { color: '#E6A23C' }
      }
    ]
  }

  scoreChart.setOption(option)
}

function copyBestPrompt() {
  if (!bestPromptData.value) return
  navigator.clipboard.writeText(bestPromptData.value.bestPrompt)
  ElMessage.success('已复制到剪贴板')
}

function showApplyDialog() {
  if (!bestPromptData.value) return
  applyForm.profileId = ''
  applyDialogVisible.value = true
}

async function applyBestPromptToProfile() {
  if (!applyForm.profileId) {
    ElMessage.warning('请选择目标 Profile')
    return
  }
  try {
    await tuningApi.applyBestPrompt(currentSession.value.session_id, applyForm.profileId)
    ElMessage.success('已应用到 Profile')
    applyDialogVisible.value = false
    loadProfiles()
  } catch (e) {
    console.error('Failed to apply prompt:', e)
    ElMessage.error('应用失败')
  }
}

// --- 生命周期 ---

onMounted(async () => {
  await loadProfiles()
  await loadSessions()
  loadBacktestPresets()
})

onUnmounted(() => {
  if (currentWs.value) {
    currentWs.value.close()
  }
  if (scoreChart) {
    scoreChart.dispose()
  }
})

// 监听窗口大小变化
window.addEventListener('resize', () => {
  if (scoreChart) {
    scoreChart.resize()
  }
})
</script>

<style scoped lang="scss">
/* ========================================
   Page Load Animations
   ======================================= */
.page-fade-enter-active {
  animation: fadeInUp 0.6s cubic-bezier(0.16, 1, 0.3, 1);
}

@keyframes fadeInUp {
  from {
    opacity: 0;
    transform: translateY(24px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

/* ========================================
   Progress Text Animation
   ======================================= */
@keyframes pulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.5; }
}

@keyframes textFadeIn {
  from {
    opacity: 0;
    transform: translateX(-8px);
  }
  to {
    opacity: 1;
    transform: translateX(0);
  }
}

.progress-text-enter-active {
  animation: textFadeIn 0.3s ease-out;
}

.progress-text-leave-active {
  animation: textFadeIn 0.2s ease-out reverse;
}

.prompt-tuning-page {
  padding: 20px;

  .stats-section { margin-bottom: 24px; }

  .page-header {
    margin-bottom: 20px;
    h1 { margin: 0 0 8px; font-size: 24px; color: #303133; }
    .subtitle { margin: 0; color: #909399; font-size: 14px; }
  }
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;

  .config-actions {
    display: flex;
    align-items: center;
  }
}
.config-panel, .progress-panel, .judge-results-panel, .round-results-panel, .quick-test-results-panel { margin-bottom: 20px; }

.config-panel {
  .test-cases-container { width: 100%; }
  .quick-add-section { padding: 12px; background-color: #f4f4f5; border-radius: 4px; margin-bottom: 12px;
    .quick-add-row { display: flex; gap: 12px; align-items: center; }
  }
  .form-tip { font-size: 12px; color: #909399; margin-top: 4px; }
}

.progress-panel {
  .session-info {
    display: flex;
    align-items: center;
    gap: 10px;

    .session-id-tag {
      font-family: monospace;
      font-size: 11px;
    }

    .restoring-tag {
      animation: pulse 1.5s infinite;
    }
  }

  .ws-error-alert {
    margin-bottom: 16px;

    .ws-error-content {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
    }
  }

  .status-tags { display: flex; align-items: center; gap: 8px;
    .heartbeat-time { font-size: 12px; color: #909399; margin-left: 8px; }
  }
  .overall-progress { margin-bottom: 20px;
    .progress-info { display: flex; justify-content: space-between; margin-bottom: 8px; font-size: 14px; color: #606266; }
    .detail-progress { margin-top: 16px;
      .progress-detail-content { display: flex; align-items: center; font-size: 13px; font-weight: 500; }
      .progress-detail-text {
        margin-top: 8px;
        font-size: 12px;
        color: #606266;
        animation: textFadeIn 0.4s ease-out;
      }
    }
  }
  .round-timeline {
    .round-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;
      .round-title { font-weight: bold; display: flex; align-items: center; gap: 4px; }
    }
    .round-stats { display: flex; gap: 16px; font-size: 13px; color: #606266; margin-bottom: 8px; strong { color: #409EFF; } }
    :deep(.el-timeline-item.active-round) {
      .el-timeline-item__timestamp { color: #409EFF; font-weight: 600; }
      .el-timeline-item__wrapper .el-timeline-item__node {
        background-color: #409EFF; border-color: #409EFF; box-shadow: 0 0 0 4px rgba(64, 158, 255, 0.2);
      }
    }
    :deep(.el-timeline-item.current-running) .el-timeline-item__wrapper .el-timeline-item__node { animation: pulse 2s infinite; }
    .active-round-card { border: 2px solid #409EFF; background-color: #ecf5ff; }
  }
}

@keyframes pulse {
  0% { box-shadow: 0 0 0 0 rgba(64, 158, 255, 0.7); }
  70% { box-shadow: 0 0 0 10px rgba(64, 158, 255, 0); }
  100% { box-shadow: 0 0 0 0 rgba(64, 158, 255, 0); }
}

.judge-results-panel, .quick-test-results-panel {
  .judge-result-title, .quick-test-round-title { display: flex; align-items: center; gap: 8px; }
  .judge-analysis-content {
    .judge-textarea { font-family: 'Monaco', 'Consolas', monospace; font-size: 13px; line-height: 1.6; margin-bottom: 8px; }
    .judge-timestamp { margin-top: 8px; font-size: 12px; color: #909399; text-align: right; }
  }
}

.quick-test-results-panel {
  .quick-test-loading { display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 60px 20px; color: #606266;
    .el-icon { font-size: 48px; margin-bottom: 16px; color: #409EFF; }
  }
}

.results-panel {
  .chart-container { height: 100%; width: 100%; }
  .best-prompt-info { margin-bottom: 10px; .score { font-size: 14px; color: #67C23A; } }
  .best-prompt-text { font-family: 'Monaco', 'Consolas', monospace; font-size: 12px; }
  .best-prompt-actions { display: flex; gap: 8px; }
}

.positive { color: #67C23A; }
.negative { color: #F56C6C; }
.best-row { background-color: #f0f9eb; }
.best-score { color: #67C23A; font-weight: bold; }

.weight-sliders { width: 100%;
  .weight-item { display: flex; align-items: center; gap: 12px; margin-bottom: 8px;
    span:first-child { width: 100px; font-size: 14px; color: #606266; }
    .el-slider { flex: 1; }
    .weight-value { width: 40px; text-align: right; font-weight: bold; color: #409EFF; }
  }
  .weight-summary { margin-top: 12px; padding: 8px 12px; background-color: #f4f4f5; border-radius: 4px; font-size: 12px; color: #606266; }
}

.import-presets-content { max-height: 400px; overflow-y: auto;
  .preset-checkbox-item { padding: 8px 0; border-bottom: 1px solid #334155; &:last-child { border-bottom: none; }
    .preset-item-info { display: flex; flex-direction: column; gap: 4px;
      .preset-name { font-weight: 500; color: #f8fafc; }
      .preset-detail { font-size: 12px; color: #94a3b8; }
    }
  }
  .no-presets-tip { text-align: center; padding: 40px 0; color: #94a3b8; font-size: 14px; }
}

.judge-analysis-section { margin-top: 12px; padding-top: 12px; border-top: 1px dashed #ebeef5;
  .collapse-title { display: flex; align-items: center; gap: 6px; font-weight: 500; color: #409EFF; }
  .judge-analysis-text { font-size: 13px; line-height: 1.6; color: #606266; background-color: #fafafa; padding: 12px; border-radius: 4px; max-height: 200px; overflow-y: auto; }
  .judge-analysis-pending { font-size: 13px; color: #909399; margin-bottom: 10px; }
  .judge-case-analyses-inline {
    margin-top: 10px;
    .case-meta-text {
      font-size: 12px;
      line-height: 1.5;
      color: #8aa0bf;
      white-space: normal;
      word-break: break-word;
    }
    .case-summary-text {
      font-size: 13px;
      line-height: 1.65;
      color: #e7eef9;
      white-space: normal;
      word-break: break-word;
      max-height: none;
      overflow: visible;
    }
    .case-summary-line {
      margin-bottom: 4px;
      &:last-child {
        margin-bottom: 0;
      }
    }
    .state-chip {
      display: inline-block;
      margin: 0 4px 2px 0;
      padding: 0 6px;
      border-radius: 10px;
      font-size: 11px;
      font-weight: 700;
      line-height: 18px;
      color: #0f172a;
      background: #fde047;
      border: 1px solid #facc15;
      vertical-align: baseline;
    }
    .case-tool-call-list {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .case-tool-call-line {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    .case-tool-args {
      font-family: 'Monaco', 'Consolas', monospace;
      font-size: 12px;
      color: #8aa0bf;
      white-space: normal;
      word-break: break-word;
    }
  }
  .judge-tool-calls-inline { margin-top: 10px; }
  .judge-tool-calls-inline-header {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 10px;
    font-size: 13px;
    color: #303133;
  }
  .tool-arguments {
    font-family: 'Monaco', 'Consolas', monospace;
    font-size: 12px;
    color: #606266;
    max-width: 460px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .tool-result-summary {
    font-family: 'Monaco', 'Consolas', monospace;
    font-size: 12px;
    line-height: 1.4;
    color: #606266;
    max-height: 52px;
    overflow: hidden;
  }
  .tool-result-summary.error {
    color: #f56c6c;
  }
}

.prompt-diff-section { margin-top: 12px; padding-top: 12px; border-top: 1px dashed #ebeef5;
  .collapse-title { display: flex; align-items: center; gap: 6px; font-weight: 500; color: #67C23A; }
  .git-diff-view {
    margin-bottom: 12px;
    border: 1px solid #e4e7ed;
    border-radius: 4px;
    overflow: hidden;
    .diff-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 8px 12px;
      background-color: #f5f7fa;
      border-bottom: 1px solid #e4e7ed;
      .diff-title { font-weight: 600; font-size: 13px; }
      .diff-stats {
        display: flex;
        gap: 12px;
        font-size: 12px;
        .stat-item {
          display: flex;
          align-items: center;
          gap: 4px;
          &.added { color: #67c23a; }
          &.removed { color: #f56c6c; }
        }
      }
    }
    .diff-lines {
      max-height: 300px;
      overflow-y: auto;
      background-color: #fafafa;
      font-family: 'Monaco', 'Consolas', monospace;
      font-size: 11px;
      line-height: 1.5;
    }
    .diff-line {
      display: flex;
      padding: 1px 0;
      .line-num {
        width: 32px;
        text-align: right;
        padding: 0 8px;
        color: #909399;
        background-color: #f0f0f0;
        user-select: none;
        flex-shrink: 0;
        &.old { border-right: 1px solid #e4e7ed; }
        &.new { border-right: 1px solid #e4e7ed; }
      }
      .line-prefix {
        width: 20px;
        text-align: center;
        flex-shrink: 0;
        font-weight: bold;
      }
      .line-content {
        flex: 1;
        white-space: pre-wrap;
        word-break: break-all;
        padding-right: 8px;
      }
      &.added {
        background-color: #e6ffec;
        .line-prefix { color: #67c23a; }
        .line-content { background-color: #e6ffec; }
      }
      &.removed {
        background-color: #ffe6e6;
        .line-prefix { color: #f56c6c; }
        .line-content { background-color: #ffe6e6; text-decoration: line-through; color: #f56c6c; }
      }
      &.unchanged {
        .line-content { color: #606266; }
      }
    }
  }
  .prompt-diff-container { display: flex; gap: 16px; margin-top: 12px; @media (max-width: 768px) { flex-direction: column; } }
  .diff-panel { flex: 1; border: 1px solid #e4e7ed; border-radius: 4px; overflow: hidden;
    .diff-header { display: flex; justify-content: space-between; align-items: center; padding: 8px 12px; font-size: 13px; font-weight: 500;
      .diff-title { font-weight: 600; }
      .diff-meta { color: #909399; font-size: 12px; }
    }
    .diff-content { max-height: 300px; overflow-y: auto; background-color: #fafafa;
      pre { margin: 0; padding: 12px; font-family: 'Monaco', 'Consolas', monospace; font-size: 11px; line-height: 1.5; white-space: pre-wrap; word-break: break-all; }
    }
    &.original .diff-header { background-color: #fdf6ec; color: #e6a23c; }
    &.optimized .diff-header { background-color: #f0f9eb; color: #67c23a; }
  }
  .diff-summary { margin-top: 12px;
    .diff-stats { display: flex; gap: 20px; font-size: 13px;
      .stat-item { display: flex; align-items: center; gap: 4px;
        .el-icon { font-size: 16px; }
      }
    }
  }
}
</style>
