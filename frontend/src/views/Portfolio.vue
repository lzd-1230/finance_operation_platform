<template>
  <div class="portfolio-page">
    <header class="page-header">
      <h1>组合交易 (Portfolio)</h1>
      <p>多股票组合训练、日K调仓建议与回测</p>
    </header>

    <!-- Tabs Navigation -->
    <el-tabs v-model="activeTab" class="portfolio-tabs">
      <!-- Training Tab -->
      <el-tab-pane label="训练" name="training">
        <div class="grid grid-3">
          <!-- Training Config -->
          <div class="card">
            <div class="card-header">
              <h3>训练配置</h3>
            </div>

            <el-form :model="trainingConfig" label-width="120px" size="small">
              <el-divider content-position="left">股票池</el-divider>

              <el-form-item label="添加股票">
                <div style="display: flex; gap: 8px;">
                  <el-select
                    v-model="selectedStockToAdd"
                    multiple
                    collapse-tags
                    collapse-tags-tooltip
                    placeholder="选择股票（可多选）"
                    filterable
	                  style="flex: 1;"
	                  :loading="loadingStocks"
                    @visible-change="handleStockDropdownVisible"
	                >
	                  <el-option
	                    v-for="stock in availableStocks"
	                    :key="stock.code"
	                    :label="formatStockOptionLabel(stock)"
	                    :value="stock.code"
	                  >
	                    <span>{{ stock.code }} - {{ stock.name || '未知' }}</span>
	                    <span style="float: right; color: #94a3b8; font-size: 12px;">
	                        {{ formatRowCount(stock.row_count) }}
	                      </span>
	                  </el-option>
                  </el-select>
                  <el-button-group>
                    <el-button type="primary" @click="selectAllStocks">全选</el-button>
                    <el-button @click="clearStockSelection">取消</el-button>
                    <el-button type="primary" @click="addStocks">添加</el-button>
                  </el-button-group>
                </div>
                <div style="color: #94a3b8; font-size: 12px; margin-top: 4px;">
                  已选择 {{ selectedStockToAdd.length }} 只股票 · 将使用原始数据 + 动态计算技术指标
                </div>
              </el-form-item>

              <el-divider content-position="left">组合参数</el-divider>

              <el-form-item label="股票池">
                <span style="color: #f1f5f9;">{{ stockPool.length }} 只股票</span>
                <!-- 股票池列表 -->
                <div v-if="stockPool.length > 0" class="stock-pool-list">
                  <el-tag
                    v-for="stock in stockPool"
                    :key="stock.code"
                    closable
                    size="small"
                    effect="plain"
                    @close="removeStock(stock)"
                    style="margin: 4px 4px 4px 0;"
                  >
                    {{ stock.code }}
                  </el-tag>
                </div>
                <div v-else style="color: #64748b; font-size: 12px; margin-top: 8px;">
                  请从上方添加股票
                </div>
                <div style="color: #94a3b8; font-size: 12px; margin-top: 4px;">
                  💡 模型将学习最优持仓数量，允许空仓（全现金）
                </div>
              </el-form-item>

              <el-form-item label="初始资金">
                <el-input-number v-model="trainingConfig.initial_cash" :step="10000" :min="1000" />
              </el-form-item>

              <el-divider content-position="left">训练设置</el-divider>

              <el-form-item label="训练回合数">
                <el-input-number v-model="trainingConfig.num_episodes" :min="100" :step="100" />
              </el-form-item>

              <el-form-item label="每回合步数">
                <el-input-number v-model="trainingConfig.num_steps_per_episode" :min="10" :max="5000" :step="10" />
              </el-form-item>

              <el-form-item label="课程学习">
                <el-switch v-model="trainingConfig.use_curriculum" />
                <span style="margin-left: 10px; color: #94a3b8; font-size: 12px;">
                  从少量股票逐步增加
                </span>
              </el-form-item>

              <el-form-item label="可变上下文">
                <el-switch v-model="trainingConfig.variable_context" />
                <span style="margin-left: 10px; color: #94a3b8; font-size: 12px;">
                  动态调整序列长度
                </span>
              </el-form-item>

              <el-divider content-position="left">执行时序</el-divider>

              <el-form-item label="执行价">
                <el-select
                  v-model="trainingConfig.execution_price_type"
                  style="width: 100%"
                >
                  <el-option
                    label="T收盘后建议，T+1开盘执行"
                    value="next_open"
                  />
                  <el-option
                    label="T收盘后建议，T+1收盘执行"
                    value="next_close"
                  />
                </el-select>
                <div style="color: #94a3b8; font-size: 12px; margin-top: 4px;">
                  状态只包含T日收盘及以前信息，动作作为盘后调仓建议
                </div>
              </el-form-item>

              <el-form-item>
                <el-button
                  type="primary"
                  @click="startTraining"
                  :loading="starting"
                  :disabled="isTraining || stockPool.length === 0"
                >
                  {{ isTraining ? '训练中...' : '开始训练' }}
                </el-button>
                <el-button
                  v-if="isTraining"
                  type="danger"
                  @click="stopTraining"
                >
                  停止训练
                </el-button>
              </el-form-item>
            </el-form>
          </div>

          <!-- Training Status & Charts -->
          <div style="grid-column: span 2;">
            <!-- Status Card -->
            <div class="card">
              <div class="card-header">
                <div class="header-left">
                  <h3>训练状态</h3>
                  <span v-if="currentSession" class="status-badge" :class="getStatusClass(currentSession.status)">
                    {{ getStatusText(currentSession.status) }}
                  </span>
                  <span v-else class="status-badge pending">未开始</span>
                </div>
                <!-- SSE connection status indicator -->
                <div v-if="isTraining" class="connection-status">
                  <span v-if="wsConnected" class="status-dot connected" title="SSE已连接"></span>
                  <span v-else-if="wsUsingFallback" class="status-dot fallback" title="使用轮询回退"></span>
                  <span v-else class="status-dot connecting" title="连接中..."></span>
                  <span class="status-text">
                    {{ wsConnected ? '实时连接' : wsUsingFallback ? '轮询模式' : '连接中...' }}
                  </span>
                </div>
              </div>

              <div v-if="currentSession" class="grid grid-4" style="margin-bottom: 20px;">
                <div class="stat-card">
                  <div class="stat-value">{{ currentSession.episode }}</div>
                  <div class="stat-label">当前 Episode</div>
                </div>
                <div class="stat-card">
                  <div class="stat-value">{{ currentSession.total_episodes }}</div>
                  <div class="stat-label">总 Episodes</div>
                </div>
                <div class="stat-card" :class="currentSession.current_reward >= 0 ? 'positive' : 'negative'">
                  <div class="stat-value">{{ currentSession.current_reward?.toFixed(2) || 0 }}</div>
                  <div class="stat-label">当前奖励</div>
                </div>
                <div class="stat-card" :class="currentSession.best_reward >= 0 ? 'positive' : 'negative'">
                  <div class="stat-value">{{ currentSession.best_reward?.toFixed(2) || 0 }}</div>
                  <div class="stat-label">最佳奖励</div>
                </div>
              </div>

              <div v-if="currentSession" class="grid grid-3" style="margin-bottom: 20px;">
                <div class="stat-card">
                  <div class="stat-value" :class="currentSession.curriculum_phase === 'A' ? 'text-blue' : 'text-purple'">
                    {{ currentSession.curriculum_phase || 'A' }}
                  </div>
                  <div class="stat-label">课程阶段</div>
                  <div class="stat-desc">
                    {{ currentSession.curriculum_phase === 'A' ? '冻结backbone训练' : '全参数微调' }}
                  </div>
                </div>
                <div class="stat-card">
                  <div class="stat-value">{{ trainingProgress }}%</div>
                  <div class="stat-label">训练进度</div>
                </div>
                <div class="stat-card">
                  <div class="stat-value">{{ stockPool.length }}</div>
                  <div class="stat-label">股票池大小</div>
                </div>
              </div>

              <!-- Progress Bar -->
              <div v-if="isTraining" class="progress-container">
                <div class="progress-label">
                  <span>训练进度</span>
                  <span>{{ trainingProgress }}%</span>
                </div>
                <el-progress
                  :percentage="trainingProgress"
                  :stroke-width="8"
                  :show-text="false"
                  color="#6366f1"
                />
              </div>
            </div>

            <!-- Current Strategy Profile -->
            <div v-if="currentSession" class="card" style="margin-top: 20px;">
              <div class="card-header">
                <div>
                  <h3>当前策略画像</h3>
                  <p class="panel-subtitle">{{ strategyProfileConclusion }}</p>
                </div>
              </div>

              <div class="grid grid-4 strategy-metrics">
                <div class="stat-card">
                  <div class="stat-value">{{ (currentCashRatio * 100).toFixed(1) }}%</div>
                  <div class="stat-label">现金比例</div>
                </div>
                <div class="stat-card">
                  <div class="stat-value">{{ currentEffectivePositions.toFixed(1) }}</div>
                  <div class="stat-label">等效持仓数</div>
                </div>
                <div class="stat-card">
                  <div class="stat-value">{{ currentHHI.toFixed(3) }}</div>
                  <div class="stat-label">HHI 集中度</div>
                </div>
                <div class="stat-card">
                  <div class="stat-value">{{ (currentL1WeightChange * 100).toFixed(1) }}%</div>
                  <div class="stat-label">当前 Σ|Δw|</div>
                </div>
              </div>

              <div class="strategy-layout">
                <div class="strategy-panel">
                  <div class="section-title">Top Holdings</div>
                  <div v-if="topHoldings.length" class="holding-list">
                    <div v-for="item in topHoldings" :key="item.code" class="holding-row">
                      <div class="holding-main">
                        <span class="holding-code">{{ item.name || item.code }}</span>
                        <span v-if="item.name" class="holding-code-sub">{{ item.code }}</span>
                        <span class="holding-meta">{{ item.market }} · {{ item.shares }}股</span>
                      </div>
                      <div class="holding-bar">
                        <span :style="{ width: `${Math.min(item.weight * 100, 100)}%` }"></span>
                      </div>
                      <span class="holding-weight">{{ (item.weight * 100).toFixed(1) }}%</span>
                    </div>
                  </div>
                  <div v-else class="empty-positions">暂无持仓权重数据</div>
                </div>

                <div class="strategy-panel">
                  <div class="section-title">调仓行为</div>
                  <div class="behavior-grid">
                    <div>
                      <span class="metric-label">重平衡触发率</span>
                      <strong>{{ (recentBehavior.rebalanceFrequency * 100).toFixed(1) }}%</strong>
                    </div>
                    <div>
                      <span class="metric-label">实际成交率</span>
                      <strong>{{ formatOptionalPercent(recentBehavior.actualTradeFrequency) }}</strong>
                    </div>
                    <div>
                      <span class="metric-label">平均换手率</span>
                      <strong>{{ formatOptionalPercent(recentBehavior.avgTurnover) }}</strong>
                    </div>
                    <div>
                      <span class="metric-label">平均 Σ|Δw|</span>
                      <strong>{{ formatOptionalPercent(recentBehavior.avgL1WeightChange) }}</strong>
                    </div>
                  </div>
                  <p class="behavior-note">{{ recentBehavior.note }}</p>
                </div>
              </div>

              <p class="strategy-table-note">
                实际权重是成交并按新价格更新后的持仓；模型目标是本步策略输出的目标组合。两者接近说明本步目标基本已执行，不代表字段重复。
              </p>
              <el-table :data="currentPositionRows" size="small" border stripe class="strategy-table">
                <template #empty>暂无持仓与目标权重数据</template>
                <el-table-column label="标的" min-width="150">
                  <template #default="{ row }">
                    <div class="asset-cell">
                      <span class="asset-name">{{ row.name || row.code }}</span>
                      <span class="asset-code">{{ row.code }}</span>
                    </div>
                  </template>
                </el-table-column>
                <el-table-column prop="market" label="市场" width="90" />
                <el-table-column label="实际权重" width="120">
                  <template #default="{ row }">{{ (row.weight * 100).toFixed(2) }}%</template>
                </el-table-column>
                <el-table-column label="模型目标" width="120">
                  <template #default="{ row }">{{ (row.targetWeight * 100).toFixed(2) }}%</template>
                </el-table-column>
                <el-table-column label="目标调仓" width="110">
                  <template #default="{ row }">
                    <span :class="row.delta >= 0 ? 'text-green' : 'text-red'">
                      {{ row.delta >= 0 ? '+' : '' }}{{ (row.delta * 100).toFixed(2) }}%
                    </span>
                  </template>
                </el-table-column>
                <el-table-column prop="shares" label="持股" width="100" />
                <el-table-column prop="action" label="本步意图" min-width="110" />
              </el-table>
            </div>

            <!-- Training Logs -->
            <div v-if="isTraining && trainingLogs.length > 0" class="card" style="margin-top: 20px;">
              <div class="card-header">
                <h3>训练日志</h3>
                <el-button size="small" text @click="clearLogs">清空</el-button>
              </div>
              <div class="logs-container" ref="logsContainer">
                <div
                  v-for="(log, index) in trainingLogs"
                  :key="index"
                  class="log-entry"
                  :class="log.type"
                >
                  <span class="log-time">{{ log.time }}</span>
                  <span class="log-content">{{ log.message }}</span>
                </div>
              </div>
            </div>

            <!-- Reward Chart -->
            <div class="card" style="margin-top: 20px;">
              <div class="card-header">
                <h3>训练奖励曲线</h3>
                <div class="chart-actions">
                  <el-tooltip content="显示 MA20 移动均线" placement="top">
                    <el-button
                      size="small"
                      :type="showRewardMA ? 'warning' : 'default'"
                      :plain="!showRewardMA"
                      class="ma-toggle"
                      @click="showRewardMA = !showRewardMA"
                    >
                      MA20
                    </el-button>
                  </el-tooltip>
                </div>
              </div>
              <div class="chart-container" style="height: 300px;">
                <v-chart :option="rewardChartOption" autoresize />
              </div>
            </div>

            <!-- Training Visualization -->
            <div style="margin-top: 20px;">
              <!-- Asset Curve Chart -->
              <div class="card">
                <div class="card-header">
                  <h3>资产曲线</h3>
                </div>
                <div class="chart-container" style="height: 250px;">
                  <v-chart :option="assetChartOption" autoresize />
                </div>
              </div>

            </div>

            <!-- Loss Chart -->
            <div class="card" style="margin-top: 20px;">
              <div class="card-header">
                <h3>训练损失曲线</h3>
              </div>
              <div class="chart-container" style="height: 300px;">
                <v-chart :option="lossChartOption" autoresize />
              </div>
            </div>

            <!-- Reward Breakdown Chart -->
            <div class="card" style="margin-top: 20px;">
              <div class="card-header">
                <h3>Reward 组件分解</h3>
              </div>
              <div class="chart-container" style="height: 300px;">
                <v-chart :option="rewardBreakdownChartOption" autoresize />
              </div>
            </div>

            <!-- Trade Frequency Chart -->
            <div class="card" style="margin-top: 20px;">
              <div class="card-header">
                <h3>重平衡触发率</h3>
              </div>
              <div class="chart-container" style="height: 250px;" data-chart-ref="tradeFrequency">
                <v-chart ref="tradeFrequencyChartRef" :option="tradeFrequencyChartOption" autoresize @click="handleTradeFrequencyChartClick" />
              </div>
              <div style="text-align: center; padding: 8px;">
                <el-button size="small" type="primary" link @click="loadFirstEpisodeWithDetails('trade')">
                  查看详情
                </el-button>
              </div>
            </div>

            <!-- Max Drawdown Chart -->
            <div class="card" style="margin-top: 20px;">
              <div class="card-header">
                <h3>最大回撤</h3>
              </div>
              <div class="chart-container" style="height: 250px;" data-chart-ref="maxDrawdown">
                <v-chart ref="maxDrawdownChartRef" :option="maxDrawdownChartOption" autoresize @click="handleMaxDrawdownChartClick" />
              </div>
              <div style="text-align: center; padding: 8px;">
                <el-button size="small" type="primary" link @click="loadFirstEpisodeWithDetails('drawdown')">
                  查看详情
                </el-button>
              </div>
            </div>

            <!-- Cash/Position Weights Chart (similar to max drawdown) -->
            <div class="card" style="margin-top: 20px;">
              <div class="card-header">
                <h3>持仓权重 (现金/股票)</h3>
              </div>
              <div class="chart-container" style="height: 250px;" data-chart-ref="cashWeight">
                <v-chart ref="cashWeightChartRef" :option="cashWeightChartOption" autoresize @click="handleCashWeightChartClick" />
              </div>
              <div style="text-align: center; padding: 8px;">
                <el-button size="small" type="primary" link @click="loadFirstEpisodeWithDetails('cash')">
                  查看详情
                </el-button>
              </div>
            </div>

            <!-- Daily Return Distribution -->
            <div class="card" style="margin-top: 20px;">
              <div class="card-header">
                <h3>日收益分布</h3>
              </div>
              <div class="chart-container" style="height: 250px;">
                <v-chart :option="returnDistributionOption" autoresize />
              </div>
            </div>
          </div>
        </div>

        <!-- Episode History Collapse Panel -->
        <el-collapse v-if="detailedEpisodeHistory.length > 0" class="episode-history-collapse" style="margin-top: 24px;">
          <el-collapse-item>
            <template #title>
              <div class="collapse-title">
                <h3>Episode 历史</h3>
                <span class="episode-count">共 {{ detailedEpisodeHistory.length }} 个有详情 Episode</span>
              </div>
            </template>

            <!-- Episode List -->
            <div class="episode-list">
              <el-collapse v-model="expandedEpisodes" accordion>
                <el-collapse-item
                  v-for="ep in detailedEpisodeHistory"
                  :key="ep.episode"
                  :name="ep.episode"
                  class="episode-item"
                >
                  <template #title>
                    <div class="episode-header">
                      <span class="episode-number">Episode {{ ep.episode }}</span>
                      <div class="episode-stats">
                        <span class="stat-item" :class="ep.reward >= 0 ? 'positive' : 'negative'">
                          <span class="stat-label">奖励:</span>
                          <span class="stat-value">{{ ep.reward?.toFixed(2) || 0 }}</span>
                        </span>
                        <span class="stat-item">
                          <span class="stat-label">最终资产:</span>
                          <span class="stat-value">{{ formatCurrency(ep.steps?.[ep.steps.length - 1]?.portfolio_value || trainingConfig.initial_cash) }}</span>
                        </span>
                        <span class="stat-item">
                          <span class="stat-label">步数:</span>
                          <span class="stat-value">{{ ep.steps?.length || ep.episode_length || 0 }}</span>
                        </span>
                      </div>
                    </div>
                  </template>

                  <!-- Episode Detail -->
                  <div class="episode-detail" v-if="ep.steps && ep.steps.length > 0">
                    <el-table :data="ep.steps" size="small" border stripe max-height="400">
                      <el-table-column label="日期" width="110">
                        <template #default="{ row, $index }">
                          {{ formatPortfolioStepDate(row, $index) }}
                        </template>
                      </el-table-column>
                      <el-table-column label="组合价值" width="130">
                        <template #default="{ row }">
                          <span :class="row.portfolio_value >= trainingConfig.initial_cash ? 'text-green' : 'text-red'">
                            {{ formatCurrency(row.portfolio_value || 0) }}
                          </span>
                        </template>
                      </el-table-column>
                      <el-table-column label="现金" width="110">
                        <template #default="{ row }">
                          <div>
                            {{ formatCurrency(row.cash || 0) }}
                          </div>
                          <div style="font-size: 11px; color: #94a3b8;">
                            ({{ ((row.cash_ratio || 0) * 100).toFixed(1) }}%)
                          </div>
                        </template>
                      </el-table-column>
                      <el-table-column label="实际权重">
                        <template #default="{ row }">
                          <div v-if="formatTopWeights(row.weights).length > 0" class="positions-display">
                            <el-tag
                              v-for="item in formatTopWeights(row.weights)"
                              :key="item.code"
                              size="small"
                              :type="item.weight >= 0.1 ? 'success' : 'info'"
                              style="margin-right: 4px; margin-bottom: 2px;"
                            >
                              {{ item.label }}: {{ (item.weight * 100).toFixed(1) }}%
                            </el-tag>
                          </div>
                          <span v-else class="empty-positions">空仓</span>
                        </template>
                      </el-table-column>
                      <el-table-column label="目标权重">
                        <template #default="{ row }">
                          <div v-if="formatTopWeights(row.target_weights).length > 0" class="positions-display">
                            <el-tag
                              v-for="item in formatTopWeights(row.target_weights)"
                              :key="`target-${item.code}`"
                              size="small"
                              :type="item.weight >= 0.1 ? 'warning' : 'info'"
                              style="margin-right: 4px; margin-bottom: 2px;"
                            >
                              {{ item.label }}: {{ (item.weight * 100).toFixed(1) }}%
                            </el-tag>
                          </div>
                          <span v-else class="empty-positions">无目标</span>
                        </template>
                      </el-table-column>
                      <el-table-column label="权重变化" width="180">
                        <template #default="{ row }">
                          <div v-if="row.weight_delta && Object.keys(row.weight_delta).length > 0" style="font-size: 12px;">
                            Σ|Δw|={{ Object.values(row.weight_delta).reduce((s, v) => s + Math.abs(v), 0).toFixed(3) }}
                          </div>
                          <div v-else style="font-size: 12px; color: #94a3b8;">-</div>
                        </template>
                      </el-table-column>
                      <el-table-column label="不确定性" width="110">
                        <template #default="{ row }">
                          {{ (row.uncertainty_exposure ?? 0).toFixed(3) }}
                        </template>
                      </el-table-column>
                      <el-table-column label="交易步" width="90">
                        <template #default="{ row }">
                          <el-tag :type="row.is_trade_step ? 'danger' : 'info'" size="small">
                            {{ row.is_trade_step ? '是' : '否' }}
                          </el-tag>
                        </template>
                      </el-table-column>
                      <el-table-column label="操作" width="180">
                        <template #default="{ row }">
                          <span style="font-size: 12px;">{{ formatActionSummary(row.action) }}</span>
                        </template>
                      </el-table-column>
                      <el-table-column label="奖励" width="100">
                        <template #default="{ row }">
                          <span :class="row.reward >= 0 ? 'text-green' : 'text-red'">
                            {{ (row.reward || 0).toFixed(4) }}
                          </span>
                        </template>
                      </el-table-column>
                    </el-table>
                  </div>
                  <div v-else-if="ep.has_details" class="no-steps" style="color: #3b82f6; cursor: pointer;" @click="loadEpisodeDetailToHistory(ep.episode)">
                    <el-icon class="is-loading" v-if="loadingEpisodes.has(String(ep.episode))" style="margin-right: 4px;"><Loading /></el-icon>
                    <span v-else style="text-decoration: underline;">点击加载详细步骤数据</span>
                  </div>
                </el-collapse-item>
              </el-collapse>
            </div>
          </el-collapse-item>
        </el-collapse>

        <!-- Training Sessions History -->
        <div class="card" style="margin-top: 24px;">
          <div class="card-header">
            <h3>训练历史</h3>
            <div style="display: flex; gap: 8px;">
              <el-button
                v-if="failedSessionsCount > 0"
                size="small"
                type="danger"
                @click="cleanupFailedSessions"
              >
                一键清理异常任务 ({{ failedSessionsCount }})
              </el-button>
              <el-button size="small" @click="loadTrainingSessions">刷新</el-button>
            </div>
          </div>
	          <el-table :data="trainingSessions" border stripe size="small" style="font-size: 13px;" v-loading="loadingTrainingSessions">
            <el-table-column label="会话ID" width="180">
              <template #default="{ row }">
                <span :title="row.session_id" style="font-family: monospace; font-size: 12px;">
                  {{ row.session_id?.length > 20 ? row.session_id.slice(0, 20) + '...' : row.session_id }}
                </span>
              </template>
            </el-table-column>
            <el-table-column label="状态" width="100">
              <template #default="{ row }">
                <span class="status-badge" :class="getStatusClass(row.status)">
                  {{ getStatusText(row.status) }}
                </span>
              </template>
            </el-table-column>
            <el-table-column label="进度" width="150">
              <template #default="{ row }">
                {{ row.episode || 0 }} / {{ row.total_episodes || 0 }}
              </template>
            </el-table-column>
            <el-table-column label="当前奖励" width="120">
              <template #default="{ row }">
                <span :class="isValidReward(row.current_reward) && row.current_reward >= 0 ? 'text-green' : isValidReward(row.current_reward) ? 'text-red' : ''">
                  {{ formatReward(row.current_reward) }}
                </span>
              </template>
            </el-table-column>
            <el-table-column label="最佳奖励" width="120">
              <template #default="{ row }">
                <span :class="isValidReward(row.best_reward) && row.best_reward >= 0 ? 'text-green' : isValidReward(row.best_reward) ? 'text-red' : ''">
                  {{ formatReward(row.best_reward) }}
                </span>
              </template>
            </el-table-column>
            <el-table-column prop="start_time" label="开始时间" width="180">
              <template #default="{ row }">
                {{ formatTime(row.start_time) }}
              </template>
            </el-table-column>
            <el-table-column label="操作" width="200">
              <template #default="{ row }">
                <el-button size="small" type="primary" text @click="viewSession(row)">
                  查看
                </el-button>
                <el-button
                  size="small"
                  type="success"
                  text
                  @click="resumeSession(row)"
                  :disabled="row.status === 'running'"
                  title="继续训练"
                >
                  继续
                </el-button>
                <el-button
                  size="small"
                  type="danger"
                  text
                  @click="deleteTrainingSession(row.session_id)"
                >
                  删除
                </el-button>
              </template>
            </el-table-column>
          </el-table>
          <div v-if="trainingSessions.length === 0" style="text-align: center; padding: 40px; color: #94a3b8;">
            暂无训练历史
          </div>
        </div>
      </el-tab-pane>

      <!-- Scoring Tab -->
      <el-tab-pane v-if="false" label="股票打分" name="scoring">
        <div class="card">
          <div class="card-header">
            <h3>批量股票打分</h3>
            <p style="color: #94a3b8; font-size: 12px; margin: 0;">
              使用训练好的模型对多只股票进行评分
            </p>
          </div>

          <el-form :model="scoringConfig" label-width="120px" size="small">
            <el-form-item label="选择模型">
              <el-select
                v-model="scoringConfig.model_path"
                placeholder="选择组合模型"
	                  style="width: 400px;"
	                  :loading="loadingPortfolioModels"
                    @visible-change="handlePortfolioModelDropdownVisible"
	              >
                <el-option
                  v-for="model in portfolioModels"
                  :key="model.path"
                  :label="model.name"
                  :value="model.path"
                />
              </el-select>
            </el-form-item>

            <el-form-item label="股票列表">
              <el-input
                v-model="scoringStockCodesText"
                type="textarea"
                :rows="4"
                placeholder="输入股票代码，用逗号或换行分隔，例如：&#10;600019,600519,000001&#10;600036"
              />
            </el-form-item>

            <el-form-item label="序列长度">
              <el-input-number v-model="scoringConfig.seq_length" :min="5" :max="100" />
            </el-form-item>

            <el-form-item>
              <el-button type="primary" @click="scoreStocks" :loading="scoring">
                开始打分
              </el-button>
            </el-form-item>
          </el-form>

          <!-- Scoring Results -->
          <div v-if="scoringResults.length > 0" style="margin-top: 24px;">
            <h4 style="margin-bottom: 16px;">打分结果</h4>
            <el-table :data="scoringResults" border stripe>
              <el-table-column prop="rank" label="排名" width="80" />
              <el-table-column prop="stock_code" label="股票代码" width="120" />
              <el-table-column label="收益概率" width="120">
                <template #default="{ row }">
                  <span :class="row.return_prob >= 0.5 ? 'text-green' : 'text-red'">
                    {{ (row.return_prob * 100).toFixed(1) }}%
                  </span>
                </template>
              </el-table-column>
              <el-table-column label="不确定性" width="120">
                <template #default="{ row }">
                  {{ (row.uncertainty * 100).toFixed(1) }}%
                </template>
              </el-table-column>
              <el-table-column label="综合得分">
                <template #default="{ row }">
                  <span :class="row.composite_score >= 0 ? 'text-green' : 'text-red'" style="font-weight: bold;">
                    {{ row.composite_score.toFixed(3) }}
                  </span>
                </template>
              </el-table-column>
            </el-table>
          </div>
        </div>
      </el-tab-pane>

      <!-- Recommendation Tab -->
      <el-tab-pane v-if="false" label="权重推荐" name="recommendation">
        <div class="card">
          <div class="card-header">
            <h3>组合权重推荐</h3>
            <p style="color: #94a3b8; font-size: 12px; margin: 0;">
              根据模型评分和风险偏好生成目标权重
            </p>
          </div>

          <el-form :model="recommendConfig" label-width="120px" size="small">
            <el-form-item label="选择模型">
              <el-select
                v-model="recommendConfig.model_path"
                placeholder="选择组合模型"
	                  style="width: 400px;"
	                  :loading="loadingPortfolioModels"
                    @visible-change="handlePortfolioModelDropdownVisible"
	              >
                <el-option
                  v-for="model in portfolioModels"
                  :key="model.path"
                  :label="model.name"
                  :value="model.path"
                />
              </el-select>
            </el-form-item>

            <el-form-item label="股票列表">
              <el-input
                v-model="recommendStockCodesText"
                type="textarea"
                :rows="4"
                placeholder="输入股票代码，用逗号或换行分隔"
              />
            </el-form-item>

            <el-form-item label="风险偏好">
              <el-radio-group v-model="recommendConfig.risk_tolerance">
                <el-radio-button value="low">保守 (高现金缓冲)</el-radio-button>
                <el-radio-button value="medium">平衡</el-radio-button>
                <el-radio-button value="high">激进 (低现金缓冲)</el-radio-button>
              </el-radio-group>
            </el-form-item>

            <el-form-item label="初始资金">
              <el-input-number v-model="recommendConfig.initial_cash" :step="10000" :min="1000" />
            </el-form-item>

            <el-form-item>
              <el-button type="primary" @click="getRecommendation" :loading="recommending">
                获取推荐
              </el-button>
            </el-form-item>
          </el-form>

          <!-- Recommendation Results -->
          <div v-if="recommendationResult" style="margin-top: 24px;">
            <h4 style="margin-bottom: 16px;">推荐结果</h4>
            <div class="grid grid-2" style="margin-bottom: 16px;">
              <div class="stat-card">
                <div class="stat-value">{{ (recommendationResult.confidence * 100).toFixed(1) }}%</div>
                <div class="stat-label">置信度</div>
              </div>
              <div class="stat-card">
                <div class="stat-value">{{ (recommendationResult.cash_weight * 100).toFixed(1) }}%</div>
                <div class="stat-label">现金权重</div>
              </div>
            </div>

            <div style="margin-bottom: 16px; padding: 12px; background: #334155; border-radius: 8px;">
              <strong style="color: #f1f5f9;">推荐理由：</strong>
              <span style="color: #94a3b8;">{{ recommendationResult.reasoning }}</span>
            </div>

            <h5 style="margin-bottom: 12px;">目标权重分配</h5>
            <el-table :data="weightTableData" border stripe>
              <el-table-column prop="stock_code" label="股票代码" width="120" />
              <el-table-column label="目标权重">
                <template #default="{ row }">
                  <div style="display: flex; align-items: center; gap: 8px;">
                    <el-progress
                      :percentage="row.weight_percent"
                      :stroke-width="20"
                      :show-text="false"
                      :color="getWeightColor(row.weight_percent)"
                      style="flex: 1;"
                    />
                    <span style="width: 60px; text-align: right;">{{ row.weight_percent.toFixed(1) }}%</span>
                  </div>
                </template>
              </el-table-column>
              <el-table-column label="建议金额" width="150">
                <template #default="{ row }">
                  {{ formatCurrency(row.amount) }}
                </template>
              </el-table-column>
            </el-table>
          </div>
        </div>
      </el-tab-pane>

      <!-- Backtest Tab -->
      <el-tab-pane label="回测" name="backtest">
        <div class="card">
          <div class="card-header">
            <h3>组合回测</h3>
          </div>

          <el-form :model="backtestConfig" label-width="120px" size="small">
            <el-divider content-position="left">回测股票池</el-divider>

            <el-form-item label="添加股票">
              <div style="display: flex; gap: 8px;">
                <el-select
                  v-model="selectedBacktestStockToAdd"
                  multiple
                  collapse-tags
                  collapse-tags-tooltip
                  placeholder="选择股票（可多选）"
                  filterable
	                  style="flex: 1;"
	                  :loading="loadingStocks"
                  @visible-change="handleStockDropdownVisible"
	                >
                  <el-option
	                    v-for="stock in availableStocks"
	                    :key="stock.code"
	                    :label="formatStockOptionLabel(stock)"
	                    :value="stock.code"
                  >
	                    <span>{{ stock.code }} - {{ stock.name || '未知' }}</span>
	                    <span style="float: right; color: #94a3b8; font-size: 12px;">
	                      {{ formatRowCount(stock.row_count) }}
	                    </span>
                  </el-option>
                </el-select>
                <el-button type="primary" @click="addBacktestStocks">添加</el-button>
              </div>
              <div style="color: #94a3b8; font-size: 12px; margin-top: 4px;">
                已选择 {{ selectedBacktestStockToAdd.length }} 只股票 · 将使用原始数据
              </div>
            </el-form-item>

            <el-form-item label="回测股票池" v-if="backtestStockPool.length > 0">
              <el-table :data="backtestStockPool" size="small" border style="width: 100%" max-height="200">
                <el-table-column prop="code" label="代码" width="100" />
                <el-table-column label="操作" width="80">
                  <template #default="{ row }">
                    <el-button type="danger" size="small" text @click="removeBacktestStock(row)">
                      移除
                    </el-button>
                  </template>
                </el-table-column>
              </el-table>
            </el-form-item>

            <el-divider content-position="left">回测参数</el-divider>

            <el-form-item label="选择模型">
              <el-select
                v-model="backtestConfig.model_path"
                placeholder="选择组合模型"
	                style="width: 400px;"
	                :loading="loadingPortfolioModels"
                  @visible-change="handlePortfolioModelDropdownVisible"
	              >
                <el-option
                  v-for="model in portfolioModels"
                  :key="model.path"
                  :label="model.name"
                  :value="model.path"
                />
              </el-select>
            </el-form-item>

            <el-form-item label="开始日期">
              <el-date-picker
                v-model="backtestStartDate"
                type="date"
                placeholder="可选"
                value-format="YYYY-MM-DD"
                style="width: 200px;"
              />
            </el-form-item>

            <el-form-item label="结束日期">
              <el-date-picker
                v-model="backtestEndDate"
                type="date"
                placeholder="可选"
                value-format="YYYY-MM-DD"
                style="width: 200px;"
              />
            </el-form-item>

            <el-form-item label="初始资金">
              <el-input-number v-model="backtestConfig.initial_cash" :step="10000" :min="1000" />
            </el-form-item>

            <el-form-item>
              <el-button
                type="primary"
                @click="startBacktest"
                :loading="backtesting"
                :disabled="backtestStockPool.length === 0"
              >
                开始回测
              </el-button>
            </el-form-item>
          </el-form>

          <!-- Backtest Results -->
          <div v-if="backtestResult" style="margin-top: 24px;">
            <h4 style="margin-bottom: 16px;">回测结果</h4>
            <div class="grid grid-4" style="margin-bottom: 16px;">
              <div class="stat-card">
                <div class="stat-value">{{ formatCurrency(backtestResult.final_value) }}</div>
                <div class="stat-label">最终资产</div>
              </div>
              <div class="stat-card" :class="backtestResult.total_return >= 0 ? 'positive' : 'negative'">
                <div class="stat-value">{{ (backtestResult.total_return * 100).toFixed(2) }}%</div>
                <div class="stat-label">总收益率</div>
              </div>
              <div class="stat-card">
                <div class="stat-value">{{ backtestResult.session_id }}</div>
                <div class="stat-label">回测 ID</div>
              </div>
              <div class="stat-card" :class="{
                'positive': backtestResult.status === 'completed',
                'negative': backtestResult.status === 'failed'
              }">
                <div class="stat-value">{{ getBacktestStatusText(backtestResult.status) }}</div>
                <div class="stat-label">状态</div>
              </div>
            </div>

            <el-table :data="backtestResult.daily_values || []" border stripe max-height="300">
              <el-table-column prop="step" label="步数" width="80" />
              <el-table-column label="总资产" width="150">
                <template #default="{ row }">
                  {{ formatCurrency(row.total_value) }}
                </template>
              </el-table-column>
              <el-table-column label="现金" width="150">
                <template #default="{ row }">
                  {{ formatCurrency(row.cash) }}
                </template>
              </el-table-column>
              <el-table-column label="组合收益">
                <template #default="{ row }">
                  <span :class="row.portfolio_return >= 0 ? 'text-green' : 'text-red'">
                    {{ (row.portfolio_return * 100).toFixed(2) }}%
                  </span>
                </template>
              </el-table-column>
              <el-table-column label="基准收益">
                <template #default="{ row }">
                  <span :class="row.benchmark_return >= 0 ? 'text-green' : 'text-red'">
                    {{ (row.benchmark_return * 100).toFixed(2) }}%
                  </span>
                </template>
              </el-table-column>
            </el-table>
          </div>
        </div>
      </el-tab-pane>

      <!-- Models Tab -->
      <el-tab-pane label="模型管理" name="models">
        <div class="card">
          <div class="card-header">
            <h3>组合模型列表</h3>
	            <el-button size="small" @click="loadPortfolioModels(true)">刷新</el-button>
          </div>

	          <el-table :data="portfolioModels" border stripe v-loading="loadingPortfolioModels">
            <el-table-column prop="name" label="模型名称" width="250" />
            <el-table-column prop="relative_path" label="相对路径" />
            <el-table-column label="文件大小" width="120">
              <template #default="{ row }">
                {{ formatFileSize(row.size) }}
              </template>
            </el-table-column>
            <el-table-column label="操作" width="150">
              <template #default="{ row }">
                <el-button size="small" type="primary" text @click="useModel(row)">
                  使用
                </el-button>
              </template>
            </el-table-column>
          </el-table>

          <div v-if="portfolioModels.length === 0" style="text-align: center; padding: 40px; color: #94a3b8;">
            暂无组合模型，请先进行训练
          </div>
        </div>
      </el-tab-pane>
    </el-tabs>

    <!-- Episode Detail Dialog -->
    <el-dialog
      v-model="episodeDetailVisible"
      :title="`Episode ${episodeDetailData?.episode || ''} 持仓明细`"
      width="95%"
      destroy-on-close
    >
      <div v-if="loadingDetail" style="text-align: center; padding: 40px;">
        <el-icon class="is-loading" size="32"><Loading /></el-icon>
        <p style="margin-top: 10px;">加载中...</p>
      </div>
      <div v-else-if="episodeDetailData?.steps?.length > 0">
        <div class="episode-summary-grid">
          <div class="episode-summary-item">
            <span>最终收益</span>
            <strong :class="episodeDetailSummary.returnPct >= 0 ? 'text-green' : 'text-red'">
              {{ episodeDetailSummary.returnPct.toFixed(2) }}%
            </strong>
          </div>
          <div class="episode-summary-item">
            <span>最大回撤</span>
            <strong class="text-red">{{ episodeDetailSummary.maxDrawdownPct.toFixed(2) }}%</strong>
          </div>
          <div class="episode-summary-item">
            <span>平均现金</span>
            <strong>{{ episodeDetailSummary.avgCashPct.toFixed(1) }}%</strong>
          </div>
          <div class="episode-summary-item">
            <span>真实成交步</span>
            <strong>{{ episodeDetailSummary.tradeStepPct.toFixed(1) }}%</strong>
          </div>
          <div class="episode-summary-item">
            <span>平均换手</span>
            <strong>{{ episodeDetailSummary.avgTurnoverPct.toFixed(1) }}%</strong>
          </div>
        </div>

        <!-- Equal Weight Buy & Hold Benchmark -->
        <div class="benchmark-panel">
          <div class="benchmark-header">
            <div>
              <h4>等权 Buy & Hold 对比</h4>
              <p>同一组标的等权持有作为基准；柱子显示策略每天相对基准的领先或落后。</p>
            </div>
            <el-tag :type="episodeBenchmarkAnalysis.hasBenchmark ? 'success' : 'warning'" size="small">
              {{ episodeBenchmarkAnalysis.hasBenchmark ? '有基准数据' : '缺少基准数据' }}
            </el-tag>
          </div>

          <div v-if="episodeBenchmarkAnalysis.hasBenchmark">
            <div class="benchmark-summary">
              <div>
                <span>策略收益</span>
                <strong :class="episodeBenchmarkAnalysis.summary.portfolioReturnPct >= 0 ? 'text-green' : 'text-red'">
                  {{ episodeBenchmarkAnalysis.summary.portfolioReturnPct.toFixed(2) }}%
                </strong>
              </div>
              <div>
                <span>等权 B&H</span>
                <strong :class="episodeBenchmarkAnalysis.summary.benchmarkReturnPct >= 0 ? 'text-green' : 'text-red'">
                  {{ episodeBenchmarkAnalysis.summary.benchmarkReturnPct.toFixed(2) }}%
                </strong>
              </div>
              <div>
                <span>累计超额</span>
                <strong :class="episodeBenchmarkAnalysis.summary.excessReturnPct >= 0 ? 'text-green' : 'text-red'">
                  {{ episodeBenchmarkAnalysis.summary.excessReturnPct >= 0 ? '+' : '' }}{{ episodeBenchmarkAnalysis.summary.excessReturnPct.toFixed(2) }}%
                </strong>
              </div>
            </div>

            <div style="height: 330px; width: 100%; margin-bottom: 16px;">
              <v-chart class="chart-container" :option="episodeBenchmarkChartOption" autoresize />
            </div>

            <el-table :data="episodeBenchmarkAnalysis.contributionRows" size="small" border stripe max-height="260" class="rebalance-contribution-table">
              <el-table-column label="日期" width="110" prop="date" />
              <el-table-column label="超额" width="95">
                <template #default="{ row }">
                  <span :class="row.dailyExcessPct >= 0 ? 'text-green' : 'text-red'">
                    {{ row.dailyExcessPct >= 0 ? '+' : '' }}{{ row.dailyExcessPct.toFixed(2) }}%
                  </span>
                </template>
              </el-table-column>
              <el-table-column label="组合/基准日收益" width="150">
                <template #default="{ row }">
                  {{ row.portfolioDailyPct.toFixed(2) }}% / {{ row.benchmarkDailyPct.toFixed(2) }}%
                </template>
              </el-table-column>
              <el-table-column label="主要加仓" min-width="140">
                <template #default="{ row }">{{ formatActionSummary(row.mainIncrease) }}</template>
              </el-table-column>
              <el-table-column label="主要减仓" min-width="140">
                <template #default="{ row }">{{ formatActionSummary(row.mainDecrease) }}</template>
              </el-table-column>
              <el-table-column label="换手/现金" width="120">
                <template #default="{ row }">
                  {{ row.turnoverPct.toFixed(1) }}% / {{ row.cashRatioPct.toFixed(1) }}%
                </template>
              </el-table-column>
              <el-table-column label="结果" width="80" prop="direction" />
              <el-table-column label="操作" min-width="180">
                <template #default="{ row }">{{ formatActionSummary(row.action) }}</template>
              </el-table-column>
            </el-table>
          </div>
          <div v-else class="benchmark-empty">
            当前 episode 详情缺少 benchmark_value / benchmark_return，无法严谨展示等权 Buy & Hold。新保存的详情会自动带上这些字段。
          </div>
        </div>

        <!-- Portfolio Value Chart -->
        <div style="height: 320px; width: 100%; margin-bottom: 16px;">
          <v-chart class="chart-container" :option="episodeDetailChartOption" autoresize />
        </div>

        <!-- Holdings Heatmap Chart -->
        <div style="height: 380px; width: 100%; margin-bottom: 16px;">
          <v-chart class="chart-container" :option="episodeHoldingsChartOption" autoresize />
        </div>

        <!-- Data Table -->
        <el-table :data="episodeImportantSteps" size="small" border stripe max-height="400">
          <el-table-column label="日期" width="110">
            <template #default="{ row, $index }">
              {{ formatPortfolioStepDate(row, $index) }}
            </template>
          </el-table-column>
          <el-table-column label="组合价值" width="130">
            <template #default="{ row }">
              <span :class="row.portfolio_value >= (trainingConfig.initial_cash || 100000) ? 'text-green' : 'text-red'">
                {{ formatCurrency(row.portfolio_value || 0) }}
              </span>
            </template>
          </el-table-column>
          <el-table-column label="现金" width="110">
            <template #default="{ row }">
              <div>{{ formatCurrency(row.cash || 0) }}</div>
              <div style="font-size: 11px; color: #94a3b8;">
                ({{ ((row.cash_ratio || 0) * 100).toFixed(1) }}%)
              </div>
            </template>
          </el-table-column>
          <el-table-column label="持仓明细">
            <template #default="{ row }">
              <div v-if="formatTopWeights(row.weights).length > 0" class="positions-display">
                <el-tag
                  v-for="item in formatTopWeights(row.weights)"
                  :key="item.code"
                  size="small"
                  :type="item.weight >= 0.1 ? 'success' : 'info'"
                  style="margin-right: 4px; margin-bottom: 2px;"
                >
                  {{ item.label }}: {{ (item.weight * 100).toFixed(1) }}%
                </el-tag>
              </div>
              <span v-else class="empty-positions">空仓</span>
            </template>
          </el-table-column>
          <el-table-column label="换手" width="90">
            <template #default="{ row }">
              {{ ((row.turnover || 0) * 100).toFixed(1) }}%
            </template>
          </el-table-column>
          <el-table-column label="操作" width="180">
            <template #default="{ row }">
              <span style="font-size: 12px;">{{ formatActionSummary(row.action) }}</span>
            </template>
          </el-table-column>
          <el-table-column label="奖励" width="100">
            <template #default="{ row }">
              <span :class="row.reward >= 0 ? 'text-green' : 'text-red'">
                {{ (row.reward || 0).toFixed(4) }}
              </span>
            </template>
          </el-table-column>
        </el-table>
      </div>
      <div v-else style="text-align: center; padding: 40px; color: #94a3b8;">
        暂无详细步骤数据
      </div>
    </el-dialog>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, onUnmounted, nextTick, watch } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import VChart from 'vue-echarts'
import { use } from 'echarts/core'
import { CanvasRenderer } from 'echarts/renderers'
import { LineChart, BarChart, HeatmapChart } from 'echarts/charts'
import {
  TitleComponent,
  TooltipComponent,
  LegendComponent,
  GridComponent,
  DataZoomComponent,
  VisualMapComponent
} from 'echarts/components'
import {
  portfolioApi,
  dataApi,
  modelsApi,
  createPortfolioSSE
} from '../api/index'
import { buildPortfolioBenchmarkAnalysis } from '../utils/portfolioBenchmark'
import { buildSimplePortfolioRewardSeries } from '../utils/portfolioRewardBreakdown'

use([
  CanvasRenderer,
  LineChart,
  BarChart,
  HeatmapChart,
  TitleComponent,
  TooltipComponent,
  LegendComponent,
  GridComponent,
  DataZoomComponent,
  VisualMapComponent
])

// Tab management
const activeTab = ref('training')

// Stock data
const availableStocks = ref([])
const loadingStocks = ref(false)
const stocksLoaded = ref(false)
const stockNameMap = ref({})
const commonSecurityNames = Object.freeze({
  '518880': '黄金ETF',
  '513130': '恒生科技ETF',
  '601919': '中远海控'
})

// Training config
const trainingConfig = ref({
  stock_pool: [],
  min_stocks: 0,  // 0 = allow empty position
  max_stocks: 0,  // 0 = auto-calculate from pool size
  max_stocks_upper_bound: 64,
  initial_cash: 100000.0,
  num_episodes: 1000,
  num_steps_per_episode: 1000,  // 每个 episode 的 step 数量
  execution_price_type: 'next_open',
  use_curriculum: true,
  variable_context: false,
  weight_uncertainty: 0.1,
  uncertainty_threshold: 0.5
})

const stockPool = ref([])
const selectedStockToAdd = ref([])
const starting = ref(false)
const isTraining = ref(false)
const currentSession = ref(null)
const rewardHistory = ref([])
const showRewardMA = ref(false)
const rewardMAWindow = 20
const valueHistory = ref([]) // 存储真实净值历史
const currentWeights = ref({}) // 存储当前持仓权重
const portfolioMetricsHistoryLimit = 5000
const portfolioMetricsMaxPoints = 2000

// Episode history data structure for tracking each episode's detailed steps
// Structure: [{ episode: number, reward: number, steps: [{ step: number, positions: {stock_code: weight}, cash: number, portfolio_value: number }], has_details: boolean }]
const episodeHistory = ref([])
const currentEpisodeSteps = ref([]) // Temporary storage for current episode's steps
const expandedEpisodes = ref(null) // Currently expanded episode (for accordion)
const loadingEpisodes = ref(new Set()) // Track which episodes are currently loading
const detailedEpisodeHistory = computed(() => episodeHistory.value.filter(ep => ep?.has_details))

// Episode Detail Dialog
const episodeDetailVisible = ref(false)
const loadingDetail = ref(false)
const episodeDetailData = ref(null)
const latestReturnDistributionDetail = ref(null)

const formatTopWeights = (weights = {}, limit = 6) => {
  return Object.entries(weights || {})
    .map(([code, weight]) => ({
      code,
      weight: Number(weight) || 0,
      label: getStockName(code) || code
    }))
    .filter(item => item.weight > 0.001)
    .sort((a, b) => b.weight - a.weight)
    .slice(0, limit)
}

const formatPortfolioStepDate = (step = {}, index = 0) => {
  const raw = step.date || step.value_date || step.trade_date
  if (raw) {
    const text = String(raw)
    if (/^\d{8}$/.test(text)) {
      return `${text.slice(0, 4)}-${text.slice(4, 6)}-${text.slice(6, 8)}`
    }
    return text
  }
  return `Step ${step.step ?? index + 1}`
}

const episodeDetailSummary = computed(() => {
  const steps = episodeDetailData.value?.steps || []
  if (!steps.length) {
    return {
      returnPct: 0,
      maxDrawdownPct: 0,
      avgCashPct: 0,
      tradeStepPct: 0,
      avgTurnoverPct: 0
    }
  }

  const firstValue = Number(steps[0]?.portfolio_value) || 0
  const lastValue = Number(steps[steps.length - 1]?.portfolio_value) || firstValue
  let peak = firstValue || lastValue || 1
  let maxDrawdown = 0
  let cashSum = 0
  let tradeSteps = 0
  let turnoverSum = 0

  steps.forEach(step => {
    const value = Number(step.portfolio_value) || 0
    if (value > peak) peak = value
    if (peak > 0) maxDrawdown = Math.max(maxDrawdown, (peak - value) / peak)
    cashSum += Number(step.cash_ratio) || 0
    turnoverSum += Number(step.turnover) || 0
    if (step.actual_trade_step || step.is_trade_step || Number(step.turnover || 0) > 1e-8) {
      tradeSteps += 1
    }
  })

  return {
    returnPct: firstValue > 0 ? ((lastValue / firstValue) - 1) * 100 : 0,
    maxDrawdownPct: maxDrawdown * 100,
    avgCashPct: (cashSum / steps.length) * 100,
    tradeStepPct: (tradeSteps / steps.length) * 100,
    avgTurnoverPct: (turnoverSum / steps.length) * 100
  }
})

const episodeImportantSteps = computed(() => {
  const steps = episodeDetailData.value?.steps || []
  if (steps.length <= 80) return steps

  const importantIndexes = new Set([0, steps.length - 1])
  steps.forEach((step, idx) => {
    if (step.actual_trade_step || step.is_trade_step || Number(step.turnover || 0) > 0.2) {
      importantIndexes.add(idx)
    }
  })

  const stride = Math.ceil(steps.length / 40)
  steps.forEach((_, idx) => {
    if (idx % stride === 0) importantIndexes.add(idx)
  })

  return Array.from(importantIndexes)
    .sort((a, b) => a - b)
    .slice(0, 120)
    .map(idx => steps[idx])
})

const episodeBenchmarkAnalysis = computed(() => {
  return buildPortfolioBenchmarkAnalysis(episodeDetailData.value?.steps || [], {
    initialCash: trainingConfig.value.initial_cash || 100000
  })
})

const episodeBenchmarkChartOption = computed(() => {
  const analysis = episodeBenchmarkAnalysis.value
  if (!analysis.hasBenchmark) return {}

  const xData = analysis.series.map(row => row.date)
  const portfolioReturns = analysis.series.map(row => Number((row.portfolioReturnPct || 0).toFixed(4)))
  const benchmarkReturns = analysis.series.map(row => Number((row.benchmarkReturnPct || 0).toFixed(4)))
  const dailyExcess = analysis.series.map((row, idx) => {
    if (idx === 0) return 0
    const bar = analysis.dailyExcessBars.find(item => item.index === idx)
    return Number((bar?.dailyExcessPct || 0).toFixed(4))
  })

  return {
    backgroundColor: '#1e293b',
    title: {
      text: '策略 vs 等权 Buy & Hold',
      left: 'center',
      textStyle: { color: '#f8fafc', fontSize: 14 }
    },
    tooltip: {
      trigger: 'axis',
      backgroundColor: 'rgba(30, 41, 59, 0.92)',
      borderColor: '#334155',
      textStyle: { color: '#f8fafc' },
      formatter: params => {
        const idx = params[0]?.dataIndex ?? 0
        const row = analysis.series[idx]
        const bar = analysis.dailyExcessBars.find(item => item.index === idx)
        let html = `<div style="font-weight:bold;border-bottom:1px solid #475569;padding-bottom:4px;margin-bottom:4px;">${row?.date || ''}</div>`
        html += `<div>策略累计: ${(row?.portfolioReturnPct || 0).toFixed(2)}%</div>`
        html += `<div>等权B&H: ${(row?.benchmarkReturnPct || 0).toFixed(2)}%</div>`
        if (bar) {
          const color = bar.dailyExcessPct >= 0 ? '#22c55e' : '#ef4444'
          html += `<div>当日超额: <span style="color:${color};font-weight:700">${bar.dailyExcessPct >= 0 ? '+' : ''}${bar.dailyExcessPct.toFixed(2)}%</span></div>`
          html += `<div>组合/基准日收益: ${bar.portfolioDailyPct.toFixed(2)}% / ${bar.benchmarkDailyPct.toFixed(2)}%</div>`
        }
        return html
      }
    },
    legend: {
      data: ['策略累计收益', '等权B&H累计收益', '当日超额'],
      top: 25,
      textStyle: { color: '#94a3b8' }
    },
    grid: { left: '5%', right: '6%', top: 70, bottom: 55, containLabel: true },
    dataZoom: [
      { type: 'inside', start: 0, end: 100 },
      { type: 'slider', height: 18, bottom: 8, textStyle: { color: '#94a3b8' } }
    ],
    xAxis: {
      type: 'category',
      data: xData,
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8', rotate: 45 }
    },
    yAxis: [
      {
        type: 'value',
        name: '累计收益%',
        axisLabel: { color: '#94a3b8', formatter: '{value}%' },
        splitLine: { lineStyle: { color: '#334155' } },
        axisLine: { show: true, lineStyle: { color: '#94a3b8' } }
      },
      {
        type: 'value',
        name: '当日超额%',
        axisLabel: { color: '#94a3b8', formatter: '{value}%' },
        splitLine: { show: false },
        axisLine: { show: true, lineStyle: { color: '#94a3b8' } }
      }
    ],
    series: [
      {
        name: '策略累计收益',
        type: 'line',
        data: portfolioReturns,
        smooth: true,
        itemStyle: { color: '#38bdf8' },
        lineStyle: { width: 2 }
      },
      {
        name: '等权B&H累计收益',
        type: 'line',
        data: benchmarkReturns,
        smooth: true,
        itemStyle: { color: '#f59e0b' },
        lineStyle: { width: 2, type: 'dashed' }
      },
      {
        name: '当日超额',
        type: 'bar',
        yAxisIndex: 1,
        data: dailyExcess,
        itemStyle: {
          color: params => Number(params.value) >= 0 ? 'rgba(34, 197, 94, 0.65)' : 'rgba(239, 68, 68, 0.65)'
        },
        barMaxWidth: 10
      }
    ]
  }
})

const computeDailyReturnsFromValues = (values = []) => {
  const returns = []
  for (let i = 1; i < values.length; i++) {
    const prev = Number(values[i - 1])
    const curr = Number(values[i])
    if (Number.isFinite(prev) && Number.isFinite(curr) && prev > 0) {
      returns.push((curr / prev) - 1)
    }
  }
  return returns
}

const computeDailyReturnStats = (returns = []) => {
  const count = returns.length
  if (!count) {
    return {
      count: 0,
      mean: 0,
      median: 0,
      std: 0,
      min: 0,
      max: 0,
      win_rate: 0,
      histogram: { labels: [], counts: [] }
    }
  }

  const sorted = [...returns].sort((a, b) => a - b)
  const mean = returns.reduce((sum, v) => sum + v, 0) / count
  const variance = returns.reduce((sum, v) => sum + Math.pow(v - mean, 2), 0) / count
  const median = count % 2
    ? sorted[Math.floor(count / 2)]
    : (sorted[count / 2 - 1] + sorted[count / 2]) / 2
  const edges = [-10, -5, -3, -2, -1, -0.5, 0, 0.5, 1, 2, 3, 5, 10]
  const labels = [`<${edges[0]}%`]
  for (let i = 0; i < edges.length - 1; i++) {
    labels.push(`${edges[i]}%~${edges[i + 1]}%`)
  }
  labels.push(`>=${edges[edges.length - 1]}%`)
  const counts = Array(labels.length).fill(0)
  returns.forEach(value => {
    const pct = value * 100
    if (pct < edges[0]) {
      counts[0]++
      return
    }
    if (pct >= edges[edges.length - 1]) {
      counts[counts.length - 1]++
      return
    }
    const edgeIndex = edges.findIndex((edge, idx) => idx < edges.length - 1 && pct >= edge && pct < edges[idx + 1])
    counts[edgeIndex + 1]++
  })

  return {
    count,
    mean,
    median,
    std: Math.sqrt(variance),
    min: sorted[0],
    max: sorted[sorted.length - 1],
    win_rate: returns.filter(v => v > 0).length / count,
    histogram: { labels, counts }
  }
}

const getEpisodeDailyReturnStats = (episode) => {
  if (!episode) return null
  if (episode.daily_return_stats?.histogram?.labels?.length) {
    return episode.daily_return_stats
  }
  if (episode.daily_return_histogram?.labels?.length) {
    return {
      count: episode.daily_return_count || 0,
      mean: episode.daily_return_mean || 0,
      median: episode.daily_return_median || 0,
      std: episode.daily_return_std || 0,
      min: episode.daily_return_min || 0,
      max: episode.daily_return_max || 0,
      win_rate: episode.daily_return_win_rate || 0,
      histogram: episode.daily_return_histogram
    }
  }
  const values = Array.isArray(episode.step_portfolio_values)
    ? episode.step_portfolio_values
    : (episode.steps || []).map(step => step.portfolio_value)
  const returns = computeDailyReturnsFromValues(values)
  return returns.length ? computeDailyReturnStats(returns) : null
}

const pickDailyReturnFields = (source = {}) => ({
  daily_return_mean: source.daily_return_mean,
  daily_return_median: source.daily_return_median,
  daily_return_std: source.daily_return_std,
  daily_return_min: source.daily_return_min,
  daily_return_max: source.daily_return_max,
  daily_return_win_rate: source.daily_return_win_rate,
  daily_return_count: source.daily_return_count,
  daily_return_histogram: source.daily_return_histogram
})

const latestReturnDistributionSource = computed(() => {
  const completed = [...episodeHistory.value]
    .filter(ep => ep && ep.episode !== currentSession.value?.episode)
    .sort((a, b) => (b.episode || 0) - (a.episode || 0))
  for (const ep of completed) {
    const stats = getEpisodeDailyReturnStats(ep)
    if (stats?.count) return { episode: ep.episode, stats, source: 'episode_history' }
  }

  const detail = latestReturnDistributionDetail.value
  const detailStats = getEpisodeDailyReturnStats(detail)
  if (detailStats?.count) {
    return { episode: detail.episode, stats: detailStats, source: 'detail' }
  }

  return null
})

// Episode Detail Chart Options (similar to Training page)
const episodeDetailChartOption = computed(() => {
  if (!episodeDetailData.value?.steps?.length) return {}

  const steps = episodeDetailData.value.steps
  const xData = steps.map((s, idx) => formatPortfolioStepDate(s, idx))
  const portfolioValues = steps.map(s => s.portfolio_value)
  const cashRatios = steps.map(s => (s.cash_ratio || 0) * 100)
  const turnoverRatios = steps.map(s => (s.turnover || 0) * 100)

  // Base value for normalization
  const baseValue = portfolioValues[0] || 1
  const portfolioReturns = portfolioValues.map(v => ((v / baseValue) - 1) * 100)

  return {
    backgroundColor: '#1e293b',
    title: {
      text: `Episode ${episodeDetailData.value.episode} 组合价值与现金比例`,
      left: 'center',
      textStyle: { color: '#f8fafc', fontSize: 14 }
    },
    tooltip: {
      trigger: 'axis',
      backgroundColor: 'rgba(30, 41, 59, 0.9)',
      borderColor: '#334155',
      textStyle: { color: '#f8fafc' },
      formatter: (params) => {
        const idx = params[0].dataIndex
        const step = steps[idx]
        if (!step) return ''
        let html = `<div style="font-weight:bold;border-bottom:1px solid #475569;padding-bottom:4px;margin-bottom:4px;">${formatPortfolioStepDate(step, idx)}</div>`
        html += `<table style="width:100%;text-align:left;border-spacing:8px 2px;">`
        html += `<tr><td style="color:#94a3b8">组合价值:</td><td style="color:#f59e0b">${formatCurrency(step.portfolio_value)}</td></tr>`
        html += `<tr><td style="color:#94a3b8">现金:</td><td style="color:#10b981">${formatCurrency(step.cash)} (${(step.cash_ratio * 100).toFixed(1)}%)</td></tr>`
        html += `<tr><td style="color:#94a3b8">换手:</td><td style="color:#38bdf8">${((step.turnover || 0) * 100).toFixed(1)}%</td></tr>`
        html += `<tr><td style="color:#94a3b8">奖励:</td><td style="color:${step.reward >= 0 ? '#22c55e' : '#ef4444'}">${step.reward?.toFixed(4)}</td></tr>`
        html += `</table>`
        return html
      }
    },
    legend: {
      data: ['组合收益率(%)', '现金比例(%)', '换手率(%)'],
      top: 25,
      textStyle: { color: '#94a3b8' }
    },
    grid: { left: '5%', right: '8%', height: '58%', top: '18%', containLabel: true },
    dataZoom: [
      { type: 'inside', start: 0, end: 100 },
      { type: 'slider', height: 18, bottom: 8, textStyle: { color: '#94a3b8' } }
    ],
    xAxis: {
      type: 'category',
      data: xData,
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8', rotate: 45 }
    },
    yAxis: [
      {
        type: 'value',
        name: '收益率(%)',
        position: 'left',
        axisLabel: { color: '#94a3b8', formatter: '{value}%' },
        splitLine: { lineStyle: { color: '#334155' } },
        axisLine: { show: true, lineStyle: { color: '#94a3b8' } }
      },
      {
        type: 'value',
        name: '现金比例(%)',
        position: 'right',
        axisLabel: { color: '#94a3b8', formatter: '{value}%' },
        splitLine: { show: false },
        axisLine: { show: true, lineStyle: { color: '#94a3b8' } }
      }
    ],
    series: [
      {
        name: '组合收益率(%)',
        type: 'line',
        data: portfolioReturns,
        smooth: true,
        itemStyle: { color: '#f59e0b' },
        lineStyle: { width: 2 },
        areaStyle: { opacity: 0.1 }
      },
      {
        name: '现金比例(%)',
        type: 'line',
        yAxisIndex: 1,
        data: cashRatios,
        smooth: true,
        itemStyle: { color: '#10b981' },
        lineStyle: { width: 2 }
      },
      {
        name: '换手率(%)',
        type: 'bar',
        yAxisIndex: 1,
        data: turnoverRatios,
        itemStyle: { color: 'rgba(56, 189, 248, 0.35)' },
        barMaxWidth: 4
      }
    ]
  }
})

// Holdings Heatmap Chart Option
const episodeHoldingsChartOption = computed(() => {
  if (!episodeDetailData.value?.steps?.length) return {}

  const steps = episodeDetailData.value.steps
  const sampleStride = Math.max(1, Math.ceil(steps.length / 260))
  const sampledSteps = steps.filter((_, idx) => idx % sampleStride === 0 || idx === steps.length - 1)
  const xData = sampledSteps.map((s, idx) => formatPortfolioStepDate(s, idx))

  // Collect all unique stock codes
  const allCodes = new Map()
  steps.forEach(s => {
    if (s.weights) {
      Object.entries(s.weights).forEach(([code, weight]) => {
        allCodes.set(code, (allCodes.get(code) || 0) + (Number(weight) || 0))
      })
    }
  })
  const codes = Array.from(allCodes.entries())
    .sort((a, b) => b[1] - a[1])
    .map(([code]) => code)
  const yData = codes.map(code => formatAssetLabel(code, { multiline: true }))
  const heatmapData = []
  sampledSteps.forEach((step, xIdx) => {
    codes.forEach((code, yIdx) => {
      heatmapData.push([xIdx, yIdx, Number(step.weights?.[code] || 0) * 100])
    })
  })

  return {
    backgroundColor: '#1e293b',
    title: {
      text: '持仓权重热力图（颜色越亮权重越高）',
      left: 'center',
      textStyle: { color: '#f8fafc', fontSize: 14 }
    },
    tooltip: {
      trigger: 'item',
      backgroundColor: 'rgba(30, 41, 59, 0.9)',
      borderColor: '#334155',
      textStyle: { color: '#f8fafc' },
      formatter: ({ value }) => {
        const step = sampledSteps[value[0]]
        const code = codes[value[1]]
        return `${formatAssetLabel(code)}<br/>${formatPortfolioStepDate(step, value[0])}<br/>权重: ${Number(value[2] || 0).toFixed(1)}%`
      }
    },
    grid: { left: 95, right: 30, top: 52, bottom: 58 },
    visualMap: {
      min: 0,
      max: 100,
      calculable: true,
      orient: 'horizontal',
      left: 'center',
      bottom: 8,
      textStyle: { color: '#94a3b8' },
      inRange: { color: ['#0f172a', '#164e63', '#0ea5e9', '#f59e0b'] }
    },
    dataZoom: [
      { type: 'inside', xAxisIndex: 0, start: 0, end: 100 }
    ],
    xAxis: {
      type: 'category',
      data: xData,
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8', rotate: 45, interval: 'auto' }
    },
    yAxis: {
      type: 'category',
      data: yData,
      axisLabel: { color: '#cbd5e1', fontSize: 11, lineHeight: 13 },
      axisLine: { show: true, lineStyle: { color: '#94a3b8' } }
    },
    series: [
      {
        name: '权重',
        type: 'heatmap',
        data: heatmapData,
        emphasis: {
          itemStyle: {
            borderColor: '#f8fafc',
            borderWidth: 1
          }
        }
      }
    ]
  }
})

// Chart refs for ECharts instance access
const tradeFrequencyChartRef = ref(null)
const maxDrawdownChartRef = ref(null)
const cashWeightChartRef = ref(null)

// Training sessions history
const trainingSessions = ref([])
const loadingTrainingSessions = ref(false)

// Available models for transfer learning
const availableModels = ref([])
const loadingModels = ref(false)
const modelsLoaded = ref(false)

// Portfolio models
const portfolioModels = ref([])
const loadingPortfolioModels = ref(false)
const portfolioModelsLoaded = ref(false)

// Status polling interval (fallback)
let statusInterval = null
let sessionId = null

// SSE management
const trainingWs = ref(null)
const wsConnected = ref(false)
const wsReconnectAttempts = ref(0)
const wsUsingFallback = ref(false)
const trainingLogs = ref([])
const logsContainer = ref(null)

// Status mapping - never show 失败 for running states
const statusMap = {
  running: '运行中',
  started: '运行中',
  completed: '已完成',
  failed: '失败',
  stopped: '已停止',
  pending: '未开始',
  cancelled: '已取消',
  paused: '已暂停',
  stale: '已中断',
  running_backtests: '回测中'
}

// Get status CSS class - ALWAYS return a valid class
const getStatusClass = (status) => {
  return statusMap[status] ? status : 'pending'
}

// Get status display text - NEVER return '失败' for running states
const getStatusText = (status) => {
  return statusMap[status] || '未知'
}

// Get backtest status display text
const getBacktestStatusText = (status) => {
  const statusMap = {
    pending: '等待中',
    running: '运行中',
    running_backtests: '回测中',
    completed: '已完成',
    failed: '失败',
    cancelled: '已取消'
  }
  return statusMap[status] || status
}

// Format reward value - handle sentinel values like -1e10
const formatReward = (value) => {
  if (value == null || value === undefined) return '0.00'
  if (Math.abs(value) > 1e9) return '-'
  if (isNaN(value) || !isFinite(value)) return '-'
  return value.toFixed(2)
}

// Check if reward is valid for color styling
const isValidReward = (value) => {
  return value != null && Math.abs(value) < 1e9 && isFinite(value) && !isNaN(value)
}

const buildMovingAverage = (values, windowSize) => {
  return values.map((_, index) => {
    const windowValues = values
      .slice(Math.max(0, index - windowSize + 1), index + 1)
      .map(Number)
      .filter(isValidReward)

    if (windowValues.length < windowSize) return null
    return windowValues.reduce((sum, value) => sum + value, 0) / windowValues.length
  })
}

const normalizeUnitRatio = (value, { abs = false } = {}) => {
  const raw = Number(value)
  if (!Number.isFinite(raw)) return 0
  let v = abs ? Math.abs(raw) : raw
  // Backward compatibility: old sessions may persist percentage values.
  if (v > 1) v = v / 100
  if (abs) return Math.min(Math.max(v, 0), 1)
  return Math.min(Math.max(v, 0), 1)
}

const normalizeDrawdown = value => normalizeUnitRatio(value, { abs: true })
const normalizeTradeFrequency = value => normalizeUnitRatio(value)
const normalizeCashRatio = value => normalizeUnitRatio(value)
const normalizeOptionalRatio = value => {
  const raw = Number(value)
  if (!Number.isFinite(raw)) return null
  return normalizeUnitRatio(raw, { abs: false })
}

// Scoring
const scoringConfig = ref({
  model_path: '',
  seq_length: 10
})
const scoringStockCodesText = ref('')
const scoring = ref(false)
const scoringResults = ref([])

// Recommendation
const recommendConfig = ref({
  model_path: '',
  initial_cash: 100000.0,
  risk_tolerance: 'medium'
})
const recommendStockCodesText = ref('')
const recommending = ref(false)
const recommendationResult = ref(null)

// Backtest
const backtestConfig = ref({
  model_path: '',
  start_date: null,
  end_date: null,
  initial_cash: 100000.0,
  stock_pool: []
})
const backtestStockPool = ref([])
const selectedBacktestStockToAdd = ref([])
const backtestStartDate = ref(null)
const backtestEndDate = ref(null)
const backtesting = ref(false)
const backtestResult = ref(null)

// Count failed sessions
const failedSessionsCount = computed(() => {
  // 统计所有异常状态的会话（不包括 completed 和 running/pending）
  const deletableStatuses = ['failed', 'cancelled', 'stopped', 'stale']
  return trainingSessions.value.filter(s => deletableStatuses.includes(s.status)).length
})

// Training progress
const trainingProgress = computed(() => {
  if (!currentSession.value) return 0
  const progress = (currentSession.value.episode / currentSession.value.total_episodes) * 100
  return Math.min(100, Math.max(0, progress))
})

// Reward chart option
const rewardChartOption = computed(() => {
  const rewards = rewardHistory.value
  const rewardMA = buildMovingAverage(rewards, rewardMAWindow)
  const series = [{
    name: '奖励',
    type: 'line',
    data: rewards,
    smooth: true,
    lineStyle: { color: '#6366f1', width: 2 },
    areaStyle: {
      color: {
        type: 'linear',
        x: 0, y: 0, x2: 0, y2: 1,
        colorStops: [
          { offset: 0, color: 'rgba(99, 102, 241, 0.3)' },
          { offset: 1, color: 'rgba(99, 102, 241, 0.05)' }
        ]
      }
    }
  }]

  if (showRewardMA.value) {
    series.push({
      name: `MA${rewardMAWindow}`,
      type: 'line',
      data: rewardMA,
      smooth: true,
      showSymbol: false,
      connectNulls: false,
      lineStyle: { color: '#f59e0b', width: 2.5 },
      itemStyle: { color: '#f59e0b' },
      emphasis: { focus: 'series' },
      z: 3
    })
  }

  return {
    backgroundColor: 'transparent',
    title: {
      text: 'Episode 奖励',
      textStyle: { color: '#94a3b8', fontSize: 14 }
    },
    tooltip: {
      trigger: 'axis',
      formatter: params => {
        const lines = params
          .filter(item => isValidReward(item.value))
          .map(item => `${item.marker} ${item.seriesName}: ${Number(item.value).toFixed(2)}`)
        return `${params[0]?.axisValue ?? ''}<br/>${lines.join('<br/>')}`
      }
    },
    legend: {
      data: series.map(item => item.name),
      textStyle: { color: '#94a3b8' },
      top: 0,
      right: 0
    },
    grid: { left: '3%', right: '4%', bottom: '15%', containLabel: true },
    xAxis: {
      type: 'category',
      data: rewards.map((_, i) => i.toString()),
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' }
    },
    yAxis: {
      type: 'value',
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' },
      splitLine: { lineStyle: { color: '#334155', type: 'dashed' } }
    },
    dataZoom: [
      {
        type: 'slider',
        show: true,
        bottom: 5,
        height: 15,
        start: 0,
        end: 100
      },
      { type: 'inside' }
    ],
    series
  }
})

// Asset curve chart (use real value from backend)
const assetChartOption = computed(() => {
  // Use real portfolio value from backend
  const values = valueHistory.value
  const initialValue = trainingConfig.value.initial_cash || 100000

  // If no real value data, use initial value as starting point
  const assetValues = values.length > 0 ? values : [initialValue]

  return {
    backgroundColor: 'transparent',
    title: {
      text: '组合净值',
      textStyle: { color: '#94a3b8', fontSize: 14 }
    },
    tooltip: {
      trigger: 'axis',
      formatter: params => {
        return `${params[0].axisValue}<br/>${params[0].marker} 净值: ${params[0].value?.toFixed(2) || 0}`
      }
    },
    grid: { left: '3%', right: '4%', bottom: '15%', containLabel: true },
    xAxis: {
      type: 'category',
      data: assetValues.map((_, i) => i.toString()),
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' }
    },
    yAxis: {
      type: 'value',
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' },
      splitLine: { lineStyle: { color: '#334155', type: 'dashed' } }
    },
    series: [{
      name: '净值',
      type: 'line',
      data: assetValues,
      smooth: true,
      lineStyle: { color: '#22c55e', width: 2 },
      areaStyle: {
        color: {
          type: 'linear',
          x: 0, y: 0, x2: 0, y2: 1,
          colorStops: [
            { offset: 0, color: 'rgba(34, 197, 94, 0.2)' },
            { offset: 1, color: 'rgba(34, 197, 94, 0.02)' }
          ]
        }
      }
    }]
  }
})

// Loss chart
const lossChartOption = computed(() => {
  const episodes = episodeHistory.value

  return {
    backgroundColor: 'transparent',
    title: { text: '训练损失', textStyle: { color: '#94a3b8', fontSize: 14 } },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'cross' }
    },
    legend: {
      data: ['Policy Loss', 'Value Loss', 'Entropy'],
      textStyle: { color: '#94a3b8' },
      bottom: 0
    },
    grid: { left: '3%', right: '4%', bottom: '12%', containLabel: true },
    xAxis: {
      type: 'category',
      data: episodes.map(e => `#${e.episode}`),
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' }
    },
    yAxis: {
      type: 'value',
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' },
      splitLine: { lineStyle: { color: '#1e293b' } }
    },
    series: [
      {
        name: 'Policy Loss',
        type: 'line',
        data: episodes.map(e => e.avg_policy_loss),
        smooth: true,
        lineStyle: { width: 2 }
      },
      {
        name: 'Value Loss',
        type: 'line',
        data: episodes.map(e => e.avg_value_loss),
        smooth: true,
        lineStyle: { width: 2 }
      },
      {
        name: 'Entropy',
        type: 'line',
        data: episodes.map(e => e.avg_entropy),
        smooth: true,
        lineStyle: { width: 2 },
        itemStyle: { color: '#f59e0b' }
      }
    ]
  }
})

// Reward breakdown chart
const rewardBreakdownChartOption = computed(() => {
  const episodes = episodeHistory.value
  const { labels, legendData, series } = buildSimplePortfolioRewardSeries(episodes)
  const len = episodes.length
  const startValue = Math.max(0, len - 20)
  const endValue = len > 0 ? len - 1 : 0

  return {
    backgroundColor: 'transparent',
    title: {
      text: 'Reward 组件分解',
      subtext: '简化公式：绝对收益 + 相对等权BH超额 - 交易成本 - 新增回撤',
      textStyle: { color: '#94a3b8', fontSize: 14 },
      subtextStyle: { color: '#64748b', fontSize: 11 }
    },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      formatter: params => {
        const dataIndex = params[0]?.dataIndex ?? 0
        const episode = episodes[dataIndex]
        let result = `${params[0].axisValue}<br/>`
        if (Number.isFinite(Number(episode?.total_reward))) {
          result += `<b>Episode Reward: ${Number(episode.total_reward).toFixed(2)}</b><br/>`
        }
        let total = 0
        params.forEach(p => {
          result += `${p.marker} ${p.seriesName}: ${p.value?.toFixed(2) ?? 0}<br/>`
          total += p.value || 0
        })
        result += `<b>四项合计: ${total.toFixed(2)}</b>`
        return result
      }
    },
    legend: {
      data: legendData,
      textStyle: { color: '#94a3b8' },
      type: 'scroll',
      bottom: 0
    },
    dataZoom: [
      {
        type: 'slider',
        show: true,
        bottom: 5,
        height: 15,
        startValue: len > 0 ? startValue : 0,
        endValue: len > 0 ? endValue : 0
      },
      { type: 'inside' }
    ],
    grid: { left: '3%', right: '4%', bottom: '15%', containLabel: true },
    xAxis: {
      type: 'category',
      data: labels,
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8', interval: 'auto' }
    },
    yAxis: {
      type: 'value',
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' },
      splitLine: { lineStyle: { color: '#1e293b' } }
    },
    series
  }
})

// Rebalance frequency chart. This is target-weight change frequency, not
// necessarily actual executed trade frequency.
const tradeFrequencyChartOption = computed(() => {
  const episodes = episodeHistory.value

  return {
    backgroundColor: 'transparent',
    title: { text: '重平衡触发率', textStyle: { color: '#94a3b8', fontSize: 14 } },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      formatter: params => {
        const ep = episodes[params[0].dataIndex]
        const val = params[0].value
        const actual = ep?.actual_trade_frequency == null ? '-' : `${(ep.actual_trade_frequency * 100).toFixed(1)}%`
        const turnover = ep?.avg_turnover == null ? '-' : `${(ep.avg_turnover * 100).toFixed(2)}%`
        return `${params[0].axisValue}<br/>重平衡触发率: ${(val || 0).toFixed(1)}%<br/>实际成交率: ${actual}<br/>平均换手率: ${turnover}<br/>${ep?.has_details ? '✓ 有详情' : '✗ 无详情'}`
      }
    },
    dataZoom: [
      {
        type: 'slider',
        show: true,
        bottom: 5,
        height: 15,
        startValue: Math.max(0, episodes.length - 20),
        endValue: episodes.length - 1
      },
      { type: 'inside' }
    ],
    grid: { left: '3%', right: '4%', bottom: 30, containLabel: true },
    xAxis: {
      type: 'category',
      data: episodes.map(e => `#${e.episode}`),
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' }
    },
    yAxis: {
      type: 'value',
      name: '频率%',
      max: 100,
      nameTextStyle: { color: '#94a3b8' },
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' },
      splitLine: { lineStyle: { color: '#1e293b' } }
    },
    series: [{
      name: '重平衡触发率',
      type: 'bar',
      triggerEvent: true,
      data: episodes.map(e => ({
        value: (e.rebalance_frequency ?? e.trade_frequency ?? 0) * 100,
        itemStyle: {
          color: (e.rebalance_frequency ?? e.trade_frequency ?? 0) > 0.5 ? '#ef4444' : (e.rebalance_frequency ?? e.trade_frequency ?? 0) > 0.2 ? '#f59e0b' : '#22c55e',
          opacity: e.has_details ? 1 : 0.6,
          borderColor: e.has_details ? '#fff' : 'transparent',
          borderWidth: e.has_details ? 1 : 0
        }
      })),
    }]
  }
})

// Max drawdown chart
const maxDrawdownChartOption = computed(() => {
  const episodes = episodeHistory.value

  return {
    backgroundColor: 'transparent',
    title: { text: '最大回撤', textStyle: { color: '#94a3b8', fontSize: 14 } },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      formatter: params => {
        const ep = episodes[params[0].dataIndex]
        const val = params[0].value
        return `${params[0].axisValue}<br/>最大回撤: ${(val || 0).toFixed(2)}%<br/>${ep?.has_details ? '✓ 有详情' : '✗ 无详情'}`
      }
    },
    dataZoom: [
      {
        type: 'slider',
        show: true,
        bottom: 5,
        height: 15,
        startValue: Math.max(0, episodes.length - 20),
        endValue: episodes.length - 1
      },
      { type: 'inside' }
    ],
    grid: { left: '3%', right: '4%', bottom: 30, containLabel: true },
    xAxis: {
      type: 'category',
      data: episodes.map(e => `#${e.episode}`),
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' }
    },
    yAxis: {
      type: 'value',
      name: '回撤%',
      nameTextStyle: { color: '#94a3b8' },
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' },
      splitLine: { lineStyle: { color: '#1e293b' } }
    },
    series: [{
      name: 'Max Drawdown',
      type: 'bar',
      triggerEvent: true,
      data: episodes.map(e => ({
        value: (e.max_drawdown ?? 0) * 100,
        itemStyle: {
          color: ((e.max_drawdown ?? 0) * 100) > 30 ? '#ef4444' : ((e.max_drawdown ?? 0) * 100) > 15 ? '#f59e0b' : '#22c55e',
          opacity: e.has_details ? 1 : 0.6,
          borderColor: e.has_details ? '#fff' : 'transparent',
          borderWidth: e.has_details ? 1 : 0
        }
      })),
    }]
  }
})

// Cash/Position Weights Chart - similar to max drawdown bar chart
const cashWeightChartOption = computed(() => {
  const episodes = episodeHistory.value

  return {
    backgroundColor: 'transparent',
    title: { text: '现金比例 (%)', textStyle: { color: '#94a3b8', fontSize: 14 } },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      formatter: params => {
        const ep = episodes[params[0].dataIndex]
        const cashRatio = params[0].value
        const stockRatio = 100 - cashRatio
        return `${params[0].axisValue}<br/>现金: ${cashRatio.toFixed(1)}%<br/>股票: ${stockRatio.toFixed(1)}%<br/>${ep?.has_details ? '✓ 有详情' : '✗ 无详情'}`
      }
    },
    dataZoom: [
      {
        type: 'slider',
        show: true,
        bottom: 5,
        height: 15,
        startValue: Math.max(0, episodes.length - 20),
        endValue: episodes.length - 1
      },
      { type: 'inside' }
    ],
    grid: { left: '3%', right: '4%', bottom: 30, containLabel: true },
    xAxis: {
      type: 'category',
      data: episodes.map(e => `#${e.episode}`),
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' }
    },
    yAxis: {
      type: 'value',
      name: '现金比例%',
      max: 100,
      nameTextStyle: { color: '#94a3b8' },
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' },
      splitLine: { lineStyle: { color: '#1e293b' } }
    },
    series: [{
      name: 'Cash Ratio',
      type: 'bar',
      triggerEvent: true,
      data: episodes.map(e => ({
        value: (e.cash_ratio ?? 0.5) * 100,
        itemStyle: {
          color: (e.cash_ratio ?? 0.5) > 0.8 ? '#f59e0b' : (e.cash_ratio ?? 0.5) < 0.2 ? '#3b82f6' : '#22c55e',
          opacity: e.has_details ? 1 : 0.6,
          borderColor: e.has_details ? '#fff' : 'transparent',
          borderWidth: e.has_details ? 1 : 0
        }
      })),
    }]
  }
})

// Weight detail data
const weightDetailData = computed(() => {
  // Use real weight data from backend if available
  const weights = currentWeights.value
  const hasRealWeights = Object.keys(weights).length > 0

  if (hasRealWeights) {
    // Use real weights from backend
    const totalWeight = Object.values(weights).reduce((sum, w) => sum + w, 0)
    return stockPool.value.map((stock) => {
      const weight = weights[stock.code] || 0
      return {
        code: stock.code,
        weight: weight,
        value: weight * (trainingConfig.value.initial_cash || 100000)
      }
    }).filter(item => item.weight > 0)
  }

  // Fallback to uniform distribution
  const totalStock = stockPool.value.length || 1
  return stockPool.value.map((stock, i) => ({
    code: stock.code,
    weight: 1 / totalStock,
    value: (trainingConfig.value.initial_cash || 100000) / totalStock
  }))
})

// Return distribution chart
const returnDistributionOption = computed(() => {
  const source = latestReturnDistributionSource.value
  const stats = source?.stats
  const labels = stats?.histogram?.labels || []
  const counts = stats?.histogram?.counts || []

  return {
    backgroundColor: 'transparent',
    title: {
      text: source ? `Episode ${source.episode} 日收益分布` : '日收益分布',
      subtext: source
        ? `日均 ${(stats.mean * 100).toFixed(3)}% · 胜率 ${(stats.win_rate * 100).toFixed(1)}% · 样本 ${stats.count}`
        : '等待最近一个已完成 episode 的组合价值序列',
      textStyle: { color: '#94a3b8', fontSize: 14 },
      subtextStyle: { color: '#64748b', fontSize: 11 }
    },
    tooltip: {
      trigger: 'axis',
      formatter: params => {
        if (!source) return '暂无日收益数据'
        return `${params[0].axisValue}<br/>交易日数: ${params[0].value}<br/>均值: ${(stats.mean * 100).toFixed(3)}%<br/>中位数: ${(stats.median * 100).toFixed(3)}%<br/>最小/最大: ${(stats.min * 100).toFixed(2)}% / ${(stats.max * 100).toFixed(2)}%`
      }
    },
    grid: { left: '3%', right: '4%', top: 52, bottom: '18%', containLabel: true },
    xAxis: {
      type: 'category',
      data: labels,
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8', rotate: 45, fontSize: 10 }
    },
    yAxis: {
      type: 'value',
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' },
      splitLine: { lineStyle: { color: '#334155', type: 'dashed' } }
    },
    series: [{
      name: '日收益',
      type: 'bar',
      data: counts,
      itemStyle: {
        color: params => {
          const label = labels[params.dataIndex] || ''
          if (label.includes('-') || label.startsWith('<')) return '#ef4444'
          if (label.startsWith('0%') || label.startsWith('0.5%') || label.startsWith('1%') || label.startsWith('2%') || label.startsWith('3%') || label.startsWith('5%') || label.startsWith('>=') || label.startsWith('10%')) return '#22c55e'
          return '#6366f1'
        }
      },
      barWidth: '60%'
    }]
  }
})

// Weight table data for recommendation
const weightTableData = computed(() => {
  if (!recommendationResult.value) return []
  const weights = recommendationResult.value.target_weights || {}
  const cash = recommendationResult.value.cash_weight || 0
  const totalCash = recommendConfig.value.initial_cash * cash

  const data = Object.entries(weights).map(([code, weight]) => ({
    stock_code: code,
    weight_percent: weight * 100,
    amount: recommendConfig.value.initial_cash * weight
  }))

  // Sort by weight
  data.sort((a, b) => b.weight_percent - a.weight_percent)

  return data
})

// Methods
const loadStocks = async (force = false) => {
  if (stocksLoaded.value && !force) return
  if (loadingStocks.value) return
  loadingStocks.value = true
  try {
    // Keep dropdown loading light. Row counts are expensive with thousands of CSVs.
    const result = await dataApi.listFiles({
      params: { include_row_counts: false, include_names: false }
    })
    availableStocks.value = result.files || []
    mergeStockNames(availableStocks.value)
    stocksLoaded.value = true
  } catch (error) {
    console.error('Failed to load stocks:', error)
    ElMessage.error('加载股票列表失败')
  } finally {
    loadingStocks.value = false
  }
}

const loadModels = async (force = false) => {
  if (modelsLoaded.value && !force) return
  if (loadingModels.value) return
  loadingModels.value = true
  try {
    const result = await modelsApi.list({
      params: { include_checkpoints: false, limit: 100 }
    })
    // API returns array directly (like Training.vue)
    availableModels.value = Array.isArray(result) ? result : (result.models || [])
    modelsLoaded.value = true
  } catch (error) {
    console.error('Failed to load models:', error)
  } finally {
    loadingModels.value = false
  }
}

const loadPortfolioModels = async (force = false) => {
  if (portfolioModelsLoaded.value && !force) return
  if (loadingPortfolioModels.value) return
  loadingPortfolioModels.value = true
  try {
    const result = await portfolioApi.listModels({
      params: { limit: 100 }
    })
    portfolioModels.value = result.models || []
    portfolioModelsLoaded.value = true
  } catch (error) {
    console.error('Failed to load portfolio models:', error)
    ElMessage.error('加载组合模型失败')
  } finally {
    loadingPortfolioModels.value = false
  }
}

const handleStockDropdownVisible = (visible) => {
  if (visible) loadStocks()
}

const handlePretrainedModelDropdownVisible = (visible) => {
  if (visible) loadModels()
}

const handlePortfolioModelDropdownVisible = (visible) => {
  if (visible) loadPortfolioModels()
}

const formatRowCount = (rowCount) => {
  return rowCount === null || rowCount === undefined ? '未统计' : `${rowCount}条`
}

const formatStockOptionLabel = (stock) => {
  const name = stock.name ? ` - ${stock.name}` : ''
  return `${stock.code}${name} (${formatRowCount(stock.row_count)})`
}

const mergeStockNames = (items = []) => {
  const next = { ...stockNameMap.value }
  items.forEach(item => {
    const code = String(item?.code || '').trim()
    const name = String(item?.name || '').trim()
    if (code && name) next[code] = name
  })
  stockNameMap.value = next
}

const extractSessionCodes = (session = currentSession.value) => {
  const codes = new Set()
  const addKeys = obj => Object.keys(obj || {}).forEach(code => codes.add(String(code)))
  addKeys(session?.current_weights)
  addKeys(session?.current_target_weights)
  addKeys(session?.current_weight_delta)
  addKeys(session?.current_holdings)
  ;(session?.config?.stock_pool || []).forEach(item => {
    const code = typeof item === 'string' ? item : item?.code
    if (code) codes.add(String(code))
  })
  ;(stockPool.value || []).forEach(item => {
    const code = typeof item === 'string' ? item : item?.code
    if (code) codes.add(String(code))
  })
  return Array.from(codes)
}

const ensureStockNames = async (codes = []) => {
  const missing = codes
    .map(code => String(code || '').trim())
    .filter(code => code && !stockNameMap.value[code])
  if (!missing.length) return

  try {
    const result = await dataApi.getNames(missing)
    stockNameMap.value = {
      ...stockNameMap.value,
      ...(result.names || {})
    }
  } catch (error) {
    console.warn('[Portfolio] Failed to resolve stock names:', error)
  }
}

const getStockName = (code) => {
  const normalized = String(code || '')
  return stockNameMap.value[normalized] || commonSecurityNames[normalized] || ''
}

const formatAssetLabel = (code, { multiline = false } = {}) => {
  const normalized = String(code || '')
  const name = getStockName(normalized)
  if (!name) return normalized
  return multiline ? `${name}\n${normalized}` : `${name} (${normalized})`
}

const formatActionSummary = (action = '') => {
  const text = String(action || '').trim()
  if (!text || text === 'Hold all') return '保持/无显著目标'
  return text.replace(/\b(\d{6})\b/g, code => getStockName(code) || code)
}

/**
 * Load training sessions history
 */
const loadTrainingSessions = async () => {
  if (loadingTrainingSessions.value) return
  loadingTrainingSessions.value = true
  try {
    const result = await portfolioApi.listSessions({
      params: { limit: 50 }
    })
    trainingSessions.value = result.sessions || []
    // Debug: log session statuses
    trainingSessions.value.forEach(session => {
      const statusText = getStatusText(session.status)
      const statusClass = getStatusClass(session.status)
      console.log(`[Portfolio] Session ${session.session_id?.slice(0,8)}: status=${session.status} => text=${statusText} class=${statusClass}`)
    })
  } catch (error) {
    console.error('Failed to load training sessions:', error)
    ElMessage.error('加载训练历史失败')
  } finally {
    loadingTrainingSessions.value = false
  }
}

/**
 * View session - switch to this session and load its metrics
 */
const viewSession = async (session) => {
  try {
    // Switch current session
    currentSession.value = session
    sessionId = session.session_id

    // Restore stock pool from session config (for charts display)
    if (session.config && session.config.stock_pool) {
      stockPool.value = session.config.stock_pool
      mergeStockNames(stockPool.value)
    }
    await ensureStockNames(extractSessionCodes(session))

    // Reset episode history when switching sessions
    episodeHistory.value = []
    currentEpisodeSteps.value = []
    latestReturnDistributionDetail.value = null

    // Load metrics for this session
    const metricsResult = await portfolioApi.getMetrics(session.session_id, {
      params: {
        limit: portfolioMetricsHistoryLimit,
        max_points: portfolioMetricsMaxPoints,
        include_details: true
      }
    })

    // Update reward history from metrics
    // Backend returns 'metrics' array with 'reward' field in each item
    if (metricsResult.metrics && Array.isArray(metricsResult.metrics)) {
      rewardHistory.value = metricsResult.metrics.map(m => m.reward)
      // Also load portfolio value history from metrics (episode-level data)
      valueHistory.value = metricsResult.metrics.map(m => m.portfolio_value || trainingConfig.value.initial_cash || 100000)
    } else if (metricsResult.rewards && Array.isArray(metricsResult.rewards)) {
      // Fallback: also support 'rewards' format if backend changes
      rewardHistory.value = metricsResult.rewards
      valueHistory.value = []
    } else {
      rewardHistory.value = []
      valueHistory.value = []
    }

    // Load episode_history from backend (contains cash_ratio, reward_breakdown, max_drawdown, has_details)
    if (metricsResult.episode_history && Array.isArray(metricsResult.episode_history)) {
      episodeHistory.value = metricsResult.episode_history.map(ep => ({
        episode: ep.episode,
        reward: ep.total_reward,
        cash_ratio: normalizeCashRatio(ep.cash_ratio),
        max_drawdown: normalizeDrawdown(ep.max_drawdown),
        reward_breakdown: ep.reward_breakdown,
        reward_breakdown_mode: ep.reward_breakdown_mode,
        has_details: ep.has_details,
        trade_frequency: normalizeTradeFrequency(ep.trade_frequency),
        rebalance_frequency: normalizeTradeFrequency(ep.rebalance_frequency ?? ep.trade_frequency),
        actual_trade_frequency: normalizeOptionalRatio(ep.actual_trade_frequency),
        avg_turnover: normalizeOptionalRatio(ep.avg_turnover),
        avg_l1_weight_change: normalizeOptionalRatio(ep.avg_l1_weight_change),
        ...pickDailyReturnFields(ep),
        episode_length: ep.episode_length,
        portfolio_value: ep.portfolio_value,
        portfolio_return: ep.portfolio_return,
        avg_policy_loss: ep.avg_policy_loss,
        avg_value_loss: ep.avg_value_loss,
        avg_entropy: ep.avg_entropy
      }))
      const truncated = metricsResult.history_truncated ? '，已使用轻量抽样' : ''
      console.log(`[EpisodeHistory] Loaded ${episodeHistory.value.length} episodes from backend${truncated}`)
      loadLatestReturnDistributionDetail()
    }

    // Check if session is running - if so, set isTraining and connect SSE
    if (session.status === 'running') {
      isTraining.value = true

      // Reset SSE state
      wsReconnectAttempts.value = 0
      wsConnected.value = false
      wsUsingFallback.value = false

      // Connect SSE for real-time updates
      connectPortfolioTrainingSSE(session.session_id)

      ElMessage.success(`已切换到运行中的会话: ${session.session_id}`)
    } else {
      // Not running, disconnect any existing SSE
      isTraining.value = false
      if (trainingWs.value) {
        trainingWs.value.close()
        trainingWs.value = null
      }
      if (statusInterval) {
        clearInterval(statusInterval)
        statusInterval = null
      }

      ElMessage.success(`已切换到会话: ${session.session_id}`)
    }

    // Scroll to top
    window.scrollTo({ top: 0, behavior: 'smooth' })
  } catch (error) {
    console.error('Failed to load session metrics:', error)
    ElMessage.error('加载会话指标失败')
  }
}

/**
 * Resume training from a stopped session
 */
const resumeSession = async (session) => {
  try {
    await ElMessageBox.confirm(
      `确定要从会话 ${session.session_id} 继续训练吗？`,
      '继续训练',
      {
        confirmButtonText: '确定',
        cancelButtonText: '取消',
        type: 'warning'
      }
    )

    starting.value = true

    // Resume training with current config
    const result = await portfolioApi.resumeTraining(session.session_id, trainingConfig.value)

    sessionId = result.session_id
    currentSession.value = result
    isTraining.value = true
    rewardHistory.value = []
    valueHistory.value = [] // 重置净值历史
    episodeHistory.value = [] // 重置 episode 历史数据
    currentEpisodeSteps.value = [] // 重置当前 episode steps
    trainingLogs.value = []

    ElMessage.success('训练已恢复')

    // Reset SSE state
    wsReconnectAttempts.value = 0
    wsConnected.value = false
    wsUsingFallback.value = false

    // Connect SSE for real-time updates
    connectPortfolioTrainingSSE(sessionId)
  } catch (error) {
    if (error !== 'cancel') {
      console.error('Failed to resume training:', error)
      ElMessage.error('恢复训练失败')
    }
  } finally {
    starting.value = false
  }
}

/**
 * Delete training session
 */
const deleteTrainingSession = async (session_id) => {
  try {
    await ElMessageBox.confirm(
      `确定要删除会话 ${session_id} 吗？此操作不可恢复。`,
      '删除会话',
      {
        confirmButtonText: '确定',
        cancelButtonText: '取消',
        type: 'warning'
      }
    )

    const result = await portfolioApi.deleteSession(session_id)
    
    // Check response and show appropriate message
    if (result && result.status === 'deleted') {
      ElMessage.success(`会话 ${session_id} 已删除`)
    } else if (result && result.code === 'SESSION_RUNNING') {
      ElMessage.warning(result.message || '会话正在运行，请先停止训练再删除')
    } else {
      ElMessage.error('删除会话失败' + (result.detail ? ': ' + result.detail : ''))
    }

    // Reload sessions list
    await loadTrainingSessions()

    // If deleted session is current session, clear it
    if (currentSession.value?.session_id === session_id) {
      currentSession.value = null
      rewardHistory.value = []
      sessionId = null
    }
  } catch (error) {
    if (error !== 'cancel') {
      console.error('Failed to delete session:', error)
      // Try to get more specific error message
      const errorMessage = error.response?.data?.detail || 
                          error.response?.data?.message || 
                          error.message || 
                          '删除会话失败'
      ElMessage.error(errorMessage)
    }
  }
}

/**
 * Load episode detail for Portfolio (similar to Training page)
 */
const loadEpisodeDetail = async (episodeNum) => {
  const sessionId = currentSession.value?.session_id || currentSession.value?.id
  if (!sessionId) return

  episodeDetailVisible.value = true
  loadingDetail.value = true
  episodeDetailData.value = null

  try {
    const data = await portfolioApi.getEpisode(sessionId, episodeNum)
    const normalized = normalizeEpisodeDetailPayload(data)
    episodeDetailData.value = normalized
    ensureStockNames(extractEpisodeCodes(normalized))
  } catch (error) {
    console.error('Failed to load episode detail:', error)
    ElMessage.error('无法加载 Episode 详情')
    episodeDetailVisible.value = false
  } finally {
    loadingDetail.value = false
  }
}

const extractEpisodeCodes = (detail) => {
  const codes = new Set()
  ;(detail?.steps || []).forEach(step => {
    ;['weights', 'target_weights', 'weight_delta', 'holdings', 'shares_traded'].forEach(key => {
      Object.keys(step?.[key] || {}).forEach(code => codes.add(String(code)))
    })
  })
  return Array.from(codes)
}

const loadLatestReturnDistributionDetail = async () => {
  const sessionId = currentSession.value?.session_id || currentSession.value?.id
  if (!sessionId) return

  const latestWithDetails = [...episodeHistory.value]
    .filter(ep => ep.has_details)
    .sort((a, b) => (b.episode || 0) - (a.episode || 0))[0]
  if (!latestWithDetails) return

  const existingStats = getEpisodeDailyReturnStats(latestWithDetails)
  if (existingStats?.count) return

  try {
    const data = await portfolioApi.getEpisode(sessionId, latestWithDetails.episode)
    const normalized = normalizeEpisodeDetailPayload(data)
    latestReturnDistributionDetail.value = normalized
    ensureStockNames(extractEpisodeCodes(normalized))
  } catch (error) {
    console.warn('[Portfolio] Failed to load latest episode return distribution detail:', error)
  }
}

const normalizeEpisodeDetailPayload = (data) => {
  if (!data) return data
  if (Array.isArray(data.steps) && data.steps.length > 0) {
    return {
      ...data,
      steps: data.steps.map((step, idx) => ({
        ...step,
        step: step.step ?? idx + 1,
        date: step.date || step.value_date || step.trade_date || null
      }))
    }
  }
  const values = Array.isArray(data.step_portfolio_values) ? data.step_portfolio_values : []
  const rewards = Array.isArray(data.step_rewards) ? data.step_rewards : []
  if (!values.length && !rewards.length) return data
  const len = Math.max(values.length, rewards.length)
  return {
    ...data,
    steps: Array.from({ length: len }, (_, idx) => ({
      step: idx + 1,
      date: null,
      portfolio_value: values[idx] ?? data.portfolio_value ?? 0,
      reward: rewards[idx] ?? 0,
      cash: 0,
      cash_ratio: data.cash_ratio ?? 0,
      weights: {},
      target_weights: {},
      weight_delta: {},
      action: '历史详情未保存持仓明细'
    }))
  }
}

/**
 * Load episode detail into episodeHistory (for collapse panel inline display)
 */
const loadEpisodeDetailToHistory = async (episodeNum) => {
  // Use session_id instead of id
  const sessionId = currentSession.value?.session_id || currentSession.value?.id
  if (!sessionId) {
    return
  }

  const epIndex = episodeHistory.value.findIndex(ep => String(ep.episode) === String(episodeNum))
  if (epIndex === -1) {
    return
  }

  const ep = episodeHistory.value[epIndex]

  // Already has steps data, no need to load
  if (ep.steps && ep.steps.length > 0) {
    return
  }

  // No details available
  if (!ep.has_details) {
    return
  }

  // Already loading
  const loadingKey = String(episodeNum)
  if (loadingEpisodes.value.has(loadingKey)) {
    return
  }

  loadingEpisodes.value.add(loadingKey)

  try {
    const data = await portfolioApi.getEpisode(sessionId, episodeNum)
    const normalized = normalizeEpisodeDetailPayload(data)
    if (normalized && normalized.steps) {
      ensureStockNames(extractEpisodeCodes(normalized))
      // Update the episode in history with steps data
      episodeHistory.value[epIndex] = {
        ...ep,
        steps: normalized.steps
      }
    }
  } catch (error) {
    console.error('Failed to load episode detail for history:', error)
  } finally {
    loadingEpisodes.value.delete(loadingKey)
  }
}

/**
 * Watch expandedEpisodes to auto-load details when expanding
 */
watch(expandedEpisodes, (newVal) => {
  // Only handle when an episode is expanded (not when collapsed)
  if (newVal !== null) {
    loadEpisodeDetailToHistory(newVal)
  }
})

/**
 * Handle chart click for trade frequency
 */
const handleTradeFrequencyChartClick = (params) => {
  const index = params.dataIndex
  if (index >= 0 && index < episodeHistory.value.length) {
    const episode = episodeHistory.value[index]
    if (episode.has_details) {
      loadEpisodeDetail(episode.episode)
    } else if (episode.has_details === undefined) {
      loadEpisodeDetail(episode.episode)
    } else {
      ElMessage.info('该 Episode 未保存详细轨迹')
    }
  }
}

/**
 * Handle chart click for max drawdown
 */
const handleMaxDrawdownChartClick = (params) => {
  const index = params.dataIndex
  if (index >= 0 && index < episodeHistory.value.length) {
    const episode = episodeHistory.value[index]
    if (episode.has_details) {
      loadEpisodeDetail(episode.episode)
    } else if (episode.has_details === undefined) {
      loadEpisodeDetail(episode.episode)
    } else {
      ElMessage.info('该 Episode 未保存详细轨迹')
    }
  }
}

/**
 * Load first episode with details for a chart
 */
const loadFirstEpisodeWithDetails = (chartType) => {
  // Find first episode with has_details
  const ep = episodeHistory.value.find(e => e.has_details)
  if (ep) {
    loadEpisodeDetail(ep.episode)
  } else {
    ElMessage.info('暂无详细数据')
  }
}

/**
 * Handle chart click for cash weight chart - same as max drawdown
 */
const handleCashWeightChartClick = (params) => {
  const index = params.dataIndex
  if (index >= 0 && index < episodeHistory.value.length) {
    const episode = episodeHistory.value[index]
    if (episode.has_details) {
      loadEpisodeDetail(episode.episode)
    } else if (episode.has_details === undefined) {
      loadEpisodeDetail(episode.episode)
    } else {
      ElMessage.info('该 Episode 未保存详细轨迹')
    }
  }
}

/**
 * Cleanup all abnormal training sessions (failed, cancelled, stopped, stale)
 */
const cleanupFailedSessions = async () => {
  const failedCount = failedSessionsCount.value

  if (failedCount === 0) {
    ElMessage.info('没有异常状态的会话需要清理')
    return
  }

  try {
    await ElMessageBox.confirm(
      `确定要清理 ${failedCount} 个异常状态的训练会话吗？\n\n将删除：失败、取消、停止、僵尸状态的会话\n保留：已完成、运行中的会话\n\n此操作不可恢复。`,
      '清理异常任务',
      {
        confirmButtonText: '确定',
        cancelButtonText: '取消',
        type: 'warning'
      }
    )

    const result = await portfolioApi.deleteFailedSessions()

    if (result && result.deleted_count > 0) {
      ElMessage.success(`已清理 ${result.deleted_count} 个异常会话`)
    } else {
      ElMessage.info('没有异常会话被清理')
    }

    // Reload sessions list
    await loadTrainingSessions()

    // If current session was deleted, clear it
    if (currentSession.value) {
      const deletableStatuses = ['failed', 'cancelled', 'stopped', 'stale']
      if (deletableStatuses.includes(currentSession.value.status)) {
        currentSession.value = null
        rewardHistory.value = []
        sessionId = null
      }
    }
  } catch (error) {
    if (error !== 'cancel') {
      console.error('Failed to cleanup abnormal sessions:', error)
      const errorMessage = error.response?.data?.detail ||
                          error.response?.data?.message ||
                          error.message ||
                          '清理异常会话失败'
      ElMessage.error(errorMessage)
    }
  }
}

/**
 * Format timestamp to readable string
 */
const formatTime = (timestamp) => {
  if (!timestamp) return '-'
  const date = new Date(timestamp)
  return date.toLocaleString('zh-CN', {
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit'
  })
}

const addStocks = () => {
  if (!selectedStockToAdd.value || selectedStockToAdd.value.length === 0) {
    ElMessage.warning('请选择股票')
    return
  }

  let addedCount = 0
  for (const code of selectedStockToAdd.value) {
    const exists = stockPool.value.find(s => s.code === code)
    if (!exists) {
      stockPool.value.push({
        code: code,
        dataset: 'raw'  // 始终使用 raw 数据
      })
      addedCount++
    }
  }

  if (addedCount > 0) {
    ElMessage.success(`已添加 ${addedCount} 只股票`)
  } else {
    ElMessage.warning('所选股票已在股票池中')
  }

  selectedStockToAdd.value = []
}

const selectAllStocks = () => {
  if (availableStocks.value.length === 0) {
    ElMessage.warning('没有可选择的股票')
    return
  }
  selectedStockToAdd.value = availableStocks.value.map(s => s.code)
  ElMessage.success(`已选择 ${availableStocks.value.length} 只股票`)
}

const clearStockSelection = () => {
  selectedStockToAdd.value = []
  ElMessage.info('已取消选择')
}

const removeStock = (stock) => {
  const index = stockPool.value.findIndex(s => s.code === stock.code)
  if (index >= 0) {
    stockPool.value.splice(index, 1)
  }
}

const addBacktestStocks = () => {
  if (!selectedBacktestStockToAdd.value || selectedBacktestStockToAdd.value.length === 0) {
    ElMessage.warning('请选择股票')
    return
  }

  let addedCount = 0
  for (const code of selectedBacktestStockToAdd.value) {
    const exists = backtestStockPool.value.find(s => s.code === code)
    if (!exists) {
      backtestStockPool.value.push({
        code: code,
        dataset: 'raw'  // 始终使用 raw 数据
      })
      addedCount++
    }
  }

  if (addedCount > 0) {
    ElMessage.success(`已添加 ${addedCount} 只股票`)
  } else {
    ElMessage.warning('所选股票已在股票池中')
  }

  selectedBacktestStockToAdd.value = []
}

const removeBacktestStock = (stock) => {
  const index = backtestStockPool.value.findIndex(s => s.code === stock.code)
  if (index >= 0) {
    backtestStockPool.value.splice(index, 1)
  }
}

const startTraining = async () => {
  if (stockPool.value.length === 0) {
    ElMessage.warning('请先添加股票到股票池')
    return
  }

  starting.value = true
  try {
    trainingConfig.value.stock_pool = stockPool.value

    const result = await portfolioApi.startTraining(trainingConfig.value)
    sessionId = result.session_id
    currentSession.value = result
    mergeStockNames(stockPool.value)
    ensureStockNames(extractSessionCodes(result))
    isTraining.value = true
    rewardHistory.value = []
    valueHistory.value = [] // 重置净值历史
    trainingLogs.value = []
    episodeHistory.value = [] // 重置 episode 历史数据
    currentEpisodeSteps.value = [] // 重置当前 episode steps

    ElMessage.success(`训练已启动，Session ID: ${sessionId}`)

    // Reset SSE state
    wsReconnectAttempts.value = 0
    wsConnected.value = false
    wsUsingFallback.value = false

    // Connect SSE for real-time updates
    connectPortfolioTrainingSSE(sessionId)
  } catch (error) {
    console.error('Failed to start training:', error)
    ElMessage.error('启动训练失败')
  } finally {
    starting.value = false
  }
}

const stopTraining = async () => {
  if (!sessionId) return

  // Close SSE connection
  if (trainingWs.value) {
    trainingWs.value.close()
    trainingWs.value = null
  }

  // Stop fallback polling
  if (statusInterval) {
    clearInterval(statusInterval)
    statusInterval = null
  }

  try {
    await portfolioApi.stopTraining(sessionId)
    ElMessage.success('已发送停止请求')
  } catch (error) {
    console.error('Failed to stop training:', error)
    ElMessage.error('停止训练失败')
  }
}

const startStatusPolling = () => {
  if (statusInterval) {
    clearInterval(statusInterval)
  }

  wsUsingFallback.value = true

  statusInterval = setInterval(async () => {
    if (!sessionId) return

    try {
      const status = await portfolioApi.getTrainingStatus(sessionId)
      handleTrainingMessage(status)

      // Check if completed or failed
      if (status.status === 'completed' || status.status === 'failed' || status.status === 'stopped') {
        clearInterval(statusInterval)
        statusInterval = null
        handleTrainingComplete(status)
      }
    } catch (error) {
      console.error('Failed to get status:', error)
    }
  }, 2000)
}

/**
 * Connect to Portfolio Training SSE
 */
const connectPortfolioTrainingSSE = (id) => {
  trainingWs.value = createPortfolioSSE(id, {
    onOpen: () => {
      console.log('[Portfolio Training] SSE connected')
      wsConnected.value = true
      wsReconnectAttempts.value = 0
      wsUsingFallback.value = false

      // Stop fallback polling if running
      if (statusInterval) {
        clearInterval(statusInterval)
        statusInterval = null
      }
    },
    onProgress: (data) => {
      handleTrainingMessage(data)
    },
    onComplete: (data) => {
      console.log('[Portfolio Training] SSE complete:', data)
      wsConnected.value = false
      handleTrainingComplete(data)
    },
    onError: (error) => {
      console.error('[Portfolio Training] SSE error:', error)
      wsConnected.value = false
      if (!statusInterval) {
        startStatusPolling()
      }
    },
    onClose: (event) => {
      console.log('[Portfolio Training] SSE closed:', event.code, event.reason)
      wsConnected.value = false
    },
    onReconnecting: (attempt, maxAttempts) => {
      wsReconnectAttempts.value = attempt
      if (attempt >= 3 && !statusInterval) {
        // Start fallback polling after multiple failed reconnect attempts
        startStatusPolling()
      }
    }
  })
}

/**
 * Handle SSE progress messages
 * @param {Object} data - Progress data from SSE
 */
const handleTrainingMessage = (data) => {
  const normalizedEpisode = data.episode ?? data.current_episode
  const normalizedTotalEpisodes = data.total_episodes
  const normalizedReward = data.total_reward ?? data.current_reward

  // Update session status
  currentSession.value = {
    ...currentSession.value,
    ...data,
    episode: normalizedEpisode ?? currentSession.value?.episode,
    total_episodes: normalizedTotalEpisodes ?? currentSession.value?.total_episodes,
    current_reward: normalizedReward ?? currentSession.value?.current_reward,
    status: data.status || currentSession.value?.status || 'running'
  }
  ensureStockNames(extractSessionCodes(currentSession.value))

  // Track episode changes for episode history collection
  const previousEpisode = currentSession.value?._lastTrackedEpisode
  const currentEpisodeNum = normalizedEpisode

  // If episode changed, save previous episode's steps to history
  if (previousEpisode !== undefined && currentEpisodeNum !== undefined && previousEpisode !== currentEpisodeNum) {
    if (currentEpisodeSteps.value.length > 0) {
      // Find the previous episode's reward from rewardHistory
      const previousReward = rewardHistory.value[previousEpisode - 1] || 0
      // Get episode stats from backend (from episode_stats message in progress update)
      const episodeStats = data.episode_stats || currentEpisodeSteps.value._stats || {}
      episodeHistory.value.push({
        episode: previousEpisode,
        reward: previousReward,
        steps: JSON.parse(JSON.stringify(currentEpisodeSteps.value)),
        // Add full episode stats from backend
        cash_ratio: normalizeCashRatio(episodeStats.cash_ratio),
        max_drawdown: normalizeDrawdown(episodeStats.max_drawdown),
        reward_breakdown: episodeStats.reward_breakdown,
        reward_breakdown_mode: episodeStats.reward_breakdown_mode,
        has_details: episodeStats.has_details,
        trade_frequency: normalizeTradeFrequency(episodeStats.trade_frequency),
        rebalance_frequency: normalizeTradeFrequency(episodeStats.rebalance_frequency ?? episodeStats.trade_frequency),
        actual_trade_frequency: normalizeOptionalRatio(episodeStats.actual_trade_frequency),
        avg_turnover: normalizeOptionalRatio(episodeStats.avg_turnover),
        avg_l1_weight_change: normalizeOptionalRatio(episodeStats.avg_l1_weight_change),
        ...pickDailyReturnFields(episodeStats),
        episode_length: episodeStats.episode_length,
        portfolio_value: episodeStats.portfolio_value,
        portfolio_return: episodeStats.portfolio_return,
        avg_policy_loss: episodeStats.avg_policy_loss,
        avg_value_loss: episodeStats.avg_value_loss,
        avg_entropy: episodeStats.avg_entropy
      })
      console.log(`[EpisodeHistory] Saved episode ${previousEpisode} with ${currentEpisodeSteps.value.length} steps`)
      loadLatestReturnDistributionDetail()
    }
    // Reset for new episode
    currentEpisodeSteps.value = []
  }

  // Update last tracked episode
  if (currentEpisodeNum !== undefined) {
    currentSession.value._lastTrackedEpisode = currentEpisodeNum
  }

  // Collect step-level data for episode history
  if (data.current_step !== undefined && currentEpisodeNum !== undefined) {
    const stepData = {
      step: data.current_step,
      date: data.current_date || data.date || null,
      trade_date: data.current_trade_date || data.trade_date || null,
      positions: data.current_weights || {},
      weights: data.current_weights || {},
      target_weights: data.current_target_weights || {},
      weight_delta: data.current_weight_delta || {},
      l1_weight_change: data.current_l1_weight_change,
      turnover: data.current_turnover,
      actual_trade_step: data.current_actual_trade_step,
      uncertainty_exposure: data.current_uncertainty_exposure ?? 0,
      is_trade_step: Object.values(data.current_weight_delta || {}).reduce((s, v) => s + Math.abs(v), 0) > 0.05,
      cash: data.cash || 0,
      portfolio_value: data.portfolio_value || 0
    }
    currentEpisodeSteps.value.push(stepData)

    // Store episode-level stats on the steps array for later retrieval
    // Backend sends episode_stats at end of each episode
    if (normalizedReward !== undefined && currentEpisodeNum !== undefined) {
      currentEpisodeSteps.value._stats = {
        cash_ratio: normalizeCashRatio(data.cash_ratio),
        max_drawdown: normalizeDrawdown(data.max_drawdown),
        reward_breakdown: data.reward_breakdown,
        reward_breakdown_mode: data.reward_breakdown_mode,
        has_details: data.has_details,
        trade_frequency: normalizeTradeFrequency(data.trade_frequency),
        rebalance_frequency: normalizeTradeFrequency(data.rebalance_frequency ?? data.trade_frequency),
        actual_trade_frequency: normalizeOptionalRatio(data.actual_trade_frequency),
        avg_turnover: normalizeOptionalRatio(data.avg_turnover),
        avg_l1_weight_change: normalizeOptionalRatio(data.avg_l1_weight_change),
        ...pickDailyReturnFields(data),
        episode_length: data.episode_length,
        portfolio_value: data.portfolio_value,
        portfolio_return: data.portfolio_return,
        avg_policy_loss: data.avg_policy_loss,
        avg_value_loss: data.avg_value_loss,
        avg_entropy: data.avg_entropy
      }
    }
  }

  // Add to reward history (backend sends 'total_reward', not 'current_reward')
  if (normalizedReward !== undefined) {
    // Only add if it's a new value (not duplicate)
    const lastReward = rewardHistory.value[rewardHistory.value.length - 1]
    if (lastReward !== normalizedReward) {
      rewardHistory.value.push(normalizedReward)
    }
  }

  // Add to value history (real net value from backend)
  if (data.portfolio_value !== undefined) {
    const lastValue = valueHistory.value[valueHistory.value.length - 1]
    if (lastValue !== data.portfolio_value) {
      valueHistory.value.push(data.portfolio_value)
    }
  }

  // Update current weights from backend
  if (data.current_weights !== undefined) {
    currentWeights.value = data.current_weights
  }

  // Log progress
  if (currentEpisodeNum !== undefined) {
    // Check if this is a step-level update (current_step exists)
    if (data.current_step !== undefined && data.current_step > 0) {
      // Step-level information
      const holdings = data.current_holdings || {}
      const holdingsStr = Object.entries(holdings)
        .map(([code, shares]) => `${code}:${shares}股`)
        .join(', ') || '空仓'
      const actionStr = data.action_summary || ''
      const stepInfo = `Step ${data.current_step} | 持仓: ${holdingsStr} | 现金: ${(data.cash || 0).toFixed(2)} | ${actionStr} | 奖励: ${(data.step_reward || 0).toFixed(4)}`
      addLog('info', stepInfo)
    }

    // Episode-level information
    addLog('info', `Episode ${currentEpisodeNum}/${normalizedTotalEpisodes} | 奖励: ${normalizedReward?.toFixed(2) || 0} | 最佳: ${data.best_reward?.toFixed(2) || 0} | 阶段: ${data.curriculum_phase || 'A'}`)
  }
}

/**
 * Handle training completion via SSE
 * @param {Object} data - Completion data
 */
const handleTrainingComplete = (data) => {
  isTraining.value = false

  // Save the last episode's steps to history before training completes
  if (currentEpisodeSteps.value.length > 0 && currentSession.value?._lastTrackedEpisode !== undefined) {
    const lastEpisode = currentSession.value._lastTrackedEpisode
    const lastReward = rewardHistory.value[lastEpisode - 1] || data.total_reward || 0
    // Get episode stats from backend if available
    const episodeStats = currentEpisodeSteps.value._stats || {}
    episodeHistory.value.push({
      episode: lastEpisode,
      reward: lastReward,
      steps: JSON.parse(JSON.stringify(currentEpisodeSteps.value)),
      // Add full episode stats from backend
      cash_ratio: normalizeCashRatio(episodeStats.cash_ratio ?? data.cash_ratio),
      max_drawdown: normalizeDrawdown(episodeStats.max_drawdown ?? data.max_drawdown),
      reward_breakdown: episodeStats.reward_breakdown ?? data.reward_breakdown,
      reward_breakdown_mode: episodeStats.reward_breakdown_mode ?? data.reward_breakdown_mode,
      has_details: episodeStats.has_details ?? data.has_details,
      trade_frequency: normalizeTradeFrequency(episodeStats.trade_frequency ?? data.trade_frequency),
      rebalance_frequency: normalizeTradeFrequency(episodeStats.rebalance_frequency ?? data.rebalance_frequency ?? episodeStats.trade_frequency ?? data.trade_frequency),
      actual_trade_frequency: normalizeOptionalRatio(episodeStats.actual_trade_frequency ?? data.actual_trade_frequency),
      avg_turnover: normalizeOptionalRatio(episodeStats.avg_turnover ?? data.avg_turnover),
      avg_l1_weight_change: normalizeOptionalRatio(episodeStats.avg_l1_weight_change ?? data.avg_l1_weight_change),
      ...pickDailyReturnFields({ ...data, ...episodeStats }),
      episode_length: episodeStats.episode_length ?? data.episode_length,
      portfolio_value: episodeStats.portfolio_value ?? data.portfolio_value,
      portfolio_return: episodeStats.portfolio_return ?? data.portfolio_return,
      avg_policy_loss: episodeStats.avg_policy_loss ?? data.avg_policy_loss,
      avg_value_loss: episodeStats.avg_value_loss ?? data.avg_value_loss,
      avg_entropy: episodeStats.avg_entropy ?? data.avg_entropy
    })
    console.log(`[EpisodeHistory] Saved final episode ${lastEpisode} with ${currentEpisodeSteps.value.length} steps`)
    currentEpisodeSteps.value = []
  }

  // Close SSE
  if (trainingWs.value) {
    trainingWs.value.close()
    trainingWs.value = null
  }

  // Stop polling
  if (statusInterval) {
    clearInterval(statusInterval)
    statusInterval = null
  }

  const status = data.status || 'completed'

	  if (status === 'completed') {
	    addLog('success', '训练完成！')
	    ElMessage.success('训练完成')
	    loadPortfolioModels(true)
  } else if (status === 'failed') {
    addLog('error', `训练失败: ${data.message || '未知错误'}`)
    ElMessage.error(`训练失败: ${data.message || '未知错误'}`)
  } else {
    addLog('info', '训练已停止')
    ElMessage.info('训练已停止')
  }
}

/**
 * Add log entry
 */
const addLog = (type, message) => {
  const now = new Date()
  const time = `${now.getHours().toString().padStart(2, '0')}:${now.getMinutes().toString().padStart(2, '0')}:${now.getSeconds().toString().padStart(2, '0')}`
  trainingLogs.value.push({
    type,
    time,
    message
  })

  // Auto-scroll to bottom
  nextTick(() => {
    if (logsContainer.value) {
      logsContainer.value.scrollTop = logsContainer.value.scrollHeight
    }
  })
}

/**
 * Clear training logs
 */
const clearLogs = () => {
  trainingLogs.value = []
}

const parseStockCodes = (text) => {
  if (!text) return []
  return text
    .split(/[,\n\r]+/)
    .map(s => s.trim())
    .filter(s => s.length > 0)
}

const scoreStocks = async () => {
  if (!scoringConfig.value.model_path) {
    ElMessage.warning('请选择模型')
    return
  }

  const stockCodes = parseStockCodes(scoringStockCodesText.value)
  if (stockCodes.length === 0) {
    ElMessage.warning('请输入股票代码')
    return
  }

  scoring.value = true
  try {
    const result = await portfolioApi.scoreStocks({
      stock_codes: stockCodes,
      model_path: scoringConfig.value.model_path,
      seq_length: scoringConfig.value.seq_length
    })

    scoringResults.value = result
    ElMessage.success('打分完成')
  } catch (error) {
    console.error('Failed to score stocks:', error)
    ElMessage.error('打分失败')
  } finally {
    scoring.value = false
  }
}

const getRecommendation = async () => {
  if (!recommendConfig.value.model_path) {
    ElMessage.warning('请选择模型')
    return
  }

  const stockCodes = parseStockCodes(recommendStockCodesText.value)
  if (stockCodes.length === 0) {
    ElMessage.warning('请输入股票代码')
    return
  }

  recommending.value = true
  try {
    const result = await portfolioApi.getRecommendation({
      stock_codes: stockCodes,
      model_path: recommendConfig.value.model_path,
      initial_cash: recommendConfig.value.initial_cash,
      risk_tolerance: recommendConfig.value.risk_tolerance
    })

    recommendationResult.value = result
    ElMessage.success('推荐生成成功')
  } catch (error) {
    console.error('Failed to get recommendation:', error)
    ElMessage.error('获取推荐失败')
  } finally {
    recommending.value = false
  }
}

const startBacktest = async () => {
  if (!backtestConfig.value.model_path) {
    ElMessage.warning('请选择模型')
    return
  }

  if (backtestStockPool.value.length === 0) {
    ElMessage.warning('请添加回测股票')
    return
  }

  backtesting.value = true
  try {
    backtestConfig.value.stock_pool = backtestStockPool.value
    backtestConfig.value.start_date = backtestStartDate.value
    backtestConfig.value.end_date = backtestEndDate.value

    const result = await portfolioApi.startBacktest(backtestConfig.value)
    backtestResult.value = result
    ElMessage.success('回测已启动')
  } catch (error) {
    console.error('Failed to start backtest:', error)
    ElMessage.error('启动回测失败')
  } finally {
    backtesting.value = false
  }
}

const useModel = (model) => {
  scoringConfig.value.model_path = model.path
  recommendConfig.value.model_path = model.path
  backtestConfig.value.model_path = model.path
  ElMessage.success(`已选择模型: ${model.name}`)
}

// Utility functions
const formatNumber = (value) => {
  if (value >= 100000000) {
    return (value / 100000000).toFixed(2) + '亿'
  }
  if (value >= 10000) {
    return (value / 10000).toFixed(2) + '万'
  }
  return value?.toLocaleString() || '0'
}

const formatCurrency = (value) => {
  return new Intl.NumberFormat('zh-CN', {
    style: 'currency',
    currency: 'CNY',
    minimumFractionDigits: 2
  }).format(value)
}

const formatFileSize = (bytes) => {
  if (bytes < 1024) return bytes + ' B'
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(2) + ' KB'
  return (bytes / (1024 * 1024)).toFixed(2) + ' MB'
}

const getWeightColor = (percent) => {
  if (percent >= 20) return '#22c55e'
  if (percent >= 10) return '#6366f1'
  if (percent >= 5) return '#f59e0b'
  return '#94a3b8'
}

const runAfterInitialPaint = (callback) => {
  window.setTimeout(() => {
    if ('requestIdleCallback' in window) {
      window.requestIdleCallback(callback, { timeout: 1500 })
    } else {
      callback()
    }
  }, 300)
}

watch(activeTab, (tab) => {
  if (['backtest', 'models'].includes(tab)) {
    loadPortfolioModels()
  }
})

const formatOptionalPercent = (value) => {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '-'
  return `${(Number(value) * 100).toFixed(2)}%`
}

const inferMarket = (code) => {
  const normalized = String(code || '')
  if (normalized.startsWith('6')) return '沪市'
  if (normalized.startsWith('0') || normalized.startsWith('3')) return '深市'
  if (normalized.startsWith('5')) return 'ETF/沪'
  if (normalized.startsWith('1')) return 'ETF/深'
  return '未知'
}

const getSessionWeights = (key, fallback = {}) => {
  const sessionValue = currentSession.value?.[key]
  if (sessionValue && Object.keys(sessionValue).length > 0) return sessionValue
  return fallback
}

const currentWeightsForDisplay = computed(() => {
  return getSessionWeights('current_weights', currentWeights.value || {})
})

const currentTargetWeightsForDisplay = computed(() => {
  return getSessionWeights('current_target_weights', {})
})

const currentWeightDeltaForDisplay = computed(() => {
  return getSessionWeights('current_weight_delta', {})
})

const currentHoldingsForDisplay = computed(() => {
  return getSessionWeights('current_holdings', {})
})

const currentCashRatio = computed(() => normalizeCashRatio(currentSession.value?.cash_ratio ?? 0))

const currentL1WeightChange = computed(() => {
  const explicit = normalizeOptionalRatio(currentSession.value?.current_l1_weight_change)
  if (explicit !== null) return explicit
  return Object.values(currentWeightDeltaForDisplay.value || {})
    .reduce((sum, v) => sum + Math.abs(Number(v) || 0), 0)
})

const currentHHI = computed(() => {
  const weights = Object.values(currentWeightsForDisplay.value || {})
    .map(Number)
    .filter(v => Number.isFinite(v) && v > 0)
  return weights.reduce((sum, w) => sum + w * w, 0)
})

const currentEffectivePositions = computed(() => {
  return currentHHI.value > 0 ? 1 / currentHHI.value : 0
})

const currentPositionRows = computed(() => {
  const codes = new Set([
    ...Object.keys(currentWeightsForDisplay.value || {}),
    ...Object.keys(currentTargetWeightsForDisplay.value || {}),
    ...Object.keys(currentWeightDeltaForDisplay.value || {}),
    ...Object.keys(currentHoldingsForDisplay.value || {})
  ])

  return Array.from(codes).map(code => {
    const weight = Number(currentWeightsForDisplay.value?.[code] || 0)
    const targetWeight = Number(currentTargetWeightsForDisplay.value?.[code] || 0)
    const delta = Number(currentWeightDeltaForDisplay.value?.[code] ?? (targetWeight - weight))
    const shares = Number(currentHoldingsForDisplay.value?.[code] || 0)
    let action = '持有'
    if (shares <= 0 && targetWeight <= 0.001) action = '空仓'
    else if (Math.abs(delta) < 0.005) action = '基本不动'
    else if (weight <= 0.001 && targetWeight > 0.001) action = '新开'
    else if (targetWeight <= 0.001 && weight > 0.001) action = '清仓'
    else action = delta > 0 ? '加仓' : '减仓'
    return {
      code,
      name: getStockName(code),
      market: inferMarket(code),
      weight,
      targetWeight,
      delta,
      shares,
      action
    }
  }).sort((a, b) => Math.max(b.weight, b.targetWeight) - Math.max(a.weight, a.targetWeight))
})

const topHoldings = computed(() => {
  return currentPositionRows.value
    .filter(row => row.weight > 0.001 || row.shares > 0)
    .slice(0, 8)
})

const recentBehavior = computed(() => {
  const recent = episodeHistory.value.slice(-20)
  const avg = (key) => {
    const vals = recent.map(ep => ep[key]).filter(v => Number.isFinite(Number(v)))
    return vals.length ? vals.reduce((s, v) => s + Number(v), 0) / vals.length : null
  }
  const rebalanceFrequency = avg('rebalance_frequency') ?? avg('trade_frequency') ?? 0
  const actualTradeFrequency = avg('actual_trade_frequency')
  const avgTurnover = avg('avg_turnover')
  const avgL1WeightChange = avg('avg_l1_weight_change')
  let note = '旧 session 可能只有重平衡触发率，无法完整区分真实成交和目标权重变化。'
  if (actualTradeFrequency !== null || avgTurnover !== null) {
    if ((actualTradeFrequency ?? 0) > 0.8 || (avgTurnover ?? 0) > 0.2) {
      note = '最近表现为高频实际成交/高换手，需要关注交易成本和策略稳定性。'
    } else if (rebalanceFrequency > 0.8 && (actualTradeFrequency ?? 0) < 0.3) {
      note = '目标权重频繁变化，但真实成交不一定频繁，更像频繁重平衡意图。'
    } else if (currentCashRatio.value > 0.8) {
      note = '当前偏现金防守。'
    } else if (currentCashRatio.value < 0.1) {
      note = '当前低现金、接近满仓。'
    } else {
      note = '当前交易节奏相对均衡。'
    }
  }
  return {
    rebalanceFrequency,
    actualTradeFrequency,
    avgTurnover,
    avgL1WeightChange,
    note
  }
})

const strategyProfileConclusion = computed(() => {
  const top = topHoldings.value.slice(0, 3).map(item => item.name || item.code).join('/')
  const cash = currentCashRatio.value
  const hhi = currentHHI.value
  const l1 = currentL1WeightChange.value
  const cashLabel = cash > 0.8 ? '现金防守' : cash < 0.1 ? '低现金满仓' : '现金适中'
  const concentrationLabel = hhi > 0.25 ? '集中持仓' : hhi > 0.12 ? '中等集中' : '分散持仓'
  const tradeLabel = l1 > 0.5 ? '大幅重平衡' : l1 > 0.1 ? '小幅调仓' : '基本不动'
  return `${cashLabel}，${concentrationLabel}，当前${tradeLabel}${top ? `；主要持仓 ${top}` : ''}`
})

// Lifecycle
onMounted(() => {
  runAfterInitialPaint(loadTrainingSessions)
})

onUnmounted(() => {
  if (statusInterval) {
    clearInterval(statusInterval)
  }
  if (trainingWs.value) {
    trainingWs.value.close()
    trainingWs.value = null
  }
})
</script>

<style scoped>
.portfolio-page {
  padding: 20px;
}

.portfolio-tabs {
  margin-top: 20px;
}

.page-header {
  margin-bottom: 20px;
}

.page-header h1 {
  margin: 0 0 8px 0;
  font-size: 24px;
  color: #f1f5f9;
}

.page-header p {
  margin: 0;
  color: #94a3b8;
  font-size: 14px;
}

.stock-pool-list {
  margin-top: 8px;
  padding: 8px;
  background: #0f172a;
  border-radius: 6px;
  max-height: 120px;
  overflow-y: auto;
}

.stock-pool-list .el-tag {
  background: #1e293b;
  border-color: #334155;
}

.card {
  background: #1e293b;
  border-radius: 8px;
  padding: 20px;
  margin-bottom: 20px;
}

.card-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 20px;
}

.card-header h3 {
  margin: 0;
  font-size: 16px;
  color: #f1f5f9;
}

.header-left {
  display: flex;
  align-items: center;
  gap: 12px;
}

.chart-actions {
  display: flex;
  align-items: center;
  gap: 8px;
}

.ma-toggle {
  min-width: 58px;
  font-weight: 700;
  letter-spacing: 0;
}

.grid {
  display: grid;
  gap: 20px;
}

.grid-2 {
  grid-template-columns: repeat(2, 1fr);
}

.grid-3 {
  grid-template-columns: repeat(3, 1fr);
}

.grid-4 {
  grid-template-columns: repeat(4, 1fr);
}

.stat-card {
  background: #334155;
  border-radius: 8px;
  padding: 16px;
  text-align: center;
}

.stat-value {
  font-size: 24px;
  font-weight: bold;
  color: #f1f5f9;
}

.stat-label {
  font-size: 12px;
  color: #94a3b8;
  margin-top: 4px;
}

.stat-card.positive .stat-value {
  color: #22c55e;
}

.stat-card.negative .stat-value {
  color: #ef4444;
}

.status-badge {
  padding: 4px 12px;
  border-radius: 12px;
  font-size: 12px;
  font-weight: 500;
}

.status-badge.pending {
  background: #475569;
  color: #94a3b8;
}

.status-badge.running {
  background: #6366f1;
  color: #fff;
}

.status-badge.running_backtests {
  background: #6366f1 !important;
  color: #fff !important;
}

.status-badge.started {
  background: #f59e0b;
  color: #fff;
}

.status-badge.completed {
  background: #22c55e;
  color: #fff;
}

.status-badge.failed,
.status-badge.stopped,
.status-badge.stale {
  background: #ef4444;
  color: #fff;
}

.status-badge.cancelled {
  background: #f97316;
  color: #fff;
}

.status-badge.paused {
  background: #eab308;
  color: #fff;
}

.progress-container {
  margin-top: 16px;
}

.progress-label {
  display: flex;
  justify-content: space-between;
  margin-bottom: 8px;
  font-size: 12px;
  color: #94a3b8;
}

.chart-container {
  background: #0f172a;
  border-radius: 8px;
  padding: 16px;
}

.text-green {
  color: #22c55e;
}

.text-red {
  color: #ef4444;
}

.text-blue {
  color: #6366f1;
}

.text-purple {
  color: #a855f7;
}

.stat-desc {
  font-size: 11px;
  color: #64748b;
  margin-top: 4px;
}

.panel-subtitle {
  margin: 6px 0 0;
  color: #cbd5e1;
  font-size: 13px;
}

.strategy-metrics {
  margin-bottom: 16px;
}

.strategy-layout {
  display: grid;
  grid-template-columns: minmax(0, 1.3fr) minmax(260px, 0.7fr);
  gap: 16px;
  margin-bottom: 16px;
}

.strategy-panel {
  background: #0f172a;
  border: 1px solid #334155;
  border-radius: 8px;
  padding: 14px;
}

.section-title {
  color: #f1f5f9;
  font-size: 13px;
  font-weight: 600;
  margin-bottom: 10px;
}

.holding-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.holding-row {
  display: grid;
  grid-template-columns: 150px minmax(120px, 1fr) 64px;
  align-items: center;
  gap: 10px;
}

.holding-main {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.holding-code {
  color: #f8fafc;
  font-family: 'Consolas', 'Monaco', monospace;
  font-size: 13px;
  font-weight: 600;
}

.holding-code-sub {
  color: #94a3b8;
  font-family: 'Consolas', 'Monaco', monospace;
  font-size: 11px;
}

.holding-meta {
  color: #64748b;
  font-size: 11px;
}

.holding-bar {
  height: 8px;
  background: #1e293b;
  border-radius: 999px;
  overflow: hidden;
}

.holding-bar span {
  display: block;
  height: 100%;
  background: #38bdf8;
  border-radius: inherit;
}

.holding-weight {
  color: #cbd5e1;
  font-size: 12px;
  text-align: right;
}

.behavior-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
}

.behavior-grid > div {
  background: #1e293b;
  border-radius: 6px;
  padding: 10px;
}

.metric-label {
  display: block;
  color: #94a3b8;
  font-size: 11px;
  margin-bottom: 4px;
}

.behavior-grid strong {
  color: #f8fafc;
  font-size: 14px;
}

.behavior-note {
  margin: 12px 0 0;
  color: #94a3b8;
  font-size: 12px;
  line-height: 1.5;
}

.strategy-table {
  margin-top: 8px;
}

.strategy-table-note {
  margin: 4px 0 8px;
  color: #94a3b8;
  font-size: 12px;
  line-height: 1.5;
}

.asset-cell {
  display: flex;
  flex-direction: column;
  gap: 2px;
  line-height: 1.25;
}

.asset-name {
  color: #f8fafc;
  font-weight: 600;
}

.asset-code {
  color: #94a3b8;
  font-family: 'Consolas', 'Monaco', monospace;
  font-size: 11px;
}

/* SSE connection status indicator */
.connection-status {
  display: flex;
  align-items: center;
  gap: 8px;
}

.status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  display: inline-block;
}

.status-dot.connected {
  background: #22c55e;
  box-shadow: 0 0 8px rgba(34, 197, 94, 0.5);
}

.status-dot.connecting {
  background: #f59e0b;
  animation: pulse 1.5s infinite;
}

.status-dot.fallback {
  background: #64748b;
}

.status-text {
  font-size: 12px;
  color: #94a3b8;
}

@keyframes pulse {
  0%, 100% {
    opacity: 1;
  }
  50% {
    opacity: 0.5;
  }
}

/* Training logs */
.logs-container {
  background: #0f172a;
  border-radius: 8px;
  padding: 12px;
  max-height: 200px;
  overflow-y: auto;
  font-family: 'Consolas', 'Monaco', monospace;
  font-size: 12px;
}

.log-entry {
  display: flex;
  gap: 8px;
  padding: 4px 0;
  border-bottom: 1px solid #1e293b;
}

.log-entry:last-child {
  border-bottom: none;
}

.log-time {
  color: #64748b;
  min-width: 60px;
}

.log-content {
  flex: 1;
}

.log-entry.info .log-content {
  color: #94a3b8;
}

.log-entry.success .log-content {
  color: #22c55e;
}

.log-entry.warning .log-content {
  color: #f59e0b;
}

.log-entry.error .log-content {
  color: #ef4444;
}

/* Element Plus overrides */
:deep(.el-form-item__label) {
  color: #94a3b8;
}

:deep(.el-input__wrapper),
:deep(.el-textarea__inner),
:deep(.el-select .el-input__wrapper) {
  background: #334155;
  border-color: #475569;
}

:deep(.el-input__inner) {
  color: #f1f5f9;
}

:deep(.el-table) {
  background: #1e293b;
  color: #f1f5f9;
}

:deep(.el-table th.el-table__cell) {
  background: #334155;
  color: #94a3b8;
}

:deep(.el-table tr) {
  background: #1e293b;
}

:deep(.el-table td.el-table__cell) {
  border-color: #334155;
}

:deep(.el-table--enable-row-hover .el-table__body tr:hover > td) {
  background: #334155 !important;
}

:deep(.el-tabs__item) {
  color: #94a3b8;
}

:deep(.el-tabs__item.is-active) {
  color: #6366f1;
}

:deep(.el-tabs__active-bar) {
  background: #6366f1;
}

:deep(.el-progress-bar__outer) {
  background: #334155;
}

:deep(.el-divider__text) {
  background: #1e293b;
  color: #94a3b8;
}

/* Episode History Collapse */
.episode-history-collapse {
  background: #1e293b;
  border-radius: 8px;
  border: 1px solid #334155;
}

.episode-history-collapse :deep(.el-collapse-item__header) {
  background: #1e293b;
  color: #f1f5f9;
  border-bottom: 1px solid #334155;
  padding: 0 20px;
  height: 50px;
}

.episode-history-collapse :deep(.el-collapse-item__header:hover) {
  background: #334155;
}

.episode-history-collapse :deep(.el-collapse-item__wrap) {
  background: #1e293b;
  border-bottom: none;
}

.episode-history-collapse :deep(.el-collapse-item__content) {
  padding: 16px;
}

.collapse-title {
  display: flex;
  align-items: center;
  gap: 12px;
}

.collapse-title h3 {
  margin: 0;
  font-size: 16px;
  color: #f1f5f9;
}

.episode-count {
  font-size: 12px;
  color: #94a3b8;
  background: #334155;
  padding: 2px 8px;
  border-radius: 10px;
}

.episode-list :deep(.el-collapse) {
  border: none;
}

.episode-item :deep(.el-collapse-item__header) {
  background: #0f172a;
  border: 1px solid #334155;
  border-radius: 6px;
  margin-bottom: 8px;
  padding: 0 16px;
  height: auto;
  min-height: 48px;
  line-height: 1.4;
}

.episode-item :deep(.el-collapse-item__header:hover) {
  background: #1e293b;
  border-color: #475569;
}

.episode-item :deep(.el-collapse-item__wrap) {
  background: transparent;
  border: none;
}

.episode-item :deep(.el-collapse-item__content) {
  padding: 12px 0;
}

.episode-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  width: 100%;
  padding: 8px 0;
}

.episode-number {
  font-weight: 600;
  color: #f1f5f9;
  font-size: 14px;
}

.episode-stats {
  display: flex;
  gap: 16px;
  flex-wrap: wrap;
}

.episode-stats .stat-item {
  display: flex;
  align-items: center;
  gap: 4px;
}

.episode-stats .stat-label {
  color: #64748b;
  font-size: 12px;
}

.episode-stats .stat-value {
  color: #f1f5f9;
  font-size: 13px;
  font-weight: 500;
}

.episode-stats .stat-item.positive .stat-value {
  color: #22c55e;
}

.episode-stats .stat-item.negative .stat-value {
  color: #ef4444;
}

.episode-detail {
  background: #0f172a;
  border-radius: 6px;
  padding: 12px;
  border: 1px solid #334155;
}

.episode-summary-grid {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 16px;
}

.episode-summary-item {
  background: #0f172a;
  border: 1px solid #334155;
  border-radius: 8px;
  padding: 10px 12px;
}

.episode-summary-item span {
  display: block;
  color: #94a3b8;
  font-size: 12px;
  margin-bottom: 5px;
}

.episode-summary-item strong {
  color: #f8fafc;
  font-size: 16px;
}

.benchmark-panel {
  background: #0f172a;
  border: 1px solid #334155;
  border-radius: 8px;
  padding: 14px;
  margin-bottom: 16px;
}

.benchmark-header {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 16px;
  margin-bottom: 12px;
}

.benchmark-header h4 {
  margin: 0 0 4px;
  color: #f8fafc;
  font-size: 14px;
}

.benchmark-header p {
  margin: 0;
  color: #94a3b8;
  font-size: 12px;
  line-height: 1.5;
}

.benchmark-summary {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 12px;
}

.benchmark-summary > div {
  background: #1e293b;
  border-radius: 6px;
  padding: 10px 12px;
}

.benchmark-summary span {
  display: block;
  color: #94a3b8;
  font-size: 12px;
  margin-bottom: 4px;
}

.benchmark-summary strong {
  font-size: 16px;
}

.benchmark-empty {
  color: #94a3b8;
  font-size: 13px;
  line-height: 1.6;
  padding: 16px;
  background: #1e293b;
  border-radius: 6px;
}

.rebalance-contribution-table {
  margin-top: 8px;
}

.positions-display {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}

.positions-display .el-tag {
  font-size: 11px;
}

.empty-positions {
  color: #64748b;
  font-size: 12px;
  font-style: italic;
}

.no-steps {
  text-align: center;
  color: #64748b;
  padding: 20px;
  font-size: 13px;
}
</style>
