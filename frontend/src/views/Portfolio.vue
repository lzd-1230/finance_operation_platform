<template>
  <div class="portfolio-page">
    <header class="page-header">
      <h1>组合交易 (Portfolio)</h1>
      <p>多股票组合训练、打分、权重推荐与回测</p>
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
                  >
                    <el-option
                      v-for="stock in availableStocks"
                      :key="stock.code"
                      :label="`${stock.code} ${stock.name ? '- ' + stock.name : ''} (${stock.row_count}条)`"
                      :value="stock.code"
                    >
                      <span>{{ stock.code }} - {{ stock.name || '未知' }}</span>
                      <span style="float: right; color: #94a3b8; font-size: 12px;">
                        {{ stock.row_count }}条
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
                <el-input-number v-model="trainingConfig.initial_cash" :step="100000" :min="100000" />
              </el-form-item>

              <el-divider content-position="left">训练设置</el-divider>

              <el-form-item label="训练回合数">
                <el-input-number v-model="trainingConfig.num_episodes" :min="100" :step="100" />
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

              <el-divider content-position="left">预训练模型</el-divider>

              <el-form-item label="预训练模型">
                <el-select
                  v-model="trainingConfig.pretrained_model_path"
                  placeholder="选择单股模型迁移（可选）"
                  clearable
                  style="width: 100%"
                  :loading="loadingModels"
                >
                  <el-option
                    v-for="model in availableModels"
                    :key="model.path"
                    :label="model.name"
                    :value="model.path"
                  />
                </el-select>
                <div style="color: #94a3b8; font-size: 12px; margin-top: 4px;">
                  从单股模型迁移权重到组合模型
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
                  <span v-if="currentSession" class="status-badge" :class="currentSession.status || 'pending'">
                    {{ statusMap[currentSession.status] || '未开始' }}
                  </span>
                </div>
                <!-- WebSocket connection status indicator -->
                <div v-if="isTraining" class="connection-status">
                  <span v-if="wsConnected" class="status-dot connected" title="WebSocket已连接"></span>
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
              </div>
              <div class="chart-container" style="height: 300px;">
                <v-chart :option="rewardChartOption" autoresize />
              </div>
            </div>

            <!-- Training Visualization Grid -->
            <div class="grid grid-2" style="margin-top: 20px;">
              <!-- Asset Curve Chart -->
              <div class="card">
                <div class="card-header">
                  <h3>资产曲线</h3>
                </div>
                <div class="chart-container" style="height: 250px;">
                  <v-chart :option="assetChartOption" autoresize />
                </div>
              </div>

              <!-- Drawdown Chart -->
              <div class="card">
                <div class="card-header">
                  <h3>回撤曲线</h3>
                </div>
                <div class="chart-container" style="height: 250px;">
                  <v-chart :option="drawdownChartOption" autoresize />
                </div>
              </div>
            </div>

            <!-- Position Weight Chart -->
            <div class="card" style="margin-top: 20px;">
              <div class="card-header">
                <h3>持仓权重分布</h3>
              </div>
              <div class="grid grid-2">
                <div class="chart-container" style="height: 280px;">
                  <v-chart :option="weightPieOption" autoresize />
                </div>
                <div>
                  <h4 style="color: #94a3b8; margin-bottom: 12px;">权重详情</h4>
                  <el-table :data="weightDetailData" size="small" stripe>
                    <el-table-column prop="code" label="股票代码" />
                    <el-table-column prop="weight" label="权重">
                      <template #default="{ row }">
                        <span :class="row.weight >= 0.1 ? 'text-green' : ''">
                          {{ (row.weight * 100).toFixed(1) }}%
                        </span>
                      </template>
                    </el-table-column>
                    <el-table-column prop="value" label="市值">
                      <template #default="{ row }">
                        {{ formatNumber(row.value) }}
                      </template>
                    </el-table-column>
                  </el-table>
                </div>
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

        <!-- Training Sessions History -->
        <div class="card" style="margin-top: 24px;">
          <div class="card-header">
            <h3>训练历史</h3>
            <el-button size="small" @click="loadTrainingSessions">刷新</el-button>
          </div>
          <el-table :data="trainingSessions" border stripe size="small" style="font-size: 13px;">
            <el-table-column label="会话ID" width="180">
              <template #default="{ row }">
                <span :title="row.session_id" style="font-family: monospace; font-size: 12px;">
                  {{ row.session_id?.length > 20 ? row.session_id.slice(0, 20) + '...' : row.session_id }}
                </span>
              </template>
            </el-table-column>
            <el-table-column label="状态" width="100">
              <template #default="{ row }">
                <span class="status-badge" :class="row.status || 'pending'">
                  {{ statusMap[row.status] || row.status || '未知' }}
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
      <el-tab-pane label="股票打分" name="scoring">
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
      <el-tab-pane label="权重推荐" name="recommendation">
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
                <el-radio-button label="low">保守 (高现金缓冲)</el-radio-button>
                <el-radio-button label="medium">平衡</el-radio-button>
                <el-radio-button label="high">激进 (低现金缓冲)</el-radio-button>
              </el-radio-group>
            </el-form-item>

            <el-form-item label="初始资金">
              <el-input-number v-model="recommendConfig.initial_cash" :step="100000" :min="100000" />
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
                >
                  <el-option
                    v-for="stock in availableStocks"
                    :key="stock.code"
                    :label="`${stock.code} ${stock.name ? '- ' + stock.name : ''}`"
                    :value="stock.code"
                  >
                    <span>{{ stock.code }} - {{ stock.name || '未知' }}</span>
                    <span style="float: right; color: #94a3b8; font-size: 12px;">
                      {{ stock.row_count }}条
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
              <el-input-number v-model="backtestConfig.initial_cash" :step="100000" :min="100000" />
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
              <div class="stat-card">
                <div class="stat-value">{{ backtestResult.status }}</div>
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
            <el-button size="small" @click="loadPortfolioModels">刷新</el-button>
          </div>

          <el-table :data="portfolioModels" border stripe>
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
  </div>
</template>

<script setup>
import { ref, computed, onMounted, onUnmounted, nextTick } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import VChart from 'vue-echarts'
import { use } from 'echarts/core'
import { CanvasRenderer } from 'echarts/renderers'
import { LineChart, BarChart } from 'echarts/charts'
import {
  TitleComponent,
  TooltipComponent,
  LegendComponent,
  GridComponent,
  DataZoomComponent
} from 'echarts/components'
import {
  portfolioApi,
  dataApi,
  modelsApi,
  createPortfolioTrainingWebSocket
} from '../api/index'

use([
  CanvasRenderer,
  LineChart,
  BarChart,
  TitleComponent,
  TooltipComponent,
  LegendComponent,
  GridComponent,
  DataZoomComponent
])

// Tab management
const activeTab = ref('training')

// Stock data
const availableStocks = ref([])
const loadingStocks = ref(false)

// Training config
const trainingConfig = ref({
  stock_pool: [],
  min_stocks: 0,  // 0 = allow empty position
  max_stocks: 0,  // 0 = auto-calculate from pool size
  initial_cash: 1000000.0,
  num_episodes: 1000,
  pretrained_model_path: null,
  use_curriculum: true,
  variable_context: false
})

const stockPool = ref([])
const selectedStockToAdd = ref([])
const starting = ref(false)
const isTraining = ref(false)
const currentSession = ref(null)
const rewardHistory = ref([])

// Training sessions history
const trainingSessions = ref([])
const loadingTrainingSessions = ref(false)

// Available models for transfer learning
const availableModels = ref([])
const loadingModels = ref(false)

// Portfolio models
const portfolioModels = ref([])
const loadingPortfolioModels = ref(false)

// Status polling interval (fallback)
let statusInterval = null
let sessionId = null

// WebSocket management
const trainingWs = ref(null)
const wsConnected = ref(false)
const wsReconnectAttempts = ref(0)
const wsUsingFallback = ref(false)
const trainingLogs = ref([])
const logsContainer = ref(null)

// Status mapping
const statusMap = {
  running: '运行中',
  completed: '已完成',
  failed: '失败',
  stopped: '已停止',
  pending: '未开始',
  cancelled: '已取消',
  paused: '已暂停'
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
  initial_cash: 1000000.0,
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
  initial_cash: 1000000.0,
  stock_pool: []
})
const backtestStockPool = ref([])
const selectedBacktestStockToAdd = ref([])
const backtestStartDate = ref(null)
const backtestEndDate = ref(null)
const backtesting = ref(false)
const backtestResult = ref(null)

// Training progress
const trainingProgress = computed(() => {
  if (!currentSession.value) return 0
  const progress = (currentSession.value.episode / currentSession.value.total_episodes) * 100
  return Math.min(100, Math.max(0, progress))
})

// Reward chart option
const rewardChartOption = computed(() => {
  const rewards = rewardHistory.value
  return {
    backgroundColor: 'transparent',
    title: {
      text: 'Episode 奖励',
      textStyle: { color: '#94a3b8', fontSize: 14 }
    },
    tooltip: {
      trigger: 'axis',
      formatter: params => {
        return `${params[0].axisValue}<br/>${params[0].marker} 奖励: ${params[0].value?.toFixed(2) || 0}`
      }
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
    series: [{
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
  }
})

// Asset curve chart (simulated during training)
const assetChartOption = computed(() => {
  // Generate simulated asset curve from reward history
  const rewards = rewardHistory.value
  const initialValue = trainingConfig.value.initial_cash || 1000000
  const assetValues = [initialValue]

  for (let i = 0; i < rewards.length; i++) {
    const change = rewards[i] * 10000 // Scale reward to value change
    assetValues.push(assetValues[assetValues.length - 1] * (1 + change / initialValue))
  }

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

// Drawdown chart
const drawdownChartOption = computed(() => {
  const rewards = rewardHistory.value
  const initialValue = trainingConfig.value.initial_cash || 1000000
  const assetValues = [initialValue]

  for (let i = 0; i < rewards.length; i++) {
    const change = rewards[i] * 10000
    assetValues.push(assetValues[assetValues.length - 1] * (1 + change / initialValue))
  }

  // Calculate drawdown
  const peakValues = assetValues.map((v, i) => Math.max(...assetValues.slice(0, i + 1)))
  const drawdowns = assetValues.map((v, i) => {
    if (peakValues[i] === 0) return 0
    return (v - peakValues[i]) / peakValues[i] * 100
  })

  return {
    backgroundColor: 'transparent',
    title: {
      text: '回撤比例 (%)',
      textStyle: { color: '#94a3b8', fontSize: 14 }
    },
    tooltip: {
      trigger: 'axis',
      formatter: params => {
        return `${params[0].axisValue}<br/>${params[0].marker} 回撤: ${(params[0].value || 0).toFixed(2)}%`
      }
    },
    grid: { left: '3%', right: '4%', bottom: '15%', containLabel: true },
    xAxis: {
      type: 'category',
      data: drawdowns.map((_, i) => i.toString()),
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' }
    },
    yAxis: {
      type: 'value',
      max: 0,
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8', formatter: '{value}%' },
      splitLine: { lineStyle: { color: '#334155', type: 'dashed' } }
    },
    series: [{
      name: '回撤',
      type: 'line',
      data: drawdowns,
      smooth: true,
      lineStyle: { color: '#ef4444', width: 2 },
      areaStyle: {
        color: {
          type: 'linear',
          x: 0, y: 0, x2: 0, y2: 1,
          colorStops: [
            { offset: 0, color: 'rgba(239, 68, 68, 0.3)' },
            { offset: 1, color: 'rgba(239, 68, 68, 0.05)' }
          ]
        }
      }
    }]
  }
})

// Weight pie chart
const weightPieOption = computed(() => {
  const weights = weightDetailData.value
  const colors = ['#6366f1', '#22c55e', '#f59e0b', '#ef4444', '#8b5cf6', '#06b6d4', '#ec4899']

  return {
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'item',
      formatter: params => {
        return `${params.name}<br/>权重: ${(params.value * 100).toFixed(1)}%`
      }
    },
    series: [{
      type: 'pie',
      radius: ['40%', '70%'],
      center: ['50%', '50%'],
      avoidLabelOverlap: false,
      itemStyle: {
        borderRadius: 6,
        borderColor: '#1e293b',
        borderWidth: 2
      },
      label: {
        show: true,
        color: '#94a3b8',
        formatter: '{b}: {d}%'
      },
      data: weights.map((w, i) => ({
        name: w.code,
        value: w.weight,
        itemStyle: { color: colors[i % colors.length] }
      }))
    }]
  }
})

// Weight detail data
const weightDetailData = computed(() => {
  const totalWeight = stockPool.value.length || 1
  return stockPool.value.map((stock, i) => ({
    code: stock.code,
    weight: 1 / totalWeight,
    value: (trainingConfig.value.initial_cash || 1000000) / totalWeight
  }))
})

// Return distribution chart
const returnDistributionOption = computed(() => {
  const rewards = rewardHistory.value
  // Convert rewards to daily returns (scaled)
  const dailyReturns = rewards.map(r => r * 10)

  // Create histogram bins
  const min = Math.min(...dailyReturns, -5)
  const max = Math.max(...dailyReturns, 5)
  const binCount = 20
  const binWidth = (max - min) / binCount

  const bins = Array(binCount).fill(0)
  const binLabels = []

  for (let i = 0; i < binCount; i++) {
    const binStart = min + i * binWidth
    const binEnd = binStart + binWidth
    binLabels.push(`${binStart.toFixed(1)}%~${binEnd.toFixed(1)}%`)

    dailyReturns.forEach(r => {
      if (r >= binStart && r < binEnd) {
        bins[i]++
      }
    })
  }

  return {
    backgroundColor: 'transparent',
    title: {
      text: '奖励分布',
      textStyle: { color: '#94a3b8', fontSize: 14 }
    },
    tooltip: {
      trigger: 'axis',
      formatter: params => {
        return `${params[0].axisValue}<br/>次数: ${params[0].value}`
      }
    },
    grid: { left: '3%', right: '4%', bottom: '15%', containLabel: true },
    xAxis: {
      type: 'category',
      data: binLabels,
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
      type: 'bar',
      data: bins,
      itemStyle: {
        color: params => {
          const value = params.value
          if (value > bins[0] * 1.5) return '#22c55e'
          if (value < bins[0] * 0.5) return '#ef4444'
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
const loadStocks = async () => {
  loadingStocks.value = true
  try {
    // Use listFiles() to get downloaded stocks with row_count metadata
    const result = await dataApi.listFiles()
    availableStocks.value = result.files || []
  } catch (error) {
    console.error('Failed to load stocks:', error)
    ElMessage.error('加载股票列表失败')
  } finally {
    loadingStocks.value = false
  }
}

const loadModels = async () => {
  loadingModels.value = true
  try {
    const result = await modelsApi.list()
    // API returns array directly (like Training.vue)
    availableModels.value = Array.isArray(result) ? result : (result.models || [])
  } catch (error) {
    console.error('Failed to load models:', error)
  } finally {
    loadingModels.value = false
  }
}

const loadPortfolioModels = async () => {
  loadingPortfolioModels.value = true
  try {
    const result = await portfolioApi.listModels()
    portfolioModels.value = result.models || []
  } catch (error) {
    console.error('Failed to load portfolio models:', error)
    ElMessage.error('加载组合模型失败')
  } finally {
    loadingPortfolioModels.value = false
  }
}

/**
 * Load training sessions history
 */
const loadTrainingSessions = async () => {
  loadingTrainingSessions.value = true
  try {
    const result = await portfolioApi.listSessions()
    trainingSessions.value = result.sessions || []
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

    // Load metrics for this session
    const metricsResult = await portfolioApi.getMetrics(session.session_id)

    // Update reward history from metrics
    if (metricsResult.rewards && Array.isArray(metricsResult.rewards)) {
      rewardHistory.value = metricsResult.rewards
    } else {
      rewardHistory.value = []
    }

    ElMessage.success(`已切换到会话: ${session.session_id}`)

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
    trainingLogs.value = []

    ElMessage.success('训练已恢复')

    // Reset WebSocket state
    wsReconnectAttempts.value = 0
    wsConnected.value = false
    wsUsingFallback.value = false

    // Connect WebSocket for real-time updates
    connectPortfolioTrainingWebSocket(sessionId)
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
    isTraining.value = true
    rewardHistory.value = []
    trainingLogs.value = []

    ElMessage.success(`训练已启动，Session ID: ${sessionId}`)

    // Reset WebSocket state
    wsReconnectAttempts.value = 0
    wsConnected.value = false
    wsUsingFallback.value = false

    // Connect WebSocket for real-time updates
    connectPortfolioTrainingWebSocket(sessionId)
  } catch (error) {
    console.error('Failed to start training:', error)
    ElMessage.error('启动训练失败')
  } finally {
    starting.value = false
  }
}

const stopTraining = async () => {
  if (!sessionId) return

  // Close WebSocket connection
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
  addLog('info', 'WebSocket 连接失败，切换到轮询模式')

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
 * Connect to Portfolio Training WebSocket
 */
const connectPortfolioTrainingWebSocket = (id) => {
  trainingWs.value = createPortfolioTrainingWebSocket(id, {
    onOpen: () => {
      console.log('[Portfolio Training] WebSocket connected')
      wsConnected.value = true
      wsReconnectAttempts.value = 0
      wsUsingFallback.value = false
      addLog('success', 'WebSocket 已连接，实时训练中...')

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
      console.log('[Portfolio Training] WebSocket complete:', data)
      wsConnected.value = false
      handleTrainingComplete(data)
    },
    onError: (error) => {
      console.error('[Portfolio Training] WebSocket error:', error)
      wsConnected.value = false
      addLog('error', `WebSocket 错误: ${error.message || '未知错误'}`)
    },
    onClose: (event) => {
      console.log('[Portfolio Training] WebSocket closed:', event.code, event.reason)
      wsConnected.value = false
      if (isTraining.value) {
        addLog('warning', 'WebSocket 连接断开，尝试重连...')
      }
    },
    onReconnecting: (attempt, maxAttempts) => {
      wsReconnectAttempts.value = attempt
      addLog('warning', `WebSocket 重连中 (${attempt}/${maxAttempts})...`)
      if (attempt >= 3 && !statusInterval) {
        // Start fallback polling after multiple failed reconnect attempts
        startStatusPolling()
      }
    }
  })
}

/**
 * Handle WebSocket progress messages
 * @param {Object} data - Progress data from WebSocket
 */
const handleTrainingMessage = (data) => {
  // Update session status
  currentSession.value = {
    ...currentSession.value,
    ...data,
    status: data.status || currentSession.value.status
  }

  // Add to reward history
  if (data.current_reward !== undefined) {
    // Only add if it's a new value (not duplicate)
    const lastReward = rewardHistory.value[rewardHistory.value.length - 1]
    if (lastReward !== data.current_reward) {
      rewardHistory.value.push(data.current_reward)
    }
  }

  // Log progress
  if (data.episode !== undefined) {
    addLog('info', `Episode ${data.episode}/${data.total_episodes} | 奖励: ${data.current_reward?.toFixed(2) || 0} | 最佳: ${data.best_reward?.toFixed(2) || 0} | 阶段: ${data.curriculum_phase || 'A'}`)
  }
}

/**
 * Handle training completion via WebSocket
 * @param {Object} data - Completion data
 */
const handleTrainingComplete = (data) => {
  isTraining.value = false

  // Close WebSocket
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
    loadPortfolioModels()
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

// Lifecycle
onMounted(() => {
  loadStocks()
  loadModels()
  loadPortfolioModels()
  loadTrainingSessions()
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

.status-badge.completed {
  background: #22c55e;
  color: #fff;
}

.status-badge.failed,
.status-badge.stopped {
  background: #ef4444;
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

/* WebSocket connection status indicator */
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
</style>
