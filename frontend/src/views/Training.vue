<template>
  <div class="training-page">
    <header class="page-header">
      <h1>训练控制</h1>
      <p>配置参数并监控训练进度</p>
    </header>

    <el-tabs v-model="activeMainTab" class="training-main-tabs">
      <el-tab-pane label="训练控制" name="training" />
      <el-tab-pane label="Benchmark评测" name="benchmark" />
      <el-tab-pane label="模型诊断" name="diagnostics" />
    </el-tabs>

    <template v-if="activeMainTab === 'training'">
    <div class="grid grid-3">
      <!-- Training Config -->
      <div class="card">
        <div class="card-header">
          <h3>
            训练配置 
            <span v-if="isResuming" style="font-size: 12px; color: #10b981;">(续训 Session: {{ resumingSessionId }})</span>
          </h3>
        </div>
        
        <el-form :model="config" label-width="120px" size="small">
          <el-divider content-position="left">环境参数</el-divider>
          
          <el-form-item label="训练股票">
            <el-select
              v-model="selectedStockCodes"
              multiple
              placeholder="选择要训练的股票（可多选）"
              style="width: 100%"
              :loading="loadingStocks"
            >
              <el-option
                v-for="stock in localStocks"
                :key="stock.code"
                :label="`${stock.code} ${stock.name ? '- ' + stock.name : ''}${formatRowCountSuffix(stock.row_count)}`"
                :value="stock.code"
              >
                <span>{{ stock.code }} - {{ stock.name || '未知' }}</span>
                <span style="float: right; color: #94a3b8; font-size: 12px;">
                  {{ formatRowCount(stock.row_count) }}
                </span>
              </el-option>
            </el-select>
            <div v-if="localStocks.length === 0" style="color: #94a3b8; font-size: 12px; margin-top: 4px;">
              请先在数据管理页面下载股票数据
            </div>
          </el-form-item>

          <!-- 已选股票的数据集配置 -->
          <el-form-item label="数据集配置" v-if="selectedStockCodes.length > 0">
            <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 8px;">
              <span style="color: #94a3b8; font-size: 12px;">默认数据集</span>
              <el-select v-model="defaultDataset" size="small" style="width: 150px;">
                <el-option label="全量数据 (raw)" value="raw" />
                <el-option label="训练集 (train)" value="train" />
              </el-select>
              <el-button size="small" @click="applyDefaultDatasetToAll">应用到全部</el-button>
              <span style="color: #94a3b8; font-size: 12px;">影响新增股票，手动可改单只</span>
            </div>
            <el-table :data="stockDatasetConfigs" size="small" border style="width: 100%">
              <el-table-column prop="code" label="股票代码" width="120" />
              <el-table-column label="数据集" width="150">
                <template #default="{ row }">
                  <el-select
                    v-model="row.dataset"
                    size="small"
                    style="width: 130px"
                    @change="val => updateStockDataset(row.code, val)"
                  >
                    <el-option label="全量数据 (raw)" value="raw" />
                    <el-option label="训练集 (train)" value="train" />
                  </el-select>
                </template>
              </el-table-column>
              <el-table-column label="操作" width="80">
                <template #default="{ row }">
                  <el-button type="danger" size="small" text @click="removeStock(row.code)">移除</el-button>
                </template>
              </el-table-column>
            </el-table>
          </el-form-item>
          <el-form-item label="序列长度">
            <el-input-number v-model="config.seq_length" :min="5" :max="100" />
          </el-form-item>
          <el-form-item label="初始资金">
            <el-input-number v-model="config.initial_balance" :step="10000" />
          </el-form-item>
          <el-form-item label="初始持股">
            <el-input-number v-model="config.initial_stock_owned" :step="1000" />
          </el-form-item>
          
          <el-divider content-position="left">训练参数</el-divider>
          
          <el-form-item label="K Epochs">
            <el-input-number v-model="config.K_epochs" :min="1" :max="100" />
          </el-form-item>
          <el-form-item label="Clip参数">
            <el-input-number v-model="config.eps_clip" :step="0.05" :precision="2" />
          </el-form-item>
          <el-form-item label="折扣因子 γ">
            <el-input-number v-model="config.gamma" :step="0.01" :precision="3" />
          </el-form-item>
          <el-form-item label="Actor LR">
            <el-input v-model="config.lr_actor" />
          </el-form-item>
          <el-form-item label="Critic LR">
            <el-input v-model="config.lr_critic" />
          </el-form-item>
          <el-form-item label="更新步数" v-if="!config.large_buffer_mode">
            <el-input-number v-model="config.update_num" :min="10" :step="10" />
          </el-form-item>
          <el-form-item label="Episode数">
            <el-input-number v-model="config.episode_num" :min="1" />
          </el-form-item>
          <el-form-item label="每Episode步数">
            <el-input-number v-model="config.step_num" :min="100" :step="1000" />
          </el-form-item>
          
          <el-divider content-position="left">模型参数</el-divider>
          
          <el-form-item label="模型架构">
            <el-select v-model="config.architecture" style="width: 200px">
              <el-option label="LSTM-Base" value="lstm_base" />
              <el-option label="iTransformer" value="itransformer" />
            </el-select>
            <span style="margin-left: 10px; color: #94a3b8; font-size: 12px;">
              {{ config.architecture === 'lstm_base' ? 'LSTM + 残差网络' : 'Inverted Transformer (ICLR 2024)' }}
            </span>
          </el-form-item>
          
          <el-form-item label="隐藏层维度">
            <el-input-number v-model="config.hidden_dim" :step="64" />
          </el-form-item>
          
          <!-- LSTM-Base specific parameters -->
          <template v-if="config.architecture === 'lstm_base'">
            <el-form-item label="LSTM残差层">
              <el-input-number v-model="config.residual_num_lstm" :min="1" :max="10" />
            </el-form-item>
            <el-form-item label="FC残差层">
              <el-input-number v-model="config.residual_num_fc" :min="1" :max="10" />
            </el-form-item>
          </template>
          
          <!-- iTransformer specific parameters -->
          <template v-else>
            <el-form-item label="注意力头数">
              <el-input-number v-model="config.n_heads" :min="1" :max="16" />
            </el-form-item>
            <el-form-item label="FFN维度">
              <el-input-number v-model="config.d_ff" :step="128" :min="128" />
            </el-form-item>
            <el-form-item label="Encoder层数">
              <el-input-number v-model="config.e_layers" :min="1" :max="8" />
            </el-form-item>
          </template>
          
          <el-form-item label="Dropout">
            <el-input-number v-model="config.dropout" :step="0.05" :precision="2" :min="0" :max="0.5" />
          </el-form-item>
          
          <el-divider content-position="left">高级训练选项</el-divider>
          
          <el-form-item label="随机初始化">
            <el-switch v-model="config.random_init" />
            <span style="margin-left: 10px; color: #94a3b8; font-size: 12px;">
              随机化每个Episode的起始状态
            </span>
          </el-form-item>

          <el-form-item label="奖励模式">
            <el-select v-model="config.reward_mode" style="width: 200px">
              <el-option label="默认 (多组件)" value="default" />
              <el-option label="波段交易 (Swing)" value="swing" />
            </el-select>
            <span style="margin-left: 10px; color: #94a3b8; font-size: 12px;">
              {{ config.reward_mode === 'default' ? '归一化收益+差分收益+Treynor+...' : '策略盈亏+超额收益+持有奖励+终端奖励' }}
            </span>
          </el-form-item>
          



          <el-form-item label="大Buffer模式">
            <el-switch v-model="config.large_buffer_mode" />
             <span style="margin-left: 10px; color: #94a3b8; font-size: 12px;">
               PPO大批量采样 + Mini-batch更新 (更稳定)
            </span>
          </el-form-item>

          <el-form-item label="Return预测">
            <el-switch v-model="config.return_prediction.enabled" />
             <span style="margin-left: 10px; color: #94a3b8; font-size: 12px;">
               预测未来方向值：-1=偏跌，0=中性，+1=偏涨 (horizons: {{ config.return_prediction.horizons.join(', ') }})
            </span>
          </el-form-item>

          <template v-if="config.return_prediction.enabled">
            <el-form-item label="分类阶段步数">
              <el-input-number v-model="config.return_prediction.stage1_steps" :min="100" :step="100" />
              <span style="margin-left: 10px; color: #94a3b8; font-size: 12px;">
                1步=1个batch前向+反向；达到该步数后自动切换到RL阶段
              </span>
            </el-form-item>
            <el-form-item label="分类Batch大小">
              <el-input-number v-model="config.return_prediction.stage1_batch_size" :min="8" :step="8" />
            </el-form-item>
            <el-form-item label="每轮采样批数K">
              <el-input-number v-model="config.return_prediction.stage1_dataset_batches" :min="16" :step="16" />
              <span style="margin-left: 10px; color: #94a3b8; font-size: 12px;">
                每轮重采样K个batch作为分类数据集
              </span>
            </el-form-item>
            <el-form-item label="每轮训练步数">
              <el-input-number v-model="config.return_prediction.stage1_steps_per_round" :min="1" :step="16" />
            </el-form-item>
            <el-form-item label="验证间隔步数">
              <el-input-number v-model="config.return_prediction.stage1_eval_every_steps" :min="20" :step="20" />
              <span style="margin-left: 10px; color: #94a3b8; font-size: 12px;">
                每N个分类训练step在固定验证集上评估一次
              </span>
            </el-form-item>
            <el-form-item label="验证集批数">
              <el-input-number v-model="config.return_prediction.stage1_val_dataset_batches" :min="16" :step="16" />
              <span style="margin-left: 10px; color: #94a3b8; font-size: 12px;">
                Stage1启动时一次性构建，后续不再重采样
              </span>
            </el-form-item>
          </template>

          <el-form-item label="双层奖励优化">
            <el-switch v-model="config.use_dual_layer" />
             <span style="margin-left: 10px; color: #94a3b8; font-size: 12px;">
               启用 Meta-Learning 优化的动态奖励函数 (Dual-Layer)
            </span>
          </el-form-item>

          <template v-if="config.use_dual_layer">
            <el-form-item label="Reward学习率">
              <el-input v-model="config.reward_lr" placeholder="0.0001" />
            </el-form-item>
            <el-form-item label="Reward缓冲区">
              <el-input-number v-model="config.reward_buffer_size" :min="10" :step="10" />
            </el-form-item>
            <el-form-item label="Reward更新频率">
              <el-input-number v-model="config.reward_frequency" :min="64" :step="64" />
            </el-form-item>
            <el-form-item label="序列编码器(Transformer)">
              <el-switch v-model="config.reward_use_transformer" />
            </el-form-item>
            <template v-if="config.reward_use_transformer">
              <el-form-item label="Transformer头数">
                <el-input-number v-model="config.reward_transformer_heads" :min="1" :max="16" />
              </el-form-item>
              <el-form-item label="Transformer层数">
                <el-input-number v-model="config.reward_transformer_layers" :min="1" :max="4" />
              </el-form-item>
              <el-form-item label="Transformer Dropout">
                <el-input-number v-model="config.reward_transformer_dropout" :min="0" :max="0.5" :step="0.05" :precision="2" />
              </el-form-item>
              <el-form-item label="序列池化方式">
                <el-select v-model="config.reward_transformer_pooling" style="width: 140px;">
                  <el-option label="mean" value="mean" />
                  <el-option label="last" value="last" />
                </el-select>
              </el-form-item>
            </template>
          </template>

          <template v-if="config.large_buffer_mode">
             <el-form-item label="Buffer大小">
                <el-input-number v-model="config.buffer_size" :step="256" :min="512" />
                <span class="help-text">每次更新前收集的步数 (建议 2048-5000)</span>
             </el-form-item>
             <el-form-item label="Mini-batch">
                <el-input-number v-model="config.mini_batch_size" :step="16" :min="16" />
                <span class="help-text">梯度下降的批次大小</span>
             </el-form-item>
             <el-form-item label="使用GAE">
                <el-switch v-model="config.use_gae" />
                <span class="help-text">使用广义优势估计 (Generalized Advantage Estimation)</span>
             </el-form-item>
             <el-form-item v-if="config.use_gae" label="GAE Lambda">
                <el-input-number v-model="config.gae_lambda" :step="0.01" :min="0" :max="1" :precision="2" />
             </el-form-item>
          </template>

          <el-form-item label="预训练权重">
            <el-select
              v-model="config.resume_from"
              placeholder="选择预训练模型（可选）"
              clearable
              style="width: 100%"
              :loading="loadingModels"
              @visible-change="handleModelsDropdownVisible"
            >
              <el-option
                v-for="model in availableModels"
                :key="model.path"
                :label="model.name"
                :value="model.path"
              />
            </el-select>
            <div style="color: #94a3b8; font-size: 12px; margin-top: 4px;">
              从已保存的模型加载权重，用于继续训练或迁移学习
            </div>
          </el-form-item>
          
          <el-form-item>
            <el-button 
              type="primary" 
              @click="startTraining" 
              :loading="starting"
              :disabled="isTraining"
            >
              {{ isTraining ? '训练中...' : (isResuming ? '开始继续训练' : '开始训练') }}
            </el-button>
            <el-button 
              v-if="isTraining"
              type="danger"
              @click="stopTraining"
            >
              停止训练
            </el-button>
            <el-button 
              v-if="isResuming && !isTraining"
              @click="cancelResume"
            >
              取消续训
            </el-button>
          </el-form-item>
        </el-form>
      </div>

      <!-- Training Status & Charts -->
      <div style="grid-column: span 2;">
        <!-- Status Card -->
        <div class="card">
          <div class="card-header">
            <h3>训练状态</h3>
            <!-- WebSocket connection status indicator -->
            <div v-if="isTraining" class="connection-status">
              <span v-if="wsConnected" class="status-dot connected" title="WebSocket已连接"></span>
              <span v-else-if="wsUsingFallback" class="status-dot fallback" title="使用轮询回退"></span>
              <span v-else class="status-dot connecting" title="连接中..."></span>
              <span class="status-text">
                {{ wsConnected ? '实时' : (wsUsingFallback ? '轮询' : '连接中...') }}
              </span>
            </div>
            <span class="data-info">阶段: {{ stageLabelMap[currentTrainingStage] || currentTrainingStage }}</span>
            <span class="status-badge" :class="currentSession?.status || 'pending'">
              {{ statusMap[currentSession?.status] || '未开始' }}
            </span>
          </div>
          
          <div class="grid grid-4" style="margin-bottom: 20px;">
            <div class="stat-card">
              <div class="stat-value">{{ currentSession?.current_episode || 0 }}</div>
              <div class="stat-label">当前 Episode</div>
            </div>
            <div class="stat-card">
              <div class="stat-value">{{ currentSession?.current_step || 0 }}</div>
              <div class="stat-label">当前 Step</div>
            </div>
            <div class="stat-card" :class="stagePrimaryCardClass">
              <div class="stat-value">{{ stagePrimaryDisplay }}</div>
              <div class="stat-label">{{ stagePrimaryLabel }}</div>
            </div>
            <div class="stat-card">
              <div class="stat-value">{{ updateCount }}</div>
              <div class="stat-label">更新次数</div>
            </div>
          </div>

          <!-- Progress Bar -->
          <div v-if="isTraining" class="progress-container">
            <div class="progress-label">
              <span>训练进度</span>
              <span>{{ progressPercent }}%</span>
            </div>
            <el-progress 
              :percentage="progressPercent" 
              :stroke-width="8"
              :show-text="false"
              color="#6366f1"
            />
          </div>

          <div v-if="showStage1SamplingProgress" class="progress-container stage1-sampling-container">
            <div class="progress-label">
              <span>Stage1 数据集构建</span>
              <span>{{ stage1SamplingPercent }}%</span>
            </div>
            <el-progress
              :percentage="stage1SamplingPercent"
              :stroke-width="8"
              :show-text="false"
              color="#0ea5e9"
            />
            <div class="stage1-sampling-meta">{{ stage1SamplingStatusText }}</div>
          </div>
        </div>

        <!-- Loss Chart -->
        <div class="card" style="margin-top: 20px;">
          <div class="card-header">
            <h3>训练损失曲线 (每次更新)</h3>
            <div class="chart-controls">
              <el-radio-group v-model="stageHistoryView" size="small">
                <el-radio-button value="current">当前阶段</el-radio-button>
                <el-radio-button value="stage1">分类阶段</el-radio-button>
                <el-radio-button value="stage2">RL阶段</el-radio-button>
              </el-radio-group>
            </div>
          </div>
          <div
            v-if="selectedMetricsHistory.length === 0"
            class="chart-container"
            style="height: 300px; display: flex; align-items: center; justify-content: center; color: #94a3b8;"
          >
            {{ lossChartEmptyHint }}
          </div>
          <div v-else class="chart-container">
            <v-chart :option="lossChartOption" autoresize />
          </div>
        </div>

        <!-- Reward Chart -->
        <div class="card" style="margin-top: 20px;">
          <div class="card-header">
            <h3>累计奖励曲线 (每次更新)</h3>
          </div>
          <div v-if="currentTrainingStage === 'stage1'" class="chart-container" style="height: 300px; display: flex; align-items: center; justify-content: center; color: #94a3b8;">
            分类阶段为纯二分类训练，不展示RL累计奖励曲线
          </div>
          <div v-else class="chart-container" style="height: 300px;">
            <v-chart :option="rewardChartOption" autoresize />
          </div>
        </div>

        <div class="card" style="margin-top: 20px;">
          <div class="card-header">
            <h3>方向值验证曲线 (每N步评估)</h3>
            <div class="chart-controls">
              <el-switch
                v-model="stage1ValSmoothEnabled"
                active-text="平滑"
                inactive-text=""
                size="small"
              />
              <el-input-number
                v-if="stage1ValSmoothEnabled"
                v-model="stage1ValSmoothWindow"
                :min="3"
                :max="50"
                size="small"
                controls-position="right"
                style="width: 80px"
              />
              <el-checkbox-group
                v-if="config.return_prediction.target_mode !== 'direction_value'"
                v-model="stage1ValShownHorizons"
                size="small"
              >
                <el-checkbox v-for="h in stage1ValAvailableHorizons" :key="`val-h-${h}`" :value="h">
                  {{ getReturnPredLabel(h) }}
                </el-checkbox>
              </el-checkbox-group>
            </div>
          </div>
          <div v-if="metricsHistoryStage1Val.length === 0" class="chart-container" style="height: 300px; display: flex; align-items: center; justify-content: center; color: #94a3b8;">
            暂无方向值验证评估数据（达到验证间隔步数后会自动生成）
          </div>
          <div v-else class="chart-container" style="height: 300px;">
            <v-chart :option="stage1ValChartOption" autoresize />
          </div>
        </div>

        <!-- PPO Rollout 统计指标 -->
        <div class="card" style="margin-top: 20px;" v-if="ppoRolloutHasData">
          <div class="card-header">
            <h3>📊 PPO Rollout 统计指标</h3>
            <div class="chart-controls">
              <el-radio-group v-model="ppoMetricsStageView" size="small">
                <el-radio-button value="current">当前阶段</el-radio-button>
                <el-radio-button value="stage2">RL阶段</el-radio-button>
              </el-radio-group>
              <el-switch
                v-model="ppoMetricsSmooth"
                active-text="平滑"
                inactive-text=""
                size="small"
                title="滑动平均"
              />
              <el-input-number
                v-if="ppoMetricsSmooth"
                v-model="ppoMetricsSmoothWindow"
                :min="3"
                :max="50"
                size="small"
                controls-position="right"
                style="width: 80px"
              />
            </div>
          </div>
          <div class="ppo-metrics-grid">
            <div class="ppo-metric-cell">
              <div class="ppo-metric-title">Policy Loss</div>
              <div class="chart-container" style="height: 180px;">
                <v-chart :option="ppoPolicyLossChartOption" autoresize />
              </div>
            </div>
            <div class="ppo-metric-cell">
              <div class="ppo-metric-title">Value Loss</div>
              <div class="chart-container" style="height: 180px;">
                <v-chart :option="ppoValueLossChartOption" autoresize />
              </div>
            </div>
            <div class="ppo-metric-cell">
              <div class="ppo-metric-title">Entropy (策略熵)</div>
              <div class="chart-container" style="height: 180px;">
                <v-chart :option="ppoEntropyChartOption" autoresize />
              </div>
            </div>
            <div class="ppo-metric-cell">
              <div class="ppo-metric-title">KL Divergence</div>
              <div class="chart-container" style="height: 180px;">
                <v-chart :option="ppoKlDivChartOption" autoresize />
              </div>
            </div>
            <div class="ppo-metric-cell">
              <div class="ppo-metric-title">Clip Fraction</div>
              <div class="chart-container" style="height: 180px;">
                <v-chart :option="ppoClipFracChartOption" autoresize />
              </div>
            </div>
            <div class="ppo-metric-cell">
              <div class="ppo-metric-title">Explained Variance</div>
              <div class="chart-container" style="height: 180px;">
                <v-chart :option="ppoExplainedVarChartOption" autoresize />
              </div>
            </div>
          </div>
        </div>

        <!-- Episode Overview -->
        <div class="card" style="margin-top: 20px;" v-if="episodeHistory.length > 0">
          <div class="card-header">
            <h3>📊 Episode 收敛趋势</h3>
            <span class="data-info">共 {{ episodeHistory.length }} 个 Episode</span>
          </div>
          <div class="grid grid-2" style="gap: 20px;">
            <!-- Episode Reward Chart -->
            <div class="chart-wrapper">
              <div class="chart-header">
                <span class="chart-title">Episode 总奖励</span>
                <div class="chart-controls">
                  <el-switch
                    v-model="rewardChartMA.enabled"
                    active-text="MA"
                    inactive-text=""
                    size="small"
                    title="滑动平均"
                  />
                  <el-input-number
                    v-if="rewardChartMA.enabled"
                    v-model="rewardChartMA.window"
                    :min="3"
                    :max="50"
                    size="small"
                    controls-position="right"
                    style="width: 70px"
                    title="MA窗口大小"
                  />
                </div>
              </div>
              <div class="chart-container" style="height: 250px;">
                <v-chart :option="episodeRewardChartOption" autoresize @click="handleChartClick" />
              </div>
            </div>
            <!-- Episode Asset Chart -->
            <div class="chart-wrapper">
              <div class="chart-header">
                <span class="chart-title">Episode 最终资产</span>
                <div class="chart-controls">
                  <el-switch
                    v-model="assetChartMA.enabled"
                    active-text="MA"
                    inactive-text=""
                    size="small"
                    title="滑动平均"
                  />
                  <el-input-number
                    v-if="assetChartMA.enabled"
                    v-model="assetChartMA.window"
                    :min="3"
                    :max="50"
                    size="small"
                    controls-position="right"
                    style="width: 70px"
                    title="MA窗口大小"
                  />
                </div>
              </div>
              <div class="chart-container" style="height: 250px;">
                <v-chart :option="episodeAssetChartOption" autoresize @click="handleChartClick" />
              </div>
            </div>
          </div>
          <!-- Max Drawdown and Trade Frequency Charts -->
          <div class="grid grid-2" style="gap: 20px; margin-top: 16px;">
            <!-- Max Drawdown Chart (no MA/lock controls per plan) -->
            <div class="chart-container" style="height: 250px;">
              <v-chart :option="episodeDrawdownChartOption" autoresize @click="handleChartClick" />
            </div>
            <!-- Trade Frequency Chart -->
            <div class="chart-wrapper">
              <div class="chart-header">
                <span class="chart-title">交易频率 (%)</span>
                <div class="chart-controls">
                  <el-switch
                    v-model="tradeFreqChartMA.enabled"
                    active-text="MA"
                    inactive-text=""
                    size="small"
                    title="滑动平均"
                  />
                  <el-input-number
                    v-if="tradeFreqChartMA.enabled"
                    v-model="tradeFreqChartMA.window"
                    :min="3"
                    :max="50"
                    size="small"
                    controls-position="right"
                    style="width: 70px"
                    title="MA窗口大小"
                  />
                </div>
              </div>
              <div class="chart-container" style="height: 210px;">
                <v-chart :option="episodeTradeFreqChartOption" autoresize />
              </div>
            </div>
          </div>
          <!-- Reward Breakdown Chart -->
          <div style="margin-top: 16px;">
            <div class="chart-wrapper">
              <div class="chart-header">
                <span class="chart-title">Reward 组件分解</span>
                <div class="chart-controls">
                  <el-switch
                    v-model="rewardBreakdownMA.enabled"
                    active-text="MA"
                    inactive-text=""
                    size="small"
                    title="滑动平均"
                  />
                  <el-input-number
                    v-if="rewardBreakdownMA.enabled"
                    v-model="rewardBreakdownMA.window"
                    :min="3"
                    :max="50"
                    size="small"
                    controls-position="right"
                    style="width: 70px"
                    title="MA窗口大小"
                  />
                </div>
              </div>
              <div class="chart-container" style="height: 360px;">
                <v-chart :option="rewardBreakdownChartOption" autoresize />
              </div>
            </div>
          </div>

          <!-- === Dual-Layer 奖励图表（条件性显示） === -->
          <template v-if="showDualLayerCharts">
            <!-- Dual-Layer 奖励对比图 -->
            <div style="margin-top: 16px;">
              <div class="chart-wrapper">
                <div class="chart-header">
                  <span class="chart-title">Dual-Layer: Learned Reward vs Environment Reward</span>
                  <el-tag type="warning" size="small">Dual-Layer</el-tag>
                </div>
                <div class="chart-container" style="height: 300px;">
                  <v-chart :option="dualLayerRewardChartOption" autoresize />
                </div>
              </div>
            </div>

            <!-- 元学习损失图 -->
            <div style="margin-top: 16px;">
              <div class="chart-wrapper">
                <div class="chart-header">
                  <span class="chart-title">Meta-Learning Loss (Dual-Layer)</span>
                  <el-tag type="warning" size="small">Dual-Layer</el-tag>
                </div>
                <div class="chart-container" style="height: 280px;">
                  <v-chart :option="metaLearningLossChartOption" autoresize />
                </div>
              </div>
            </div>
          </template>
        </div>
      </div>
    </div>

    <!-- Sessions History -->
    <div class="card" style="margin-top: 24px;">
      <div class="card-header">
        <h3>训练历史</h3>
        <div style="display: flex; gap: 8px;">
          <el-button
            size="small"
            type="danger"
            :loading="cleaningAbnormalSessions"
            @click="cleanupAbnormalSessions"
          >
            一键清理异常任务{{ abnormalSessionsCount > 0 ? ` (${abnormalSessionsCount})` : '' }}
          </el-button>
          <el-button size="small" :loading="loadingSessions" @click="loadSessions({ refresh: true })">刷新</el-button>
        </div>
      </div>
      <table class="data-table">
        <thead>
          <tr>
            <th>会话ID</th>
            <th>状态</th>
            <th>Episode</th>
            <th>Step</th>
            <th>累计奖励</th>
            <th>开始时间</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="session in sessions" :key="session.id" 
              :class="{ 'selected-row': currentSessionId === session.id }">
            <td>{{ session.id }}</td>
            <td>
              <span class="status-badge" :class="session.status">
                {{ statusMap[session.status] || session.status }}
              </span>
            </td>
            <td>{{ session.current_episode }}</td>
            <td>
              {{ session.current_step }} 
            </td>
            <td :class="(session.total_reward || 0) >= 0 ? 'text-green' : 'text-red'">
              {{ session.total_reward?.toFixed(2) || 0 }}
            </td>
            <td>{{ formatTime(session.start_time) }}</td>
            <td>
              <el-button size="small" type="primary" text @click="viewSession(session)">
                <el-icon><View /></el-icon> 查看
              </el-button>
              <el-button 
                size="small" 
                type="warning" 
                text 
                @click="goToBacktest(session)"
                title="使用此模型进行回测"
              >
                <el-icon><TrendCharts /></el-icon> 回测
              </el-button>
              <el-button 
                size="small" 
                type="success" 
                text 
                @click="quickResumeTraining(session)"
                :disabled="session.status === 'running'"
                title="按原配置直接继续训练"
              >
                <el-icon><VideoPlay /></el-icon> 一键继续
              </el-button>
              <el-button 
                size="small" 
                type="info" 
                text 
                @click="openResumeEditor(session)"
                :disabled="session.status === 'running'"
                title="加载历史配置后编辑再继续"
              >
                编辑续训
              </el-button>
              <el-button size="small" type="danger" text @click="deleteSession(session.id)"
                :disabled="session.status === 'running'">
                <el-icon><Delete /></el-icon>
              </el-button>
            </td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- Episode Analysis Dialog -->
    <el-dialog v-model="episodeDetailVisible" :title="episodeDialogTitle" width="90%" top="5vh" append-to-body>
       <div v-loading="loadingDetail" class="episode-detail-body">
          <div style="height: 420px; width: 100%;">
            <v-chart class="chart-container" :option="episodeDetailOption" autoresize />
          </div>
          <div v-if="hasEpisodeReturnPredSeries" class="return-pred-panel compact">
            <div class="chart-wrapper">
              <div class="chart-header">
                <span class="chart-title">分类头趋势预测子图</span>
                <div class="chart-controls return-pred-controls">
                  <el-switch v-model="returnPredSmoothEnabled" active-text="平滑" inactive-text="" size="small" />
                  <el-input-number
                    v-if="returnPredSmoothEnabled"
                    v-model="returnPredSmoothWindow"
                    :min="3"
                    :max="31"
                    size="small"
                    controls-position="right"
                    style="width: 78px"
                  />
                </div>
              </div>
              <div class="return-pred-chart">
                <v-chart
                  class="chart-container"
                  :option="episodeReturnPredOption"
                  autoresize
                  @legendselectchanged="onReturnPredLegendSelectChanged"
                />
              </div>
              <div v-if="episodeReturnPredMetricsRows.length > 0" class="return-pred-metrics">
                <div class="metrics-caption">{{ episodeReturnPredMetricsCaption }}</div>
                <table class="metrics-table">
                  <thead>
                    <tr>
                      <th>{{ episodeReturnPredMetricLabels.threshold }}</th>
                      <th>{{ episodeReturnPredMetricLabels.bullish }}</th>
                      <th>{{ episodeReturnPredMetricLabels.bearish }}</th>
                      <th>{{ episodeReturnPredMetricLabels.neutral }}</th>
                      <th>平均分</th>
                      <th>{{ episodeReturnPredMetricLabels.strongMean }}</th>
                      <th>有效样本</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr v-for="row in episodeReturnPredMetricsRows" :key="row.name">
                      <td>{{ row.threshold.toFixed(2) }}</td>
                      <td>{{ row.bullish }}</td>
                      <td>{{ row.bearish }}</td>
                      <td>{{ row.neutral }}</td>
                      <td>{{ row.meanScore.toFixed(3) }}</td>
                      <td>{{ row.meanAbsSignal.toFixed(3) }}</td>
                      <td>{{ row.valid }}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          </div>
       </div>
    </el-dialog>
    </template>

    <template v-else-if="activeMainTab === 'diagnostics'">
      <div class="card diagnostics-card">
        <div class="card-header">
          <h3>模型诊断</h3>
          <span class="data-info">基于当前模型架构与参数进行诊断，不会启动训练</span>
        </div>

        <div class="diagnostics-controls">
          <el-input-number
            v-model="modelProfileParams.seq_len"
            :min="1"
            :max="2048"
            size="small"
            controls-position="right"
            style="width: 120px"
          />
          <span class="control-label">SeqLen</span>
          <el-input-number
            v-model="modelProfileParams.feature_dim"
            :min="1"
            :max="4096"
            size="small"
            controls-position="right"
            style="width: 120px"
          />
          <span class="control-label">Feature</span>
          <el-input-number
            v-model="modelProfileParams.batch_size"
            :min="1"
            :max="1024"
            size="small"
            controls-position="right"
            style="width: 120px"
          />
          <span class="control-label">Batch</span>
          <el-input-number
            v-model="modelProfileParams.warmup_iters"
            :min="0"
            :max="5000"
            size="small"
            controls-position="right"
            style="width: 120px"
          />
          <span class="control-label">Warmup</span>
          <el-input-number
            v-model="modelProfileParams.measure_iters"
            :min="1"
            :max="20000"
            size="small"
            controls-position="right"
            style="width: 120px"
          />
          <span class="control-label">Measure</span>
          <el-tag size="small" type="info">设备: 自动 (GPU优先)</el-tag>
          <el-button type="primary" :loading="profileLoading" @click="runModelProfile">
            {{ profileLoading ? '诊断中...' : '开始诊断' }}
          </el-button>
        </div>

        <div v-if="profileError" class="diagnostics-error">{{ profileError }}</div>

        <div v-if="!modelProfileResult && !profileLoading" class="diagnostics-empty">
          暂无诊断结果，点击「开始诊断」获取参数量与推理延迟。
        </div>

        <template v-if="modelProfileResult">
          <div class="diagnostics-meta">
            <el-tag size="small">{{ `架构: ${modelProfileResult.architecture}` }}</el-tag>
            <el-tag size="small" type="success">{{ `实际设备: ${modelProfileResult.device_used}` }}</el-tag>
            <el-tag size="small" type="warning">
              {{ `输入形状: (${modelProfileResult.state_shape.batch_size}, ${modelProfileResult.state_shape.seq_len}, ${modelProfileResult.state_shape.feature_dim ?? modelProfileResult.state_shape.state_dim})` }}
            </el-tag>
          </div>

          <div class="grid grid-4 diagnostics-cards">
            <div class="stat-card">
              <div class="stat-value">{{ formatCount(modelProfileResult.parameter_count.total) }}</div>
              <div class="stat-label">总参数量</div>
            </div>
            <div class="stat-card">
              <div class="stat-value">{{ formatCount(modelProfileResult.parameter_count.trainable) }}</div>
              <div class="stat-label">可训练参数</div>
            </div>
            <div class="stat-card">
              <div class="stat-value">{{ formatCount(modelProfileResult.parameter_count.actor_total) }}</div>
              <div class="stat-label">Actor参数</div>
            </div>
            <div class="stat-card">
              <div class="stat-value">{{ formatCount(modelProfileResult.parameter_count.critic_total) }}</div>
              <div class="stat-label">Critic参数</div>
            </div>
          </div>

          <div class="grid grid-3 diagnostics-cards">
            <div class="stat-card">
              <div class="stat-value">{{ formatLatencyMean(modelProfileResult.latency_ms?.actor) }}</div>
              <div class="stat-label">Actor 平均延迟</div>
              <div class="stat-sub">P95: {{ formatLatencyP95(modelProfileResult.latency_ms?.actor) }}</div>
            </div>
            <div class="stat-card">
              <div class="stat-value">{{ formatLatencyMean(modelProfileResult.latency_ms?.critic) }}</div>
              <div class="stat-label">Critic 平均延迟</div>
              <div class="stat-sub">P95: {{ formatLatencyP95(modelProfileResult.latency_ms?.critic) }}</div>
            </div>
            <div class="stat-card">
              <div class="stat-value">{{ formatLatencyMean(modelProfileResult.latency_ms?.actor_critic) }}</div>
              <div class="stat-label">Actor+Critic 平均延迟</div>
              <div class="stat-sub">P95: {{ formatLatencyP95(modelProfileResult.latency_ms?.actor_critic) }}</div>
            </div>
          </div>

          <div class="diagnostics-breakdown">
            <h4>参数量明细</h4>
            <table class="data-table">
              <thead>
                <tr>
                  <th>模块</th>
                  <th>参数量</th>
                  <th>占比</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="row in profileBreakdownRows" :key="row.name">
                  <td>{{ row.name }}</td>
                  <td>{{ formatCount(row.count) }}</td>
                  <td>{{ row.ratio }}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </template>
      </div>
    </template>

    <template v-else>
      <div class="card benchmark-card">
        <div class="card-header">
          <h3>单股 RL Benchmark</h3>
          <span class="data-info">固定多行情场景，综合评估 ckpt 收益、回撤、行为和方向头</span>
        </div>

        <div class="benchmark-controls">
          <el-select
            v-model="benchmarkConfig.model_path"
            placeholder="选择 PPO checkpoint"
            filterable
            clearable
            :loading="loadingModels"
            style="min-width: 360px;"
            @visible-change="handleModelsDropdownVisible"
          >
            <el-option
              v-for="model in availableModels"
              :key="model.path"
              :label="model.name"
              :value="model.path"
            />
          </el-select>
          <el-button :loading="benchmarkPresetLoading" @click="loadCoscoBenchmarkPreset">
            加载中远海控预设
          </el-button>
          <el-button
            type="primary"
            :loading="benchmarkStarting"
            :disabled="!canStartBenchmark"
            @click="startBenchmarkRun"
          >
            开始评测
          </el-button>
          <el-button :loading="benchmarkRunsLoading" @click="loadBenchmarkRuns">
            刷新结果
          </el-button>
        </div>

        <div class="benchmark-meta" v-if="benchmarkPreset">
          <el-tag size="small">{{ benchmarkPreset.stock_code }} {{ benchmarkPreset.stock_name }}</el-tag>
          <el-tag size="small" type="success">{{ benchmarkPreset.scenarios.length }} 个场景</el-tag>
          <el-tag size="small" type="info">seq={{ benchmarkConfig.seq_length }}</el-tag>
          <span class="data-info">{{ benchmarkPreset.description }}</span>
        </div>

        <div class="benchmark-grid">
          <div class="benchmark-section">
            <div class="section-title">评测场景</div>
            <table class="data-table compact-table">
              <thead>
                <tr>
                  <th>场景</th>
                  <th>行情</th>
                  <th>日期</th>
                  <th>目的</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="scenario in benchmarkScenarios" :key="scenario.name">
                  <td>{{ scenario.name }}</td>
                  <td><el-tag size="small">{{ scenario.regime }}</el-tag></td>
                  <td>{{ scenario.start_date }} ~ {{ scenario.end_date }}</td>
                  <td>{{ scenario.purpose }}</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div class="benchmark-section">
            <div class="section-title">最近评测</div>
            <table class="data-table compact-table">
              <thead>
                <tr>
                  <th>Run</th>
                  <th>状态</th>
                  <th>进度</th>
                  <th>平均超额</th>
                  <th>操作</th>
                </tr>
              </thead>
              <tbody>
                <tr v-if="benchmarkRuns.length === 0">
                  <td colspan="5" class="empty-cell">暂无 benchmark run</td>
                </tr>
                <tr v-for="run in benchmarkRuns.slice(0, 8)" :key="run.run_id">
                  <td>
                    <div>{{ run.name }}</div>
                    <div class="muted">{{ run.current_scenario_name || run.run_id }}</div>
                  </td>
                  <td>
                    <span class="status-badge" :class="run.status">{{ statusMap[run.status] || run.status }}</span>
                  </td>
                  <td>{{ run.completed_count || 0 }}/{{ run.scenario_count || 0 }}</td>
                  <td :class="(run.avg_excess_return || 0) >= 0 ? 'text-green' : 'text-red'">
                    {{ formatSignedPct(run.avg_excess_return) }}
                  </td>
                  <td>
                    <el-button size="small" type="primary" text @click="loadBenchmarkRunDetail(run.run_id)">
                      查看
                    </el-button>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div v-if="selectedBenchmarkRun" class="card benchmark-card" style="margin-top: 20px;">
        <div class="card-header">
          <h3>{{ selectedBenchmarkRun.name }}</h3>
          <div class="benchmark-header-actions">
            <el-tag size="small" :type="selectedBenchmarkRun.status === 'completed' ? 'success' : 'warning'">
              {{ selectedBenchmarkRun.status }}
            </el-tag>
            <span class="data-info">{{ selectedBenchmarkRun.run_id }}</span>
          </div>
        </div>

        <div v-if="selectedBenchmarkRun.aggregated" class="grid grid-4 benchmark-summary">
          <div class="stat-card">
            <div class="stat-value">{{ selectedBenchmarkRun.aggregated.completed_count || 0 }}/{{ selectedBenchmarkRun.aggregated.scenario_count || 0 }}</div>
            <div class="stat-label">完成场景</div>
          </div>
          <div class="stat-card" :class="(selectedBenchmarkRun.aggregated.avg_excess_return || 0) >= 0 ? 'positive-card' : 'negative-card'">
            <div class="stat-value">{{ formatSignedPct(selectedBenchmarkRun.aggregated.avg_excess_return) }}</div>
            <div class="stat-label">平均超额收益</div>
          </div>
          <div class="stat-card">
            <div class="stat-value">{{ formatDrawdownPct(selectedBenchmarkRun.aggregated.avg_max_drawdown) }}</div>
            <div class="stat-label">平均最大回撤</div>
          </div>
          <div class="stat-card">
            <div class="stat-value">{{ formatPct(selectedBenchmarkRun.aggregated.avg_invalid_intent_pct) }}</div>
            <div class="stat-label">平均无效意图</div>
          </div>
        </div>

        <div v-if="benchmarkQualityFlags.length > 0" class="benchmark-warnings">
          <div class="section-title">质量告警</div>
          <el-alert
            v-for="flag in benchmarkQualityFlags"
            :key="flag"
            :title="flag"
            type="warning"
            :closable="false"
            show-icon
          />
        </div>

        <table class="data-table compact-table benchmark-results-table">
          <thead>
            <tr>
              <th>场景</th>
              <th>行情</th>
              <th>收益</th>
              <th>B&H</th>
              <th>超额</th>
              <th>回撤</th>
              <th>BUY/SELL意图</th>
              <th>成交频率</th>
              <th>满仓%</th>
              <th>方向头F1</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in selectedBenchmarkRun.results || []" :key="row.name">
              <td>{{ row.name }}</td>
              <td><el-tag size="small">{{ row.regime || '-' }}</el-tag></td>
              <td :class="(row.total_return || 0) >= 0 ? 'text-green' : 'text-red'">{{ formatSignedPct(row.total_return) }}</td>
              <td>{{ formatSignedPct(row.baseline_return) }}</td>
              <td :class="(row.excess_return || 0) >= 0 ? 'text-green' : 'text-red'">{{ formatSignedPct(row.excess_return) }}</td>
              <td class="text-red">{{ formatDrawdownPct(row.max_drawdown) }}</td>
              <td>{{ formatPct(row.buy_intent_pct) }} / {{ formatPct(row.sell_intent_pct) }}</td>
              <td>{{ formatPct((row.trade_frequency || 0) * 100) }}</td>
              <td>{{ formatPct(row.fullish_pct) }}</td>
              <td>{{ formatRatio(row.return_pred_f1) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </template>

  </div>
</template>

<script setup>
import { ref, computed, onMounted, onUnmounted, watch } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { View, Delete, VideoPlay, TrendCharts } from '@element-plus/icons-vue'
import { trainingApi, createTrainingSSE, dataApi, modelsApi, benchmarkApi } from '../api/index'
import {
  RETURN_PRED_DIRECTION_THRESHOLD,
  buildReturnPredictionDirectionOverlay
} from '../utils/returnPredictionOverlay'

const normalizeReturnPredTargetMode = targetMode => String(targetMode || '').toLowerCase()
const isLargeTrendBinaryMode = targetMode => normalizeReturnPredTargetMode(targetMode) === 'large_trend_binary'
const isEventTriClassMode = targetMode => {
  const mode = normalizeReturnPredTargetMode(targetMode)
  return mode === 'event_triclass' || mode === 'threshold_triclass' || mode === 'pivot_event_triclass'
}

const getReturnPredPointPresentation = (point, threshold, targetMode) => {
  const score = Number(point?.score)
  const largeTrendBinary = isLargeTrendBinaryMode(targetMode)
  const eventTriClass = isEventTriClassMode(targetMode)
  if (!Number.isFinite(score)) {
    return {
      color: '#94a3b8',
      text: largeTrendBinary ? '大涨概率缺失' : (eventTriClass ? '事件分类缺失' : '方向不明确'),
      valueLabel: 'N/A',
      note: ''
    }
  }

  if (largeTrendBinary) {
    const triggered = score >= threshold
    return {
      color: triggered ? '#ef4444' : '#94a3b8',
      text: triggered ? '触发大涨信号' : '未触发大涨信号',
      valueLabel: `P(大上涨)=${score.toFixed(3)}`,
      note: '低概率表示非大涨/低置信，不代表看跌'
    }
  }

  if (eventTriClass) {
    const down = Number(point?.downProbability)
    const neutral = Number(point?.neutralProbability)
    const up = Number(point?.upProbability)
    const eventProbabilityThreshold = Number(point?.eventProbabilityThreshold)
    const bearish = point?.signalType === 'bearish'
    const bullish = point?.signalType === 'bullish'
    return {
      color: bullish ? '#ef4444' : (bearish ? '#22c55e' : '#94a3b8'),
      text: bullish ? '大涨事件' : (bearish ? '大跌事件' : '中性/无大事件'),
      valueLabel: `P跌=${down.toFixed(3)} P中=${neutral.toFixed(3)} P涨=${up.toFixed(3)}`,
      note: Number.isFinite(eventProbabilityThreshold)
        ? `高置信事件门控：事件概率>=${eventProbabilityThreshold.toFixed(2)} 且 |P涨-P跌|>=${threshold.toFixed(2)}`
        : '三分类互斥概率：down / neutral / up'
    }
  }

  const bearish = score <= -threshold
  const bullish = score >= threshold
  return {
    color: bullish ? '#ef4444' : (bearish ? '#22c55e' : '#94a3b8'),
    text: bullish ? '偏未来上涨' : (bearish ? '偏未来下跌' : '方向不明确'),
    valueLabel: `value=${score.toFixed(3)}`,
    note: 'value 为模型当日预测方向值：-1=偏跌，0=中性，+1=偏涨'
  }
}

const router = useRouter()
const activeMainTab = ref('training')

// Local stocks
const localStocks = ref([])
const loadingStocks = ref(false)
const securityNameLookup = ref({})

const benchmarkPreset = ref(null)
const benchmarkPresetLoading = ref(false)
const benchmarkStarting = ref(false)
const benchmarkRunsLoading = ref(false)
const benchmarkRuns = ref([])
const selectedBenchmarkRun = ref(null)
const benchmarkConfig = ref({
  model_path: '',
  dataset: 'raw',
  seq_length: 60,
  initial_balance: 100000,
  initial_stock_owned: 0,
  deterministic: true,
  uncertainty_enabled: false
})

const benchmarkScenarios = computed(() => benchmarkPreset.value?.scenarios || [])
const canStartBenchmark = computed(() => Boolean(benchmarkConfig.value.model_path && benchmarkScenarios.value.length > 0))
const benchmarkQualityFlags = computed(() => selectedBenchmarkRun.value?.aggregated?.quality_flags || [])

// Available pretrained models
const availableModels = ref([])
const loadingModels = ref(false)
const modelsLoaded = ref(false)
const profileLoading = ref(false)
const profileError = ref('')
const modelProfileResult = ref(null)
const modelProfileParams = ref({
  seq_len: 60,
  feature_dim: 9,
  batch_size: 1,
  warmup_iters: 20,
  measure_iters: 100
})

const config = ref({
  stock_code: '',           // Backward compatibility
  stock_configs: [],        // New: [{code: '600019', dataset: 'train'}, ...]
  seq_length: 60,
  initial_balance: 100000,
  initial_stock_owned: 0,
  K_epochs: 20,           // 标准PPO推荐值
  eps_clip: 0.15,        // 降低：更保守的策略更新
  gamma: 0.99,
  lr_actor: '0.00003',   // 降低：更稳定的学习
  lr_critic: '0.0001',   // 1e-4
  update_num: 64,        // 降低：更频繁但温和的更新
  episode_num: 10000,
  step_num: 512,
  // Model architecture
  architecture: 'itransformer',  // 'lstm_base' or 'itransformer'
  hidden_dim: 256,
  dropout: 0.2,
  // LSTM-Base params
  residual_num_lstm: 5,
  residual_num_fc: 5,
  // iTransformer params
  n_heads: 8,
  d_ff: 512,
  e_layers: 6,
  // Advanced training options
  random_init: true,
  reward_mode: 'default',  // 'default' or 'swing'
  use_per: false,
  per_batch_size: 256,
  resume_from: null,  // Path to pretrained model weights
  
  // Large Buffer Mode parameters
  large_buffer_mode: true,
  buffer_size: 2048,
  mini_batch_size: 512,
  use_gae: true,
  gae_lambda: 0.95,
  normalize_advantage: true,
  
  // Dual-Layer Reward
  use_dual_layer: false,
  reward_lr: '0.0001',
  reward_buffer_size: 100,
  reward_frequency: 1024,
  reward_use_transformer: true,
  reward_transformer_heads: 4,
  reward_transformer_layers: 1,
  reward_transformer_dropout: 0.1,
  reward_transformer_pooling: 'mean',

  // Return Prediction (预测头)
  return_prediction: {
    enabled: true,
    horizons: [60, -60],
    horizon_weights: [1.0, 1.0, 1.0],
    loss_weight_initial: 0.05,
    loss_weight_final: 0.02,
    aux_weight_min: 0.01,
    stage2_aux_decay_steps: 100000,
    stage2_aux_update_mode: 'auto',
    stage2_aux_max_policy_ratio: 0.10,
    stage2_aux_policy_ratio_floor: 0.0001,
    stage2_aux_backbone_grad: false,
    apply_to: 'actor',
    threshold_return: 0.20,
    pivot_event_tolerance: 0.03,
    pivot_event_radius: 3,
    pivot_event_merge_gap: null,
    pivot_event_lookback: null,
    target_mode: 'pivot_event_triclass',
    direction_value_scale: Math.log(1.2),
    training_stage: 'two_stage',
    stage1_steps: 10000,
    stage1_policy_coef: 0.0,
    stage1_freeze_critic: true,
    stage1_batch_size: 512,
    stage1_dataset_batches: 256,
    stage1_steps_per_round: 64,
    stage1_eval_every_steps: 50,
    stage1_val_dataset_batches: 64,
    aux_loss_type: 'focal',
    focal_gamma: 2.0,
    focal_alpha_mode: 'auto',
    focal_alpha: 0.25,
    triclass_class_weight_mode: 'balanced',
    triclass_class_weights: [3.0, 1.0, 3.0],
    triclass_max_class_weight: 8.0,
    triclass_neutral_false_positive_weight: 0.75
  }
})

const starting = ref(false)
const isResuming = ref(false)
const resumingSessionId = ref(null)

const defaultReturnPredictionConfig = {
  enabled: true,
  horizons: [60, -60],
  horizon_weights: [1.0, 1.0, 1.0],
  loss_weight_initial: 0.05,
  loss_weight_final: 0.02,
  aux_weight_min: 0.01,
  stage2_aux_decay_steps: 100000,
  stage2_aux_update_mode: 'auto',
  stage2_aux_max_policy_ratio: 0.10,
  stage2_aux_policy_ratio_floor: 0.0001,
  stage2_aux_backbone_grad: false,
  apply_to: 'actor',
  threshold_return: 0.20,
  pivot_event_tolerance: 0.03,
  pivot_event_radius: 3,
  pivot_event_merge_gap: null,
  pivot_event_lookback: null,
  target_mode: 'pivot_event_triclass',
  direction_value_scale: Math.log(1.2),
  training_stage: 'two_stage',
  stage1_steps: 1000,
  stage1_policy_coef: 0.0,
  stage1_freeze_critic: true,
  stage1_batch_size: 512,
  stage1_dataset_batches: 256,
  stage1_steps_per_round: 64,
  stage1_eval_every_steps: 50,
  stage1_val_dataset_batches: 64,
  aux_loss_type: 'focal',
  focal_gamma: 2.0,
  focal_alpha_mode: 'auto',
  focal_alpha: 0.25,
  triclass_class_weight_mode: 'balanced',
  triclass_class_weights: [3.0, 1.0, 3.0],
  triclass_max_class_weight: 8.0,
  triclass_neutral_false_positive_weight: 0.75
}

const eventTriClassReturnPredictionDefaults = {
  horizons: [60, -60],
  horizon_weights: [1.0, 1.0, 1.0],
  loss_weight_initial: 0.05,
  loss_weight_final: 0.02,
  aux_weight_min: 0.01,
  aux_loss_type: 'focal',
  stage2_aux_update_mode: 'auto',
  stage2_aux_max_policy_ratio: 0.10,
  stage2_aux_policy_ratio_floor: 0.0001,
  stage2_aux_backbone_grad: false,
  triclass_class_weight_mode: 'balanced',
  triclass_class_weights: [3.0, 1.0, 3.0],
  triclass_max_class_weight: 8.0,
  triclass_neutral_false_positive_weight: 0.75,
  pivot_event_tolerance: 0.03,
  pivot_event_radius: 3,
  pivot_event_merge_gap: null,
  pivot_event_lookback: null
}

// Multi-stock selection
const selectedStockCodes = ref([])
const defaultDataset = ref('raw')

// Computed: stock dataset configurations for the table
const stockDatasetConfigs = computed(() => {
  return selectedStockCodes.value.map(code => {
    const existing = config.value.stock_configs.find(c => c.code === code)
    return existing || { code, dataset: defaultDataset.value }  // 默认使用全量数据
  })
})

const normalizeStockConfigs = (configs) => {
  if (!Array.isArray(configs)) return []
  return configs
    .filter(c => c && c.code)
    .map(c => ({
      code: c.code,
      dataset: c.dataset || defaultDataset.value
    }))
}

const normalizeReturnPredictionConfig = (rp) => {
  const targetMode = rp?.target_mode ?? defaultReturnPredictionConfig.target_mode
  const defaults = isEventTriClassMode(targetMode)
    ? { ...defaultReturnPredictionConfig, ...eventTriClassReturnPredictionDefaults }
    : defaultReturnPredictionConfig
  return {
    enabled: rp?.enabled ?? defaults.enabled,
    horizons: rp?.horizons ?? defaults.horizons,
    horizon_weights: rp?.horizon_weights ?? defaults.horizon_weights,
    loss_weight_initial: rp?.loss_weight_initial ?? defaults.loss_weight_initial,
    loss_weight_final: rp?.loss_weight_final ?? defaults.loss_weight_final,
    aux_weight_min: rp?.aux_weight_min ?? defaults.aux_weight_min,
    stage2_aux_decay_steps: rp?.stage2_aux_decay_steps ?? defaults.stage2_aux_decay_steps,
    stage2_aux_update_mode: rp?.stage2_aux_update_mode ?? defaults.stage2_aux_update_mode,
    stage2_aux_max_policy_ratio: rp?.stage2_aux_max_policy_ratio ?? defaults.stage2_aux_max_policy_ratio,
    stage2_aux_policy_ratio_floor: rp?.stage2_aux_policy_ratio_floor ?? defaults.stage2_aux_policy_ratio_floor,
    stage2_aux_backbone_grad: rp?.stage2_aux_backbone_grad ?? defaults.stage2_aux_backbone_grad,
    apply_to: rp?.apply_to ?? defaults.apply_to,
    threshold_return: rp?.threshold_return ?? defaults.threshold_return,
    pivot_event_tolerance: rp?.pivot_event_tolerance ?? defaults.pivot_event_tolerance,
    pivot_event_radius: rp?.pivot_event_radius ?? defaults.pivot_event_radius,
    pivot_event_merge_gap: rp?.pivot_event_merge_gap ?? defaults.pivot_event_merge_gap,
    pivot_event_lookback: rp?.pivot_event_lookback ?? defaults.pivot_event_lookback,
    target_mode: targetMode,
    direction_value_scale: rp?.direction_value_scale ?? defaults.direction_value_scale,
    training_stage: rp?.training_stage ?? defaults.training_stage,
    stage1_steps: rp?.stage1_steps ?? defaults.stage1_steps,
    stage1_policy_coef: rp?.stage1_policy_coef ?? defaults.stage1_policy_coef,
    stage1_freeze_critic: rp?.stage1_freeze_critic ?? defaults.stage1_freeze_critic,
    stage1_batch_size: rp?.stage1_batch_size ?? defaults.stage1_batch_size,
    stage1_dataset_batches: rp?.stage1_dataset_batches ?? defaults.stage1_dataset_batches,
    stage1_steps_per_round: rp?.stage1_steps_per_round ?? defaults.stage1_steps_per_round,
    stage1_eval_every_steps: rp?.stage1_eval_every_steps ?? defaults.stage1_eval_every_steps,
    stage1_val_dataset_batches: rp?.stage1_val_dataset_batches ?? defaults.stage1_val_dataset_batches,
    aux_loss_type: rp?.aux_loss_type ?? defaults.aux_loss_type,
    focal_gamma: rp?.focal_gamma ?? defaults.focal_gamma,
    focal_alpha_mode: rp?.focal_alpha_mode ?? defaults.focal_alpha_mode,
    focal_alpha: rp?.focal_alpha ?? defaults.focal_alpha,
    triclass_class_weight_mode: rp?.triclass_class_weight_mode ?? defaults.triclass_class_weight_mode,
    triclass_class_weights: rp?.triclass_class_weights ?? defaults.triclass_class_weights,
    triclass_max_class_weight: rp?.triclass_max_class_weight ?? defaults.triclass_max_class_weight,
    triclass_neutral_false_positive_weight: (
      rp?.triclass_neutral_false_positive_weight ??
      defaults.triclass_neutral_false_positive_weight
    )
  }
}

// Watch selectedStockCodes to sync with config.stock_configs
watch(selectedStockCodes, (newCodes) => {
  config.value.stock_configs = newCodes.map(code => {
    const existing = config.value.stock_configs.find(c => c.code === code)
    return existing || { code, dataset: defaultDataset.value }  // 默认使用全量数据
  })
  // Update stock_code for backward compatibility (use first selected)
  config.value.stock_code = newCodes.length > 0 ? newCodes[0] : ''
}, { deep: true })

const updateStockDataset = (code, dataset) => {
  const index = config.value.stock_configs.findIndex(c => c.code === code)
  if (index >= 0) {
    config.value.stock_configs[index].dataset = dataset
  } else {
    config.value.stock_configs.push({ code, dataset })
  }
}

const applyDefaultDatasetToAll = () => {
  config.value.stock_configs = config.value.stock_configs.map(c => ({
    ...c,
    dataset: defaultDataset.value
  }))
}

// Remove stock from selection
const removeStock = (code) => {
  selectedStockCodes.value = selectedStockCodes.value.filter(c => c !== code)
}

const formatRowCount = (rowCount) => {
  const count = Number(rowCount)
  return Number.isFinite(count) && count > 0 ? `${count}条` : '未统计'
}

const formatRowCountSuffix = (rowCount) => {
  const count = Number(rowCount)
  return Number.isFinite(count) && count > 0 ? ` (${count}条)` : ''
}

const sessions = ref([])
const loadingSessions = ref(false)
const cleaningAbnormalSessions = ref(false)
const currentSession = ref(null)
const currentSessionId = ref(null)
const metricsHistory = ref([])
const metricsHistoryStage1 = ref([])
const metricsHistoryStage2 = ref([])
const metricsHistoryStage1Val = ref([])
const stage1Sampling = ref(null)
const stageHistoryView = ref('current') // current | stage1 | stage2
const rewardsHistory = ref([])
const episodeHistory = ref([])
const episodeHistoryVersion = ref(0)  // Version counter for forcing reactivity
const stage1ValSmoothEnabled = ref(false)
const stage1ValSmoothWindow = ref(7)
const stage1ValShownHorizons = ref([20, -20])

const stageLabelMap = {
  stage1: '分类阶段',
  stage2: 'RL阶段'
}

const currentTrainingStage = computed(() => (
  currentSession.value?.current_stage || 'stage2'
))

const latestStage1Metric = computed(() => {
  if (!metricsHistoryStage1.value.length) return null
  return metricsHistoryStage1.value[metricsHistoryStage1.value.length - 1]
})

const stagePrimaryLabel = computed(() => (
  currentTrainingStage.value === 'stage1' ? '最新分类Loss' : '累计奖励'
))

const stagePrimaryValue = computed(() => {
  if (currentTrainingStage.value === 'stage1') {
    if (!latestStage1Metric.value) return null
    const lossValue = Number(latestStage1Metric.value?.return_pred_loss)
    return Number.isFinite(lossValue) ? lossValue : null
  }
  return Number(currentSession.value?.total_reward ?? 0)
})

const stagePrimaryDecimals = computed(() => (
  currentTrainingStage.value === 'stage1' ? 4 : 2
))

const stagePrimaryCardClass = computed(() => {
  if (stagePrimaryValue.value === null) return ''
  return stagePrimaryValue.value >= 0 ? 'positive' : 'negative'
})

const stagePrimaryDisplay = computed(() => {
  if (stagePrimaryValue.value === null) return '--'
  return stagePrimaryValue.value.toFixed(stagePrimaryDecimals.value)
})

const stage1SamplingPercent = computed(() => {
  const pct = Number(stage1Sampling.value?.progress_percent ?? 0)
  if (!Number.isFinite(pct)) return 0
  return Math.max(0, Math.min(100, Math.round(pct)))
})

const showStage1SamplingProgress = computed(() => {
  if (currentTrainingStage.value !== 'stage1') return false
  const sampling = stage1Sampling.value
  if (!sampling) return false
  return sampling.phase === 'val_build' || sampling.phase === 'train_build'
})

const stage1SamplingStatusText = computed(() => {
  const sampling = stage1Sampling.value
  if (!sampling) return '正在准备 Stage1 数据集...'

  const phaseText = sampling.phase === 'val_build' ? '验证集采样' : '训练集采样'
  const roundText = Number(sampling.round || 0) > 0 ? `第${sampling.round}轮` : '初始化'
  const collected = Number(sampling.collected_batches || 0)
  const target = Number(sampling.target_batches || 0)
  const collectSteps = Number(sampling.collect_steps || 0)
  const maxCollectSteps = Number(sampling.max_collect_steps || 0)
  const fallbackText = `${phaseText}(${roundText})：${collected}/${target} batches，采样步数 ${collectSteps}/${maxCollectSteps}`
  return sampling.last_message || fallbackText
})

const lossChartEmptyHint = computed(() => {
  if (effectiveHistoryStage.value === 'stage1') {
    if (showStage1SamplingProgress.value) {
      const collected = Number(stage1Sampling.value?.collected_batches || 0)
      const target = Number(stage1Sampling.value?.target_batches || 0)
      return `正在构建 Stage1 数据集（${collected}/${target} batches）`
    }
    return '暂无分类阶段损失数据，等待首个更新...'
  }
  return '暂无训练损失数据'
})

const effectiveHistoryStage = computed(() => {
  if (stageHistoryView.value === 'stage1') return 'stage1'
  if (stageHistoryView.value === 'stage2') return 'stage2'
  return currentTrainingStage.value
})

const selectedMetricsHistory = computed(() => {
  const stage = effectiveHistoryStage.value
  if (stage === 'stage1') {
    return metricsHistoryStage1.value.length > 0 ? metricsHistoryStage1.value : metricsHistory.value
  }
  if (stage === 'stage2') {
    return metricsHistoryStage2.value.length > 0 ? metricsHistoryStage2.value : metricsHistory.value
  }
  return metricsHistory.value
})

// Helper to update episode history with proper deep reactivity
const updateEpisodeHistory = (newHistory) => {
  // Create a deep copy to ensure all nested objects are reactive
  episodeHistory.value = JSON.parse(JSON.stringify(newHistory || []))
  episodeHistoryVersion.value++  // Increment version to trigger computed properties
  // Debug log for troubleshooting
  console.log('[EpisodeHistory] Updated', episodeHistory.value.length, 'episodes, version:', episodeHistoryVersion.value)
  if (episodeHistory.value.length > 0 && episodeHistory.value[0].reward_breakdown) {
    console.log('[EpisodeHistory] Sample reward_breakdown:', JSON.stringify(episodeHistory.value[0].reward_breakdown))
  }
}

// MA (Moving Average) configuration for each chart
const rewardChartMA = ref({ enabled: false, window: 10 })
const assetChartMA = ref({ enabled: false, window: 10 })
const tradeFreqChartMA = ref({ enabled: false, window: 10 })
const rewardBreakdownMA = ref({ enabled: false, window: 10 })

// === Dual-Layer 条件性显示 ===
// 检查当前配置或会话是否启用了 Dual-Layer 奖励优化
const showDualLayerCharts = computed(() => {
    // 优先使用当前训练配置
    if (config.value.use_dual_layer === true) {
        return true
    }
    // 如果有当前会话，检查会话配置
    if (currentSession.value?.config?.use_dual_layer === true) {
        return true
    }
    return false
})

// Dual-Layer 奖励对比图（Learned Reward vs Environment Reward）
const dualLayerRewardChartOption = computed(() => {
    const episodes = episodeHistory.value
    const labels = episodes.map(e => `#${e.episode}`)
    const learnedRewards = episodes.map(e => e.dual_layer_info?.learned_reward_total ?? 0)
    const envRewards = episodes.map(e => e.dual_layer_info?.env_reward_total ?? 0)
    const rewardDiffs = episodes.map(e => e.dual_layer_info?.reward_diff ?? 0)

    const len = episodes.length
    const startValue = Math.max(0, len - 20)
    const endValue = len > 0 ? len - 1 : 0

    return {
        backgroundColor: 'transparent',
        title: {
            text: 'Dual-Layer: Learned Reward vs Environment Reward',
            textStyle: { color: '#94a3b8', fontSize: 14 }
        },
        tooltip: {
            trigger: 'axis',
            formatter: params => {
                let result = `${params[0].axisValue}<br/>`
                params.forEach(p => {
                    result += `${p.marker} ${p.seriesName}: ${p.value?.toFixed(4) ?? 0}<br/>`
                })
                // 显示差异
                const idx = params[0].dataIndex
                const diff = rewardDiffs[idx]
                if (diff !== undefined) {
                    const diffColor = diff >= 0 ? '#22c55e' : '#ef4444'
                    result += `<span style="color: ${diffColor}">Diff: ${diff >= 0 ? '+' : ''}${diff.toFixed(4)}</span>`
                }
                return result
            }
        },
        legend: {
            data: ['Learned Reward (RL优化目标)', 'Environment Reward (参考)', '差异'],
            textStyle: { color: '#94a3b8' },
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
            name: 'Reward',
            nameTextStyle: { color: '#94a3b8' },
            axisLine: { lineStyle: { color: '#334155' } },
            axisLabel: { color: '#94a3b8' },
            splitLine: { lineStyle: { color: '#334155' } }
        },
        series: [
            {
                name: 'Learned Reward (RL优化目标)',
                type: 'line',
                data: learnedRewards,
                smooth: true,
                lineStyle: { width: 2, color: '#8b5cf6' },
                itemStyle: { color: '#8b5cf6' },
                areaStyle: { opacity: 0.2 }
            },
            {
                name: 'Environment Reward (参考)',
                type: 'line',
                data: envRewards,
                smooth: true,
                lineStyle: { width: 2, color: '#64748b', type: 'dashed' },
                itemStyle: { color: '#64748b' }
            },
            {
                name: '差异',
                type: 'bar',
                data: rewardDiffs,
                itemStyle: {
                    color: params => params.value >= 0 ? 'rgba(34, 197, 94, 0.6)' : 'rgba(239, 68, 68, 0.6)'
                }
            }
        ]
    }
})

// 元学习损失图
const metaLearningLossChartOption = computed(() => {
    const episodes = episodeHistory.value
    const labels = episodes.map(e => `#${e.episode}`)
    const rewardLosses = episodes.map(e => e.dual_layer_info?.reward_function_loss ?? 0)
    const valueLosses = episodes.map(e => e.dual_layer_info?.value_function_loss ?? 0)
    const metaLosses = episodes.map(e => e.dual_layer_info?.meta_gradient_loss ?? 0)

    const len = episodes.length
    const startValue = Math.max(0, len - 20)
    const endValue = len > 0 ? len - 1 : 0

    return {
        backgroundColor: 'transparent',
        title: {
            text: 'Meta-Learning Loss (Dual-Layer)',
            textStyle: { color: '#94a3b8', fontSize: 14 }
        },
        tooltip: {
            trigger: 'axis',
            formatter: params => {
                let result = `${params[0].axisValue}<br/>`
                params.forEach(p => {
                    result += `${p.marker} ${p.seriesName}: ${p.value?.toFixed(6) ?? 0}<br/>`
                })
                return result
            }
        },
        legend: {
            data: ['Reward Loss', 'Value Loss', 'Meta Loss'],
            textStyle: { color: '#94a3b8' },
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
            name: 'Loss',
            nameTextStyle: { color: '#94a3b8' },
            axisLine: { lineStyle: { color: '#334155' } },
            axisLabel: {
                color: '#94a3b8',
                formatter: val => val.toExponential(2)
            },
            splitLine: { lineStyle: { color: '#334155' } }
        },
        series: [
            {
                name: 'Reward Loss',
                type: 'line',
                data: rewardLosses,
                smooth: true,
                lineStyle: { width: 2, color: '#ef4444' },
                itemStyle: { color: '#ef4444' }
            },
            {
                name: 'Value Loss',
                type: 'line',
                data: valueLosses,
                smooth: true,
                lineStyle: { width: 2, color: '#f59e0b' },
                itemStyle: { color: '#f59e0b' }
            },
            {
                name: 'Meta Loss',
                type: 'line',
                data: metaLosses,
                smooth: true,
                lineStyle: { width: 2, color: '#3b82f6' },
                itemStyle: { color: '#3b82f6' }
            }
        ]
    }
})

// Helper function: calculate moving average
const calculateMA = (data, window) => {
  if (!window || window <= 1) return data
  return data.map((val, idx, arr) => {
    const start = Math.max(0, idx - window + 1)
    const slice = arr.slice(start, idx + 1)
    const sum = slice.reduce((a, b) => a + (parseFloat(b) || 0), 0)
    return sum / slice.length
  })
}

let ws = null
let pollInterval = null

// WebSocket connection management
const trainingWs = ref(null)
const wsReconnectAttempts = ref(0)
const wsConnected = ref(false)
const wsUsingFallback = ref(false)  // Whether we're using polling fallback

const closeTrainingStream = () => {
  if (trainingWs.value) {
    trainingWs.value.close()
    trainingWs.value = null
  }
  wsConnected.value = false
}

// Track metrics length for incremental updates
const lastMetricsLength = {
  metrics: 0,
  stage1: 0,
  stage2: 0,
  stage1_val: 0
}

const statusMap = {
  running: '运行中',
  running_backtests: '运行中',
  completed: '已完成',
  failed: '失败',
  pending: '等待中',
  cancelled: '已取消',
  stopped: '已停止',
  stale: '僵尸',
  paused: '已暂停'
}

const isTraining = computed(() => currentSession.value?.status === 'running')
const abnormalSessionStatuses = ['failed', 'cancelled', 'stopped', 'stale']
const abnormalSessionsCount = computed(() => {
  return sessions.value.filter(session => abnormalSessionStatuses.includes(session.status)).length
})
const updateCount = computed(() => metricsHistory.value.length)
const profileBreakdownRows = computed(() => {
  const breakdown = modelProfileResult.value?.parameter_count?.breakdown
  const total = Number(modelProfileResult.value?.parameter_count?.total || 0)
  if (!breakdown || typeof breakdown !== 'object') return []
  return Object.entries(breakdown).map(([name, count]) => {
    const countNum = Number(count) || 0
    const ratio = total > 0 ? `${((countNum / total) * 100).toFixed(2)}%` : '--'
    return { name, count: countNum, ratio }
  })
})

const progressPercent = computed(() => {
  if (!currentSession.value) return 0
  if (currentTrainingStage.value === 'stage1') {
    const total = Number(config.value.return_prediction?.stage1_steps || 0)
    const done = Number(currentSession.value.stage1_train_steps_done ?? currentSession.value.current_step ?? 0)
    if (total <= 0) return 0
    return Math.min(100, Math.round((done / total) * 100))
  }
  if (!config.value.step_num) return 0
  return Math.min(100, Math.round(
    ((currentSession.value.current_step || 0) / config.value.step_num) * 100
  ))
})

const lossChartOption = computed(() => {
  const chartMetrics = selectedMetricsHistory.value
  const isStage1View = effectiveHistoryStage.value === 'stage1'
  const hasReturnPredLoss = chartMetrics.some(m => m.return_pred_loss !== undefined && m.return_pred_loss !== null)
  const legendData = []
  const seriesList = []

  if (!isStage1View) {
    legendData.push('Total Loss', 'Policy Loss', 'Value Loss', 'Entropy Loss')
    seriesList.push(
      {
        name: 'Total Loss',
        type: 'line',
        data: chartMetrics.map(m => m.total_loss),
        smooth: true,
        lineStyle: { width: 2 }
      },
      {
        name: 'Policy Loss',
        type: 'line',
        data: chartMetrics.map(m => m.policy_loss),
        smooth: true,
        lineStyle: { width: 1, opacity: 0.7 }
      },
      {
        name: 'Value Loss',
        type: 'line',
        data: chartMetrics.map(m => m.value_loss),
        smooth: true,
        lineStyle: { width: 1, opacity: 0.7 }
      },
      {
        name: 'Entropy Loss',
        type: 'line',
        data: chartMetrics.map(m => m.entropy_loss),
        smooth: true,
        lineStyle: { width: 1, opacity: 0.7 },
        itemStyle: { color: '#f59e0b' }
      }
    )
  } else {
    legendData.push('Aux Total Loss')
    seriesList.push({
      name: 'Aux Total Loss',
      type: 'line',
      data: chartMetrics.map(m => m.total_loss),
      smooth: true,
      lineStyle: { width: 2 }
    })
  }

  if (hasReturnPredLoss) {
    legendData.push('Return Pred Loss')
    seriesList.push({
      name: 'Return Pred Loss',
      type: 'line',
      data: chartMetrics.map(m => m.return_pred_loss),
      smooth: true,
      lineStyle: { width: 1.5, opacity: 0.9 },
      itemStyle: { color: '#ec4899' }
    })
  }

  return {
    backgroundColor: 'transparent',
    tooltip: { trigger: 'axis' },
    legend: {
      data: legendData,
      textStyle: { color: '#94a3b8' }
    },
    xAxis: {
      type: 'category',
      name: '更新次数',
      nameLocation: 'middle',
      nameGap: 25,
      nameTextStyle: { color: '#94a3b8' },
      data: chartMetrics.map((_, i) => `#${i + 1}`),
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8', interval: 'auto' }
    },
    yAxis: {
      type: 'value',
      name: 'Loss',
      nameTextStyle: { color: '#94a3b8' },
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8', formatter: '{value}' },
      splitLine: { lineStyle: { color: '#334155' } }
    },
    series: seriesList
  }
})

const rewardChartOption = computed(() => ({
  backgroundColor: 'transparent',
  tooltip: { trigger: 'axis' },
  xAxis: {
    type: 'category',
    name: '更新次数',
    nameLocation: 'middle',
    nameGap: 25,
    nameTextStyle: { color: '#94a3b8' },
    data: rewardsHistory.value.map((_, i) => `#${i + 1}`),
    axisLine: { lineStyle: { color: '#334155' } },
    axisLabel: { color: '#94a3b8', interval: 'auto' }
  },
  yAxis: {
    type: 'value',
    name: '累计奖励',
    nameTextStyle: { color: '#94a3b8' },
    axisLine: { lineStyle: { color: '#334155' } },
    axisLabel: { color: '#94a3b8' },
    splitLine: { lineStyle: { color: '#334155' } }
  },
  series: [{
    name: 'Reward',
    type: 'line',
    data: rewardsHistory.value,
    smooth: true,
    areaStyle: { opacity: 0.3 },
    lineStyle: { color: '#10b981' },
    itemStyle: { color: '#10b981' }
  }]
}))

const stage1ValAvailableHorizons = computed(() => {
  if (config.value?.return_prediction?.target_mode === 'direction_value') return []
  const cfgHorizons = Array.isArray(config.value?.return_prediction?.horizons)
    ? config.value.return_prediction.horizons.map(h => Number(h)).filter(h => Number.isFinite(h) && h !== 0)
    : []
  const metricHorizons = new Set()
  const latest = metricsHistoryStage1Val.value[metricsHistoryStage1Val.value.length - 1] || {}
  Object.keys(latest).forEach(k => {
    const matched = /^return_pred_f1_h(-?\d+)$/.exec(k)
    if (matched) metricHorizons.add(Number(matched[1]))
  })
  return Array.from(new Set([...cfgHorizons, ...Array.from(metricHorizons)])).sort((a, b) => a - b)
})

watch(stage1ValAvailableHorizons, (horizons) => {
  if (!Array.isArray(horizons) || horizons.length === 0) {
    stage1ValShownHorizons.value = []
    return
  }
  const next = stage1ValShownHorizons.value
    .map(h => Number(h))
    .filter(h => horizons.includes(h))
  stage1ValShownHorizons.value = next.length > 0 ? next : horizons.slice()
}, { immediate: true })

const stage1ValChartOption = computed(() => {
  const metrics = metricsHistoryStage1Val.value
  if (!Array.isArray(metrics) || metrics.length === 0) return {}

  const shownHorizons = stage1ValShownHorizons.value
  const xData = metrics.map(m => `#${m.step ?? '-'}`)
  const valLossRaw = metrics.map(m => Number(m.return_pred_loss ?? m.total_loss ?? 0))
  const valLossData = stage1ValSmoothEnabled.value
    ? calculateMA(valLossRaw, stage1ValSmoothWindow.value)
    : valLossRaw

  const series = [{
    name: 'Val Return Pred Loss',
    type: 'line',
    data: valLossData,
    smooth: true,
    yAxisIndex: 0,
    lineStyle: { width: 2, color: '#38bdf8' },
    itemStyle: { color: '#38bdf8' }
  }]

  const directionValueMode = config.value?.return_prediction?.target_mode === 'direction_value'
  if (directionValueMode) {
    const addDirectionMetric = (name, key, color, yAxisIndex = 1) => {
      const raw = metrics.map(m => {
        const val = Number(m[key])
        return Number.isFinite(val) ? val : null
      })
      const data = stage1ValSmoothEnabled.value
        ? calculateMA(raw.map(v => v === null ? 0 : v), stage1ValSmoothWindow.value)
        : raw
      series.push({
        name,
        type: 'line',
        data,
        smooth: true,
        yAxisIndex,
        lineStyle: { width: 1.6, color },
        itemStyle: { color }
      })
    }
    addDirectionMetric('Direction MAE', 'return_pred_direction_mae', '#f59e0b', 0)
    addDirectionMetric('Direction Sign Acc', 'return_pred_direction_sign_acc', '#10b981', 1)
    addDirectionMetric('Direction Corr', 'return_pred_direction_corr', '#ec4899', 1)
  } else {
    shownHorizons.forEach((h, idx) => {
      const key = `return_pred_f1_h${h}`
      const raw = metrics.map(m => {
        const val = m[key]
        return Number.isFinite(Number(val)) ? Number(val) : null
      })
      const data = stage1ValSmoothEnabled.value
        ? calculateMA(raw.map(v => v === null ? 0 : v), stage1ValSmoothWindow.value)
        : raw
      series.push({
        name: `Val F1 ${getReturnPredLabel(h)}`,
        type: 'line',
        data,
        smooth: true,
        yAxisIndex: 1,
        lineStyle: { width: 1.6, color: ['#f59e0b', '#10b981', '#ec4899', '#a855f7', '#22d3ee'][idx % 5] },
        itemStyle: { color: ['#f59e0b', '#10b981', '#ec4899', '#a855f7', '#22d3ee'][idx % 5] }
      })
    })
  }

  return {
    backgroundColor: 'transparent',
    tooltip: { trigger: 'axis' },
    legend: {
      data: series.map(s => s.name),
      textStyle: { color: '#94a3b8' }
    },
    grid: { left: '4%', right: '6%', bottom: 35, containLabel: true },
    xAxis: {
      type: 'category',
      name: '评估点',
      nameTextStyle: { color: '#94a3b8' },
      data: xData,
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8', interval: 'auto' }
    },
    yAxis: [
      {
        type: 'value',
        name: 'Val Loss',
        nameTextStyle: { color: '#94a3b8' },
        axisLine: { lineStyle: { color: '#334155' } },
        axisLabel: { color: '#94a3b8' },
        splitLine: { lineStyle: { color: '#334155' } }
      },
      {
        type: 'value',
        name: directionValueMode ? 'Acc/Corr' : 'Val F1',
        min: directionValueMode ? -1 : 0,
        max: 1,
        nameTextStyle: { color: '#94a3b8' },
        axisLine: { lineStyle: { color: '#334155' } },
        axisLabel: { color: '#94a3b8' },
        splitLine: { show: false }
      }
    ],
    series
  }
})

// Episode-level charts for convergence overview
const episodeRewardChartOption = computed(() => {
  const rawData = episodeHistory.value.map(e => parseFloat(e.total_reward?.toFixed(2)) || 0)
  const displayData = rewardChartMA.value.enabled
    ? calculateMA(rawData, rewardChartMA.value.window)
    : rawData

  const len = episodeHistory.value.length
  // 默认显示最近20条数据
  const startValue = Math.max(0, len - 20)
  const endValue = len > 0 ? len - 1 : 0

  return {
    backgroundColor: 'transparent',
    title: { text: 'Episode 总奖励', textStyle: { color: '#94a3b8', fontSize: 14 } },
    tooltip: {
      trigger: 'axis',
      formatter: params => {
        const idx = params[0].dataIndex
        const rawVal = rawData[idx]
        const displayVal = displayData[idx]
        const isMA = rewardChartMA.value.enabled
        // 修复：使用真实的 episode 编号，而不是 idx + 1
        const episodeNum = episodeHistory.value[idx]?.episode ?? (idx + 1)
        return `Episode ${episodeNum}<br/>${isMA ? 'MA: ' : ''}${displayVal?.toFixed(2) || 0}${!isMA ? `<br/>Raw: ${rawVal?.toFixed(2) || 0}` : ''}`
      }
    },
    xAxis: {
      type: 'category',
      name: 'Episode',
      nameLocation: 'middle',
      nameGap: 25,
      nameTextStyle: { color: '#94a3b8' },
      data: episodeHistory.value.map(e => `#${e.episode}`),
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8', interval: 'auto' }
    },
    yAxis: {
      type: 'value',
      name: '总奖励',
      nameTextStyle: { color: '#94a3b8' },
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' },
      splitLine: { lineStyle: { color: '#334155' } }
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
    grid: { left: '3%', right: '4%', bottom: 30, containLabel: true },
    series: [{
      name: 'Total Reward',
      type: 'line',
      data: displayData,
      smooth: true,
      areaStyle: { opacity: 0.2 },
      lineStyle: { color: '#8b5cf6', width: 2 },
      itemStyle: { color: '#8b5cf6' }
    }]
  }
})

const episodeAssetChartOption = computed(() => {
  const rawData = episodeHistory.value.map(e => parseFloat(e.final_asset?.toFixed(2)) || 0)
  const displayData = assetChartMA.value.enabled
    ? calculateMA(rawData, assetChartMA.value.window)
    : rawData

  const len = episodeHistory.value.length
  // 默认显示最近20条数据
  const startValue = Math.max(0, len - 20)
  const endValue = len > 0 ? len - 1 : 0

  return {
    backgroundColor: 'transparent',
    title: { text: 'Episode 最终资产', textStyle: { color: '#94a3b8', fontSize: 14 } },
    tooltip: {
      trigger: 'axis',
      formatter: params => {
        const idx = params[0].dataIndex
        const rawVal = rawData[idx]
        const displayVal = displayData[idx]
        const isMA = assetChartMA.value.enabled
        // 修复：使用真实的 episode 编号，而不是 idx + 1
        const episodeNum = episodeHistory.value[idx]?.episode ?? (idx + 1)
        return `Episode ${episodeNum}<br/>${isMA ? 'MA: ' : ''}${displayVal?.toFixed(2) || 0}${!isMA ? `<br/>Raw: ${rawVal?.toFixed(2) || 0}` : ''}`
      }
    },
    xAxis: {
      type: 'category',
      name: 'Episode',
      nameLocation: 'middle',
      nameGap: 25,
      nameTextStyle: { color: '#94a3b8' },
      data: episodeHistory.value.map(e => `#${e.episode}`),
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8', interval: 'auto' }
    },
    yAxis: {
      type: 'value',
      name: '资产',
      nameTextStyle: { color: '#94a3b8' },
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' },
      splitLine: { lineStyle: { color: '#334155' } }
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
    grid: { left: '3%', right: '4%', bottom: 30, containLabel: true },
    series: [{
      name: 'Final Asset',
      type: 'line',
      data: displayData,
      smooth: true,
      areaStyle: { opacity: 0.2 },
      lineStyle: { color: '#f59e0b', width: 2 },
      itemStyle: { color: '#f59e0b' }
    }]
  }
})

// Max Drawdown Chart
const episodeDrawdownChartOption = computed(() => ({
  backgroundColor: 'transparent',
  title: { text: '最大回撤 (%)', textStyle: { color: '#94a3b8', fontSize: 14 } },
  tooltip: { 
    trigger: 'axis',
    formatter: params => `${params[0].name}<br/>最大回撤: ${params[0].value}%`
  },
  xAxis: {
    type: 'category',
    name: 'Episode',
    nameLocation: 'middle',
    nameGap: 25,
    nameTextStyle: { color: '#94a3b8' },
    data: episodeHistory.value.map(e => `#${e.episode}`),
    axisLine: { lineStyle: { color: '#334155' } },
    axisLabel: { color: '#94a3b8', interval: 'auto' }
  },
  yAxis: {
    type: 'value',
    name: '回撤%',
    nameTextStyle: { color: '#94a3b8' },
    axisLine: { lineStyle: { color: '#334155' } },
    axisLabel: { color: '#94a3b8' },
    splitLine: { lineStyle: { color: '#334155' } }
  },
  dataZoom: [
    { 
      type: 'slider', 
      show: true, 
      bottom: 5, 
      height: 15,
      startValue: Math.max(0, episodeHistory.value.length - 20),
      endValue: episodeHistory.value.length - 1
    },
    { type: 'inside' }
  ],
  grid: { left: '3%', right: '4%', bottom: 30, containLabel: true },
  series: [{
    name: 'Max Drawdown',
    type: 'bar',
    data: episodeHistory.value.map(e => ({
      value: e.max_drawdown ?? 0,
      itemStyle: {
         color: (e.max_drawdown ?? 0) > 30 ? '#ef4444' : (e.max_drawdown ?? 0) > 15 ? '#f59e0b' : '#22c55e',
         opacity: e.has_details ? 1 : 0.6,
         borderColor: e.has_details ? '#fff' : 'transparent',
         borderWidth: e.has_details ? 1 : 0
      }
    })),
    // data: episodeHistory.value.map(e => e.max_drawdown ?? 0),
    // itemStyle: { 
    //   color: params => params.value > 30 ? '#ef4444' : params.value > 15 ? '#f59e0b' : '#22c55e'
    // }
  }]
}))

// --- Episode Detail Logic ---
const episodeDetailVisible = ref(false)
const loadingDetail = ref(false)
const episodeDetailData = ref(null)
const episodeReturnPredSnapshot = ref(null) // Freeze sub-chart data while dialog is open
const returnPredLegendSelected = ref({})
const returnPredSmoothEnabled = ref(false)
const returnPredSmoothWindow = ref(5)

const onReturnPredLegendSelectChanged = (evt) => {
  if (!evt || typeof evt.selected !== 'object') return
  returnPredLegendSelected.value = { ...evt.selected }
}

const handleChartClick = (params) => {
  const index = params.dataIndex
  if (index >= 0 && index < episodeHistory.value.length) {
    const episode = episodeHistory.value[index]
    if (episode.has_details) {
      loadEpisodeDetail(episode.episode)
    } else {
      // Check if it's best reward or %10 == 0 manually if flag missing (backward compat)
      // But we added flag in backend. 
      // If old session, flag might be missing.
      // Just try to load.
      if (episode.has_details === undefined) {
         loadEpisodeDetail(episode.episode)
      } else {
         ElMessage.info('该 Episode 未保存详细轨迹')
      }
    }
  }
}

const loadEpisodeDetail = async (episodeNum) => {
  if (!currentSession.value?.id) return
  
  episodeDetailVisible.value = true
  loadingDetail.value = true
  episodeDetailData.value = null
  episodeReturnPredSnapshot.value = null
  returnPredLegendSelected.value = {}
  
  try {
    const data = await trainingApi.getEpisode(currentSession.value.id, episodeNum)
    episodeDetailData.value = data
    episodeReturnPredSnapshot.value = JSON.parse(JSON.stringify(data))
    await resolveSecurityNames([data.stock_code])
  } catch (error) {
    ElMessage.error('无法加载 Episode 详情')
    episodeDetailVisible.value = false
  } finally {
    loadingDetail.value = false
  }
}

watch(episodeDetailVisible, (visible) => {
  if (!visible) {
    episodeReturnPredSnapshot.value = null
    returnPredLegendSelected.value = {}
  }
})

const normalizeSecurityCode = (code) => String(code || '').trim()

const isUsefulSecurityName = (name, code) => {
  const normalizedName = String(name || '').trim()
  const normalizedCode = normalizeSecurityCode(code)
  return Boolean(normalizedName) && normalizedName !== normalizedCode
}

const findLocalStockName = (code) => {
  const normalizedCode = normalizeSecurityCode(code)
  if (!normalizedCode) return ''

  const stock = localStocks.value.find(s => {
    const localCode = normalizeSecurityCode(s.code)
    return localCode === normalizedCode || localCode.endsWith(normalizedCode) || normalizedCode.endsWith(localCode)
  })
  return stock?.name || ''
}

const resolveSecurityNames = async (codes) => {
  const pendingCodes = [...new Set(
    (codes || [])
      .map(normalizeSecurityCode)
      .filter(code => code && !securityNameLookup.value[code])
  )]
  if (pendingCodes.length === 0) return

  try {
    const result = await dataApi.getNames(pendingCodes)
    securityNameLookup.value = {
      ...securityNameLookup.value,
      ...(result.names || {})
    }
  } catch (error) {
    console.warn('Failed to resolve security names:', error)
  }
}

const getSecurityDisplayName = (code, explicitName = '') => {
  const normalizedCode = normalizeSecurityCode(code)
  if (isUsefulSecurityName(explicitName, normalizedCode)) return String(explicitName).trim()

  const localName = findLocalStockName(normalizedCode)
  if (isUsefulSecurityName(localName, normalizedCode)) return localName

  const cachedName = securityNameLookup.value[normalizedCode]
  if (isUsefulSecurityName(cachedName, normalizedCode)) return cachedName

  return normalizedCode || 'Stock'
}

// Dialog title for episode detail
const episodeDialogTitle = computed(() => {
  if (!episodeDetailData.value) return 'Episode 详细分析'

  const episode = episodeDetailData.value.episode
  const code = episodeDetailData.value.stock_code
  const name = episodeDetailData.value.stock_name
  const displayName = getSecurityDisplayName(code, name)

  if (displayName) {
    return `Episode ${episode} - ${displayName} 详情`
  }
  return `Episode ${episode} 详细分析`
})

// Detail Chart Option
const episodeDetailOption = computed(() => {
  if (!episodeDetailData.value) return {}
  
  const steps = episodeDetailData.value.steps || []
  const dates = steps.map(s => s.date)
  const prices = steps.map(s => s.price)
  const assets = steps.map(s => s.asset)

  // ========== 归一化为收益率百分比 ==========
  const priceBase = prices[0] || 1
  const assetBase = assets[0] || 1
  const priceReturns = prices.map(p => ((p / priceBase) - 1) * 100)
  const assetReturns = assets.map(a => ((a / assetBase) - 1) * 100)
  // =========================================
  
  // Extra data for tooltip
  const balances = steps.map(s => s.balance)
  const stocks = steps.map(s => s.stock_owned)
  const actionValues = steps.map(s => {
      // Return percentage string for tooltip
      if (s.action_value !== undefined) return (s.action_value * 100).toFixed(1) + '%'
      return 'N/A'
  })
  
  // Construct markers
  const markers = []
  steps.forEach((s, i) => {
    // Check if trade actually happened (amount > 0)
    // User requested strict filtering of unreasonable actions
    const isExecuted = (s.trade_amount !== undefined && s.trade_amount > 0)
    
    // Legacy support: if trade_amount undefined, show it (assume valid)
    const legacyValid = (s.trade_amount === undefined)
    
    if (!isExecuted && !legacyValid) return
    
    if (s.action_type === 'buy') {
      markers.push({
        name: 'Buy',
        coord: [i, s.price],
        value: s.trade_amount ? `Buy: ${s.trade_amount}` : 'Buy',
        itemStyle: { color: '#ef4444' },
        symbol: 'arrow', 
        symbolSize: 8,
        symbolRotate: 0,
        label: { show: false },
        tooltip: {
            formatter: `Buy<br/>Price: ${s.price}<br/>Amount: ${s.trade_amount || 'N/A'}`
        }
      })
    } else if (s.action_type === 'sell') {
      markers.push({
        name: 'Sell',
        coord: [i, s.price],
        value: s.trade_amount ? `Sell: ${s.trade_amount}` : 'Sell',
        itemStyle: { color: '#22c55e' },
        symbol: 'arrow',
        symbolSize: 8,
        symbolRotate: 180,
        label: { show: false },
        tooltip: {
            formatter: `Sell<br/>Price: ${s.price}<br/>Amount: ${s.trade_amount || 'N/A'}`
        }
      })
    }
  })

  const returnPredHorizonRaw = Array.isArray(episodeDetailData.value.return_pred_horizons)
    ? episodeDetailData.value.return_pred_horizons.map(h => Number(h))
    : []
  const profitPredThreshold = RETURN_PRED_DIRECTION_THRESHOLD
  const profitPredOverlay = buildReturnPredictionDirectionOverlay({
    steps,
    dates,
    priceReturns,
    horizons: returnPredHorizonRaw,
    targetMode: episodeDetailData.value.return_pred_target_mode,
    threshold: profitPredThreshold
  })
  const profitPredByIndex = profitPredOverlay.scoreByDecisionIndex
  const detailReturnPredTargetMode = String(episodeDetailData.value.return_pred_target_mode || '').toLowerCase()
  const detailUsesLargeTrendBinary = isLargeTrendBinaryMode(detailReturnPredTargetMode)
  const detailUsesEventTriClass = isEventTriClassMode(detailReturnPredTargetMode)
  const bullishPredArrowName = detailUsesLargeTrendBinary
    ? '分类头大涨箭头'
    : (detailUsesEventTriClass ? '分类头大涨箭头' : '分类头看涨箭头')
  const bearishPredArrowName = detailUsesEventTriClass ? '分类头大跌箭头' : '分类头看跌箭头'
  const detailLegendData = detailUsesLargeTrendBinary
    ? ['基准收益 (Price)', '策略收益 (Asset)', '分类头大涨信号段', bullishPredArrowName]
    : (
      detailUsesEventTriClass
        ? ['基准收益 (Price)', '策略收益 (Asset)', '分类头大涨事件段', '分类头大跌事件段', bullishPredArrowName, bearishPredArrowName]
        : ['基准收益 (Price)', '策略收益 (Asset)', '分类头看涨段', '分类头看跌段', bullishPredArrowName, bearishPredArrowName]
    )
  const buildPredictionArrowData = markers => markers.map(marker => ({
    value: [marker.index, marker.value],
    prediction: marker
  }))


  return {
    backgroundColor: '#1e293b',
    title: {
      text: (() => {
        const code = episodeDetailData.value.stock_code
        const stockName = getSecurityDisplayName(code, episodeDetailData.value.stock_name)

        return `Episode ${episodeDetailData.value.episode} [${stockName}] 详情 (Reward: ${episodeDetailData.value.total_reward})`
      })(),
      left: 'center',
      textStyle: { color: '#f8fafc' }
    },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'cross' },
      backgroundColor: 'rgba(30, 41, 59, 0.9)',
      borderColor: '#334155',
      textStyle: { color: '#f8fafc' },
      formatter: function (params) {
        const index = params[0].dataIndex
        const step = steps[index]
        if (!step) return ''
        
        let html = `<div style="font-weight:bold;border-bottom:1px solid #475569;padding-bottom:4px;margin-bottom:4px;">${step.date} (Step ${index})</div>`
        html += `<table style="width:100%;text-align:left;border-spacing:8px 2px;">`
        
        // Market & Asset with returns
        const priceReturn = ((step.price / priceBase) - 1) * 100
        const assetReturn = ((step.asset / assetBase) - 1) * 100
        const excessReturn = assetReturn - priceReturn

        html += `<tr><td style="color:#94a3b8">Price:</td><td style="color:#3b82f6">${step.price.toFixed(2)} (${priceReturn >= 0 ? '+' : ''}${priceReturn.toFixed(2)}%)</td></tr>`
        html += `<tr><td style="color:#94a3b8">Asset:</td><td style="color:#f59e0b">${step.asset.toFixed(2)} (${assetReturn >= 0 ? '+' : ''}${assetReturn.toFixed(2)}%)</td></tr>`

        // 超额收益
        const excessColor = excessReturn >= 0 ? '#22c55e' : '#ef4444'
        html += `<tr><td style="color:#94a3b8">超额收益:</td><td style="color:${excessColor}">${excessReturn >= 0 ? '+' : ''}${excessReturn.toFixed(2)}%</td></tr>`
        
        html += `<tr><td colspan="2" style="height:4px"></td></tr>`
        
        // Portfolio State
        html += `<tr><td style="color:#94a3b8">Balance:</td><td style="color:#10b981">${step.balance.toFixed(2)}</td></tr>`
        html += `<tr><td style="color:#94a3b8">Stock:</td><td style="color:#8b5cf6">${step.stock_owned}</td></tr>`
        
        html += `<tr><td colspan="2" style="height:4px"></td></tr>`
        
        // Action Info
        let actionColor = '#94a3b8'
        if (step.action_type === 'buy') actionColor = '#ef4444'
        if (step.action_type === 'sell') actionColor = '#22c55e'
        
        const actionVal = step.action_value !== undefined ? (step.action_value * 100).toFixed(1) + '%' : 'N/A'
        html += `<tr><td style="color:#94a3b8">Action:</td><td style="color:${actionColor}">${step.action_type.toUpperCase()} (${actionVal})</td></tr>`

        if (profitPredByIndex.has(index)) {
          const point = profitPredByIndex.get(index)
          const pred = getReturnPredPointPresentation(point, profitPredThreshold, detailReturnPredTargetMode)
          html += `<tr><td style="color:#94a3b8">${detailUsesLargeTrendBinary ? '大涨概率:' : (detailUsesEventTriClass ? '事件分类:' : '方向值:')}</td><td style="color:${pred.color}">${pred.text} ${pred.valueLabel}</td></tr>`
          if (detailUsesLargeTrendBinary || detailUsesEventTriClass) {
            html += `<tr><td style="color:#94a3b8"></td><td style="color:#64748b">${pred.note}</td></tr>`
          }
        }
        
        if (step.trade_amount > 0) {
            html += `<tr><td style="color:#94a3b8">Trade:</td><td style="color:#e2e8f0">${step.trade_amount} shares</td></tr>`
        } else if (step.action_type !== 'hold' && Math.abs(step.action_value || 0) > 0.05) {
             // Show why trade didn't happen if action was significant
             html += `<tr><td style="color:#94a3b8">Trade:</td><td style="color:#64748b">0 (Invalid)</td></tr>`
        }

        html += `</table>`
        return html
      }
    },
    legend: {
      data: detailLegendData,
      top: 30,
      textStyle: { color: '#94a3b8' }
    },
    grid: { left: '5%', right: '8%', height: '65%', top: '12%', containLabel: true },
    xAxis: {
      type: 'category',
      data: dates,
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8', rotate: 45, interval: 'auto' }
    },
    yAxis: {
      type: 'value',
      name: '收益率 (%)',
      position: 'left',
      axisLabel: {
        color: '#94a3b8',
        formatter: '{value}%'
      },
      splitLine: { lineStyle: { color: '#334155' } },
      axisLine: { show: true, lineStyle: { color: '#94a3b8' } }
    },
    series: [
      {
        name: '基准收益 (Price)',
        type: 'line',
        data: priceReturns,
        smooth: true,
        itemStyle: { color: '#3b82f6' },
        lineStyle: { width: 2 },
        markPoint: {
          data: markers.map(m => ({
            ...m,
            coord: [m.coord[0], priceReturns[m.coord[0]]]  // 更新坐标到收益率
          }))
        }
      },
      {
        name: '策略收益 (Asset)',
        type: 'line',
        data: assetReturns,
        smooth: true,
        itemStyle: { color: '#f59e0b' },
        lineStyle: { width: 2 },
        areaStyle: { opacity: 0.1 }
      },
      {
        name: detailUsesLargeTrendBinary
          ? '分类头大涨信号段'
          : (detailUsesEventTriClass ? '分类头大涨事件段' : '分类头看涨段'),
        type: 'line',
        data: profitPredOverlay.bullishPriceLine,
        connectNulls: false,
        showSymbol: false,
        smooth: true,
        lineStyle: { color: '#991b1b', width: 4 },
        z: 18
      },
      ...(!detailUsesLargeTrendBinary ? [{
        name: detailUsesEventTriClass ? '分类头大跌事件段' : '分类头看跌段',
        type: 'line',
        data: profitPredOverlay.bearishPriceLine,
        connectNulls: false,
        showSymbol: false,
        smooth: true,
        lineStyle: { color: '#166534', width: 4 },
        z: 18
      }] : []),
      {
        name: bullishPredArrowName,
        type: 'scatter',
        data: buildPredictionArrowData(profitPredOverlay.bullishPriceMarkers),
        symbol: 'triangle',
        symbolSize: 11,
        symbolRotate: 0,
        itemStyle: {
          color: '#fb7185',
          borderColor: '#fecdd3',
          borderWidth: 1
        },
        emphasis: { scale: 1.3 },
        z: 30,
        tooltip: {
          formatter: params => {
            const point = params?.data?.prediction
            if (!point) return bullishPredArrowName
            const pred = getReturnPredPointPresentation(point, profitPredThreshold, detailReturnPredTargetMode)
            return `${point.date}<br/>${pred.text}: ${pred.valueLabel}`
          }
        }
      },
      ...(!detailUsesLargeTrendBinary ? [{
        name: bearishPredArrowName,
        type: 'scatter',
        data: buildPredictionArrowData(profitPredOverlay.bearishPriceMarkers),
        symbol: 'triangle',
        symbolSize: 11,
        symbolRotate: 180,
        itemStyle: {
          color: '#34d399',
          borderColor: '#bbf7d0',
          borderWidth: 1
        },
        emphasis: { scale: 1.3 },
        z: 30,
        tooltip: {
          formatter: params => {
            const point = params?.data?.prediction
            if (!point) return bearishPredArrowName
            const pred = getReturnPredPointPresentation(point, profitPredThreshold, detailReturnPredTargetMode)
            return `${point.date}<br/>${pred.text}: ${pred.valueLabel}`
          }
        }
      }] : [])
    ]
  }
})

const normalizeHorizons = (horizons) => {
  const deduped = []
  ;(horizons || []).forEach(h => {
    const num = Number(h)
    if (Number.isFinite(num) && num !== 0 && !deduped.includes(num)) {
      deduped.push(num)
    }
  })
  return deduped
}

const getReturnPredHorizonDays = h => Math.abs(Number(h) || 0)

const getReturnPredLabel = h => {
  const days = getReturnPredHorizonDays(h)
  const threshold = Number(
    episodeReturnPredSnapshot.value?.return_pred_threshold ??
    episodeDetailData.value?.return_pred_threshold ??
    config.value?.return_prediction?.threshold_return ??
    0.2
  )
  const pct = (Number.isFinite(threshold) ? threshold * 100 : 20).toFixed(0)
  if (Number(h) < 0) return `${days}日跌破-${pct}%`
  return `${days}日上涨+${pct}%`
}

const getReturnPredHorizons = (steps, detailSnapshot) => {
  const horizonsFromDetail = Array.isArray(detailSnapshot?.return_pred_horizons)
    ? detailSnapshot.return_pred_horizons
    : []
  const samplePred = steps.find(s => Array.isArray(s.return_pred))
  const predLen = samplePred?.return_pred?.length || 0
  const configuredHorizons = normalizeHorizons(config.value?.return_prediction?.horizons || [])
  const targetMode = String(detailSnapshot?.return_pred_target_mode || '').toLowerCase()

  if (targetMode === 'direction_value' || predLen === 1) {
    const positiveHorizon = normalizeHorizons(horizonsFromDetail).find(h => h > 0) ??
      configuredHorizons.find(h => h > 0) ??
      20
    return [Math.abs(Number(positiveHorizon) || 20)]
  }

  const fallbackHorizons = configuredHorizons.length === predLen
    ? configuredHorizons
    : Array.from({ length: predLen }, (_, i) => i + 1)

  if (horizonsFromDetail.length > 0) return normalizeHorizons(horizonsFromDetail)
  return normalizeHorizons(fallbackHorizons)
}

const smoothNullableSeries = (data, windowSize) => {
  if (!windowSize || windowSize <= 1) return data.slice()
  const half = Math.floor(windowSize / 2)
  return data.map((val, idx) => {
    if (val === null || val === undefined) return null
    let sum = 0
    let count = 0
    const start = Math.max(0, idx - half)
    const end = Math.min(data.length - 1, idx + half)
    for (let j = start; j <= end; j++) {
      const x = data[j]
      if (x === null || x === undefined) continue
      sum += x
      count += 1
    }
    return count > 0 ? sum / count : null
  })
}

const episodeReturnPredBase = computed(() => {
  const detail = episodeReturnPredSnapshot.value
  if (!detail) return null

  const steps = detail.steps || []
  if (!steps.length) return null

  const hasPred = steps.some(s => Array.isArray(s.return_pred))
  if (!hasPred) return null

  const horizons = getReturnPredHorizons(steps, detail)
  if (!horizons.length) return null

  const horizonIndexMap = new Map(horizons.map((h, idx) => [h, idx]))
  return {
    steps,
    dates: steps.map(s => s.date),
    n: steps.length,
    horizons,
    horizonIndexMap,
    targetMode: String(detail?.return_pred_target_mode || '').toLowerCase()
  }
})

const episodeReturnPredHorizonOptions = computed(() => (
  episodeReturnPredBase.value?.horizons || []
))

const hasEpisodeReturnPredSeries = computed(() => {
  const option = episodeReturnPredOption.value
  return Array.isArray(option?.series) && option.series.length > 0
})

const isEpisodeReturnPredLargeTrendBinary = computed(() => (
  isLargeTrendBinaryMode(episodeReturnPredBase.value?.targetMode)
))

const isEpisodeReturnPredEventTriClass = computed(() => (
  isEventTriClassMode(episodeReturnPredBase.value?.targetMode)
))

const episodeReturnPredMetricsCaption = computed(() => (
  isEpisodeReturnPredLargeTrendBinary.value
    ? '大涨概率统计（仅模型决策日预测；红=触发大涨信号，灰=未触发；低概率不代表看跌）'
    : (
      isEpisodeReturnPredEventTriClass.value
        ? '事件三分类统计（仅模型决策日预测；红=大涨事件，绿=大跌事件，灰=中性/无大事件）'
        : '方向值统计（仅模型决策日预测；红=偏未来上涨，绿=偏未来下跌，灰=不明确）'
    )
))

const episodeReturnPredMetricLabels = computed(() => (
  isEpisodeReturnPredLargeTrendBinary.value
    ? {
        threshold: '信号阈值',
        bullish: '大涨信号天数',
        bearish: '看跌输出',
        neutral: '未触发',
        strongMean: '信号均值'
      }
    : (
      isEpisodeReturnPredEventTriClass.value
        ? {
            threshold: '事件阈值',
            bullish: '大涨事件天数',
            bearish: '大跌事件天数',
            neutral: '中性天数',
            strongMean: '事件强度均值'
          }
        : {
            threshold: '方向阈值',
            bullish: '看涨天数',
            bearish: '看跌天数',
            neutral: '不明确',
            strongMean: '强信号均值'
          }
    )
))

const episodeReturnPredMetricsRows = computed(() => {
  const base = episodeReturnPredBase.value
  if (!base) return []

  const overlay = buildReturnPredictionDirectionOverlay({
    steps: base.steps,
    dates: base.dates,
    priceReturns: Array(base.n).fill(0),
    horizons: base.horizons,
    targetMode: base.targetMode,
    threshold: RETURN_PRED_DIRECTION_THRESHOLD
  })
  const points = overlay.points || []
  if (!points.length) return []

  const threshold = Number(overlay.threshold ?? RETURN_PRED_DIRECTION_THRESHOLD)
  const eventTriClass = isEventTriClassMode(base.targetMode)
  const bullish = eventTriClass
    ? points.filter(p => p.signalType === 'bullish').length
    : points.filter(p => p.score >= threshold).length
  const bearish = eventTriClass
    ? points.filter(p => p.signalType === 'bearish').length
    : points.filter(p => p.score <= -threshold).length
  const neutral = points.length - bullish - bearish
  const meanScore = points.reduce((acc, p) => acc + p.score, 0) / points.length
  const strongSignals = eventTriClass
    ? points.filter(p => p.signalType === 'bullish' || p.signalType === 'bearish')
    : points.filter(p => Math.abs(p.score) >= threshold)
  const meanAbsSignal = strongSignals.length > 0
    ? strongSignals.reduce((acc, p) => acc + Math.abs(p.score), 0) / strongSignals.length
    : 0

  return [{
    name: 'direction',
    threshold,
    bullish,
    bearish,
    neutral,
    meanScore,
    meanAbsSignal,
    valid: points.length
  }]
})

const episodeReturnPredOption = computed(() => {
  const base = episodeReturnPredBase.value
  if (!base) return {}

  const { dates, n } = base
  const overlay = buildReturnPredictionDirectionOverlay({
    steps: base.steps,
    dates,
    priceReturns: Array(n).fill(0),
    horizons: base.horizons,
    targetMode: base.targetMode,
    threshold: RETURN_PRED_DIRECTION_THRESHOLD
  })
  if (!overlay.points?.length) return {}

  const smoothWindow = Number(returnPredSmoothWindow.value) || 5
  const largeTrendBinary = isLargeTrendBinaryMode(base.targetMode)
  const eventTriClass = isEventTriClassMode(base.targetMode)
  const rawScoreLine = overlay.directionScoreLine
  const scoreLine = returnPredSmoothEnabled.value
    ? smoothNullableSeries(rawScoreLine, smoothWindow)
    : rawScoreLine.slice()
  const threshold = Number(overlay.threshold ?? RETURN_PRED_DIRECTION_THRESHOLD)
  const bullishLine = eventTriClass
    ? (returnPredSmoothEnabled.value ? smoothNullableSeries(overlay.bullishScoreLine, smoothWindow) : overlay.bullishScoreLine.slice())
    : scoreLine.map(v => (v !== null && v >= threshold ? v : null))
  const bearishLine = eventTriClass
    ? (returnPredSmoothEnabled.value ? smoothNullableSeries(overlay.bearishScoreLine, smoothWindow) : overlay.bearishScoreLine.slice())
    : (
        largeTrendBinary
          ? Array(scoreLine.length).fill(null)
          : scoreLine.map(v => (v !== null && v <= -threshold ? v : null))
      )
  const neutralLine = eventTriClass
    ? (returnPredSmoothEnabled.value ? smoothNullableSeries(overlay.neutralScoreLine, smoothWindow) : overlay.neutralScoreLine.slice())
    : (
        largeTrendBinary
          ? scoreLine.map(v => (v !== null && v < threshold ? v : null))
          : scoreLine.map(v => (v !== null && Math.abs(v) < threshold ? v : null))
      )

  const series = [
    {
      name: largeTrendBinary ? '大涨信号' : (eventTriClass ? '大涨事件' : '看涨方向线'),
      type: 'line',
      data: bullishLine,
      connectNulls: false,
      showSymbol: false,
      smooth: true,
      lineStyle: { color: '#ef4444', width: 3 },
      z: 12
    },
    ...(largeTrendBinary ? [] : [
    {
      name: eventTriClass ? '大跌事件' : '看跌方向线',
      type: 'line',
      data: bearishLine,
      connectNulls: false,
      showSymbol: false,
      smooth: true,
      lineStyle: { color: '#22c55e', width: 3 },
      z: 12
    }
    ]),
    {
      name: largeTrendBinary ? '未触发大涨信号' : (eventTriClass ? '中性/无大事件' : '方向不明确'),
      type: 'line',
      data: neutralLine,
      connectNulls: false,
      showSymbol: false,
      smooth: true,
      lineStyle: { color: '#64748b', width: 2, type: 'dashed' },
      z: 10
    }
  ]

  series[0].markLine = {
    silent: true,
    symbol: 'none',
    label: { color: '#94a3b8', position: 'end' },
    lineStyle: { color: '#64748b', type: 'dashed', width: 1.1 },
    data: largeTrendBinary
      ? [
          { yAxis: threshold, label: { formatter: `P>=${threshold.toFixed(2)} 大涨信号` } }
        ]
      : [
          { yAxis: 0, label: { formatter: '0 中性' } },
          { yAxis: threshold, label: { formatter: `+${threshold.toFixed(2)} 看涨` } },
          { yAxis: -threshold, label: { formatter: `-${threshold.toFixed(2)} 看跌` } }
        ]
  }

  const legendData = series.map(s => s.name)
  const legendSelected = {}
  const savedLegendSelected = returnPredLegendSelected.value || {}
  legendData.forEach(name => {
    legendSelected[name] = savedLegendSelected[name] !== undefined ? savedLegendSelected[name] : true
  })

  return {
    backgroundColor: '#0f172a',
    title: {
      text: largeTrendBinary
        ? '未来1个月 大涨概率信号线（决策日预测）'
        : (eventTriClass ? '未来1个月 大跌/中性/大涨事件线（决策日预测）' : '未来1个月 tanh 方向值线（决策日预测）'),
      left: 'center',
      textStyle: { color: '#f8fafc', fontSize: 13 }
    },
    legend: {
      type: 'scroll',
      top: 30,
      data: legendData,
      selected: legendSelected,
      textStyle: { color: '#94a3b8' }
    },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'cross' },
      backgroundColor: 'rgba(15, 23, 42, 0.95)',
      borderColor: '#334155',
      textStyle: { color: '#f8fafc' },
      formatter: params => {
        if (!Array.isArray(params) || params.length === 0) return ''
        const idx = params[0].dataIndex
        if (idx === undefined || idx === null) return ''

        let html = `<div style="font-weight:bold;border-bottom:1px solid #475569;padding-bottom:4px;margin-bottom:4px;">${dates[idx]}</div>`
        const point = overlay.scoreByDecisionIndex.get(idx)
        if (!point) return html
        const pred = getReturnPredPointPresentation(point, threshold, base.targetMode)
        html += `<div style="margin-top:6px;color:${pred.color}">${pred.text}: ${pred.valueLabel}</div>`
        html += `<div style="margin-top:4px;color:#94a3b8">${pred.note}</div>`
        return html
      }
    },
    grid: { left: '5%', right: '8%', top: '19%', height: '64%', containLabel: true },
    xAxis: {
      type: 'category',
      data: dates,
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8', rotate: 45, interval: 'auto' }
    },
    yAxis: {
      type: 'value',
      name: largeTrendBinary ? 'P(大上涨)' : (eventTriClass ? 'P涨-P跌' : '方向分'),
      min: largeTrendBinary ? 0 : -1,
      max: 1,
      axisLabel: { color: '#94a3b8' },
      splitLine: { lineStyle: { color: '#334155' } }
    },
    dataZoom: [
      { type: 'inside' },
      { type: 'slider', height: 15, bottom: 8 }
    ],
    series
  }
})

// Trade Frequency Chart
const episodeTradeFreqChartOption = computed(() => {
  const rawData = episodeHistory.value.map(e => e.trade_frequency ?? 0)
  const displayData = tradeFreqChartMA.value.enabled
    ? calculateMA(rawData, tradeFreqChartMA.value.window)
    : rawData

  const len = episodeHistory.value.length
  // 默认显示最近20条数据
  const startValue = Math.max(0, len - 20)
  const endValue = len > 0 ? len - 1 : 0

  return {
    backgroundColor: 'transparent',
    title: { text: '交易频率 (%)', textStyle: { color: '#94a3b8', fontSize: 14 } },
    tooltip: {
      trigger: 'axis',
      formatter: params => {
        const idx = params[0].dataIndex
        const rawVal = rawData[idx]
        const displayVal = displayData[idx]
        const ep = episodeHistory.value[idx]
        const dist = ep?.action_distribution || { hold: 0, buy: 0, sell: 0 }
        const isMA = tradeFreqChartMA.value.enabled
        return `${params[0].name}<br/>${isMA ? 'MA: ' : ''}${displayVal?.toFixed(2) || 0}%${!isMA ? `<br/>Raw: ${rawVal?.toFixed(2) || 0}%` : ''}<br/>Hold: ${dist.hold}<br/>Buy: ${dist.buy}<br/>Sell: ${dist.sell}`
      }
    },
    xAxis: {
      type: 'category',
      name: 'Episode',
      nameLocation: 'middle',
      nameGap: 25,
      nameTextStyle: { color: '#94a3b8' },
      data: episodeHistory.value.map(e => `#${e.episode}`),
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8', interval: 'auto' }
    },
    yAxis: {
      type: 'value',
      name: '频率%',
      nameTextStyle: { color: '#94a3b8' },
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' },
      splitLine: { lineStyle: { color: '#334155' } }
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
    grid: { left: '3%', right: '4%', bottom: 30, containLabel: true },
    series: [{
      name: 'Trade Frequency',
      type: 'line',
      data: displayData,
      smooth: true,
      areaStyle: { opacity: 0.2 },
      lineStyle: { color: '#06b6d4', width: 2 },
      itemStyle: { color: '#06b6d4' }
    }]
  }
})

// Reward Breakdown Chart - Shows each reward component as stacked bars
const rewardBreakdownChartOption = computed(() => {
  // Access version to trigger re-evaluation when data changes
  const version = episodeHistoryVersion.value
  const episodes = episodeHistory.value
  const labels = episodes.map(e => `#${e.episode}`)

  // Detect reward mode from the running session config
  const isSwingMode = currentSession.value?.config?.reward_mode === 'swing'

  // Debug log for troubleshooting
  if (episodes.length > 0 && episodes[0].reward_breakdown) {
    console.log('[RewardChart] Using episode 90 reward_breakdown:', JSON.stringify(
      episodes.find(e => e.episode === 90)?.reward_breakdown || episodes[0].reward_breakdown
    ))
  }

  const getComponent = (e, key) => Number(e.reward_breakdown?.[key] ?? 0)
  const asPenalty = value => {
    const numeric = Number(value || 0)
    return numeric <= 0 ? numeric : -numeric
  }

  // Values below are signed to match the baseline PPO reward formula.
  const defaultComponentDefs = [
    { name: '绝对收益', color: '#22c55e', values: episodes.map(e => getComponent(e, 'absolute_return')) },
    { name: 'Alpha收益', color: '#3b82f6', values: episodes.map(e => getComponent(e, 'differential_return')) },
    { name: '交易成本', color: '#f59e0b', values: episodes.map(e => asPenalty(getComponent(e, 'transaction_penalty'))) },
    { name: '最大回撤', color: '#be123c', values: episodes.map(e => asPenalty(getComponent(e, 'drawdown_penalty'))) }
  ]

  const swingComponentDefs = [
    { name: '策略盈亏', color: '#4CAF50', values: episodes.map(e => getComponent(e, 'swing_pnl')) },
    { name: '超额收益', color: '#2196F3', values: episodes.map(e => getComponent(e, 'swing_alpha')) },
    { name: '持有奖励', color: '#FF9800', values: episodes.map(e => getComponent(e, 'holding_bonus')) },
    { name: '交易成本', color: '#F44336', values: episodes.map(e => asPenalty(getComponent(e, 'transaction_penalty'))) },
    { name: '回撤惩罚', color: '#9C27B0', values: episodes.map(e => asPenalty(getComponent(e, 'drawdown_penalty'))) },
    {
      name: '终端奖励',
      color: '#00BCD4',
      values: episodes.map(e => getComponent(e, 'terminal_reward') + getComponent(e, 'terminal_diff_reward'))
    }
  ]

  const componentDefs = isSwingMode ? swingComponentDefs : defaultComponentDefs
  const rawData = Object.fromEntries(componentDefs.map(def => [def.name, def.values]))
  const rawTotalRewards = episodes.map(e => Number(e.total_reward ?? 0))
  const displayedTotalRewards = rewardBreakdownMA.value.enabled
    ? calculateMA(rawTotalRewards, rewardBreakdownMA.value.window)
    : rawTotalRewards

  // Apply MA if enabled
  const displayData = {}
  if (rewardBreakdownMA.value.enabled) {
    Object.keys(rawData).forEach(key => {
      displayData[key] = calculateMA(rawData[key], rewardBreakdownMA.value.window)
    })
  } else {
    Object.keys(rawData).forEach(key => {
      displayData[key] = rawData[key]
    })
  }

  const len = episodes.length
  // 默认显示最近20条数据
  const startValue = Math.max(0, len - 20)
  const endValue = len > 0 ? len - 1 : 0

  const series = componentDefs.map(def => ({
    name: def.name,
    type: 'bar',
    stack: 'reward',
    data: displayData[def.name],
    itemStyle: { color: def.color }
  }))
  const legendData = componentDefs.map(def => def.name)

  return {
    backgroundColor: 'transparent',
    title: {
      text: isSwingMode ? 'Reward 组件分解 (Swing模式)' : 'Reward 组件分解',
      subtext: rewardBreakdownMA.value.enabled
        ? `当前显示 MA${rewardBreakdownMA.value.window}；tooltip 同时给出原始 Episode Reward`
        : '组件已按真实 reward 公式带符号展示',
      subtextStyle: { color: '#64748b', fontSize: 11 },
      textStyle: { color: '#94a3b8', fontSize: 14 }
    },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      formatter: params => {
        const dataIndex = params[0]?.dataIndex ?? 0
        const episode = episodes[dataIndex]
        const rawReward = episode?.total_reward
        const maLabel = rewardBreakdownMA.value.enabled ? `MA${rewardBreakdownMA.value.window} ` : ''
        let result = `${params[0].axisValue}`
        if (episode?.stock_code) result += ` ${episode.stock_code}`
        result += '<br/>'
        if (Number.isFinite(rawReward)) {
          result += `<b>Episode Reward: ${rawReward.toFixed(2)}</b><br/>`
        }
        if (rewardBreakdownMA.value.enabled) {
          const displayedReward = displayedTotalRewards[dataIndex]
          if (Number.isFinite(displayedReward)) {
            result += `<b>${maLabel}Reward: ${displayedReward.toFixed(2)}</b><br/>`
          }
        }
        let componentTotal = 0
        params.forEach(p => {
          result += `${p.marker} ${p.seriesName}: ${p.value?.toFixed(2) ?? 0}<br/>`
          componentTotal += p.value || 0
        })
        result += `<b>${maLabel}组件合计: ${componentTotal.toFixed(2)}</b>`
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
      name: 'Reward',
      nameTextStyle: { color: '#94a3b8' },
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' },
      splitLine: { lineStyle: { color: '#334155' } }
    },
    series
  }
})

// ============ PPO Rollout 统计指标 ============
const ppoMetricsStageView = ref('current')
const ppoMetricsSmooth = ref(false)
const ppoMetricsSmoothWindow = ref(7)

// 获取 PPO metrics 数据（根据阶段视图切换）
const ppoRolloutDataSource = computed(() => {
  if (ppoMetricsStageView.value === 'stage2') {
    return metricsHistoryStage2.value.length > 0
      ? metricsHistoryStage2.value
      : metricsHistory.value
  }
  return selectedMetricsHistory.value
})

// 检查是否有 PPO rollout 数据（approx_kl / clip_fraction / explained_variance）
const ppoRolloutHasData = computed(() => {
  const data = ppoRolloutDataSource.value
  return data.length > 0 && data.some(m =>
    m.approx_kl !== undefined && m.approx_kl !== null &&
    m.clip_fraction !== undefined && m.clip_fraction !== null
  )
})

// 构建 PPO 单指标图表的基础配置
const buildPpoMetricChartOption = (data, field, color, yAxisName, markLine) => {
  const raw = data.map(m => m[field] ?? null)
  const values = ppoMetricsSmooth.value
    ? calculateMA(raw, ppoMetricsSmoothWindow.value)
    : raw
  const labels = data.map((_, i) => `#${i + 1}`)

  const series = {
    type: 'line',
    data: values,
    smooth: true,
    lineStyle: { width: 1.5, color },
    itemStyle: { color },
    symbol: 'none',
    areaStyle: { opacity: 0.1 }
  }

  if (markLine) {
    series.markLine = {
      silent: true,
      lineStyle: { color: '#f59e0b', type: 'dashed', width: 1 },
      data: markLine,
      label: { color: '#f59e0b', fontSize: 10 },
      symbol: 'none'
    }
  }

  return {
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      formatter: params => {
        const p = params[0]
        const val = p.value !== null && p.value !== undefined ? p.value.toFixed(6) : '-'
        return `${p.axisValue}<br/>${p.marker} ${yAxisName}: ${val}`
      }
    },
    grid: { left: '12%', right: '5%', top: '8%', bottom: '18%', containLabel: false },
    dataZoom: [
      { type: 'inside', startValue: Math.max(0, data.length - 50), endValue: data.length > 0 ? data.length - 1 : 0 }
    ],
    xAxis: {
      type: 'category',
      data: labels,
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#64748b', fontSize: 10, interval: 'auto' },
      axisTick: { show: false }
    },
    yAxis: {
      type: 'value',
      name: yAxisName,
      nameTextStyle: { color: '#64748b', fontSize: 10 },
      axisLine: { show: false },
      axisLabel: { color: '#64748b', fontSize: 10 },
      splitLine: { lineStyle: { color: '#1e293b' } }
    },
    series: [series]
  }
}

const ppoPolicyLossChartOption = computed(() =>
  buildPpoMetricChartOption(ppoRolloutDataSource.value, 'policy_loss', '#6366f1', 'Policy Loss')
)

const ppoValueLossChartOption = computed(() =>
  buildPpoMetricChartOption(ppoRolloutDataSource.value, 'value_loss', '#3b82f6', 'Value Loss')
)

const ppoEntropyChartOption = computed(() =>
  buildPpoMetricChartOption(ppoRolloutDataSource.value, 'entropy_loss', '#f59e0b', 'Entropy')
)

const ppoKlDivChartOption = computed(() =>
  buildPpoMetricChartOption(
    ppoRolloutDataSource.value,
    'approx_kl',
    '#ef4444',
    'KL Div',
    [{ yAxis: 0.02, name: '阈值 0.02' }]
  )
)

const ppoClipFracChartOption = computed(() =>
  buildPpoMetricChartOption(
    ppoRolloutDataSource.value,
    'clip_fraction',
    '#8b5cf6',
    'Clip Frac',
    [{ yAxis: 0.2, name: '阈值 0.2' }]
  )
)

const ppoExplainedVarChartOption = computed(() =>
  buildPpoMetricChartOption(
    ppoRolloutDataSource.value,
    'explained_variance',
    '#10b981',
    'Expl.Var',
    [{ yAxis: 1.0, name: '理想值 1.0' }]
  )
)

const formatTime = (isoString) => {
  if (!isoString) return '-'
  return new Date(isoString).toLocaleString('zh-CN')
}

const formatCount = (count) => {
  const value = Number(count || 0)
  if (!Number.isFinite(value)) return '--'
  return value.toLocaleString('zh-CN')
}

const formatLatencyMean = (latency) => {
  const value = Number(latency?.mean)
  if (!Number.isFinite(value)) return '--'
  return `${value.toFixed(3)} ms`
}

const formatLatencyP95 = (latency) => {
  const value = Number(latency?.p95)
  if (!Number.isFinite(value)) return '--'
  return `${value.toFixed(3)} ms`
}

const buildTrainingRequestConfig = () => ({
  ...config.value,
  lr_actor: parseFloat(config.value.lr_actor),
  lr_critic: parseFloat(config.value.lr_critic)
})

const runModelProfile = async () => {
  profileLoading.value = true
  profileError.value = ''

  try {
    const result = await trainingApi.profileModel({
      architecture: config.value.architecture,
      hidden_dim: config.value.hidden_dim,
      dropout: config.value.dropout,
      residual_num_lstm: config.value.residual_num_lstm,
      residual_num_fc: config.value.residual_num_fc,
      n_heads: config.value.n_heads,
      d_ff: config.value.d_ff,
      e_layers: config.value.e_layers,
      seq_len: modelProfileParams.value.seq_len,
      feature_dim: modelProfileParams.value.feature_dim,
      batch_size: modelProfileParams.value.batch_size,
      warmup_iters: modelProfileParams.value.warmup_iters,
      measure_iters: modelProfileParams.value.measure_iters,
      device: 'auto',
      include_actor: true,
      include_critic: true
    })
    modelProfileResult.value = result
    ElMessage.success('模型诊断完成')
  } catch (e) {
    const detail = e?.response?.data?.detail || e.message || '模型诊断失败'
    profileError.value = detail
    ElMessage.error(`模型诊断失败: ${detail}`)
  } finally {
    profileLoading.value = false
  }
}

const loadSessions = async ({ refresh = false, limit = 50 } = {}) => {
  loadingSessions.value = true
  try {
    sessions.value = await trainingApi.listSessions({
      params: { refresh, limit }
    })
  } catch (e) {
    console.error('Failed to load sessions:', e)
  } finally {
    loadingSessions.value = false
  }
}

const connectTrainingStream = (sessionId) => {
  closeTrainingStream()
  currentSessionId.value = sessionId

  // Reset SSE state
  wsReconnectAttempts.value = 0
  wsConnected.value = false
  wsUsingFallback.value = false

  // Connect SSE for real-time updates
  trainingWs.value = createTrainingSSE(sessionId, {
    onOpen: () => {
      console.log('[Training] SSE connected')
      wsConnected.value = true
      wsReconnectAttempts.value = 0
      wsUsingFallback.value = false
    },
    onProgress: (data) => {
      handleTrainingMessage(data)
    },
    onComplete: (data) => {
      console.log('[Training] SSE complete:', data)
      wsConnected.value = false
      handleTrainingComplete(data)
    },
    onError: (error) => {
      console.error('[Training] SSE error:', error)
      wsConnected.value = false
    },
    onClose: (event) => {
      console.log('[Training] SSE closed:', event.code, event.reason)
      wsConnected.value = false
    },
    onReconnecting: (attempt, maxAttempts) => {
      wsReconnectAttempts.value = attempt
      console.log(`[Training] SSE reconnecting: ${attempt}/${maxAttempts}`)
      if (attempt >= 3 && !wsUsingFallback.value) {
        startPolling()
      }
    },
    onReconnectFailed: () => {
      console.warn('[Training] SSE reconnect failed, using polling fallback')
      if (!wsUsingFallback.value) {
        startPolling()
      }
    }
  })
}

const startTraining = async () => {
  if (selectedStockCodes.value.length === 0) {
    ElMessage.warning('请先选择至少一只训练股票')
    return
  }

  starting.value = true

  // Only clear history if NOT resuming
  if (!isResuming.value) {
    metricsHistory.value = []
    metricsHistoryStage1.value = []
    metricsHistoryStage2.value = []
    metricsHistoryStage1Val.value = []
    stage1Sampling.value = null
    stageHistoryView.value = 'current'
    rewardsHistory.value = []
    updateEpisodeHistory([])

    // Reset metrics length tracking for new training
    lastMetricsLength.metrics = 0
    lastMetricsLength.stage1 = 0
    lastMetricsLength.stage2 = 0
    lastMetricsLength.stage1_val = 0
  }

  try {
    const requestConfig = buildTrainingRequestConfig()

    let result
    if (isResuming.value && resumingSessionId.value) {
      // Call resume API
      result = await trainingApi.resume(resumingSessionId.value, requestConfig)
      ElMessage.success('已继续训练')
    } else {
      // Call start API
      result = await trainingApi.start(requestConfig)
      ElMessage.success('训练已启动')
    }

    connectTrainingStream(result.session_id)

    // Reset resume state after successful start
    isResuming.value = false
    resumingSessionId.value = null

  } catch (e) {
    ElMessage.error((isResuming.value ? '续训' : '启动') + '失败: ' + (e.response?.data?.detail || e.message))
  } finally {
    starting.value = false
  }
}

const stopTraining = async () => {
  if (!currentSessionId.value) return

  // Close SSE connection
  closeTrainingStream()
  wsUsingFallback.value = false

  // Stop polling if active
  if (pollInterval) {
    clearInterval(pollInterval)
    pollInterval = null
  }

  try {
    await trainingApi.stop(currentSessionId.value)
    ElMessage.info('正在停止训练...')
  } catch (e) {
    ElMessage.error('停止失败')
  }
}

/**
 * Handle WebSocket progress messages
 * @param {Object} data - Progress data from WebSocket
 */
const handleTrainingMessage = (data) => {
  // Update session status
  if (data.status) {
    currentSession.value = { ...currentSession.value, ...data }
  }

  // Update metrics
  if (data.metrics) {
    appendMetrics(metricsHistory, data.metrics, 'metrics')
  }
  if (Array.isArray(data.metrics_stage1)) {
    appendMetrics(metricsHistoryStage1, data.metrics_stage1, 'stage1')
  }
  if (Array.isArray(data.metrics_stage2)) {
    appendMetrics(metricsHistoryStage2, data.metrics_stage2, 'stage2')
  }
  if (Array.isArray(data.metrics_stage1_val)) {
    appendMetrics(metricsHistoryStage1Val, data.metrics_stage1_val, 'stage1_val')
  }

  // Update stage-specific fields
  if (data.current_stage && currentSession.value) {
    currentSession.value.current_stage = data.current_stage
  }
  if (data.stage1_train_steps_done !== undefined && currentSession.value) {
    currentSession.value.stage1_train_steps_done = data.stage1_train_steps_done
  }
  if (data.stage1_round !== undefined && currentSession.value) {
    currentSession.value.stage1_round = data.stage1_round
  }
  if (data.stage1_sampling !== undefined) {
    stage1Sampling.value = data.stage1_sampling || null
    if (currentSession.value) {
      currentSession.value.stage1_sampling = stage1Sampling.value
    }
  }

  // Update episode history
  if (data.episode_history) {
    updateEpisodeHistory(data.episode_history)
  }

  // Update rewards history
  if (data.total_reward !== undefined) {
    rewardsHistory.value.push(data.total_reward)
  }
}

/**
 * Handle training completion via WebSocket
 * @param {Object} data - Completion data
 */
const handleTrainingComplete = (data) => {
  console.log('[Training] Training complete:', data)

  // Final status update
  if (data.status) {
    currentSession.value = { ...currentSession.value, ...data }
  }

  // Stop polling if active
  if (pollInterval) {
    clearInterval(pollInterval)
    pollInterval = null
  }

  // Close SSE connection
  closeTrainingStream()
  wsUsingFallback.value = false

  // Refresh sessions list
  loadSessions()

  // Show completion message
  const status = data.status || currentSession.value?.status || 'unknown'
  ElMessage.info(`训练${statusMap[status] || status}`)
}

/**
 * Start polling as fallback when WebSocket fails
 * Uses adaptive polling interval (500ms initially, 1000ms when stable)
 */
const startPolling = () => {
  if (pollInterval) clearInterval(pollInterval)

  wsUsingFallback.value = true
  let consecutiveStableUpdates = 0
  const stableThreshold = 5  // Consider stable after 5 consecutive updates

  pollInterval = setInterval(async () => {
    if (!currentSessionId.value) return

    try {
      const status = await trainingApi.getStatus(currentSessionId.value)
      currentSession.value = status

      // Load metrics with incremental update
      const metricsData = await trainingApi.getMetrics(currentSessionId.value)

      // Use incremental updates for better performance
      if (metricsData.metrics) {
        appendMetrics(metricsHistory, metricsData.metrics, 'metrics')
      }
      if (Array.isArray(metricsData.metrics_stage1)) {
        appendMetrics(metricsHistoryStage1, metricsData.metrics_stage1, 'stage1')
      }
      if (Array.isArray(metricsData.metrics_stage2)) {
        appendMetrics(metricsHistoryStage2, metricsData.metrics_stage2, 'stage2')
      }
      if (Array.isArray(metricsData.metrics_stage1_val)) {
        appendMetrics(metricsHistoryStage1Val, metricsData.metrics_stage1_val, 'stage1_val')
      }

      if (metricsData.current_stage && currentSession.value) {
        currentSession.value.current_stage = metricsData.current_stage
      }
      if (currentSession.value) {
        if (metricsData.stage1_train_steps_done !== undefined) {
          currentSession.value.stage1_train_steps_done = metricsData.stage1_train_steps_done
        }
        if (metricsData.stage1_round !== undefined) {
          currentSession.value.stage1_round = metricsData.stage1_round
        }
        if (metricsData.stage1_sampling !== undefined) {
          stage1Sampling.value = metricsData.stage1_sampling || null
          currentSession.value.stage1_sampling = stage1Sampling.value
        }
      }

      // Update episode history for real-time display
      if (metricsData.episode_history) {
        updateEpisodeHistory(metricsData.episode_history)
      }

      // Update rewards history
      if (status.total_reward) {
        rewardsHistory.value.push(status.total_reward)
      }

      // Track stability for adaptive polling
      consecutiveStableUpdates++

      // Stop polling if training ended
      if (['completed', 'failed', 'cancelled'].includes(status.status)) {
        clearInterval(pollInterval)
        wsUsingFallback.value = false
        loadSessions()
        ElMessage.info(`训练${statusMap[status.status]}`)
      }
    } catch (e) {
      console.error('Polling error:', e)
      consecutiveStableUpdates = 0
    }
  }, 5000)  // Fallback polling at 5000ms interval
}

/**
 * Incrementally append metrics data to target ref.
 * Only adds new data points to avoid unnecessary array replacements.
 * @param {Ref} targetRef - The target ref to append data to
 * @param {Array} newData - New data from API
 * @param {string} key - Key for tracking last length (metrics/stage1/stage2/stage1_val)
 */
const appendMetrics = (targetRef, newData, key) => {
  if (!Array.isArray(newData)) return

  const currentLength = targetRef.value.length
  const lastLength = lastMetricsLength[key] || 0

  // Only append if we have new data
  if (newData.length > currentLength) {
    // Append only the new data points
    targetRef.value.push(...newData.slice(currentLength))
    lastMetricsLength[key] = newData.length
  } else if (newData.length < lastLength) {
    // Data was reset (session switched), replace entirely
    targetRef.value = [...newData]
    lastMetricsLength[key] = newData.length
  }
}

const loadLocalStocks = async () => {
  loadingStocks.value = true
  try {
    const result = await dataApi.listFiles({ params: { include_row_counts: false } })
    localStocks.value = result.files || []
  } catch (e) {
    console.error('Failed to load local stocks:', e)
  } finally {
    loadingStocks.value = false
  }
}

const loadAvailableModels = async ({ force = false } = {}) => {
  if (modelsLoaded.value && !force) return
  loadingModels.value = true
  try {
    const result = await modelsApi.list({
      params: { include_checkpoints: true, limit: 100 }
    })
    // API returns array directly
    availableModels.value = Array.isArray(result) ? result : []
    modelsLoaded.value = true
  } catch (e) {
    console.error('Failed to load available models:', e)
  } finally {
    loadingModels.value = false
  }
}

const handleModelsDropdownVisible = (visible) => {
  if (visible) {
    loadAvailableModels()
  }
}

const normalizeBenchmarkScenario = (scenario, defaults = {}) => ({
  ...scenario,
  initial_balance: scenario.initial_balance ?? defaults.initial_balance ?? 100000,
  initial_stock_owned: scenario.initial_stock_owned ?? defaults.initial_stock_owned ?? 0,
  dataset: scenario.dataset ?? defaults.dataset ?? 'raw',
  seq_length: scenario.seq_length ?? defaults.seq_length ?? 60
})

const pickCoscoModelPath = () => {
  const models = availableModels.value || []
  const preferred = models.find(model => /cosco_stalefix2_0f4a0a92_best\.pth$/.test(model.path || ''))
    || models.find(model => /601919|cosco/i.test(`${model.name || ''} ${model.path || ''}`) && /best\.pth$/.test(model.path || ''))
    || models.find(model => /601919|cosco/i.test(`${model.name || ''} ${model.path || ''}`))
  return preferred?.path || ''
}

const loadCoscoBenchmarkPreset = async () => {
  benchmarkPresetLoading.value = true
  try {
    const preset = await benchmarkApi.getCoscoPreset()
    benchmarkPreset.value = {
      ...preset,
      scenarios: (preset.scenarios || []).map(s => normalizeBenchmarkScenario(s, preset.runtime_defaults || {}))
    }
    const defaults = preset.runtime_defaults || {}
    benchmarkConfig.value = {
      ...benchmarkConfig.value,
      dataset: defaults.dataset || 'raw',
      seq_length: defaults.seq_length || 60,
      initial_balance: defaults.initial_balance || 100000,
      initial_stock_owned: defaults.initial_stock_owned || 0,
      deterministic: defaults.deterministic ?? true,
      uncertainty_enabled: defaults.uncertainty_enabled ?? false
    }
    await loadAvailableModels()
    if (!benchmarkConfig.value.model_path) {
      benchmarkConfig.value.model_path = pickCoscoModelPath()
    }
    if (!benchmarkConfig.value.model_path) {
      ElMessage.warning('已加载场景，但未自动找到中远海控 ckpt，请手动选择模型')
    }
  } catch (e) {
    ElMessage.error('加载 Benchmark 预设失败: ' + (e.response?.data?.detail || e.message))
  } finally {
    benchmarkPresetLoading.value = false
  }
}

const loadBenchmarkRuns = async () => {
  benchmarkRunsLoading.value = true
  try {
    benchmarkRuns.value = await benchmarkApi.listRuns()
  } catch (e) {
    ElMessage.error('加载 Benchmark 结果失败: ' + (e.response?.data?.detail || e.message))
  } finally {
    benchmarkRunsLoading.value = false
  }
}

const loadBenchmarkRunDetail = async (runId) => {
  try {
    selectedBenchmarkRun.value = await benchmarkApi.getRun(runId)
  } catch (e) {
    ElMessage.error('加载 Benchmark 详情失败: ' + (e.response?.data?.detail || e.message))
  }
}

const startBenchmarkRun = async () => {
  if (!canStartBenchmark.value) {
    ElMessage.warning('请先加载场景并选择 PPO checkpoint')
    return
  }
  benchmarkStarting.value = true
  try {
    const payload = {
      name: `${benchmarkPreset.value?.stock_name || '单股'} PPO Benchmark ${new Date().toLocaleString()}`,
      description: benchmarkPreset.value?.description || '',
      agent_type: 'ppo',
      model_path: benchmarkConfig.value.model_path,
      dataset: benchmarkConfig.value.dataset,
      seq_length: benchmarkConfig.value.seq_length,
      initial_balance: benchmarkConfig.value.initial_balance,
      initial_stock_owned: benchmarkConfig.value.initial_stock_owned,
      deterministic: benchmarkConfig.value.deterministic,
      uncertainty_enabled: benchmarkConfig.value.uncertainty_enabled,
      scenarios: benchmarkScenarios.value
    }
    const result = await benchmarkApi.startRun(payload)
    ElMessage.success(`Benchmark 已启动: ${result.run_id}`)
    await loadBenchmarkRuns()
    selectedBenchmarkRun.value = {
      run_id: result.run_id,
      name: payload.name,
      status: result.status,
      results: [],
      aggregated: null
    }
  } catch (e) {
    ElMessage.error('启动 Benchmark 失败: ' + (e.response?.data?.detail || e.message))
  } finally {
    benchmarkStarting.value = false
  }
}

const formatPct = (value) => {
  const num = Number(value)
  return Number.isFinite(num) ? `${num.toFixed(2)}%` : '-'
}

const formatSignedPct = (value) => {
  const num = Number(value)
  if (!Number.isFinite(num)) return '-'
  return `${num >= 0 ? '+' : ''}${num.toFixed(2)}%`
}

const formatDrawdownPct = (value) => {
  const num = Number(value)
  if (!Number.isFinite(num)) return '-'
  return `-${Math.abs(num).toFixed(2)}%`
}

const formatRatio = (value) => {
  const num = Number(value)
  return Number.isFinite(num) ? num.toFixed(3) : '-'
}

const viewSession = async (session) => {
  currentSessionId.value = session.id
  currentSession.value = session
  metricsHistory.value = []
  metricsHistoryStage1.value = []
  metricsHistoryStage2.value = []
  metricsHistoryStage1Val.value = []
  stage1Sampling.value = null
  rewardsHistory.value = []
  updateEpisodeHistory([])

  // Reset metrics length tracking when switching sessions
  lastMetricsLength.metrics = 0
  lastMetricsLength.stage1 = 0
  lastMetricsLength.stage2 = 0
  lastMetricsLength.stage1_val = 0

  try {
    // Load full session detail including config
    const detail = await trainingApi.getDetail(session.id)

    // 修复: 更新 currentSession.config 为完整配置 (解决"查看"后图表消失问题)
    if (detail.config_dict) {
      currentSession.value.config = detail.config_dict
    } else if (detail.config) {
      currentSession.value.config = detail.config
    }

    // Populate config form with session's config
    if (detail.config) {
      const c = detail.config
      config.value = {
        stock_code: c.stock_code || '',
        stock_configs: c.stock_configs || [],
        seq_length: c.seq_length ?? 60,
        initial_balance: c.initial_balance ?? 100000,
        initial_stock_owned: c.initial_stock_owned ?? 0,
        K_epochs: c.K_epochs ?? 20,
        eps_clip: c.eps_clip ?? 0.15,
        gamma: c.gamma ?? 0.99,
        lr_actor: String(c.lr_actor ?? 0.00003),
        lr_critic: String(c.lr_critic ?? 0.0001),
        update_num: c.update_num ?? 64,
        episode_num: c.episode_num ?? 10000,
        step_num: c.step_num ?? 512,
        // Model architecture
        architecture: c.architecture ?? 'itransformer',
        hidden_dim: c.hidden_dim ?? 256,
        dropout: c.dropout ?? 0.2,
        // LSTM-Base params
        residual_num_lstm: c.residual_num_lstm ?? 5,
        residual_num_fc: c.residual_num_fc ?? 5,
        // iTransformer params
        n_heads: c.n_heads ?? 8,
        d_ff: c.d_ff ?? 512,
        e_layers: c.e_layers ?? 6,
        random_init: c.random_init ?? true,
        // Large Buffer Mode
        large_buffer_mode: c.large_buffer_mode ?? true,
        buffer_size: c.buffer_size ?? 2048,
        mini_batch_size: c.mini_batch_size ?? 512,
        use_gae: c.use_gae ?? true,
        gae_lambda: c.gae_lambda ?? 0.95,
        resume_from: c.resume_from ?? null,
        // Dual-Layer parameters
        use_dual_layer: c.use_dual_layer ?? false,
        reward_lr: String(c.reward_lr ?? '0.0001'),
        reward_buffer_size: c.reward_buffer_size ?? 100,
        reward_frequency: c.reward_frequency ?? 1024,
        reward_use_transformer: c.reward_use_transformer ?? true,
        reward_transformer_heads: c.reward_transformer_heads ?? 4,
        reward_transformer_layers: c.reward_transformer_layers ?? 1,
        reward_transformer_dropout: c.reward_transformer_dropout ?? 0.1,
        reward_transformer_pooling: c.reward_transformer_pooling ?? 'mean',
        // Return Prediction parameters
        return_prediction: c.return_prediction ?? {
          enabled: true,
          horizons: [20, -20],
          horizon_weights: [1.0, 1.0],
          loss_weight_initial: 0.005,
          loss_weight_final: 0.001,
          aux_weight_min: 0.001,
          stage2_aux_decay_steps: 100000,
          stage2_aux_backbone_grad: false,
          apply_to: 'actor',
          threshold_return: 0.20,
          target_mode: 'direction_value',
          direction_value_scale: Math.log(1.2),
          aux_loss_type: 'smooth_l1'
        }
      }
      config.value.stock_configs = normalizeStockConfigs(config.value.stock_configs)
      config.value.return_prediction = normalizeReturnPredictionConfig(config.value.return_prediction)
      // Update selectedStockCodes from stock_configs
      if (c.stock_configs && c.stock_configs.length > 0) {
        selectedStockCodes.value = c.stock_configs.map(s => s.code)
      } else if (c.stock_code) {
        selectedStockCodes.value = [c.stock_code]
      }
    }

    // Load metrics
    if (detail.metrics_history && detail.metrics_history.length > 0) {
      metricsHistory.value = detail.metrics_history
      // Build rewards history from total_reward progression
      const totalReward = detail.total_reward || 0
      const len = detail.metrics_history.length
      rewardsHistory.value = detail.metrics_history.map((m, i) => 
        totalReward * (i + 1) / len
      )
    } else {
      metricsHistory.value = []
    }
    metricsHistoryStage1.value = Array.isArray(detail.metrics_history_stage1) ? detail.metrics_history_stage1 : []
    metricsHistoryStage2.value = Array.isArray(detail.metrics_history_stage2) ? detail.metrics_history_stage2 : []
    metricsHistoryStage1Val.value = Array.isArray(detail.stage1_val_metrics_history) ? detail.stage1_val_metrics_history : []
    stage1Sampling.value = detail.stage1_sampling || null
    currentSession.value.current_stage = detail.current_stage || currentSession.value.current_stage || 'stage2'
    currentSession.value.stage1_train_steps_done = Number(detail.stage1_train_steps_done || 0)
    currentSession.value.stage1_round = Number(detail.stage1_round || 0)
    currentSession.value.stage1_sampling = stage1Sampling.value
    
    // Load episode history
    if (detail.episode_history && detail.episode_history.length > 0) {
      updateEpisodeHistory(detail.episode_history)
    }
    
    // If running, connect SSE for real-time updates (not polling)
    if (session.status === 'running') {
      connectTrainingStream(session.id)
    }
    
    ElMessage.success(`已加载会话 ${session.id} 的配置`)
  } catch (e) {
    console.error('Failed to load session:', e)
    ElMessage.error('加载会话失败')
  }
}

const clearCurrentSessionState = () => {
  currentSessionId.value = null
  currentSession.value = null
  metricsHistory.value = []
  metricsHistoryStage1.value = []
  metricsHistoryStage2.value = []
  metricsHistoryStage1Val.value = []
  stage1Sampling.value = null
  rewardsHistory.value = []

  lastMetricsLength.metrics = 0
  lastMetricsLength.stage1 = 0
  lastMetricsLength.stage2 = 0
  lastMetricsLength.stage1_val = 0
}

const cleanupAbnormalSessions = async () => {
  const count = abnormalSessionsCount.value

  try {
    await ElMessageBox.confirm(
      `确定要清理异常状态的训练会话吗？\n\n当前列表识别到 ${count} 个失败/取消/停止/僵尸状态会话，后端还会额外扫描 PID 已死亡的 running 会话。\n保留：已完成、等待中、暂停中、PID 存活的运行中会话。\n\n此操作不可恢复。`,
      '清理异常任务',
      {
        confirmButtonText: '确定清理',
        cancelButtonText: '取消',
        type: 'warning'
      }
    )

    cleaningAbnormalSessions.value = true
    const result = await trainingApi.deleteFailedSessions()
    const deletedCount = Number(result?.deleted_count || 0)

    if (deletedCount > 0) {
      ElMessage.success(`已清理 ${deletedCount} 个异常训练会话`)
    } else {
      ElMessage.info('没有异常训练会话被清理')
    }

    const deletedIds = new Set((result?.deleted_sessions || []).map(item => item.session_id || item.id || item))
    await loadSessions({ refresh: true })

    if (currentSessionId.value && deletedIds.has(currentSessionId.value)) {
      closeTrainingStream()
      clearCurrentSessionState()
    }
  } catch (e) {
    if (e !== 'cancel') {
      console.error('Failed to cleanup abnormal sessions:', e)
      ElMessage.error('清理异常会话失败: ' + (e.response?.data?.detail || e.message))
    }
  } finally {
    cleaningAbnormalSessions.value = false
  }
}

const deleteSession = async (sessionId) => {
  try {
    await ElMessageBox.confirm(
      '确定要删除此训练记录吗？将同时删除状态文件和检查点文件。',
      '删除确认',
      { type: 'warning' }
    )
    
    // Call backend delete API
    await trainingApi.delete(sessionId)
    
    // Remove from local list
    sessions.value = sessions.value.filter(s => s.id !== sessionId)
    
    // Clear current session if it was the deleted one
    if (currentSessionId.value === sessionId) {
      closeTrainingStream()
      clearCurrentSessionState()
    }
    
    ElMessage.success('训练记录已删除')
  } catch (e) {
    if (e !== 'cancel') {
      ElMessage.error('删除失败: ' + (e.response?.data?.detail || e.message))
    }
  }
}

const quickResumeTraining = async (session) => {
  try {
    const result = await trainingApi.resume(session.id, {})
    isResuming.value = false
    resumingSessionId.value = null
    ElMessage.success('已按历史配置继续训练')
    connectTrainingStream(result.session_id)
    await loadSessions()
  } catch (e) {
    ElMessage.error('续训失败: ' + (e.response?.data?.detail || e.message))
  }
}

const openResumeEditor = async (session) => {
  // Get the model path for this session
  const modelPath = session.model_path
  if (!modelPath) {
    // Don't block resume - backend will try to find checkpoint in training_state dir
    console.warn('Session has no model_path, backend will try fallback paths')
  }
  
  try {
    // Load session config and populate form for editing
    const detail = await trainingApi.getDetail(session.id)
    if (detail.config) {
      const c = detail.config
      config.value = {
        stock_code: c.stock_code || '',
        stock_configs: c.stock_configs || [],
        seq_length: c.seq_length ?? 60,
        initial_balance: c.initial_balance ?? 100000,
        initial_stock_owned: c.initial_stock_owned ?? 0,
        K_epochs: c.K_epochs ?? 20,
        eps_clip: c.eps_clip ?? 0.15,
        gamma: c.gamma ?? 0.99,
        lr_actor: String(c.lr_actor ?? '0.00003'),
        lr_critic: String(c.lr_critic ?? '0.0001'),
        update_num: c.update_num ?? 64,
        episode_num: c.episode_num ?? 10000,
        // When resuming, suggest a default increment for episode num
         // But keep original for reference via placeholder if desired
         // Here we just keep what was there, user should change it
        step_num: c.step_num ?? 512,
        architecture: c.architecture ?? 'itransformer',
        hidden_dim: c.hidden_dim ?? 256,
        dropout: c.dropout ?? c.dropout_lstm ?? 0.2,
        residual_num_lstm: c.residual_num_lstm ?? 5,
        residual_num_fc: c.residual_num_fc ?? 5,
        n_heads: c.n_heads ?? 8,
        d_ff: c.d_ff ?? 512,
        e_layers: c.e_layers ?? 6,
        dropout_lstm: c.dropout_lstm ?? c.dropout ?? 0.2,
        random_init: c.random_init ?? true,
        use_per: c.use_per ?? false,
        per_batch_size: c.per_batch_size ?? 256,
        large_buffer_mode: c.large_buffer_mode ?? true,
        buffer_size: c.buffer_size ?? 2048,
        mini_batch_size: c.mini_batch_size ?? 512,
        use_gae: c.use_gae ?? true,
        gae_lambda: c.gae_lambda ?? 0.95,
        normalize_advantage: c.normalize_advantage ?? true,
        resume_from: c.resume_from ?? modelPath ?? null,
        // Dual-Layer parameters
        use_dual_layer: c.use_dual_layer ?? false,
        reward_lr: String(c.reward_lr ?? '0.0001'),
        reward_buffer_size: c.reward_buffer_size ?? 100,
        reward_frequency: c.reward_frequency ?? 1024,
        reward_use_transformer: c.reward_use_transformer ?? true,
        reward_transformer_heads: c.reward_transformer_heads ?? 4,
        reward_transformer_layers: c.reward_transformer_layers ?? 1,
        reward_transformer_dropout: c.reward_transformer_dropout ?? 0.1,
        reward_transformer_pooling: c.reward_transformer_pooling ?? 'mean',
        // Return Prediction parameters
        return_prediction: c.return_prediction ?? {
          enabled: true,
          horizons: [20, -20],
          horizon_weights: [1.0, 1.0],
          loss_weight_initial: 0.005,
          loss_weight_final: 0.001,
          aux_weight_min: 0.001,
          stage2_aux_decay_steps: 100000,
          stage2_aux_backbone_grad: false,
          apply_to: 'actor',
          threshold_return: 0.20,
          target_mode: 'direction_value',
          direction_value_scale: Math.log(1.2),
          aux_loss_type: 'smooth_l1'
        }
      }
      config.value.stock_configs = normalizeStockConfigs(config.value.stock_configs)
      config.value.return_prediction = normalizeReturnPredictionConfig(config.value.return_prediction)
      // Update selectedStockCodes from stock_configs
      if (c.stock_configs && c.stock_configs.length > 0) {
        selectedStockCodes.value = c.stock_configs.map(s => s.code)
      } else if (c.stock_code) {
        selectedStockCodes.value = [c.stock_code]
      }
    }

    // Enter resume mode
    isResuming.value = true
    resumingSessionId.value = session.id
    
    // Load history for context
    if (detail.metrics_history) metricsHistory.value = detail.metrics_history
    metricsHistoryStage1.value = Array.isArray(detail.metrics_history_stage1) ? detail.metrics_history_stage1 : []
    metricsHistoryStage2.value = Array.isArray(detail.metrics_history_stage2) ? detail.metrics_history_stage2 : []
    metricsHistoryStage1Val.value = Array.isArray(detail.stage1_val_metrics_history) ? detail.stage1_val_metrics_history : []
    stage1Sampling.value = detail.stage1_sampling || null
    if (detail.episode_history) updateEpisodeHistory(detail.episode_history)
    currentSession.value = session
    currentSession.value.current_stage = detail.current_stage || session.current_stage || 'stage2'
    currentSession.value.stage1_train_steps_done = Number(detail.stage1_train_steps_done || 0)
    currentSession.value.stage1_round = Number(detail.stage1_round || 0)
    currentSession.value.stage1_sampling = stage1Sampling.value
    currentSessionId.value = session.id

    ElMessage.info({
      message: '配置已加载。请修改参数（如增加Episode数），然后点击左上方的【开始继续训练】按钮。',
      duration: 5000,
      showClose: true
    })
    
    // Scroll to top to see config
    window.scrollTo({ top: 0, behavior: 'smooth' })
    
  } catch (e) {
    ElMessage.error('加载会话配置失败: ' + (e.response?.data?.detail || e.message))
  }
}

const cancelResume = () => {
  isResuming.value = false
  resumingSessionId.value = null
  ElMessage.info('已取消续训模式')
  // Optional: clear config or reset to default
}

const goToBacktest = (session) => {
  // Construct checkpoint path
  let modelPath = session.model_path 
  if (!modelPath) {
    // Default location: backend/training_state/<session_id>_checkpoint.pth
    modelPath = `training_state/${session.id}_checkpoint.pth`
  }
  
  router.push({
    name: 'Backtest',
    query: {
      modelPath: modelPath,
      stockCode: session.config?.stock_code || '600019'
    }
  })
}

watch(activeMainTab, (tab) => {
  if (tab === 'benchmark') {
    if (!benchmarkPreset.value) {
      loadCoscoBenchmarkPreset()
    }
    loadBenchmarkRuns()
  }
})

onMounted(() => {
  loadSessions()
  loadLocalStocks()
})

onUnmounted(() => {
  if (pollInterval) clearInterval(pollInterval)
  if (ws) ws.close()
  closeTrainingStream()
  wsUsingFallback.value = false
})
</script>

<style scoped lang="scss">
.training-main-tabs {
  margin-bottom: 16px;
}

.diagnostics-card {
  margin-bottom: 24px;
}

.benchmark-card {
  margin-bottom: 24px;
}

.benchmark-controls,
.benchmark-meta,
.benchmark-header-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}

.benchmark-controls {
  margin-bottom: 12px;
}

.benchmark-meta {
  margin-bottom: 16px;
}

.benchmark-grid {
  display: grid;
  grid-template-columns: 1.4fr 1fr;
  gap: 20px;
}

.benchmark-section {
  min-width: 0;
}

.section-title {
  margin-bottom: 10px;
  font-size: 14px;
  font-weight: 600;
  color: #e2e8f0;
}

.compact-table {
  font-size: 12px;
}

.compact-table th,
.compact-table td {
  padding: 8px;
  vertical-align: top;
}

.empty-cell {
  text-align: center;
  color: #94a3b8;
}

.muted {
  color: #94a3b8;
  font-size: 11px;
}

.benchmark-summary {
  margin-bottom: 16px;
}

.benchmark-warnings {
  display: grid;
  gap: 8px;
  margin: 16px 0;
}

.benchmark-results-table {
  margin-top: 12px;
}

.positive-card .stat-value {
  color: #10b981;
}

.negative-card .stat-value {
  color: #ef4444;
}

@media (max-width: 1200px) {
  .benchmark-grid {
    grid-template-columns: 1fr;
  }
}

.diagnostics-controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-bottom: 12px;
}

.control-label {
  color: #94a3b8;
  font-size: 12px;
  margin-right: 8px;
}

.diagnostics-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 12px;
}

.diagnostics-cards {
  margin-top: 10px;
}

.diagnostics-empty {
  padding: 18px;
  color: #94a3b8;
  border: 1px dashed #334155;
  border-radius: 8px;
  margin-top: 12px;
}

.diagnostics-error {
  margin-top: 12px;
  color: #ef4444;
  font-size: 13px;
}

.diagnostics-breakdown {
  margin-top: 16px;
}

.diagnostics-breakdown h4 {
  margin-bottom: 10px;
  color: #cbd5e1;
}

.stat-sub {
  margin-top: 4px;
  font-size: 12px;
  color: #94a3b8;
}

.progress-container {
  margin-top: 16px;

  .progress-label {
    display: flex;
    justify-content: space-between;
    margin-bottom: 8px;
    font-size: 14px;
    color: #94a3b8;
  }
}

.stage1-sampling-container {
  margin-top: 14px;
}

.stage1-sampling-meta {
  margin-top: 8px;
  color: #94a3b8;
  font-size: 12px;
}

:deep(.el-divider__text) {
  background: #1e293b;
  color: #94a3b8;
  font-size: 12px;
}

:deep(.el-form-item__label) {
  color: #94a3b8;
}

:deep(.el-input__wrapper),
:deep(.el-input-number) {
  background: #0f172a !important;
}

.selected-row {
  background: rgba(99, 102, 241, 0.15) !important;
  border-left: 3px solid #6366f1;
}

.text-green { color: #10b981; }
.text-red { color: #ef4444; }

.help-text {
  margin-left: 10px;
  color: #94a3b8;
  font-size: 12px;
}

.episode-detail-body {
  width: 100%;
  max-height: 82vh;
  display: flex;
  flex-direction: column;
  gap: 16px;
  overflow-y: auto;
  padding-right: 4px;
}

// Chart wrapper for individual charts with controls
.chart-wrapper {
  display: flex;
  flex-direction: column;
}

.return-pred-panel {
  width: 100%;
}

.return-pred-chart {
  height: 300px;
  width: 100%;
  min-height: 300px;
}

.chart-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 8px;
  padding: 0 4px;

  .chart-title {
    font-size: 14px;
    color: #94a3b8;
    font-weight: 500;
  }

  .chart-controls {
    display: flex;
    gap: 8px;
    align-items: center;

    :deep(.el-switch__label) {
      color: #94a3b8;
      font-size: 12px;
    }

    :deep(.el-input-number) {
      .el-input__wrapper {
        background: #0f172a !important;
      }
    }
  }
}

.return-pred-controls {
  flex-wrap: wrap;
  justify-content: flex-end;
}

.return-pred-controls :deep(.el-radio-button__inner) {
  background: #0f172a;
  border-color: #334155;
  color: #cbd5e1;
}

.return-pred-controls :deep(.el-radio-button__original-radio:checked + .el-radio-button__inner) {
  background: #1d4ed8;
  border-color: #1d4ed8;
  color: #f8fafc;
}

.return-pred-metrics {
  margin-top: 10px;
  padding: 10px;
  border: 1px solid #334155;
  border-radius: 6px;
  background: #0b1220;
}

.metrics-caption {
  color: #94a3b8;
  font-size: 12px;
  margin-bottom: 6px;
}

.metrics-table {
  width: 100%;
  border-collapse: collapse;
  color: #cbd5e1;
  font-size: 12px;
}

.metrics-table th,
.metrics-table td {
  border: 1px solid #334155;
  padding: 4px 6px;
  text-align: center;
  white-space: nowrap;
}

.metrics-table th {
  background: #111b2e;
  color: #e2e8f0;
}

// PPO Rollout Metrics 2x3 grid
.ppo-metrics-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 12px;
}

.ppo-metric-cell {
  background: #0f172a;
  border: 1px solid #1e293b;
  border-radius: 8px;
  padding: 8px 10px 4px;
}

.ppo-metric-title {
  font-size: 12px;
  color: #94a3b8;
  font-weight: 500;
  margin-bottom: 4px;
}

@media (max-width: 1200px) {
  .ppo-metrics-grid {
    grid-template-columns: repeat(2, 1fr);
  }
}

@media (max-width: 768px) {
  .ppo-metrics-grid {
    grid-template-columns: 1fr;
  }
}

// WebSocket connection status indicator
.connection-status {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-right: 12px;
}

.status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  display: inline-block;

  &.connected {
    background: #10b981;
    box-shadow: 0 0 6px rgba(16, 185, 129, 0.6);
    animation: pulse-green 2s infinite;
  }

  &.fallback {
    background: #f59e0b;
    box-shadow: 0 0 6px rgba(245, 158, 11, 0.4);
  }

  &.connecting {
    background: #6366f1;
    animation: blink 1s infinite;
  }
}

.status-text {
  font-size: 12px;
  color: #94a3b8;
}

@keyframes pulse-green {
  0%, 100% {
    opacity: 1;
  }
  50% {
    opacity: 0.6;
  }
}

@keyframes blink {
  0%, 100% {
    opacity: 1;
  }
  50% {
    opacity: 0.3;
  }
}
</style>
