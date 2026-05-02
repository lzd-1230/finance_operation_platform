<template>
  <div class="dashboard">
    <header class="page-header">
      <h1>控制台</h1>
      <p>强化学习金融交易系统概览</p>
    </header>

    <!-- Stats Grid -->
    <div class="grid grid-4" style="margin-bottom: 24px;">
      <div class="stat-card">
        <div class="stat-value">{{ stats.totalModels }}</div>
        <div class="stat-label">已保存模型</div>
      </div>
      <div class="stat-card">
        <div class="stat-value">{{ stats.trainingSessions }}</div>
        <div class="stat-label">训练会话</div>
      </div>
      <div class="stat-card" :class="stats.latestReturn >= 0 ? 'positive' : 'negative'">
        <div class="stat-value">{{ stats.latestReturn }}%</div>
        <div class="stat-label">最新回测收益</div>
      </div>
      <div class="stat-card">
        <div class="stat-value">{{ stats.dataFiles }}</div>
        <div class="stat-label">数据文件</div>
      </div>
    </div>

    <div class="grid grid-2">
      <!-- Recent Training Sessions -->
      <div class="card">
        <div class="card-header">
          <h3>最近训练</h3>
          <router-link to="/training" class="btn btn-secondary" style="padding: 6px 12px; font-size: 12px;">
            查看全部
          </router-link>
        </div>
        <div v-if="sessions.length === 0" class="empty-state">
          <el-icon :size="48"><VideoPlay /></el-icon>
          <p>暂无训练记录</p>
          <router-link to="/training" class="btn btn-primary">开始训练</router-link>
        </div>
        <table v-else class="data-table">
          <thead>
            <tr>
              <th>会话ID</th>
              <th>状态</th>
              <th>进度</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="session in sessions.slice(0, 5)" :key="session.id">
              <td>{{ session.id }}</td>
              <td>
                <span class="status-badge" :class="session.status">
                  {{ statusMap[session.status] || session.status }}
                </span>
              </td>
              <td>Step {{ session.current_step }}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <!-- Recent Backtest Logs -->
      <div class="card">
        <div class="card-header">
          <h3>回测日志</h3>
          <router-link to="/backtest" class="btn btn-secondary" style="padding: 6px 12px; font-size: 12px;">
            查看全部
          </router-link>
        </div>
        <div v-if="logs.length === 0" class="empty-state">
          <el-icon :size="48"><TrendCharts /></el-icon>
          <p>暂无回测记录</p>
          <router-link to="/backtest" class="btn btn-primary">运行回测</router-link>
        </div>
        <table v-else class="data-table">
          <thead>
            <tr>
              <th>名称</th>
              <th>文件数</th>
              <th>操作</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="log in logs.slice(0, 5)" :key="log.name">
              <td>{{ log.name }}</td>
              <td>{{ log.files }}</td>
              <td>
                <router-link :to="`/backtest?log=${log.name}`" class="btn btn-secondary" style="padding: 4px 8px; font-size: 11px;">
                  查看
                </router-link>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- Quick Actions -->
    <div class="card" style="margin-top: 24px;">
      <div class="card-header">
        <h3>快速操作</h3>
      </div>
      <div class="quick-actions">
        <router-link to="/data" class="action-card">
          <el-icon :size="32"><Download /></el-icon>
          <h4>下载数据</h4>
          <p>从 AKShare 获取股票数据</p>
        </router-link>
        <router-link to="/training" class="action-card">
          <el-icon :size="32"><VideoPlay /></el-icon>
          <h4>开始训练</h4>
          <p>配置参数并启动训练</p>
        </router-link>
        <router-link to="/backtest" class="action-card">
          <el-icon :size="32"><TrendCharts /></el-icon>
          <h4>回测分析</h4>
          <p>评估模型表现</p>
        </router-link>
        <router-link to="/models" class="action-card">
          <el-icon :size="32"><Box /></el-icon>
          <h4>管理模型</h4>
          <p>查看和管理已保存模型</p>
        </router-link>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { modelsApi, trainingApi, backtestApi } from '../api/index'

const stats = ref({
  totalModels: 0,
  trainingSessions: 0,
  latestReturn: 0,
  dataFiles: 0
})

const sessions = ref([])
const logs = ref([])

const statusMap = {
  running: '运行中',
  running_backtests: '运行中',
  completed: '已完成',
  failed: '失败',
  pending: '等待中',
  cancelled: '已取消'
}

onMounted(async () => {
  try {
    // Load models
    const models = await modelsApi.list()
    stats.value.totalModels = models.length
    
    // Load sessions
    const sessionsData = await trainingApi.listSessions()
    sessions.value = sessionsData
    stats.value.trainingSessions = sessionsData.length
    
    // Load logs
    const logsData = await backtestApi.listLogs()
    logs.value = logsData.logs || []
    
  } catch (e) {
    console.error('Failed to load dashboard data:', e)
  }
})
</script>

<style scoped lang="scss">
.page-header {
  margin-bottom: 24px;

  h1 {
    font-size: 28px;
    font-weight: 700;
    margin-bottom: 4px;
  }

  p {
    color: #94a3b8;
  }
}

.empty-state {
  text-align: center;
  padding: 40px 20px;
  color: #94a3b8;

  .el-icon {
    margin-bottom: 16px;
    opacity: 0.5;
  }

  p {
    margin-bottom: 16px;
  }
}

.quick-actions {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 16px;

  .action-card {
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 24px;
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.1) 0%, rgba(16, 185, 129, 0.1) 100%);
    border: 1px solid rgba(99, 102, 241, 0.2);
    border-radius: 12px;
    text-decoration: none;
    color: inherit;
    transition: all 0.3s ease;

    &:hover {
      transform: translateY(-4px);
      border-color: rgba(99, 102, 241, 0.5);
      box-shadow: 0 8px 24px rgba(99, 102, 241, 0.2);
    }

    .el-icon {
      color: #6366f1;
      margin-bottom: 12px;
    }

    h4 {
      font-size: 16px;
      font-weight: 600;
      margin-bottom: 4px;
    }

    p {
      font-size: 12px;
      color: #94a3b8;
      text-align: center;
    }
  }
}

@media (max-width: 1200px) {
  .quick-actions {
    grid-template-columns: repeat(2, 1fr);
  }
}

@media (max-width: 768px) {
  .quick-actions {
    grid-template-columns: 1fr;
  }
}
</style>
