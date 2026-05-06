<template>
  <div class="app-container">
    <!-- Sidebar -->
    <aside class="sidebar">
      <div class="logo">
        <h1>RL Finance</h1>
        <span>强化学习交易系统</span>
      </div>
      
      <nav>
        <ul class="nav-menu">
          <li>
            <router-link to="/dashboard">
              <el-icon class="icon"><DataAnalysis /></el-icon>
              <span>控制台</span>
            </router-link>
          </li>
          <li>
            <router-link to="/data">
              <el-icon class="icon"><Folder /></el-icon>
              <span>数据管理</span>
            </router-link>
          </li>
          <li>
            <router-link to="/training">
              <el-icon class="icon"><VideoPlay /></el-icon>
              <span>训练控制</span>
            </router-link>
          </li>
          <li>
            <router-link to="/backtest">
              <el-icon class="icon"><TrendCharts /></el-icon>
              <span>回测分析</span>
            </router-link>
          </li>
          <li>
            <router-link to="/rule-backtest">
              <el-icon class="icon"><DataAnalysis /></el-icon>
              <span>策略回测</span>
            </router-link>
          </li>
          <li>
            <router-link to="/strategy-radar">
              <el-icon class="icon"><Aim /></el-icon>
              <span>策略雷达</span>
            </router-link>
          </li>
          <li>
            <router-link to="/models">
              <el-icon class="icon"><Box /></el-icon>
              <span>模型管理</span>
            </router-link>
          </li>
          <li>
            <router-link to="/validation">
              <el-icon class="icon"><Aim /></el-icon>
              <span>模型验证</span>
            </router-link>
          </li>
          <li>
            <router-link to="/prompt-tuning">
              <el-icon class="icon"><Edit /></el-icon>
              <span>Prompt调优</span>
            </router-link>
          </li>
          <li>
            <router-link to="/portfolio">
              <el-icon class="icon"><Grid /></el-icon>
              <span>组合交易</span>
            </router-link>
          </li>
        </ul>
      </nav>
      
      <!-- Connection Status -->
      <div class="connection-status" :class="{ connected: isConnected }">
        <el-icon><Connection /></el-icon>
        <span>{{ isConnected ? '已连接' : '未连接' }}</span>
      </div>
    </aside>
    
    <!-- Main Content -->
    <main class="main-content">
      <router-view v-slot="{ Component }">
        <transition name="fade" mode="out-in">
          <component :is="Component" />
        </transition>
      </router-view>
    </main>
  </div>
</template>

<script setup>
import { ref, onMounted, onUnmounted } from 'vue'
import { checkApiHealth } from './api/index'

const isConnected = ref(false)
let healthInterval = null
let consecutiveFailures = 0
const FAILURE_THRESHOLD = 3

async function checkHealth() {
  try {
    await checkApiHealth()
    consecutiveFailures = 0
    isConnected.value = true
  } catch {
    consecutiveFailures++
    if (consecutiveFailures >= FAILURE_THRESHOLD) {
      isConnected.value = false
    }
  }
}

onMounted(() => {
  checkHealth()  // 立即检查一次
  healthInterval = setInterval(checkHealth, 10000)  // 每10秒心跳
})

onUnmounted(() => {
  if (healthInterval) clearInterval(healthInterval)
})
</script>

<style scoped lang="scss">
.connection-status {
  position: absolute;
  bottom: 20px;
  left: 20px;
  right: 20px;
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 10px 16px;
  background: rgba(239, 68, 68, 0.1);
  border: 1px solid rgba(239, 68, 68, 0.3);
  border-radius: 8px;
  color: #ef4444;
  font-size: 12px;

  &.connected {
    background: rgba(16, 185, 129, 0.1);
    border-color: rgba(16, 185, 129, 0.3);
    color: #10b981;
  }
}

.fade-enter-active,
.fade-leave-active {
  transition: opacity 0.2s ease;
}

.fade-enter-from,
.fade-leave-to {
  opacity: 0;
}
</style>
