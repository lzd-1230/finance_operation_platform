<template>
  <div class="data-manage">
    <header class="page-header">
      <h1>数据管理</h1>
      <p>管理股票数据源和本地数据</p>
    </header>

    <div class="grid grid-3">
      <!-- Data Source Card -->
      <div class="card">
        <div class="card-header">
          <h3>数据源</h3>
        </div>
        <div class="source-list">
          <div 
            v-for="source in dataSources" 
            :key="source.id"
            class="source-item"
            :class="{ active: source.is_active }"
            @click="switchSource(source.id)"
          >
            <div class="source-info">
              <h4>{{ source.name }}</h4>
              <span class="status-badge" :class="source.is_available ? 'completed' : 'failed'">
                {{ source.is_available ? '可用' : '不可用' }}
              </span>
            </div>
            <el-icon v-if="source.is_active"><Select /></el-icon>
          </div>
        </div>
      </div>

      <!-- Download Data Card -->
      <div class="card" style="grid-column: span 2;">
        <div class="card-header">
          <h3>下载股票数据</h3>
        </div>
        <el-form :model="downloadForm" label-width="100px">
          <el-form-item label="股票代码">
            <div class="code-input-row">
              <el-input v-model="downloadForm.symbol" placeholder="输入代码，如: 600019 (股票) 或 510300 (ETF)" style="flex: 1;">
                <template #append>
                  <el-button @click="checkAvailability" :loading="checking" type="success">
                    查询可用性
                  </el-button>
                </template>
              </el-input>
              <el-button @click="searchStock" :loading="searching" style="margin-left: 12px;">
                🔍 按名称搜索
              </el-button>
            </div>
            <div class="input-hint">
              <span>💡 <strong>查询可用性</strong>：检查代码是否有数据</span>
              <span style="margin-left: 24px;">🔍 <strong>按名称搜索</strong>：输入关键词查找股票</span>
            </div>
          </el-form-item>
          
          <!-- Availability Result -->
          <el-form-item v-if="availabilityResult" label="查询结果">
            <div class="availability-result" :class="availabilityResult.available ? 'success' : 'error'">
              <template v-if="availabilityResult.available">
                <el-tag :type="availabilityResult.is_etf ? 'warning' : 'primary'" size="small">
                  {{ availabilityResult.type }}
                </el-tag>
                <span class="result-info">
                  <strong>{{ availabilityResult.code }}</strong>
                  <template v-if="availabilityResult.name"> ({{ availabilityResult.name }})</template>
                  数据可用
                </span>
                <span class="result-detail">
                  📅 {{ availabilityResult.start_date }} ~ {{ availabilityResult.end_date }}
                  <template v-if="availabilityResult.rows">
                    &nbsp;|&nbsp;
                    📊 {{ availabilityResult.rows?.toLocaleString() }} 条记录
                  </template>
                </span>
              </template>
              <template v-else>
                <el-tag type="danger" size="small">不可用</el-tag>
                <span>{{ availabilityResult.error || '未找到数据' }}</span>
              </template>
            </div>
          </el-form-item>
          <el-form-item label="开始日期">
            <el-date-picker
              v-model="downloadForm.start_date"
              type="date"
              placeholder="选择开始日期"
              format="YYYY-MM-DD"
              value-format="YYYYMMDD"
            />
          </el-form-item>
          <el-form-item label="结束日期">
            <el-date-picker
              v-model="downloadForm.end_date"
              type="date"
              placeholder="选择结束日期（默认今天）"
              format="YYYY-MM-DD"
              value-format="YYYYMMDD"
            />
          </el-form-item>
          <el-form-item label="复权方式">
            <el-select v-model="downloadForm.adjust">
              <el-option label="后复权" value="hfq" />
              <el-option label="前复权" value="qfq" />
              <el-option label="不复权" value="" />
            </el-select>
          </el-form-item>
          <el-form-item label="ETF数据选项">
            <el-checkbox v-model="downloadForm.allow_nav_fallback">
              允许净值数据（当市场数据不可用时）
            </el-checkbox>
            <div class="input-hint" style="margin-top: 4px;">
              <span>⚠️ 勾选后，当ETF市场数据不可用时将使用净值数据（volume=0，可能影响回测准确性）</span>
            </div>
          </el-form-item>
          <el-form-item>
            <el-button type="primary" @click="downloadData" :loading="downloading">
              下载数据
            </el-button>
          </el-form-item>
        </el-form>
      </div>
    </div>

    <!-- 训练因子卡片 -->
    <div class="card" style="margin-top: 24px;">
      <div class="card-header">
        <h3>训练因子 (技术指标)</h3>
        <el-tag size="small" type="info">{{ indicators.length }} 项</el-tag>
      </div>
      <div class="indicator-list">
        <el-tag
          v-for="ind in indicators"
          :key="ind.name"
          class="indicator-tag"
          effect="plain"
          :title="ind.description"
        >
          {{ ind.name }}
        </el-tag>
      </div>
      <div class="indicator-hint">
        💡 这些技术指标在训练时动态计算，无需手动拆分数据
      </div>
    </div>

    <!-- Search Results -->
    <div v-if="searchResults.length > 0" class="card" style="margin-top: 24px;">
      <div class="card-header">
        <h3>搜索结果</h3>
        <el-button size="small" @click="searchResults = []">清除</el-button>
      </div>
      <table class="data-table">
        <thead>
          <tr>
            <th>代码</th>
            <th>名称</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="stock in searchResults" :key="stock.code">
            <td>{{ stock.code }}</td>
            <td>{{ stock.name }}</td>
            <td>
              <el-button size="small" @click="selectStock(stock)">选择</el-button>
            </td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- Downloaded Files List -->
    <div class="card" style="margin-top: 24px;">
      <div class="card-header">
        <h3>已下载数据</h3>
        <div class="header-actions">
          <el-radio-group v-model="dataTypeFilter" size="small">
            <el-radio-button value="all">全部 {{ downloadedFileStats.total }}</el-radio-button>
            <el-radio-button value="stock">股票 {{ downloadedFileStats.stock }}</el-radio-button>
            <el-radio-button value="etf">ETF {{ downloadedFileStats.etf }}</el-radio-button>
          </el-radio-group>
          <el-button
            type="primary"
            size="small"
            @click="updateAllFiles"
            :loading="updatingAll"
            :disabled="downloadedFiles.length === 0"
          >
            🔄 全部更新
          </el-button>
          <el-button size="small" @click="loadFiles" :loading="loadingFiles">
            <el-icon><Refresh /></el-icon>
            刷新
          </el-button>
        </div>
      </div>

      <div v-if="downloadedFiles.length > 0" class="data-summary">
        <div class="summary-item">
          <span class="summary-label">总数据</span>
          <span class="summary-value">{{ downloadedFileStats.total }}</span>
        </div>
        <div class="summary-item">
          <span class="summary-label">股票</span>
          <span class="summary-value">{{ downloadedFileStats.stock }}</span>
        </div>
        <div class="summary-item">
          <span class="summary-label">ETF</span>
          <span class="summary-value">{{ downloadedFileStats.etf }}</span>
        </div>
        <div class="summary-item">
          <span class="summary-label">总记录数</span>
          <span class="summary-value">{{ downloadedFileStats.rows.toLocaleString() }}</span>
        </div>
        <div class="summary-item">
          <span class="summary-label">总文件大小</span>
          <span class="summary-value">{{ formatFileSizeKb(downloadedFileStats.sizeKb) }} KB</span>
        </div>
      </div>

      <div v-if="downloadedFiles.length === 0" class="empty-state">
        <p>暂无已下载的数据文件</p>
      </div>

      <div v-else-if="filteredDownloadedFiles.length === 0" class="empty-state">
        <p>当前分类下暂无数据文件</p>
      </div>

      <table v-else class="data-table">
        <thead>
          <tr>
            <th>代码</th>
            <th>类型</th>
            <th>数据条数</th>
            <th>文件大小</th>
            <th>下载时间</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="file in filteredDownloadedFiles" :key="file.code">
            <td>
              <span class="code-text">{{ file.code }}</span>
              <span v-if="file.name" class="stock-name">({{ file.name }})</span>
            </td>
            <td>
              <el-tag :type="getAssetType(file) === 'etf' ? 'warning' : 'primary'" size="small">
                {{ getAssetTypeLabel(file) }}
              </el-tag>
            </td>
            <td>{{ formatRowCount(file.row_count) }} 条</td>
            <td>{{ file.size_kb }} KB</td>
            <td>{{ formatDate(file.modified_at) }}</td>
            <td>
              <div class="action-buttons">
                <el-button size="small" @click="previewFile(file.code)">预览</el-button>
                <el-button
                  size="small"
                  type="success"
                  @click="updateFile(file.code)"
                  :loading="updatingFile === file.code"
                  :title="`使用${downloadForm.adjust === 'hfq' ? '后复权' : downloadForm.adjust === 'qfq' ? '前复权' : '不复权'}更新数据`"
                >
                  更新
                </el-button>
              </div>
            </td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- Data Preview -->
    <div v-if="previewData" class="card" style="margin-top: 24px;">
      <div class="card-header">
        <h3>数据预览 - {{ previewData.code }}</h3>
        <span class="text-secondary">共 {{ previewData.total_rows }} 条记录</span>
      </div>
      <div class="chart-container">
        <v-chart :option="previewChartOption" autoresize />
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import { ElMessage } from 'element-plus'
import { Refresh, Select } from '@element-plus/icons-vue'
import { dataApi } from '../api/index'

const dataSources = ref([])
const downloadedFiles = ref([])
const dataTypeFilter = ref('all')
const loadingFiles = ref(false)
const downloadForm = ref({
  symbol: '600019',
  start_date: '20000101',
  end_date: '',
  adjust: 'qfq',
  allow_nav_fallback: false
})

const downloading = ref(false)
const checking = ref(false)  // For check availability loading
const updatingAll = ref(false)  // For update all loading
const searching = ref(false)  // For search loading
const updatingFile = ref(null)  // Tracks which file is being updated
const searchResults = ref([])
const previewData = ref(null)
const availabilityResult = ref(null)  // Store check result
const indicators = ref([])  // Training indicators list

const isEtfCode = (code) => {
  return typeof code === 'string' && /^(51|52|15|16|11|56)/.test(code)
}

const getAssetType = (file) => {
  return file.asset_type || (isEtfCode(file.code) ? 'etf' : 'stock')
}

const getAssetTypeLabel = (file) => {
  return file.asset_type_label || (getAssetType(file) === 'etf' ? 'ETF' : '股票')
}

const formatRowCount = (rowCount) => {
  const count = Number(rowCount || 0)
  return Number.isFinite(count) ? count.toLocaleString() : '0'
}

const formatFileSizeKb = (sizeKb) => {
  const size = Number(sizeKb || 0)
  return Number.isFinite(size) ? Math.round(size).toLocaleString() : '0'
}

const downloadedFileStats = computed(() => {
  return downloadedFiles.value.reduce((stats, file) => {
    const type = getAssetType(file)
    stats.total += 1
    if (type === 'etf') {
      stats.etf += 1
    } else {
      stats.stock += 1
    }
    stats.rows += Number(file.row_count || 0)
    stats.sizeKb += Number(file.size_kb || 0)
    return stats
  }, {
    total: 0,
    stock: 0,
    etf: 0,
    rows: 0,
    sizeKb: 0
  })
})

const filteredDownloadedFiles = computed(() => {
  if (dataTypeFilter.value === 'all') return downloadedFiles.value
  return downloadedFiles.value.filter(file => getAssetType(file) === dataTypeFilter.value)
})

const previewChartOption = computed(() => {
  if (!previewData.value?.data) return {}
  
  const data = previewData.value.data
  
  const dateKey = Object.keys(data[0]).find(k => ['date', 'Date', '日期'].includes(k)) || 'date'
  
  return {
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'cross' }
    },
    grid: {
      left: '3%',
      right: '4%',
      bottom: '15%',
      containLabel: true
    },
    xAxis: {
      type: 'category',
      data: data.map(d => d[dateKey]),
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' }
    },
    yAxis: {
      type: 'value',
      scale: true,
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#94a3b8' },
      splitLine: { lineStyle: { color: '#334155' } }
    },
    dataZoom: [
      {
        type: 'inside',
        start: 0,
        end: 100
      },
      {
        show: true,
        type: 'slider',
        top: '90%',
        start: 0,
        end: 100,
        height: 20
      }
    ],
    series: [{
      type: 'candlestick',
      data: data.map(d => [d['开盘'], d['收盘'], d['最低'], d['最高']])
    }]
  }
})

const formatDate = (isoString) => {
  const date = new Date(isoString)
  return date.toLocaleString('zh-CN', { 
    year: 'numeric', 
    month: '2-digit', 
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit'
  })
}

const loadFiles = async () => {
  loadingFiles.value = true
  try {
    const result = await dataApi.listFiles()
    downloadedFiles.value = result.files || []
  } catch (e) {
    console.error('Failed to load files:', e)
  } finally {
    loadingFiles.value = false
  }
}

onMounted(async () => {
  try {
    // 并行加载，不互相阻塞
    const [sourcesRes, , indRes] = await Promise.all([
      dataApi.listSources().catch(e => { console.error('Failed to load sources:', e); return [] }),
      loadFiles().catch(e => { console.error('Failed to load files:', e); return null }),
      dataApi.getIndicators().catch(e => { console.error('Failed to load indicators:', e); return { indicators: [] } })
    ])

    dataSources.value = sourcesRes || []
    indicators.value = indRes?.indicators || []
  } catch (e) {
    console.error('Failed to load data:', e)
  }
})

const switchSource = async (sourceId) => {
  try {
    await dataApi.switchSource(sourceId)
    dataSources.value = await dataApi.listSources()
    ElMessage.success(`已切换到 ${sourceId}`)
  } catch (e) {
    ElMessage.error('切换失败')
  }
}

const searchStock = async () => {
  if (!downloadForm.value.symbol) {
    ElMessage.warning('请输入搜索关键词')
    return
  }
  searching.value = true
  try {
    searchResults.value = await dataApi.searchStocks(downloadForm.value.symbol)
    if (searchResults.value.length === 0) {
      ElMessage.info('未找到匹配的股票')
    }
  } catch (e) {
    ElMessage.error('搜索失败')
  } finally {
    searching.value = false
  }
}

const selectStock = (stock) => {
  downloadForm.value.symbol = stock.code
  searchResults.value = []
  availabilityResult.value = null  // Clear previous result
  ElMessage.success(`已选择 ${stock.name}`)
}

const checkAvailability = async () => {
  if (!downloadForm.value.symbol) {
    ElMessage.warning('请输入股票/ETF代码')
    return
  }
  
  checking.value = true
  availabilityResult.value = null
  try {
    const result = await dataApi.checkStock(downloadForm.value.symbol)
    availabilityResult.value = result
    
    if (result.available) {
      ElMessage.success(`${result.type} ${result.code} 数据可用`)
    } else {
      ElMessage.warning(`未找到 ${downloadForm.value.symbol} 的数据`)
    }
  } catch (e) {
    availabilityResult.value = { available: false, error: e.message }
    ElMessage.error('查询失败: ' + e.message)
  } finally {
    checking.value = false
  }
}

const downloadData = async () => {
  if (!downloadForm.value.symbol) {
    ElMessage.warning('请输入股票代码')
    return
  }
  
  downloading.value = true
  try {
    const result = await dataApi.downloadStock(downloadForm.value)

    // Show warning if NAV fallback data was accepted
    if (result.warning) {
      ElMessage({
        type: 'warning',
        message: result.warning,
        duration: 5000,
        showClose: true
      })
    } else {
      ElMessage.success('数据下载成功')
    }

    // Reload file list
    await loadFiles()

    // Load preview
    const data = await dataApi.getStockData(downloadForm.value.symbol, { dataset: 'raw', limit: 10000 })
    previewData.value = data
  } catch (e) {
    ElMessage.error('下载失败: ' + (e.response?.data?.detail || e.message))
  } finally {
    downloading.value = false
  }
}

const updateAllFiles = async () => {
  if (downloadedFiles.value.length === 0) return

  updatingAll.value = true
  const adjust = downloadForm.value.adjust || 'qfq'
  let successCount = 0
  let totalNewRows = 0

  for (const file of downloadedFiles.value) {
    try {
      const result = await dataApi.updateStock(file.code, adjust)
      if (result.new_rows > 0) {
        totalNewRows += result.new_rows
        successCount++
      }
    } catch (e) {
      console.error(`Failed to update ${file.code}:`, e)
    }
  }

  if (successCount > 0) {
    ElMessage.success(`更新完成: ${successCount} 只股票，新增 ${totalNewRows} 条数据`)
  } else {
    ElMessage.info('所有股票数据已是最新')
  }

  await loadFiles()
  updatingAll.value = false
}

const previewFile = async (code) => {
  try {
    const data = await dataApi.getStockData(code, { dataset: 'raw', limit: 10000 })
    previewData.value = data
    downloadForm.value.symbol = code
  } catch (e) {
    ElMessage.error('预览失败')
  }
}

const updateFile = async (code) => {
  updatingFile.value = code
  try {
    // Use the current adjustment setting from the download form
    const adjust = downloadForm.value.adjust || 'hfq'
    const result = await dataApi.updateStock(code, adjust)
    if (result.new_rows > 0) {
      ElMessage.success(`${code} 更新成功，新增 ${result.new_rows} 条数据 (${adjust === 'hfq' ? '后复权' : adjust === 'qfq' ? '前复权' : '不复权'})`)
    } else {
      ElMessage.info(`${code} 数据已是最新`)
    }
    await loadFiles()
  } catch (e) {
    ElMessage.error('更新失败: ' + (e.response?.data?.detail || e.message))
  } finally {
    updatingFile.value = null
  }
}
</script>

<style scoped lang="scss">
.code-input-row {
  display: flex;
  align-items: center;
  width: 100%;
}

.input-hint {
  margin-top: 8px;
  font-size: 12px;
  color: #64748b;
  
  strong {
    color: #94a3b8;
  }
}

.source-list {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.source-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 16px;
  background: rgba(0, 0, 0, 0.2);
  border: 1px solid #334155;
  border-radius: 8px;
  cursor: pointer;
  transition: all 0.3s ease;

  &:hover {
    background: rgba(99, 102, 241, 0.1);
    border-color: rgba(99, 102, 241, 0.3);
  }

  &.active {
    background: rgba(99, 102, 241, 0.15);
    border-color: #6366f1;

    .el-icon {
      color: #6366f1;
    }
  }

  .source-info {
    h4 {
      font-size: 14px;
      font-weight: 600;
      margin-bottom: 4px;
    }
  }
}

.text-secondary {
  color: #94a3b8;
  font-size: 14px;
}

.empty-state {
  padding: 40px;
  text-align: center;
  color: #64748b;
}

.code-text {
  font-family: 'Monaco', 'Consolas', monospace;
  font-weight: 600;
  color: #6366f1;
}

.stock-name {
  margin-left: 6px;
  color: #94a3b8;
  font-size: 13px;
}

.split-status {
  display: flex;
  align-items: center;
  gap: 8px;
  
  .split-detail {
    font-size: 12px;
    color: #64748b;
  }
}

.action-buttons {
  display: flex;
  gap: 8px;
}

.header-actions {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.data-summary {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
  gap: 12px;
  margin-bottom: 16px;
}

.summary-item {
  padding: 12px 14px;
  background: rgba(15, 23, 42, 0.45);
  border: 1px solid #334155;
  border-radius: 8px;
}

.summary-label {
  display: block;
  color: #94a3b8;
  font-size: 12px;
  margin-bottom: 4px;
}

.summary-value {
  color: #e2e8f0;
  font-size: 18px;
  font-weight: 700;
  line-height: 1.2;
}

.indicator-list {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  padding: 12px 0;
}

.indicator-tag {
  cursor: help;
}

.indicator-hint {
  font-size: 12px;
  color: #64748b;
  margin-top: 8px;
}

.availability-result {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 12px 16px;
  border-radius: 8px;
  font-size: 14px;
  
  &.success {
    background: rgba(16, 185, 129, 0.1);
    border: 1px solid rgba(16, 185, 129, 0.3);
  }
  
  &.error {
    background: rgba(239, 68, 68, 0.1);
    border: 1px solid rgba(239, 68, 68, 0.3);
  }
  
  .result-info {
    color: #e2e8f0;
    
    strong {
      color: #6366f1;
      font-family: 'Monaco', 'Consolas', monospace;
    }
  }
  
  .result-detail {
    color: #94a3b8;
    font-size: 13px;
  }
}
</style>
