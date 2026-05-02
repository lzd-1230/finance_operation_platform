<template>
  <div class="models-page">
    <header class="page-header">
      <h1>模型管理</h1>
      <p>查看和管理已保存的训练模型</p>
    </header>

    <div class="card">
      <div class="card-header">
        <h3>模型列表</h3>
        <div class="header-actions">
          <el-button size="small" @click="loadModels">
            <el-icon><Refresh /></el-icon>
            刷新
          </el-button>
        </div>
      </div>

      <div v-if="loading" class="loading-state">
        <el-icon class="pulse" :size="32"><Loading /></el-icon>
        <p>加载中...</p>
      </div>

      <div v-else-if="models.length === 0" class="empty-state">
        <el-icon :size="48"><Box /></el-icon>
        <p>暂无保存的模型</p>
        <router-link to="/training" class="btn btn-primary">开始训练</router-link>
      </div>

      <table v-else class="data-table">
        <thead>
          <tr>
            <th>模型名称</th>
            <th>环境名称</th>
            <th>Episode</th>
            <th>文件大小</th>
            <th>创建时间</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="model in models" :key="model.name">
            <td>
              <div class="model-name">
                <el-icon><Document /></el-icon>
                <span>{{ model.name }}</span>
              </div>
            </td>
            <td>
              <span class="env-name">{{ model.env_name || '-' }}</span>
            </td>
            <td>{{ model.episode ?? '-' }}</td>
            <td>{{ model.size_mb }} MB</td>
            <td>{{ formatTime(model.created_at) }}</td>
            <td>
              <div class="action-buttons">
                <el-button size="small" @click="useForBacktest(model)">
                  <el-icon><TrendCharts /></el-icon>
                  回测
                </el-button>
                <el-button size="small" @click="copyModel(model)">
                  <el-icon><CopyDocument /></el-icon>
                </el-button>
                <el-popconfirm
                  title="确定要删除这个模型吗？"
                  confirm-button-text="删除"
                  cancel-button-text="取消"
                  @confirm="deleteModel(model)"
                >
                  <template #reference>
                    <el-button size="small" type="danger">
                      <el-icon><Delete /></el-icon>
                    </el-button>
                  </template>
                </el-popconfirm>
              </div>
            </td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- Model Groups by Environment -->
    <div v-if="envGroups.length > 0" class="card" style="margin-top: 24px;">
      <div class="card-header">
        <h3>按环境分组</h3>
      </div>
      
      <div class="env-groups">
        <div v-for="group in envGroups" :key="group.env" class="env-group">
          <div class="env-header" @click="group.expanded = !group.expanded">
            <div class="env-info">
              <el-icon :class="{ rotated: group.expanded }"><ArrowRight /></el-icon>
              <h4>{{ group.env }}</h4>
              <span class="model-count">{{ group.models.length }} 个模型</span>
            </div>
          </div>
          
          <div v-if="group.expanded" class="env-models">
            <div 
              v-for="model in group.models" 
              :key="model.name"
              class="model-item"
            >
              <div class="model-info">
                <span class="episode-badge">Episode {{ model.episode }}</span>
                <span class="model-size">{{ model.size_mb }} MB</span>
              </div>
              <el-button size="small" @click="useForBacktest(model)">回测</el-button>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- Copy Dialog -->
    <el-dialog v-model="copyDialogVisible" title="复制模型" width="400px">
      <el-form>
        <el-form-item label="新模型名称">
          <el-input v-model="newModelName" placeholder="输入新的模型名称" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="copyDialogVisible = false">取消</el-button>
        <el-button type="primary" @click="confirmCopy">确认</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import { modelsApi } from '../api/index'

const router = useRouter()

const models = ref([])
const loading = ref(false)
const copyDialogVisible = ref(false)
const selectedModel = ref(null)
const newModelName = ref('')

const envGroups = computed(() => {
  const groups = {}
  
  models.value.forEach(model => {
    const env = model.env_name || 'Unknown'
    if (!groups[env]) {
      groups[env] = {
        env,
        models: [],
        expanded: false
      }
    }
    groups[env].models.push(model)
  })
  
  // Sort models by episode within each group
  Object.values(groups).forEach(group => {
    group.models.sort((a, b) => (b.episode || 0) - (a.episode || 0))
  })
  
  return Object.values(groups).sort((a, b) => 
    b.models.length - a.models.length
  )
})

const formatTime = (isoString) => {
  if (!isoString) return '-'
  return new Date(isoString).toLocaleString('zh-CN')
}

const loadModels = async () => {
  loading.value = true
  try {
    models.value = await modelsApi.list()
  } catch (e) {
    ElMessage.error('加载模型列表失败')
  } finally {
    loading.value = false
  }
}

const useForBacktest = (model) => {
  router.push({
    path: '/backtest',
    query: { model: model.path }
  })
}

const copyModel = (model) => {
  selectedModel.value = model
  newModelName.value = model.name.replace('.pth', '_copy.pth')
  copyDialogVisible.value = true
}

const confirmCopy = async () => {
  if (!newModelName.value) {
    ElMessage.warning('请输入新的模型名称')
    return
  }
  
  try {
    await modelsApi.copy(selectedModel.value.name, newModelName.value)
    ElMessage.success('模型复制成功')
    copyDialogVisible.value = false
    loadModels()
  } catch (e) {
    ElMessage.error('复制失败: ' + (e.response?.data?.detail || e.message))
  }
}

const deleteModel = async (model) => {
  try {
    await modelsApi.delete(model.name)
    ElMessage.success('模型已删除')
    loadModels()
  } catch (e) {
    ElMessage.error('删除失败')
  }
}

onMounted(() => {
  loadModels()
})
</script>

<style scoped lang="scss">
.header-actions {
  display: flex;
  gap: 8px;
}

.loading-state {
  text-align: center;
  padding: 60px 20px;
  color: #94a3b8;

  .el-icon {
    margin-bottom: 16px;
  }
}

.empty-state {
  text-align: center;
  padding: 60px 20px;
  color: #94a3b8;

  .el-icon {
    margin-bottom: 16px;
    opacity: 0.5;
  }

  p {
    margin-bottom: 16px;
  }
}

.model-name {
  display: flex;
  align-items: center;
  gap: 8px;

  .el-icon {
    color: #6366f1;
  }

  span {
    font-family: monospace;
    font-size: 13px;
  }
}

.env-name {
  font-size: 12px;
  color: #94a3b8;
  max-width: 200px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  display: block;
}

.action-buttons {
  display: flex;
  gap: 4px;
}

.env-groups {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.env-group {
  border: 1px solid #334155;
  border-radius: 8px;
  overflow: hidden;

  .env-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 16px;
    background: rgba(0, 0, 0, 0.2);
    cursor: pointer;
    transition: background 0.3s ease;

    &:hover {
      background: rgba(99, 102, 241, 0.1);
    }

    .env-info {
      display: flex;
      align-items: center;
      gap: 12px;

      .el-icon {
        transition: transform 0.3s ease;

        &.rotated {
          transform: rotate(90deg);
        }
      }

      h4 {
        font-size: 14px;
        font-weight: 600;
        max-width: 400px;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
      }

      .model-count {
        font-size: 12px;
        color: #94a3b8;
        background: rgba(99, 102, 241, 0.2);
        padding: 2px 8px;
        border-radius: 12px;
      }
    }
  }

  .env-models {
    padding: 12px 16px;
    display: flex;
    flex-direction: column;
    gap: 8px;

    .model-item {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 8px 12px;
      background: rgba(0, 0, 0, 0.3);
      border-radius: 6px;

      .model-info {
        display: flex;
        gap: 12px;

        .episode-badge {
          background: linear-gradient(135deg, #6366f1, #4f46e5);
          padding: 2px 10px;
          border-radius: 12px;
          font-size: 12px;
          font-weight: 500;
        }

        .model-size {
          color: #94a3b8;
          font-size: 12px;
        }
      }
    }
  }
}
</style>
