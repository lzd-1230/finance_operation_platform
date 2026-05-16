# 强化学习金融交易系统

基于 PPO (Proximal Policy Optimization) 算法的股票交易强化学习系统，支持数据管理、训练可视化、回测分析等功能。

## 🚀 特性

- **模块化架构**: 清晰的代码结构，便于扩展和维护
- **多数据源支持**: 目前支持 AKShare，可扩展其他数据源
- **Web 前端面板**: 基于 Vue 3 + ECharts 的可视化界面
- **实时训练监控**: WebSocket 实时推送训练进度
- **回测分析**: 丰富的图表和指标分析

## 📁 项目结构

```
├── backend/                    # 后端模块
│   ├── api/                    # FastAPI 接口层
│   │   ├── main.py             # 应用入口
│   │   └── routes/             # API 路由
│   ├── core/                   # 核心配置
│   │   └── config.py           # 配置管理
│   ├── data_sources/           # 数据源模块
│   │   ├── base.py             # 数据源基类
│   │   ├── akshare_source.py   # AKShare 实现
│   │   └── preprocessor.py     # 数据预处理
│   ├── models/                 # 神经网络模型
│   │   ├── lstm_resnet.py      # LSTM-ResNet
│   │   └── networks.py         # Actor-Critic 网络
│   ├── agents/                 # 智能体模块
│   │   ├── ppo.py              # PPO 智能体
│   │   └── buffer.py           # 经验回放
│   ├── envs/                   # 交易环境
│   │   └── stock_day_env.py    # 股票日线环境
│   ├── training/               # 训练模块
│   │   ├── trainer.py          # 训练管理器
│   │   └── callbacks.py        # 训练回调
│   └── analysis/               # 分析模块
│       ├── metrics.py          # 指标计算
│       └── visualizer.py       # 可视化工具
├── frontend/                   # 前端项目
│   ├── src/
│   │   ├── views/              # 页面组件
│   │   ├── api/                # API 封装
│   │   └── assets/             # 静态资源
│   └── package.json
├── backend/database/stockData/ # 本地行情 CSV 缓存（运行产物，不提交）
├── backend/model/              # 本地模型权重（运行产物，不提交）
├── backend/*_state/            # 训练、回测、调优状态（运行产物，不提交）
├── backend/logs/               # 后端运行日志（运行产物，不提交）
└── requirements.txt            # Python 依赖
```

根目录不再保留 `database/`、`log/`、`logs/`、`model/`、`results/`、
`training_state/` 这类历史运行目录。新代码应把后端数据和状态写入
`backend/` 下对应目录，并让这些运行产物保持在 `.gitignore` 中。

## 🛠️ 安装

### 后端

```bash
# 创建虚拟环境
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 安装依赖
pip install -r requirements.txt
```

### 前端

```bash
cd frontend
npm install
```

## 🚀 运行

### 启动后端 API

```bash
# 从项目根目录
cd backend
uvicorn api.main:app --reload --port 8000
```

或者直接运行:
```bash
python -m backend.api.main
```

### 启动前端开发服务器

```bash
cd frontend
npm run dev
```

访问 http://localhost:3000 打开前端面板

### API 文档

启动后端后访问:
- Swagger UI: http://localhost:8000/api/docs
- ReDoc: http://localhost:8000/api/redoc

## 📊 功能说明

### 数据管理

1. 选择/切换数据源
2. 搜索并下载股票数据
3. 自动拆分训练集/测试集

### 训练控制

1. 配置训练参数（网络结构、学习率等）
2. 启动/停止训练
3. 实时查看训练进度和损失曲线

### 回测分析

1. 选择已保存的回测结果
2. 查看关键指标（夏普比率、最大回撤等）
3. 可视化图表：
   - 资产曲线
   - K线图 + 交易动作标注
   - 奖励曲线
   - 胜率分析

### 模型管理

1. 查看已保存模型列表
2. 按环境分组显示
3. 模型复制/删除操作

## 🔧 配置说明

配置可通过 YAML 文件或 API 参数传递:

```yaml
training:
  K_epochs: 20
  eps_clip: 0.2
  gamma: 0.99
  lr_actor: 0.0001
  lr_critic: 0.0001

model:
  hidden_dim: 256
  residual_num_lstm: 3
  residual_num_fc: 3
  dropout_lstm: 0.2

env:
  code: "600019"
  seq_length: 10
  initial_balance: 100000
```

## 📝 扩展开发

### 添加新数据源

1. 继承 `DataSourceBase` 基类
2. 实现 `fetch_stock_data`, `list_available_stocks` 等方法
3. 在 API 路由中注册新数据源

### 添加新智能体算法

1. 参考 `PPOAgent` 实现
2. 实现 `select_action`, `update` 方法
3. 支持相同的回调接口

## 📄 License

MIT License
