# 长运行 AI Agent 开发流程规范 - 框架总结

> 基于 Anthropic "Effective Harnesses for Long-Running Agents" 论文
> 适配强化学习金融交易系统的长周期开发场景

---

## 📋 目录

1. [核心概念](#核心概念)
2. [双代理架构](#双代理架构)
3. [目录结构](#目录结构)
4. [关键文件说明](#关键文件说明)
5. [工作流程](#工作流程)
6. [最佳实践](#最佳实践)
7. [快速参考](#快速参考)

---

## 核心概念

### 长运行任务的定义

长运行任务是指**需要多个会话完成**的复杂开发任务，通常具有以下特征：

- ✅ 需要实现多个关联功能
- ✅ 预计需要2个以上会话完成
- ✅ 涉及多个子系统（前端、后端、算法）
- ✅ 需要持续的状态追踪和进度管理

### 框架解决的核心问题

| 问题 | 表现 | 解决方案 |
|-----|-----|---------|
| **上下文丢失** | 每个新会话从头开始，无记忆 | 状态持久化 + 进度追踪 |
| **一次性编码** | 尝试单次完成整个功能，导致半成品 | 增量迭代 + 特性列表 |
| **过早声明完成** | 部分功能实现后认为任务完成 | 端到端测试验证 |
| **环境混乱** | 留下未记录的Bug和技术债 | 清理状态提交 + Git规范 |

---

## 双代理架构

### 架构图

```
┌─────────────────────────────────────────────────────────────┐
│                   初始化代理 (Initializer Agent)            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │
│  │ 特性列表创建  │  │ 环境初始化   │  │ Git 仓库建立  │ │
│  │ feature_list  │  │ init.sh      │  │ 初始提交      │ │
│  └──────────────┘  └──────────────┘  └──────────────┘ │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                   编码代理 (Coding Agent)                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │
│  │ 读取进度状态  │  │ 实现单个特性  │  │ 端到端测试    │ │
│  │ 选择待办项    │  │ Git 提交      │  │ 更新进度      │ │
│  └──────────────┘  └──────────────┘  └──────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

### 代理职责

#### 初始化代理 (Initializer Agent)

**触发条件**：
- 用户提出全新的功能需求
- 需要重构多个子系统
- 预计需要多个会话完成的任务
- `.claude/long-running/` 目录不存在或为空

**核心任务**：
1. **特性列表创建**：将需求拆分为细粒度特性
2. **环境初始化**：创建 init.sh 脚本
3. **Git仓库建立**：配置 .gitignore 和初始提交
4. **进度文件创建**：建立 progress.md

**输出产物**：
- `.claude/long-running/feature_list.json`
- `.claude/long-running/init.sh`
- `.claude/long-running/progress.md`

#### 编码代理 (Coding Agent)

**触发条件**：
- 初始化已完成，存在特性列表
- 每个新的开发会话开始

**核心任务**：
1. **读取进度**：了解当前状态和历史
2. **选择特性**：从特性列表中选择下一个待办项
3. **实现功能**：编写代码、测试
4. **验证提交**：端到端测试、Git提交
5. **更新状态**：更新特性状态和进度日志

**工作循环**：
```
读取进度 → 选择特性 → 实现功能 → 测试验证 → Git提交 → 更新状态 → 结束会话
```

---

## 目录结构

```
.reinforcement-learning-project/
├── .claude/                          # Claude Agent 配置
│   ├── plans/                         # 计划文件（自动生成）
│   └── long-running/                  # 长运行任务管理 ⭐
│       ├── feature_list.json            # 特性列表（核心）
│       ├── feature_list.template.json    # 特性列表模板
│       ├── progress.md                 # 进度日志（核心）
│       ├── progress.template.md         # 进度日志模板
│       ├── init.sh                    # 初始化脚本（核心）
│       ├── session_history/            # 会话历史
│       │   ├── session_001.md
│       │   ├── session_002.md
│       │   └── ...
│       └── README.md                 # 本文档
│
├── backend/                           # 后端代码
├── frontend/                          # 前端代码
├── docs/                             # 文档目录
│   ├── plan/                          # 实施计划
│   ├── feature/                       # 功能文档
│   ├── readme/                        # 算法知识
│   ├── paper/                         # 论文资料
│   ├── debug/                         # 调试经验
│   ├── diagrams/                       # 架构图
│   └── test_verification/              # 测试验证
│
└── CLAUDE.md                         # 项目指南
```

---

## 关键文件说明

### 1. feature_list.json - 特性列表

**用途**：定义任务的所有特性及其依赖关系

**核心字段**：

```json
{
  "version": "1.0",
  "created_at": "2025-02-12T10:00:00Z",
  "project_name": "项目名称",
  "description": "项目描述",
  "categories": [
    {
      "name": "核心功能",
      "id": "core",
      "features": [
        {
          "id": "core-001",                    // 全局唯一ID
          "title": "简短标题",
          "description": "详细描述",
          "priority": "critical",                // critical/high/medium/low
          "status": "pending",                  // pending/in_progress/completed/blocked
          "dependencies": [],                   // 依赖的特性ID
          "estimated_sessions": 2,              // 预计需要的会话数
          "acceptance_criteria": [],            // 验收标准
          "verification_steps": [],             // 验证步骤
          "files_to_modify": []                // 预计修改的文件
        }
      ]
    }
  ],
  "metadata": {
    "total_features": 0,
    "completed_features": 0,
    "estimated_total_sessions": 0,
    "current_focus": "feature-id"
  }
}
```

**状态流转**：
```
pending → in_progress → completed
            ↓
         blocked (遇到阻碍时)
```

### 2. progress.md - 进度日志

**用途**：记录每个会话的工作内容、问题和经验

**核心结构**：

```markdown
# 长运行任务进度日志

**项目**: 项目名称
**开始时间**: YYYY-MM-DD HH:MM:SS
**最后更新**: YYYY-MM-DD HH:MM:SS

---

## 当前状态

🟢 **进行中**: feature-id - feature-title

**已完成**:
- [x] feature-001
- [x] feature-002

**待办**:
- [ ] feature-003
- [ ] feature-004

---

## 会话历史

### Session 001 - YYYY-MM-DD

**目标**: 目标描述

**完成内容**:
1. 内容1
2. 内容2

**遇到的问题**:
- 问题描述

**经验教训**:
- 经验总结

**Git 提交**:
commit hash
Author: AI Agent
Date: YYYY-MM-DD

    提交信息

---

## 待解决问题
- [ ] 问题1
- [ ] 问题2

---

## 下一步计划
下个会话的计划
```

### 3. init.sh - 初始化脚本

**用途**：每个会话开始时快速启动开发环境

**核心功能**：

```bash
#!/bin/bash
set -e  # 遇到错误立即退出

# 1. 检查Python环境
python --version

# 2. 安装后端依赖
pip install -r backend/requirements.txt

# 3. 检查前端依赖
cd frontend && npm install

# 4. 检查数据目录
mkdir -p database/stockData model logs

# 5. 运行基础测试
pytest tests/training/test_stage1_metrics_fix.py -v

# 6. 检查Git状态
git log --oneline -3

# 7. 显示环境摘要
echo "环境就绪，可以开始开发"
```

---

## 工作流程

### 初始化阶段流程图

```mermaid
graph TD
    A[接收用户需求] --> B[分析需求范围]
    B --> C{是否为长运行任务?}
    C -->|是| D[启动初始化代理]
    C -->|否| E[直接执行任务]

    D --> F[创建特性列表]
    D --> G[编写初始化脚本]
    D --> H[建立Git仓库]
    D --> I[创建进度文件]

    F --> J[保存 feature_list.json]
    G --> K[保存 init.sh]
    H --> L[初始Git提交]
    I --> M[创建 progress.md]

    J --> N[环境就绪]
    K --> N
    L --> N
    M --> N
```

### 编码阶段流程图

```mermaid
graph TD
    A[会话开始] --> B[pwd 确认目录]
    B --> C[读取 progress.md]
    C --> D[读取 feature_list.json]
    D --> E[读取 Git 日志]
    E --> F[运行 init.sh]
    F --> G[基础功能验证]

    G --> H{环境正常?}
    H -->|否| I[修复环境问题]
    H -->|是| J[选择下一个特性]

    I --> G

    J --> K[更新特性状态为 in_progress]
    K --> L[实现特性]
    L --> M[编写测试]
    M --> N[运行测试]

    N --> O{测试通过?}
    O -->|否| P[修复问题]
    O -->|是| Q[Git 提交]

    P --> M

    Q --> R[更新特性状态为 completed]
    R --> S[更新 progress.md]
    S --> T[会话结束]
```

### 每个会话的标准流程

#### 1️⃣ 会话启动（5分钟）

```bash
# 确认工作目录
pwd
# → 应该在项目根目录

# 读取进度文件
cat .claude/long-running/progress.md
# → 了解当前状态和历史

# 读取特性列表
cat .claude/long-running/feature_list.json
# → 找到待办特性

# 查看Git历史
git log --oneline -20
# → 了解最近工作

# 运行初始化脚本
bash .claude/long-running/init.sh
# → 启动开发环境
```

#### 2️⃣ 实现特性（主要工作时间）

- 更新特性状态为 `in_progress`
- 实现功能代码
- 编写单元测试
- 运行测试验证

#### 3️⃣ 验证和提交（10分钟）

```bash
# 运行所有相关测试
pytest tests/<模块>/ -v

# 代码质量检查（如果配置）
pylint backend/file.py
ruff check backend/file.py

# Git提交
git add .
git commit -m "feat(scope): description"
```

#### 4️⃣ 会话结束（5分钟）

- 更新特性状态为 `completed`
- 更新 `progress.md`
- 确定下一个特性
- 清理临时文件

---

## 最佳实践

### ✅ DO - 推荐做法

#### 特性拆分

- ✅ **细粒度**：每个特性1-2个会话完成
- ✅ **可测试**：每个特性都有明确的验收标准
- ✅ **可依赖**：特性之间依赖关系清晰

**示例**：
```json
{
  "id": "core-001",
  "title": "LLM Agent 基础实现",
  "estimated_sessions": 2,
  "acceptance_criteria": [
    "能够接收市场状态输入",
    "能够输出交易动作",
    "通过单元测试"
  ]
}
```

#### 会话管理

- ✅ **单一特性**：每个会话只实现一个特性
- ✅ **完整测试**：实现后立即运行测试
- ✅ **及时提交**：完成后立即Git提交
- ✅ **状态更新**：更新所有相关文件

#### Git规范

- ✅ **规范提交信息**：
  ```bash
  feat(llm): 实现流式输出支持

  - 添加 select_action_streaming() 方法
  - 实现流式 API 调用
  - 添加单元测试覆盖
  ```

- ✅ **频繁提交**：每个特性完成后立即提交
- ✅ **提交前测试**：确保所有测试通过

### ❌ DON'T - 避免做法

#### 特性管理

- ❌ **不要创建过于笼统的特性**
  - ❌ "实现前端界面"
  - ✅ "LLM回测页面 - 实时日志显示"

- ❌ **不要跳过验收标准**
- ❌ **不要修改已完成的特性验收标准**

#### 会话执行

- ❌ **不要在一个会话实现多个特性**
- ❌ **不要跳过测试直接声明完成**
- ❌ **不要留下未提交的更改**

#### Git使用

- ❌ **不要批量提交多个不相关更改**
- ❌ **不要使用模糊的提交信息**
  - ❌ "fix bug"
  - ❌ "update"
  - ✅ "fix(backtest): 修复状态序列化错误"

---

## 快速参考

### 常用命令

```bash
# 环境管理
bash .claude/long-running/init.sh          # 初始化环境
pwd                                     # 确认目录

# 文件查看
cat .claude/long-running/progress.md      # 查看进度
cat .claude/long-running/feature_list.json  # 查看特性列表

# 测试验证
cd backend && pytest tests/ -v            # 运行所有测试
pytest tests/<模块>/ -v                   # 运行特定模块
pytest --cov=. --cov-report=html         # 带覆盖率

# Git操作
git status                               # 查看状态
git log --oneline -20                    # 查看日志
git add .                               # 暂存更改
git commit -m "feat: ..."              # 提交

# 服务启动
cd backend && uvicorn api.main:app --reload --port 8000
cd frontend && npm run dev
```

### 特性ID命名规范

| 前缀 | 用途 | 示例 |
|-----|------|-----|
| `core-` | 核心功能 | core-001, core-002 |
| `frontend-` | 前端功能 | frontend-001, frontend-002 |
| `backend-` | 后端功能 | backend-001, backend-002 |
| `test-` | 测试相关 | test-001, test-002 |
| `docs-` | 文档相关 | docs-001, docs-002 |

### Git提交信息格式

```
<type>(<scope>): <subject>

<body>

<footer>
```

**Type类型**：
- `feat`: 新功能
- `fix`: Bug修复
- `refactor`: 重构
- `test`: 测试
- `docs`: 文档
- `chore`: 构建/工具
- `perf`: 性能优化

**Scope范围**：
- `llm`: LLM Agent
- `backtest`: 回测系统
- `training`: 训练系统
- `env`: 交易环境
- `agent`: PPO Agent
- `api`: API路由
- `frontend`: 前端代码
- `core`: 核心配置

### 优先级定义

| 优先级 | 说明 | 示例 |
|--------|------|-----|
| `critical` | 阻塞性任务，必须优先完成 | 核心算法实现 |
| `high` | 重要但不阻塞 | 主要功能模块 |
| `medium` | 常规任务 | 辅助功能 |
| `low` | 可选任务 | 优化改进 |

### 状态定义

| 状态 | 说明 | 下一步 |
|-----|------|-------|
| `pending` | 待开始 | 等待依赖完成 |
| `in_progress` | 进行中 | 继续实现 |
| `completed` | 已完成 | 标记依赖完成 |
| `blocked` | 被阻塞 | 解决阻塞问题 |

---

## 与项目现有系统的集成

### Agent Teams集成

根据特性类型选择专业Agent：

```
特性ID前缀     → 选择Agent
─────────────────────────────
frontend-*    → Frontend Agent
core-*, api-* → Backend Agent
env-*, agent-* → Algorithm Agent
test-*        → Testing Agent
```

### 状态持久化利用

| 状态类型 | 存储位置 | 用途 |
|---------|-----------|------|
| 训练状态 | `backend/training_state/` | 训练会话恢复 |
| 回测状态 | `backend/backtest_state/` | 回测会话恢复 |
| 投资组合状态 | `backend/portfolio_state/` | 投资组合会话恢复 |
| **任务进度** | `.claude/long-running/progress.md` | **长运行任务恢复** |

### 测试框架集成

#### 后端测试

```bash
# 快速验证
pytest tests/<模块>/ -v

# 全面验证
pytest -v

# 关键验证（WebSocket和状态同步）
pytest tests/training/test_stage1_metrics_fix.py -v

# 带覆盖率
pytest --cov=. --cov-report=html
```

#### 前端测试

**代码质量检查（Lint）**：

```bash
# 运行 ESLint 检查
cd frontend
npm run lint

# 自动修复可修复的问题
npm run lint:fix

# 检查 TypeScript 类型错误
npm run type-check

# 运行所有前端检查
npm run check-all
```

**构建验证**：

```bash
# 开发构建验证
npm run build

# 生产构建验证
npm run build -- --mode production

# 预览生产构建
npm run preview
```

**单元测试**（如果配置）：

```bash
# 运行组件测试
npm run test:unit

# 运行 E2E 测试
npm run test:e2e

# 测试覆盖率
npm run test:coverage
```

#### 端到端测试（Chrome MCP）

**使用 Chrome DevTools MCP 进行真实浏览器测试**：

```bash
# 1. 确保前端和后端服务运行
cd backend && uvicorn api.main:app --reload --port 8000 &
cd frontend && npm run dev &

# 2. 使用 Claude Code 的 Chrome MCP 工具进行测试
```

**Chrome MCP 测试流程**：

```javascript
// 测试场景1: 训练页面功能测试
// 1. 导航到训练页面
mcp__chrome-devtools__navigate_page({
  "type": "url",
  "url": "http://localhost:5000/training"
})

// 2. 获取页面快照
mcp__chrome-devtools__take_snapshot()

// 3. 填写训练配置
mcp__chrome-devtools__fill({
  "uid": "stock-code-input",
  "value": "000001"
})

// 4. 启动训练
mcp__chrome-devtools__click({
  "uid": "start-training-button"
})

// 5. 验证 WebSocket 连接
mcp__chrome-devtools__wait_for({
  "text": "训练已启动",
  "timeout": 5000
})
```

**测试场景示例**：

```javascript
// 场景1: LLM 回测页面完整流程
// ========================================
// 1. 打开回测页面
navigate_page({ url: "http://localhost:5000/backtest" })

// 2. 等待页面加载完成
wait_for({ text: "LLM 回测", timeout: 3000 })

// 3. 获取初始快照
take_snapshot()

// 4. 配置回测参数
fill_form({
  "elements": [
    { "uid": "stock-code", "value": "000001" },
    { "uid": "start-date", "value": "2024-01-01" },
    { "uid": "end-date", "value": "2024-12-31" }
  ]
})

// 5. 选择 LLM Agent
click({ uid: "agent-type-llm" })

// 6. 启动回测
click({ uid: "start-backtest-button" })

// 7. 等待 WebSocket 连接
wait_for({ text: "连接成功", timeout: 5000 })

// 8. 验证日志区域显示
take_snapshot({
  "filePath": "screenshots/backtest-logs.png"
})

// 9. 等待回测完成
wait_for({ text: "回测完成", timeout: 60000 })

// 10. 验证结果显示
evaluate_script({
  "function": "() => { return { profit: document.querySelector('.profit').textContent, trades: document.querySelector('.trades').textContent } }"
})
```

**测试检查清单**：

```javascript
// 页面加载测试
✅ 页面可以正常访问
✅ 无控制台错误
✅ 无 JavaScript 异常
✅ API 端点可访问

// 功能测试
✅ 表单输入正常工作
✅ 按钮点击有响应
✅ WebSocket 连接成功
✅ 实时数据更新正常
✅ 错误处理正确显示

// 用户体验测试
✅ 页面响应速度可接受
✅ 加载状态正确显示
✅ 错误消息清晰友好
✅ 数据可视化正确渲染
```

**Chrome MCP 命令速查**：

| 命令 | 用途 | 示例 |
|-----|------|-----|
| `navigate_page` | 导航到 URL | `{"type": "url", "url": "http://localhost:5000"}` |
| `take_snapshot` | 获取页面快照 | 查看页面结构和元素 UID |
| `take_screenshot` | 截图 | 保存页面截图 |
| `fill` | 填写表单 | `{"uid": "input-id", "value": "text"}` |
| `fill_form` | 批量填写 | 一次填写多个表单元素 |
| `click` | 点击元素 | `{"uid": "button-id"}` |
| `wait_for` | 等待文本 | `{"text": "完成", "timeout": 5000}` |
| `evaluate_script` | 执行 JS | 获取页面状态或数据 |
| `list_console_messages` | 查看控制台 | 检查错误和警告 |
| `list_network_requests` | 查看网络请求 | 验证 API 调用 |

**完整测试脚本示例**：

```python
# test_frontend_with_chrome.py
"""
使用 Chrome MCP 进行前端自动化测试的示例脚本
在 Claude Code 中通过 MCP 工具调用这些步骤
"""

test_steps = [
    # 1. 启动服务
    {"action": "start_backend", "command": "cd backend && uvicorn api.main:app --port 8000"},
    {"action": "start_frontend", "command": "cd frontend && npm run dev"},

    # 2. 导航到页面
    {"action": "navigate", "url": "http://localhost:5000/training"},

    # 3. 验证页面加载
    {"action": "snapshot", "name": "initial_state"},

    # 4. 测试表单填写
    {
        "action": "fill_form",
        "elements": [
            {"uid": "stock-code", "value": "000001"},
            {"uid": "episodes", "value": "100"}
        ]
    },

    # 5. 测试按钮点击
    {"action": "click", "uid": "start-training"},

    # 6. 验证响应
    {"action": "wait_for", "text": "训练中", "timeout": 5000},

    # 7. 检查控制台错误
    {"action": "check_console", "expect_errors": False},

    # 8. 验证 API 调用
    {"action": "check_network", "expected_endpoint": "/api/training/start"},

    # 9. 最终截图
    {"action": "screenshot", "path": "screenshots/training_test.png"},

    # 10. 清理
    {"action": "stop_backend"},
    {"action": "stop_frontend"}
]
```

---

## 故障排查

### 常见问题

| 问题 | 症状 | 解决方案 |
|-----|------|---------|
| 端口被占用 | 服务启动失败 | `lsof -ti:8000 \| xargs kill -9` |
| 依赖冲突 | ImportError | 重新创建虚拟环境 |
| 数据目录缺失 | FileNotFoundError | `mkdir -p database/stockData` |
| 测试失败 | pytest error | 检查环境配置和依赖 |
| Git未提交 | 大量未追踪文件 | 运行 `git add . && git commit` |

### 会话中断恢复

如果会话意外中断，按以下步骤恢复：

1. **读取进度文件**
   ```bash
   cat .claude/long-running/progress.md
   ```

2. **检查特性状态**
   ```bash
   cat .claude/long-running/feature_list.json
   # 找到 status="in_progress" 的特性
   ```

3. **检查Git状态**
   ```bash
   git status
   git log -1 --stat
   ```

4. **决定下一步**
   - 如果有未提交的更改 → 先完成并提交
   - 如果没有未提交的更改 → 直接继续特性开发

---

## 示例参考

### 示例1：LLM回测功能开发

**阶段1：初始化**

```
用户：实现LLM智能体回测功能，支持实时流式输出

初始化代理：
1. 分析需求 → 3个主要特性
2. 创建 feature_list.json
3. 创建 init.sh
4. 建立 Git 仓库
```

**阶段2：编码会话**

```
Session 001: LLM Agent 基础实现
  - 实现 select_action_streaming()
  - 编写测试
  - Git 提交

Session 002: 回测会话管理
  - 实现状态持久化
  - 编写测试
  - Git 提交

Session 003: 前端界面
  - 实现实时日志显示
  - WebSocket 连接
  - Git 提交
```

### 示例2：特性列表结构

```json
{
  "categories": [
    {
      "name": "核心功能",
      "features": [
        {
          "id": "core-001",
          "title": "LLM Agent 基础实现",
          "priority": "critical",
          "status": "pending",
          "dependencies": [],
          "estimated_sessions": 2,
          "acceptance_criteria": [
            "能够接收市场状态输入",
            "能够输出交易动作 (-1.0 到 1.0)",
            "包含推理过程输出",
            "通过单元测试"
          ],
          "verification_steps": [
            "运行 tests/llm/test_llm_agent.py",
            "验证输出格式符合JSON schema",
            "检查推理过程日志"
          ],
          "files_to_modify": [
            "backend/agents/llm_agent.py",
            "backend/agents/llm/client.py"
          ]
        }
      ]
    }
  ]
}
```

---

## 附录

### A. 模板文件位置

- `feature_list.template.json` - 特性列表模板
- `progress.template.md` - 进度日志模板
- `session_template.md` - 会话记录模板
- `init.sh` - 初始化脚本

### B. 参考资料

- [Anthropic: Effective Harnesses for Long-Running Agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)
- [项目 CLAUDE.md](../../CLAUDE.md)
- [Agent Teams 工作流](../../CLAUDE.md#agent-teams-workflow)

### C. 测试相关文档

- [CHROME_MCP_TESTING.md](./CHROME_MCP_TESTING.md) - Chrome MCP 测试完整指南
- [前端代码检查](#前端测试) - npm run lint 使用说明
- [端到端测试](#端到端测试-chrome-mcp) - Chrome MCP 测试流程

### D. 版本历史

- **v1.1** (2025-02-12): 添加前端 lint 和 Chrome MCP 测试支持
- **v1.0** (2025-02-12): 初始版本

---

**文档维护**: 本文档应随项目演进持续更新
**问题反馈**: 在 `docs/debug/` 中记录遇到的问题和解决方案
