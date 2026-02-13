# Auto Agent Loop Skill - Work Plan

## TL;DR

> **Quick Summary**: 将 `.claude\long-running` 目录和 `scripts/auto_dev_loop.py` 打包成可复用的 skill，新增数据库集成、AgentTeams 集成和 Web 监控面板功能。

> **Deliverables**:
> - `auto-agent-loop/` skill 目录（可直接复制到任意项目使用）
> - MySQL 数据库表结构（agent_loop 库）
> - Flask Web 监控面板（独立服务，SSE 实时推送）
> - AgentTeams 能力集成到 prompt 中

> **Estimated Effort**: Large
> **Parallel Execution**: YES - 3 waves
> **Critical Path**: 数据库设计 → 核心脚本 → Web 面板 → AgentTeams 集成

---

## Context

### Original Request
用户希望将 `.claude\long-running` 和 `scripts/auto_dev_loop.py` 打包成一个 skill，让用户在任何项目中都能启动 agent 循环工作。新增功能：
1. 数据库集成 - 检查并创建任务相关的库表，生成 UML 可视化
2. AgentTeams 集成 - 将多 Agent 模式能力写入 prompt
3. Web 监控面板 - 使用 SSE 实时显示任务状态和输出

### User Confirmed Decisions
- **数据库名称**: `agent_loop`
- **存储策略**: 数据库优先 + 文件备份
- **Web 面板部署**: 独立 Flask 服务
- **认证**: 无需认证
- **测试数据库**: mysql -uroot -h gpu-new.myslab.site -P3306 -pLzdhomeDb1122!（已验证可用）

### Metis Review Findings

**Identified Gaps (addressed)**:
1. ~~UML 范围不明确~~ → 锁定为 ER 图，使用 Mermaid 语法渲染
2. ~~Web 面板功能蔓延~~ → 锁定为只读任务列表 + SSE 事件，无控制按钮
3. ~~Skill 安装方式~~ → 锁定为手动复制文件 + 编辑配置文件
4. ~~AgentTeams 触发机制~~ → 锁定为 Claude 根据任务复杂度自行判断

---

## Work Objectives

### Core Objective
创建一个可复用的 `auto-agent-loop` skill，包含：
1. 数据库持久化的任务管理
2. 实时 Web 监控面板（SSE）
3. AgentTeams 多 Agent 模式集成

### Concrete Deliverables
- `SKILL.md` - Skill 定义文件
- `scripts/run_agent_loop.py` - 主循环脚本（重构自 auto_dev_loop.py）
- `scripts/db_manager.py` - 数据库管理器
- `scripts/web_panel.py` - Flask Web 监控面板
- `scripts/init_db.py` - 数据库初始化脚本
- `config.yaml.example` - 配置文件模板
- `assets/dashboard.html` - 监控面板前端
- `references/schema.md` - 数据库 Schema 文档

### Definition of Done
- [ ] 技能可通过复制文件方式安装到任意项目
- [ ] 数据库连接可配置，支持 MySQL
- [ ] Web 面板可独立启动，显示任务列表
- [ ] SSE 可实时推送任务状态变化
- [ ] prompt 中包含 AgentTeams 使用指导
- [ ] 现有 JSON 文件存储兼容（文件备份模式）

### Must Have
- MySQL 数据库支持（agent_loop 库）
- 配置文件（config.yaml）
- Flask Web 面板（独立服务）
- SSE 实时推送
- 文件归档备份

### Must NOT Have (Guardrails)
- ❌ 用户认证系统
- ❌ 任务调度/排队系统
- ❌ npm/pip 包发布
- ❌ 分析图表/指标
- ❌ 复杂前端框架
- ❌ PostgreSQL/SQLite 支持

---

## Verification Strategy

### Test Decision
- **Infrastructure exists**: NO (new skill)
- **Automated tests**: YES (tests-after)
- **Framework**: pytest

### Test Infrastructure Setup Task
- [ ] 0. Setup Test Infrastructure
  - Install: `pip install pytest flask pymysql pyyaml`
  - Verify: `pytest --version` → shows version
  - Verify: `flask --version` → shows version

### Agent-Executed QA Scenarios

**Scenario: 数据库连接验证**
  Tool: Bash
  Preconditions: MySQL 服务可访问
  Steps:
    1. python -c "import pymysql; conn = pymysql.connect(host='gpu-new.myslab.site', port=3306, user='root', password='LzdhomeDb1122!'); print('OK')"
    2. Assert: 输出包含 "OK"
  Expected Result: 数据库连接成功
  Evidence: 命令输出

**Scenario: Web 面板启动验证**
  Tool: Bash + curl
  Preconditions: Flask 服务未占用端口 5000
  Steps:
    1. cd skills/auto-agent-loop && python scripts/web_panel.py &
    2. sleep 3
    3. curl -s http://localhost:5000/api/tasks
    4. Assert: 返回 JSON 格式
    5. kill %1
  Expected Result: Web 面板正常启动，API 可访问
  Evidence: curl 输出 JSON

**Scenario: SSE 事件验证**
  Tool: Bash + curl
  Preconditions: Web 面板运行中
  Steps:
    1. timeout 3 curl -N -s http://localhost:5000/events
    2. Assert: 输出包含 "data:" 或 "retry:"
  Expected Result: SSE 格式正确
  Evidence: SSE 输出

**Scenario: Skill 文件完整性验证**
  Tool: Bash
  Preconditions: 无
  Steps:
    1. ls -la auto-agent-loop/
    2. Assert: 包含 SKILL.md, scripts/, assets/
    3. ls -la auto-agent-loop/scripts/
    4. Assert: 包含 run_agent_loop.py, db_manager.py, web_panel.py
  Expected Result: 文件结构完整
  Evidence: ls 输出

---

## Execution Strategy

### Parallel Execution Waves

```
Wave 1 (Start Immediately):
├── Task 1: 创建 skill 目录结构和 SKILL.md
├── Task 2: 创建 config.yaml 配置文件模板
└── Task 3: 创建数据库管理器 db_manager.py

Wave 2 (After Wave 1):
├── Task 4: 创建 init_db.py 数据库初始化脚本
├── Task 5: 创建 run_agent_loop.py 主循环脚本
└── Task 6: 创建 web_panel.py Flask 监控面板

Wave 3 (After Wave 2):
├── Task 7: 创建 dashboard.html 前端页面
├── Task 8: 创建数据库 Schema 文档
└── Task 9: 集成测试验证
```

### Dependency Matrix

| Task | Depends On | Blocks | Can Parallelize With |
|------|------------|--------|---------------------|
| 1 | None | 2, 3 | - |
| 2 | 1 | 4, 5 | 3 |
| 3 | 1 | 4, 5 | 2 |
| 4 | 2, 3 | 6, 7 | 5 |
| 5 | 2, 3 | 6, 7 | 4 |
| 6 | 4, 5 | 9 | 7 |
| 7 | 4, 5 | 9 | 6 |
| 8 | 6, 7 | None | 9 |
| 9 | 6, 7, 8 | None | - |

### Agent Dispatch Summary

| Wave | Tasks | Recommended Agents |
|------|-------|-------------------|
| 1 | 1, 2, 3 | task(category="quick", ...) - 文件创建和简单脚本 |
| 2 | 4, 5, 6 | task(category="unspecified-high", ...) - 核心逻辑实现 |
| 3 | 7, 8, 9 | task(category="visual-engineering", ...), task(category="quick", ...) |

---

## TODOs

### Wave 1: 基础结构

- [ ] 1. 创建 skill 目录结构和 SKILL.md

  **What to do**:
  - 创建 `auto-agent-loop/` 目录
  - 创建 `SKILL.md` 包含：
    - Skill 名称和描述
    - 使用方法
    - 配置说明
    - AgentTeams 集成指导
  - 创建 `scripts/` 目录
  - 创建 `assets/` 目录
  - 创建 `references/` 目录

  **Must NOT do**:
  - 不要创建 npm/pip 包结构
  - 不要添加认证相关代码

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: 主要是目录和文件结构创建
  - **Skills**: []
  - **Skills Evaluated but Omitted**:
    - N/A

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Wave 1 (sequential within wave)
  - **Blocks**: Tasks 2, 3
  - **Blocked By**: None

  **References**:
  - 参考现有的 `AgentTeams/SKILL.md` 结构
  - 参考现有的 `.claude/long-running/README.md` 内容

  **Acceptance Criteria**:
  - [ ] 目录 auto-agent-loop/ 创建成功
  - [ ] SKILL.md 包含完整使用说明
  - [ ] scripts/ 目录存在
  - [ ] assets/ 目录存在
  - [ ] references/ 目录存在

- [ ] 2. 创建 config.yaml 配置文件模板

  **What to do**:
  - 创建 `config.yaml.example` 包含：
    ```yaml
    database:
      host: "gpu-new.myslab.site"
      port: 3306
      user: "root"
      password: "LzdhomeDb1122!"
      name: "agent_loop"
    
    web:
      host: "0.0.0.0"
      port: 5000
    
    claude:
      node_path: "node"
      cli_path: "~/.npm-global/lib/node_modules/@anthropic-ai/claude-code/cli.js"
    
    storage:
      mode: "db_first"  # db_first, file_only
      backup_dir: ".claude/long-running/session_history"
    ```

  **Must NOT do**:
  - 不要硬编码敏感信息到代码中
  - 不要创建读取环境变量的逻辑（用户手动配置）

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: 配置文件模板创建

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Task 1, 3)
  - **Blocks**: Task 4
  - **Blocked By**: Task 1

  **Acceptance Criteria**:
  - [ ] config.yaml.example 包含所有必需字段
  - [ ] 字段注释清晰

- [ ] 3. 创建数据库管理器 db_manager.py

  **What to do**:
  - 创建 `scripts/db_manager.py` 包含：
    - `DBManager` 类
    - `connect()` - 数据库连接
    - `init_database()` - 初始化数据库和表
    - `check_tables()` - 检查表是否存在
    - `save_task()` - 保存任务
    - `get_task()` - 获取任务
    - `list_tasks()` - 列出任务
    - `update_task_status()` - 更新任务状态
    - `save_session()` - 保存会话
    - `get_session_output()` - 获取会话输出

  **数据库表结构**:
  ```sql
  CREATE TABLE IF NOT EXISTS tasks (
      id INT AUTO_INCREMENT PRIMARY KEY,
      task_id VARCHAR(64) NOT NULL,
      category VARCHAR(64),
      title VARCHAR(255) NOT NULL,
      description TEXT,
      priority ENUM('critical', 'high', 'medium', 'low') DEFAULT 'medium',
      status ENUM('pending', 'in_progress', 'completed', 'failed', 'cancelled') DEFAULT 'pending',
      dependencies JSON,
      estimated_sessions INT DEFAULT 1,
      acceptance_criteria JSON,
      verification_steps JSON,
      files_to_modify JSON,
      created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
      updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
      INDEX idx_task_id (task_id),
      INDEX idx_status (status)
  );
  
  CREATE TABLE IF NOT EXISTS sessions (
      id INT AUTO_INCREMENT PRIMARY KEY,
      session_id VARCHAR(64) NOT NULL,
      task_id VARCHAR(64),
      start_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
      end_time TIMESTAMP NULL,
      duration_seconds INT,
      exit_code INT,
      output_length INT,
      status ENUM('running', 'completed', 'failed', 'cancelled') DEFAULT 'running',
      notes TEXT,
      INDEX idx_session_id (session_id),
      INDEX idx_task_id (task_id)
  );
  
  CREATE TABLE IF NOT EXISTS task_outputs (
      id INT AUTO_INCREMENT PRIMARY KEY,
      session_id VARCHAR(64),
      output_text LONGTEXT,
      archived_path VARCHAR(500),
      created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
      INDEX idx_session_id (session_id)
  );
  
  CREATE TABLE IF NOT EXISTS projects (
      id INT AUTO_INCREMENT PRIMARY KEY,
      project_name VARCHAR(255) NOT NULL,
      description TEXT,
      created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
      updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
  );
  ```

  **Must NOT do**:
  - 不要添加 SQLite/PostgreSQL 支持
  - 不要添加复杂的 ORM

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: 数据库操作逻辑需要仔细实现

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Task 1, 2)
  - **Blocks**: Tasks 4, 5
  - **Blocked By**: Task 1

  **References**:
  - `scripts/auto_dev_loop.py` - 现有的任务处理逻辑

  **Acceptance Criteria**:
  - [ ] DBManager 类完整实现
  - [ ] init_database() 可创建表
  - [ ] check_tables() 可检查表是否存在
  - [ ] 基本的 CRUD 操作可用

### Wave 2: 核心功能

- [ ] 4. 创建 init_db.py 数据库初始化脚本

  **What to do**:
  - 创建 `scripts/init_db.py` 包含：
    - 从 config.yaml 读取配置
    - 创建数据库（如果不存在）
    - 创建表结构
    - 显示初始化结果

  **Must NOT do**:
  - 不要自动创建数据库（需要用户确认权限）

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: 初始化脚本逻辑简单

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Wave 2
  - **Blocks**: Tasks 6, 7
  - **Blocked By**: Tasks 2, 3

  **References**:
  - `scripts/db_manager.py` - 使用 DBManager

  **Acceptance Criteria**:
  - [ ] 可创建 agent_loop 数据库
  - [ ] 可创建所有表
  - [ ] 显示初始化结果

- [ ] 5. 创建 run_agent_loop.py 主循环脚本

  **What to do**:
  - 创建 `scripts/run_agent_loop.py` 重构自现有的 `scripts/auto_dev_loop.py`：
    - 支持从数据库读取任务
    - 支持配置文件
    - 保留文件备份功能
    - AgentTeams 能力集成到 prompt 中

  **Prompt 集成 AgentTeams**:
  在 build_prompt() 中添加：
  ```
  ## AgentTeams 多 Agent 模式
  
  对于复杂任务（涉及多个子系统、多个技术栈），你可以考虑使用 AgentTeams 模式：
  
  - 使用 "Create an agent team to [任务]" 启动多 Agent
  - 角色包括：PM、Frontend Engineer、Backend Engineer、QA Engineer、Algorithm Engineer
  - 详细说明参考 AgentTeams skill
  
  判断标准：
  - 任务涉及前端+后端 → 考虑多 Agent
  - 任务需要测试+实现 → 考虑多 Agent
  - 任务复杂需要架构设计 → 考虑多 Agent
  ```

  **Must NOT do**:
  - 不要删除现有的 JSON 文件兼容
  - 不要移除文件归档功能

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: 核心逻辑重构

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Wave 2
  - **Blocks**: Tasks 6, 7
  - **Blocked By**: Tasks 2, 3

  **References**:
  - `scripts/auto_dev_loop.py` - 原始脚本
  - `AgentTeams/SKILL.md` - AgentTeams 集成参考

  **Acceptance Criteria**:
  - [ ] 从数据库读取任务列表
  - [ ] 执行任务并更新状态
  - [ ] 包含 AgentTeams 集成
  - [ ] 保留文件归档功能

- [ ] 6. 创建 web_panel.py Flask 监控面板

  **What to do**:
  - 创建 `scripts/web_panel.py` 包含：
    - Flask 应用
    - `/api/tasks` - 获取任务列表
    - `/api/tasks/<id>` - 获取任务详情
    - `/api/sessions` - 获取会话列表
    - `/events` - SSE 实时事件流
    - `/` - 静态页面

  **SSE 事件格式**:
  ```
  data: {"type":"task_status","task_id":"xxx","status":"running","timestamp":"xxx"}
  data: {"type":"task_completed","task_id":"xxx","duration":123,"timestamp":"xxx"}
  data: {"type":"task_error","task_id":"xxx","error":"xxx","timestamp":"xxx"}
  data: {"type":"heartbeat","timestamp":"xxx"}
  ```

  **Must NOT do**:
  - 不要添加认证
  - 不要添加任务控制按钮
  - 不要添加图表/分析

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Flask 应用需要完整实现

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Wave 2
  - **Blocks**: Task 9
  - **Blocked By**: Tasks 4, 5

  **References**:
  - Flask 官方文档
  - SSE 实现参考

  **Acceptance Criteria**:
  - [ ] Flask 应用可启动
  - [ ] /api/tasks 返回 JSON
  - [ ] /events 推送 SSE
  - [ ] 静态页面可访问

### Wave 3: 前端和文档

- [ ] 7. 创建 dashboard.html 前端页面

  **What to do**:
  - 创建 `assets/dashboard.html`：
    - 任务列表显示
    - 实时状态更新（SSE）
    - 简洁的 CSS 样式

  **功能**:
  - 显示所有任务及其状态
  - 实时更新（通过 SSE）
  - 状态颜色标识：
    - pending: 灰色
    - in_progress: 蓝色
    - completed: 绿色
    - failed: 红色
    - cancelled: 橙色

  **Must NOT do**:
  - 不要添加任何控制按钮
  - 不要添加设置页面
  - 不要添加复杂框架（React/Vue）

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: 前端页面设计

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Wave 3
  - **Blocks**: Task 9
  - **Blocked By**: Task 6

  **References**:
  - `scripts/web_panel.py` - 后端 API

  **Acceptance Criteria**:
  - [ ] 任务列表正确显示
  - [ ] SSE 实时更新
  - [ ] 状态颜色正确

- [ ] 8. 创建数据库 Schema 文档

  **What to do**:
  - 创建 `references/schema.md`：
    - 表结构说明
    - 字段说明
    - ER 图（Mermaid 语法）

  **Mermaid ER 图**:
  ```mermaid
  erDiagram
      projects ||--o{ tasks : contains
      tasks ||--o{ sessions : executes
      sessions ||--o{ task_outputs : produces
  
      projects {
          int id PK
          string project_name
          text description
          timestamp created_at
          timestamp updated_at
      }
  
      tasks {
          int id PK
          string task_id UK
          string category
          string title
          text description
          enum priority
          enum status
          json dependencies
          int estimated_sessions
          json acceptance_criteria
          json verification_steps
          json files_to_modify
          timestamp created_at
          timestamp updated_at
      }
  
      sessions {
          int id PK
          string session_id UK
          string task_id FK
          timestamp start_time
          timestamp end_time
          int duration_seconds
          int exit_code
          int output_length
          enum status
          text notes
      }
  
      task_outputs {
          int id PK
          string session_id FK
          longtext output_text
          string archived_path
          timestamp created_at
      }
  ```

  **Must NOT do**:
  - 不要添加使用指南（SKILL.md 中已有）

  **Recommended Agent Profile**:
  - **Category**: `writing`
    - Reason: 文档编写

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 3 (with Task 7)
  - **Blocks**: None
  - **Blocked By**: Task 6

  **Acceptance Criteria**:
  - [ ] Schema 文档完整
  - [ ] ER 图使用 Mermaid 语法
  - [ ] 字段说明清晰

- [ ] 9. 集成测试验证

  **What to do**:
  - 验证数据库连接
  - 验证 Web 面板启动
  - 验证 SSE 事件
  - 验证任务执行流程

  **Must NOT do**:
  - 不要修改已完成的代码

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: 测试验证

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Wave 3
  - **Blocks**: None
  - **Blocked By**: Tasks 6, 7, 8

  **Acceptance Criteria**:
  - [ ] 数据库连接成功
  - [ ] Web 面板可启动
  - [ ] SSE 正常推送
  - [ ] 任务可执行

---

## Commit Strategy

| After Task | Message | Files | Verification |
|------------|---------|-------|--------------|
| 1 | `feat(skill): 创建 skill 目录结构和 SKILL.md` | SKILL.md, 目录结构 | ls 验证 |
| 2 | `feat(config): 添加配置文件模板` | config.yaml.example | 文件存在 |
| 3 | `feat(db): 实现数据库管理器` | db_manager.py | import 测试 |
| 4 | `feat(db): 添加数据库初始化脚本` | init_db.py | 执行测试 |
| 5 | `feat(loop): 重构主循环脚本支持数据库` | run_agent_loop.py | 执行测试 |
| 6 | `feat(web): 实现 Flask 监控面板` | web_panel.py | 启动测试 |
| 7 | `feat(ui): 创建监控面板前端` | dashboard.html | 浏览器测试 |
| 8 | `docs: 添加数据库 Schema 文档` | schema.md | 文件存在 |
| 9 | `test: 集成测试验证` | - | 全部通过 |

---

## Success Criteria

### Verification Commands
```bash
# 1. 验证数据库连接
python -c "import pymysql; conn = pymysql.connect(host='gpu-new.myslab.site', port=3306, user='root', password='LzdhomeDb1122!'); print('DB OK')"

# 2. 验证初始化脚本
cd auto-agent-loop && python scripts/init_db.py

# 3. 验证 Web 面板
cd auto-agent-loop && python scripts/web_panel.py &
sleep 3
curl -s http://localhost:5000/api/tasks

# 4. 验证 SSE
timeout 3 curl -N -s http://localhost:5000/events

# 5. 验证 skill 完整性
ls -la auto-agent-loop/
ls -la auto-agent-loop/scripts/
```

### Final Checklist
- [ ] 所有 Must Have 满足
- [ ] 所有 Must NOT Have 排除
- [ ] 测试全部通过
- [ ] Skill 可复制到新项目使用
