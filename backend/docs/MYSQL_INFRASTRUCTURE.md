# MySQL 持久化基础设施

## 概述

本模块为 RL Finance Trading System 提供 MySQL 数据库持久化支持，包括：

- **数据库连接管理**：通过环境变量配置，使用连接池提高性能
- **Schema 迁移**：自动创建和管理数据库表结构
- **健康检查 API**：实时监控数据库连接状态

## 快速开始

### 1. 安装依赖

```bash
cd backend
pip install -r requirements.txt
```

这将安装：
- `pymysql>=1.1.0` - MySQL Python 客户端
- `dbutils>=3.0.0` - 数据库连接池管理

### 2. 配置环境变量

创建 `.env` 文件或直接设置环境变量：

```bash
# MySQL 连接配置
export MYSQL_HOST=localhost
export MYSQL_PORT=3306
export MYSQL_USER=root
export MYSQL_PASSWORD=your_password
export MYSQL_DATABASE=rl_finance

# 可选：连接池配置
export MYSQL_POOL_SIZE=5
export MYSQL_CONNECT_TIMEOUT=10
```

### 3. 验证数据库连接

```bash
# 使用 MySQL 客户端验证连接
mysql -uroot -h localhost -P3306 -p -e "SELECT 1;"
```

### 4. 运行 Schema 迁移

```bash
cd backend
python migrations/migrate_schema.py
```

### 5. 启动 API 服务器

```bash
cd backend
uvicorn api.main:app --reload --port 8000
```

### 6. 测试健康检查 API

```bash
# 完整健康检查
curl http://localhost:8000/api/health/db

# 简单 ping 检查
curl http://localhost:8000/api/health/db/ping
```

## 数据库 Schema

### training_sessions 表

会话主表，存储训练/回测会话的元数据和状态：

| 字段 | 类型 | 说明 |
|------|------|------|
| session_id | VARCHAR(64) | 会话唯一标识（主键） |
| session_type | ENUM | 会话类型（training/backtest/prompt_tuning/portfolio） |
| agent_type | ENUM | Agent 类型（ppo/llm/unknown） |
| stock_code | VARCHAR(20) | 股票代码 |
| config_json | JSON | 完整配置 JSON |
| status | ENUM | 会话状态（running/completed/failed/stopped） |
| current_episode | INT | 当前 Episode |
| current_step | INT | 当前 Step |
| best_reward | DOUBLE | 最佳奖励 |
| final_reward | DOUBLE | 最终奖励 |
| metrics_json | JSON | 性能指标 JSON |
| start_time | DATETIME | 开始时间 |
| end_time | DATETIME | 结束时间 |
| updated_at | DATETIME | 更新时间（自动） |
| error_message | TEXT | 错误信息 |
| checkpoint_path | VARCHAR(512) | 检查点路径 |

### session_events 表

事件表，记录会话执行过程中的详细事件：

| 字段 | 类型 | 说明 |
|------|------|------|
| event_id | BIGINT | 事件 ID（主键，自增） |
| session_id | VARCHAR(64) | 关联的会话 ID（外键） |
| event_type | VARCHAR(50) | 事件类型 |
| event_data | JSON | 事件数据 |
| event_time | DATETIME | 事件时间 |
| episode | INT | Episode 编号 |
| step | INT | Step 编号 |
| metadata_json | JSON | 元数据 |

### schema_version 表

Schema 版本管理表：

| 字段 | 类型 | 说明 |
|------|------|------|
| version_id | INT | 版本 ID（主键，自增） |
| version | VARCHAR(20) | 版本号（唯一） |
| applied_at | DATETIME | 应用时间 |
| description | TEXT | 版本描述 |

## API 端点

### GET /api/health/db

完整健康检查，返回详细状态信息。

**响应示例：**

```json
{
  "healthy": true,
  "database": {
    "healthy": true,
    "host": "localhost",
    "port": 3306,
    "database": "rl_finance",
    "message": "Database connection successful"
  },
  "message": "Database health check completed"
}
```

### GET /api/health/db/ping

简单 ping 检查，返回 200 或 503 状态码。

**成功响应：**

```json
{
  "status": "ok"
}
```

## 测试

### 单元测试

```bash
cd backend
pytest tests/backend/test_mysql_infrastructure.py -v
```

### 集成测试

需要真实 MySQL 环境，设置环境变量后：

```bash
cd backend
pytest tests/backend/test_mysql_infrastructure.py -v -m integration
```

## 模块说明

### core/db_config.py

MySQL 配置管理模块，负责：

- 从环境变量加载配置
- 生成连接 URL 和参数
- 配置验证

```python
from backend.core.db_config import MySQLConfig

# 从环境变量加载
config = MySQLConfig.from_env()

# 或手动创建
config = MySQLConfig(
    host="localhost",
    port=3306,
    user="root",
    password="secret",
    database="rl_finance"
)

# 获取连接 URL
url = config.get_connection_url()
```

### core/db_pool.py

数据库连接池管理模块，提供：

- 单例模式连接池
- 上下文管理器
- 健康检查
- 查询执行封装

```python
from backend.core.db_pool import get_db_pool, health_check_database

# 获取连接池
pool = get_db_pool()

# 使用游标执行查询
with pool.get_db_cursor() as cursor:
    cursor.execute("SELECT * FROM training_sessions WHERE status = %s", ("running",))
    results = cursor.fetchall()

# 健康检查
health = health_check_database()
```

### migrations/migrate_schema.py

Schema 迁移脚本，负责：

- 创建数据库表
- 管理 Schema 版本
- 验证 Schema 完整性

```python
from backend.migrations.migrate_schema import apply_migrations, verify_schema

# 应用迁移
success = apply_migrations()

# 验证 Schema
is_valid = verify_schema()
```

### api/routes/health.py

健康检查 API 路由：

- `/api/health/db` - 完整健康检查
- `/api/health/db/ping` - 简单 ping 检查

## 环境变量参考

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| MYSQL_HOST | localhost | MySQL 服务器地址 |
| MYSQL_PORT | 3306 | MySQL 端口 |
| MYSQL_USER | root | MySQL 用户名 |
| MYSQL_PASSWORD | (空) | MySQL 密码 |
| MYSQL_DATABASE | rl_finance | 数据库名称 |
| MYSQL_POOL_SIZE | 5 | 连接池大小 |
| MYSQL_CONNECT_TIMEOUT | 10 | 连接超时（秒） |

## 故障排查

### 连接失败

1. 检查 MySQL 服务是否运行：
   ```bash
   # Linux/Mac
   sudo systemctl status mysql
   # 或
   brew services list

   # Windows
   net start MySQL
   ```

2. 检查防火墙设置

3. 验证用户权限：
   ```sql
   GRANT ALL PRIVILEGES ON rl_finance.* TO 'root'@'%';
   FLUSH PRIVILEGES;
   ```

### 导入错误

如果遇到 `ImportError: No module named 'pymysql'`：

```bash
pip install pymysql dbutils
```

### Schema 迁移失败

1. 检查数据库权限
2. 查看错误日志
3. 手动执行 SQL：
   ```bash
   mysql -uroot -p rl_finance < backend/migrations/schema.sql
   ```

## 生产环境建议

1. **连接池大小**：根据并发量调整 `MYSQL_POOL_SIZE`（建议 10-20）
2. **SSL 连接**：在生产环境启用 SSL
3. **监控**：定期调用健康检查 API
4. **备份**：定期备份数据库
5. **索引优化**：根据查询模式调整索引

## 后续工作

- [ ] 实现 Session 数据从 JSON 文件迁移到 MySQL
- [ ] 添加数据库读写分离支持
- [ ] 实现事件流持久化
- [ ] 添加数据归档策略
- [ ] 实现分布式锁（基于数据库）
