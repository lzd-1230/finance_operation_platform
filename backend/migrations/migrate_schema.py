"""
数据库 Schema 迁移脚本

创建会话主表和事件表
"""

import logging
import sys
import os
from typing import List

# 添加项目根目录到路径
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from core.db_pool import get_db_pool

logger = logging.getLogger(__name__)


# Schema 版本
SCHEMA_VERSION = "1.3.0"


def get_migration_sql() -> List[str]:
    """获取所有迁移 SQL 语句"""
    return [
        # 1. 创建会话主表 (training_sessions)
        """
        CREATE TABLE IF NOT EXISTS training_sessions (
            session_id VARCHAR(64) PRIMARY KEY COMMENT '会话唯一标识',
            session_type ENUM('training', 'backtest', 'prompt_tuning', 'portfolio') NOT NULL COMMENT '会话类型',
            agent_type ENUM('ppo', 'llm', 'unknown') DEFAULT 'unknown' COMMENT 'Agent类型',

            -- 配置信息
            stock_code VARCHAR(20) COMMENT '股票代码',
            config_json JSON COMMENT '完整配置JSON',

            -- 状态信息
            status ENUM('running', 'completed', 'failed', 'stopped') DEFAULT 'running' COMMENT '会话状态',
            current_episode INT DEFAULT 0 COMMENT '当前Episode',
            current_step INT DEFAULT 0 COMMENT '当前Step',
            total_episodes INT DEFAULT 0 COMMENT '总Episode数',
            total_steps INT DEFAULT 0 COMMENT '总Step数',

            -- 性能指标
            best_reward DOUBLE DEFAULT NULL COMMENT '最佳奖励',
            final_reward DOUBLE DEFAULT NULL COMMENT '最终奖励',
            metrics_json JSON COMMENT '性能指标JSON',

            -- 时间戳
            start_time DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '开始时间',
            end_time DATETIME DEFAULT NULL COMMENT '结束时间',
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',

            -- 元数据
            error_message TEXT COMMENT '错误信息',
            checkpoint_path VARCHAR(512) COMMENT '检查点路径',

            INDEX idx_session_type (session_type),
            INDEX idx_agent_type (agent_type),
            INDEX idx_status (status),
            INDEX idx_stock_code (stock_code),
            INDEX idx_start_time (start_time),
            INDEX idx_updated_at (updated_at)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='训练/回测会话主表';
        """,

        # 2. 创建会话事件表 (session_events)
        """
        CREATE TABLE IF NOT EXISTS session_events (
            event_id BIGINT AUTO_INCREMENT PRIMARY KEY COMMENT '事件ID',
            session_id VARCHAR(64) NOT NULL COMMENT '关联的会话ID',

            -- 事件信息
            event_type VARCHAR(50) NOT NULL COMMENT '事件类型',
            event_data JSON COMMENT '事件数据',

            -- 时间信息
            event_time DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '事件时间',
            episode INT DEFAULT NULL COMMENT 'Episode编号',
            step INT DEFAULT NULL COMMENT 'Step编号',

            -- 元数据
            metadata_json JSON COMMENT '元数据',

            INDEX idx_session_id (session_id),
            INDEX idx_event_type (event_type),
            INDEX idx_event_time (event_time),
            INDEX idx_episode_step (episode, step),

            FOREIGN KEY (session_id) REFERENCES training_sessions(session_id)
                ON DELETE CASCADE ON UPDATE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='会话事件记录表';
        """,

        # 3. 创建 Schema 版本表
        """
        CREATE TABLE IF NOT EXISTS schema_version (
            version_id INT AUTO_INCREMENT PRIMARY KEY,
            version VARCHAR(20) NOT NULL COMMENT '版本号',
            applied_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '应用时间',
            description TEXT COMMENT '版本描述',

            UNIQUE KEY uk_version (version)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='Schema版本管理表';
        """,

        # 4. 创建 Prompt Tuning 会话表 (prompt_tuning_sessions)
        """
        CREATE TABLE IF NOT EXISTS prompt_tuning_sessions (
            session_id VARCHAR(64) PRIMARY KEY COMMENT '会话唯一标识',

            -- 状态信息
            status ENUM('pending', 'running', 'completed', 'failed', 'stopped', 'cancelled') DEFAULT 'pending' COMMENT '会话状态',
            process_type ENUM('subprocess', 'task') DEFAULT 'subprocess' COMMENT '进程类型',
            pid INT DEFAULT NULL COMMENT '进程ID',

            -- 配置信息
            config_json JSON NOT NULL COMMENT '完整配置JSON',
            initial_prompt TEXT COMMENT '初始Prompt',

            -- Round 信息
            current_round INT DEFAULT 0 COMMENT '当前Round',
            best_round INT DEFAULT -1 COMMENT '最佳Round',
            best_score DOUBLE DEFAULT NULL COMMENT '最佳分数',
            best_prompt TEXT COMMENT '最佳Prompt',
            rounds_json JSON COMMENT '所有Round数据',

            -- 进度信息
            progress_detail TEXT COMMENT '进度详情',
            overall_progress_percent DOUBLE DEFAULT 0.0 COMMENT '总体进度百分比',

            -- 错误处理
            error_message TEXT COMMENT '错误信息',
            cancel_requested BOOLEAN DEFAULT FALSE COMMENT '是否请求取消',

            -- 时间戳
            created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
            last_heartbeat DATETIME DEFAULT NULL COMMENT '最后心跳时间',

            INDEX idx_status (status),
            INDEX idx_created_at (created_at),
            INDEX idx_updated_at (updated_at),
            INDEX idx_last_heartbeat (last_heartbeat)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='Prompt调优会话表';
        """,

        # 5. 创建 Portfolio 会话表 (portfolio_sessions)
        """
        CREATE TABLE IF NOT EXISTS portfolio_sessions (
            session_id VARCHAR(64) PRIMARY KEY COMMENT '会话唯一标识',

            -- 状态信息
            status ENUM('pending', 'running', 'completed', 'failed', 'stopped', 'cancelled') DEFAULT 'pending' COMMENT '会话状态',
            pid INT DEFAULT NULL COMMENT '进程ID',

            -- 配置信息
            config_json JSON NOT NULL COMMENT '完整配置JSON',

            -- 训练进度
            episode INT DEFAULT 0 COMMENT '当前Episode',
            total_episodes INT DEFAULT 0 COMMENT '总Episode数',

            -- 训练指标
            current_reward DOUBLE DEFAULT 0 COMMENT '当前奖励',
            best_reward DOUBLE DEFAULT 0 COMMENT '最佳奖励',
            curriculum_phase ENUM('A', 'B') DEFAULT 'A' COMMENT '课程阶段',

            -- 组合状态
            portfolio_value DOUBLE DEFAULT 0 COMMENT '组合价值',
            portfolio_return DOUBLE DEFAULT 0 COMMENT '组合收益率',
            cash_ratio DOUBLE DEFAULT 0 COMMENT '现金比例',

            -- 历史记录
            episode_history_json JSON COMMENT 'Episode历史',
            metrics_history_json JSON COMMENT '指标历史',

            -- 元数据
            error_message TEXT COMMENT '错误信息',
            model_path VARCHAR(512) COMMENT '模型路径',

            -- 时间戳
            start_time DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '开始时间',
            end_time DATETIME DEFAULT NULL COMMENT '结束时间',
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',

            INDEX idx_status (status),
            INDEX idx_start_time (start_time),
            INDEX idx_updated_at (updated_at),
            INDEX idx_curriculum_phase (curriculum_phase)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='Portfolio训练会话表';
        """,

        # 6. 创建 Backtest 会话表 (backtest_sessions)
        """
        CREATE TABLE IF NOT EXISTS backtest_sessions (
            session_id VARCHAR(64) PRIMARY KEY COMMENT '会话唯一标识',
            agent_type ENUM('ppo', 'llm') DEFAULT 'ppo' COMMENT 'Agent类型',

            -- 配置信息
            config_json JSON NOT NULL COMMENT '完整配置JSON',
            stock_code VARCHAR(20) COMMENT '股票代码',
            start_date DATE COMMENT '回测开始日期',
            end_date DATE COMMENT '回测结束日期',

            -- 状态信息
            status ENUM('pending', 'running', 'completed', 'failed', 'stopped', 'cancelled') DEFAULT 'pending' COMMENT '会话状态',
            pid INT DEFAULT NULL COMMENT '进程ID',

            -- 进度信息
            current_step INT DEFAULT 0 COMMENT '当前Step',
            total_steps INT DEFAULT 0 COMMENT '总Step数',
            progress_percent DOUBLE DEFAULT 0.0 COMMENT '进度百分比',
            current_date DATE COMMENT '当前回测日期',

            -- 回测指标
            metrics_json JSON COMMENT '回测指标JSON',
            results_json JSON COMMENT '回测结果JSON',

            -- LLM特定字段
            system_prompt TEXT COMMENT 'LLM系统Prompt',
            streaming_chunks_json JSON COMMENT '流式推理数据',
            logs_json JSON COMMENT '调试日志',

            -- 检查点（用于恢复）
            account_state_json JSON COMMENT '账户状态快照',
            data_checkpoint_json JSON COMMENT '数据检查点',
            stop_requested BOOLEAN DEFAULT FALSE COMMENT '是否请求停止',

            -- 元数据
            error_message TEXT COMMENT '错误信息',
            latest_step_data_json JSON COMMENT '最新一步数据',

            -- 时间戳
            start_time DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '开始时间',
            end_time DATETIME DEFAULT NULL COMMENT '结束时间',
            elapsed_time DOUBLE DEFAULT 0 COMMENT '耗时（秒）',
            step_time_ms DOUBLE DEFAULT 0 COMMENT '当前步耗时（毫秒）',
            avg_step_time_ms DOUBLE DEFAULT 0 COMMENT '平均步耗时（毫秒）',
            created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
            last_saved DATETIME DEFAULT NULL COMMENT '最后保存时间',

            INDEX idx_agent_type (agent_type),
            INDEX idx_status (status),
            INDEX idx_stock_code (stock_code),
            INDEX idx_start_time (start_time),
            INDEX idx_updated_at (updated_at)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='回测会话表';
        """,

        # 7. 创建 Validation 会话表 (validation_sessions)
        """
        CREATE TABLE IF NOT EXISTS validation_sessions (
            session_id VARCHAR(64) PRIMARY KEY COMMENT '会话唯一标识',

            -- 配置信息
            config_json JSON NOT NULL COMMENT '完整配置JSON',
            model_path VARCHAR(512) COMMENT '模型路径',
            stock_code VARCHAR(20) COMMENT '股票代码',

            -- 状态信息
            status ENUM('pending', 'running', 'completed', 'failed', 'stopped', 'cancelled') DEFAULT 'pending' COMMENT '会话状态',
            pid INT DEFAULT NULL COMMENT '进程ID',

            -- 进度信息
            current_step INT DEFAULT 0 COMMENT '当前Step',
            total_steps INT DEFAULT 0 COMMENT '总Step数',
            progress_percent DOUBLE DEFAULT 0.0 COMMENT '进度百分比',

            -- 验证结果
            metrics_json JSON COMMENT '验证指标JSON',
            results_json JSON COMMENT '验证结果JSON',

            -- 元数据
            error_message TEXT COMMENT '错误信息',
            stop_requested BOOLEAN DEFAULT FALSE COMMENT '是否请求停止',

            -- 时间戳
            start_time DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '开始时间',
            end_time DATETIME DEFAULT NULL COMMENT '结束时间',
            created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',

            INDEX idx_status (status),
            INDEX idx_stock_code (stock_code),
            INDEX idx_start_time (start_time),
            INDEX idx_updated_at (updated_at)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='验证会话表';
        """,
    ]


def check_schema_version() -> str:
    """检查当前 Schema 版本"""
    try:
        pool = get_db_pool()
        result = pool.execute_query(
            "SELECT version FROM schema_version ORDER BY applied_at DESC LIMIT 1"
        )
        if result:
            return result[0]["version"]
        return "0.0.0"
    except Exception as e:
        logger.warning(f"Failed to check schema version: {e}")
        return "0.0.0"


def apply_migrations():
    """应用所有迁移"""
    logger.info(f"Applying schema migrations, target version: {SCHEMA_VERSION}")

    try:
        # 检查当前版本
        current_version = check_schema_version()
        logger.info(f"Current schema version: {current_version}")

        if current_version == SCHEMA_VERSION:
            logger.info("Schema already up-to-date, skipping migrations")
            return True

        # 获取迁移 SQL
        migrations = get_migration_sql()
        pool = get_db_pool()

        # 执行每个迁移
        for idx, sql in enumerate(migrations, 1):
            logger.info(f"Applying migration {idx}/{len(migrations)}...")
            try:
                pool.execute_update(sql)
                logger.info(f"Migration {idx} applied successfully")
            except Exception as e:
                logger.error(f"Failed to apply migration {idx}: {e}")
                raise

        # 记录版本
        pool.execute_update(
            "INSERT INTO schema_version (version, description) VALUES (%s, %s)",
            (SCHEMA_VERSION, "Added backtest_sessions and validation_sessions tables for state persistence")
        )

        logger.info(f"Schema migrations completed successfully, version: {SCHEMA_VERSION}")
        return True

    except Exception as e:
        logger.error(f"Failed to apply schema migrations: {e}")
        return False


def verify_schema():
    """验证 Schema 是否正确"""
    try:
        pool = get_db_pool()

        # 检查必需的表
        required_tables = [
            "training_sessions", "session_events", "schema_version",
            "prompt_tuning_sessions", "portfolio_sessions",
            "backtest_sessions", "validation_sessions"
        ]
        result = pool.execute_query("SHOW TABLES")
        existing_tables = [list(row.values())[0] for row in result]

        missing_tables = [t for t in required_tables if t not in existing_tables]
        if missing_tables:
            logger.error(f"Missing required tables: {missing_tables}")
            return False

        # 检查版本
        current_version = check_schema_version()
        if current_version != SCHEMA_VERSION:
            logger.warning(
                f"Schema version mismatch: current={current_version}, expected={SCHEMA_VERSION}"
            )
            return False

        logger.info("Schema verification passed")
        return True

    except Exception as e:
        logger.error(f"Schema verification failed: {e}")
        return False


if __name__ == "__main__":
    # 直接运行此脚本以应用迁移
    import sys
    import os

    # 添加 backend 目录到路径
    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    print("=" * 60)
    print("MySQL Schema Migration Script")
    print("=" * 60)

    # 应用迁移
    success = apply_migrations()

    if success:
        print("\n✅ Migrations applied successfully!")
        # 验证
        if verify_schema():
            print("✅ Schema verification passed!")
        else:
            print("⚠️  Schema verification failed!")
    else:
        print("\n❌ Migration failed!")
        sys.exit(1)
