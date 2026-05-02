"""
数据库优先的 Backtest 状态持久化管理模块

支持 MySQL 数据库存储，保留 JSON 文件作为一次性导入源

默认行为：
- 仅使用数据库存储
- 不写入 JSON 文件（除非 ENABLE_JSON_STATE_FALLBACK=true）
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any

from backtest.state_manager import BacktestStateInfo

logger = logging.getLogger(__name__)

# 环境变量控制是否启用 JSON 回退（默认启用）
ENABLE_JSON_FALLBACK = os.getenv("ENABLE_JSON_STATE_FALLBACK", "true").lower() in ("true", "1", "yes")

# 延迟导入数据库模块
try:
    from backend.core.db_pool import get_db_pool
    DATABASE_AVAILABLE = True
except ImportError:
    try:
        from core.db_pool import get_db_pool
        DATABASE_AVAILABLE = True
    except ImportError:
        DATABASE_AVAILABLE = False
        if not ENABLE_JSON_FALLBACK:
            logger.warning("Database pool not available and JSON fallback disabled via ENABLE_JSON_STATE_FALLBACK")
        else:
            logger.warning("Database pool not available, falling back to JSON storage")


class DatabaseBacktestStateManager:
    """数据库优先的 Backtest 状态管理器

    默认行为：
    - 仅使用数据库存储
    - 不写入 JSON 文件（除非 ENABLE_JSON_STATE_FALLBACK=true）

    回退模式（ENABLE_JSON_STATE_FALLBACK=true）：
    - 数据库不可用时回退到 JSON 存储
    - 可以从 JSON 读取旧数据（用于迁移）
    """

    def __init__(self, fallback_to_json: Optional[bool] = None):
        """
        初始化状态管理器

        Args:
            fallback_to_json: 当数据库不可用时是否回退到 JSON 存储
                             None 时使用环境变量 ENABLE_JSON_STATE_FALLBACK 控制
        """
        # 优先使用参数，否则使用环境变量
        self.fallback_to_json = (
            fallback_to_json if fallback_to_json is not None
            else ENABLE_JSON_FALLBACK
        )
        self._json_state_manager = None

        # 检查数据库可用性
        self._db_available = DATABASE_AVAILABLE
        if self._db_available:
            try:
                # 测试数据库连接
                pool = get_db_pool()
                result = pool.health_check()
                if result.get("healthy"):
                    logger.info("DatabaseBacktestStateManager initialized with database storage (JSON fallback=%s)" % self.fallback_to_json)
                else:
                    logger.warning(f"Database health check failed: {result.get('error')}")
                    self._db_available = False
            except Exception as e:
                logger.warning(f"Database not available: {e}, JSON fallback={self.fallback_to_json}")
                self._db_available = False

        if not self._db_available and not self.fallback_to_json:
            raise RuntimeError(
                "Database not available and JSON fallback disabled. "
                "Set ENABLE_JSON_STATE_FALLBACK=true to enable fallback."
            )

        # 初始化 JSON 回退管理器
        if self.fallback_to_json:
            from backtest.state_manager import get_state_manager
            self._json_state_manager = get_state_manager()

    # ========== 主要操作方法 ==========

    def save_state(self, session_id: str, state_data: Dict[str, Any], agent_type: str = "ppo") -> bool:
        """
        保存会话状态（优先数据库，失败时回退到 JSON）

        Args:
            session_id: 会话 ID
            state_data: 要保存的状态字典
            agent_type: Agent类型 (ppo/llm)

        Returns:
            bool: 保存是否成功
        """
        if self._db_available:
            try:
                return self._save_to_database(session_id, state_data, agent_type)
            except Exception as e:
                logger.error(f"Failed to save state to database: {e}")
                if self.fallback_to_json:
                    logger.info("Falling back to JSON storage")
                    return self._save_to_json(session_id, state_data, agent_type)
                return False
        elif self.fallback_to_json:
            return self._save_to_json(session_id, state_data, agent_type)
        else:
            logger.error("No storage backend available")
            return False

    def load_state(self, session_id: str) -> Optional[BacktestStateInfo]:
        """
        加载会话状态（优先数据库，失败时回退到 JSON）

        Args:
            session_id: 会话 ID

        Returns:
            Optional[BacktestStateInfo]: 加载的状态对象，不存在则返回 None
        """
        if self._db_available:
            try:
                state = self._load_from_database(session_id)
                if state:
                    return state
                # 数据库中没有，尝试从 JSON 加载
                if self.fallback_to_json:
                    return self._load_from_json(session_id)
            except Exception as e:
                logger.error(f"Failed to load state from database: {e}")
                if self.fallback_to_json:
                    logger.info("Falling back to JSON storage")
                    return self._load_from_json(session_id)
                return None
        elif self.fallback_to_json:
            return self._load_from_json(session_id)
        else:
            logger.error("No storage backend available")
            return None

    def delete_state(self, session_id: str) -> bool:
        """
        删除会话状态（从数据库和 JSON 文件同时删除）

        Args:
            session_id: 会话 ID

        Returns:
            bool: 删除是否成功
        """
        success = True

        # 从数据库删除
        if self._db_available:
            try:
                self._delete_from_database(session_id)
            except Exception as e:
                logger.error(f"Failed to delete state from database: {e}")
                success = False

        # 从 JSON 文件删除
        if self.fallback_to_json:
            try:
                self._delete_from_json(session_id)
            except Exception as e:
                logger.error(f"Failed to delete state from JSON: {e}")
                success = False

        return success

    def list_all_states(self) -> List[BacktestStateInfo]:
        """
        列出所有会话（优先数据库，失败时回退到 JSON）

        Returns:
            List[BacktestStateInfo]: 所有会话列表
        """
        if self._db_available:
            try:
                return self._list_from_database()
            except Exception as e:
                logger.error(f"Failed to list states from database: {e}")
                if self.fallback_to_json:
                    logger.info("Falling back to JSON storage")
                    return self._list_from_json()
                return []
        elif self.fallback_to_json:
            return self._list_from_json()
        else:
            logger.error("No storage backend available")
            return []

    def list_running_states(self) -> List[BacktestStateInfo]:
        """
        列出所有运行中的会话

        Returns:
            List[BacktestStateInfo]: 运行中的会话列表
        """
        all_states = self.list_all_states()
        return [s for s in all_states if s.status == "running"]

    def load_raw_state(self, session_id: str) -> Optional[dict]:
        """
        加载原始状态数据（包括 streaming_chunks）

        Args:
            session_id: 会话 ID

        Returns:
            Optional[dict]: 原始状态字典
        """
        if self._db_available:
            try:
                state = self._load_raw_from_database(session_id)
                if state:
                    return state
                if self.fallback_to_json:
                    return self._load_raw_from_json(session_id)
            except Exception as e:
                logger.error(f"Failed to load raw state from database: {e}")
                if self.fallback_to_json:
                    return self._load_raw_from_json(session_id)
                return None
        elif self.fallback_to_json:
            return self._load_raw_from_json(session_id)
        return None

    # ========== 数据库操作 ==========

    def _save_to_database(self, session_id: str, state_data: Dict[str, Any], agent_type: str) -> bool:
        """保存状态到数据库"""
        pool = get_db_pool()

        # 提取配置
        config = state_data.get('config', {})
        stock_code = config.get('stock_code', '')

        # 准备数据
        db_data = {
            "session_id": session_id,
            "agent_type": agent_type,
            "config_json": json.dumps(config, ensure_ascii=False),
            "stock_code": stock_code,
            "status": state_data.get('status', 'pending'),
            "pid": state_data.get('pid'),
            "current_step": state_data.get('current_step', 0),
            "total_steps": state_data.get('total_steps', 0),
            "progress_percent": state_data.get('progress_percent', 0.0),
            "current_date": state_data.get('current_date'),
            "error_message": state_data.get('error_message'),
            "elapsed_time": state_data.get('elapsed_time', 0),
            "step_time_ms": state_data.get('step_time_ms', 0),
            "avg_step_time_ms": state_data.get('avg_step_time_ms', 0),
        }

        # 处理时间字段
        start_time = state_data.get('start_time')
        if start_time:
            if isinstance(start_time, str):
                db_data["start_time"] = start_time
            else:
                db_data["start_time"] = datetime.fromtimestamp(start_time).isoformat()

        # JSON字段
        if 'result' in state_data:
            db_data["results_json"] = json.dumps(state_data['result'], ensure_ascii=False)
        if 'metrics' in state_data:
            db_data["metrics_json"] = json.dumps(state_data['metrics'], ensure_ascii=False)
        if 'streaming_chunks' in state_data:
            db_data["streaming_chunks_json"] = json.dumps(state_data['streaming_chunks'], ensure_ascii=False)
        if 'logs' in state_data:
            db_data["logs_json"] = json.dumps(state_data['logs'], ensure_ascii=False)
        if 'latest_step_data' in state_data:
            db_data["latest_step_data_json"] = json.dumps(state_data['latest_step_data'], ensure_ascii=False)

        # LLM 特定字段
        if agent_type == "llm":
            llm_config = config.get('llm_config', {})
            if isinstance(llm_config, dict):
                db_data["system_prompt"] = llm_config.get('system_prompt')

        # 使用 INSERT ... ON DUPLICATE KEY UPDATE
        query = """
            INSERT INTO backtest_sessions (
                session_id, agent_type, config_json, stock_code, status, pid,
                current_step, total_steps, progress_percent, current_date,
                elapsed_time, step_time_ms, avg_step_time_ms,
                system_prompt, streaming_chunks_json, logs_json,
                results_json, metrics_json, latest_step_data_json,
                error_message, start_time, last_saved
            ) VALUES (
                %(session_id)s, %(agent_type)s, %(config_json)s, %(stock_code)s, %(status)s, %(pid)s,
                %(current_step)s, %(total_steps)s, %(progress_percent)s, %(current_date)s,
                %(elapsed_time)s, %(step_time_ms)s, %(avg_step_time_ms)s,
                %(system_prompt)s, %(streaming_chunks_json)s, %(logs_json)s,
                %(results_json)s, %(metrics_json)s, %(latest_step_data_json)s,
                %(error_message)s, %(start_time)s, NOW()
            )
            ON DUPLICATE KEY UPDATE
                status = VALUES(status),
                pid = VALUES(pid),
                current_step = VALUES(current_step),
                total_steps = VALUES(total_steps),
                progress_percent = VALUES(progress_percent),
                current_date = VALUES(current_date),
                elapsed_time = VALUES(elapsed_time),
                step_time_ms = VALUES(step_time_ms),
                avg_step_time_ms = VALUES(avg_step_time_ms),
                streaming_chunks_json = VALUES(streaming_chunks_json),
                logs_json = VALUES(logs_json),
                results_json = VALUES(results_json),
                metrics_json = VALUES(metrics_json),
                latest_step_data_json = VALUES(latest_step_data_json),
                error_message = VALUES(error_message),
                end_time = IF(status IN ('completed', 'failed', 'stopped', 'cancelled'), COALESCE(end_time, NOW()), end_time),
                last_saved = NOW(),
                updated_at = NOW()
        """

        pool.execute_update(query, db_data)
        return True

    def _load_from_database(self, session_id: str) -> Optional[BacktestStateInfo]:
        """从数据库加载状态"""
        pool = get_db_pool()

        query = "SELECT * FROM backtest_sessions WHERE session_id = %s"
        results = pool.execute_query(query, (session_id,))

        if not results:
            return None

        row = results[0]
        return self._row_to_state_info(row)

    def _load_raw_from_database(self, session_id: str) -> Optional[dict]:
        """从数据库加载原始状态"""
        pool = get_db_pool()

        query = "SELECT * FROM backtest_sessions WHERE session_id = %s"
        results = pool.execute_query(query, (session_id,))

        if not results:
            return None

        row = results[0]
        return self._row_to_dict(row)

    def _delete_from_database(self, session_id: str):
        """从数据库删除状态"""
        pool = get_db_pool()
        query = "DELETE FROM backtest_sessions WHERE session_id = %s"
        pool.execute_update(query, (session_id,))

    def _list_from_database(self) -> List[BacktestStateInfo]:
        """从数据库列出所有会话"""
        pool = get_db_pool()

        query = "SELECT * FROM backtest_sessions ORDER BY start_time DESC"
        results = pool.execute_query(query)

        states = []
        for row in results:
            try:
                state = self._row_to_state_info(row)
                states.append(state)
            except Exception as e:
                logger.error(f"Failed to parse session {row.get('session_id')}: {e}")

        return states

    def _row_to_state_info(self, row: dict) -> BacktestStateInfo:
        """将数据库行转换为 BacktestStateInfo 对象"""
        state_dict = self._row_to_dict(row)
        return BacktestStateInfo.from_dict(state_dict)

    def _row_to_dict(self, row: dict) -> dict:
        """将数据库行转换为状态字典"""
        # 解析 JSON 字段
        config = json.loads(row["config_json"]) if row.get("config_json") else {}
        result = json.loads(row["results_json"]) if row.get("results_json") else None
        metrics = json.loads(row["metrics_json"]) if row.get("metrics_json") else None
        streaming_chunks = json.loads(row["streaming_chunks_json"]) if row.get("streaming_chunks_json") else []
        logs = json.loads(row["logs_json"]) if row.get("logs_json") else []
        latest_step_data = json.loads(row["latest_step_data_json"]) if row.get("latest_step_data_json") else None

        # 处理时间字段
        start_time = row.get("start_time")
        if start_time:
            if isinstance(start_time, datetime):
                start_time_str = start_time.isoformat()
            else:
                start_time_str = str(start_time)
        else:
            start_time_str = ""

        return {
            "session_id": row["session_id"],
            "status": row["status"],
            "config": config,
            "current_step": row.get("current_step", 0),
            "total_steps": row.get("total_steps", 0),
            "progress_percent": row.get("progress_percent", 0.0),
            "current_date": row.get("current_date", ""),
            "agent_type": row.get("agent_type", "ppo"),
            "start_time": start_time_str,
            "elapsed_time": row.get("elapsed_time", 0),
            "step_time_ms": row.get("step_time_ms", 0),
            "avg_step_time_ms": row.get("avg_step_time_ms", 0),
            "system_prompt": row.get("system_prompt"),
            "streaming_chunks": streaming_chunks,
            "logs": logs,
            "result": result,
            "metrics": metrics,
            "latest_step_data": latest_step_data,
            "error_message": row.get("error_message"),
            "stop_requested": bool(row.get("stop_requested", False)),
            "last_saved": row.get("last_saved", "").isoformat() if isinstance(row.get("last_saved"), datetime) else str(row.get("last_saved", "")),
            "created_at": row.get("created_at", "").isoformat() if isinstance(row.get("created_at"), datetime) else str(row.get("created_at", "")),
            "updated_at": row.get("updated_at", "").isoformat() if isinstance(row.get("updated_at"), datetime) else str(row.get("updated_at", "")),
        }

    # ========== JSON 操作（回退） ==========

    def _save_to_json(self, session_id: str, state_data: Dict[str, Any], agent_type: str) -> bool:
        """保存状态到 JSON 文件（回退）"""
        if self._json_state_manager:
            try:
                return self._json_state_manager.save_state(
                    session_id=session_id,
                    status=state_data.get('status', 'pending'),
                    config=state_data.get('config', {}),
                    current_step=state_data.get('current_step', 0),
                    total_steps=state_data.get('total_steps', 0),
                    progress_percent=state_data.get('progress_percent', 0.0),
                    current_date=state_data.get('current_date', ''),
                    agent_type=agent_type,
                    start_time=state_data.get('start_time', 0),
                    elapsed_time=state_data.get('elapsed_time', 0),
                    step_time_ms=state_data.get('step_time_ms', 0),
                    avg_step_time_ms=state_data.get('avg_step_time_ms', 0),
                    latest_step_data=state_data.get('latest_step_data'),
                    result=state_data.get('result'),
                    error=state_data.get('error_message'),
                    streaming_chunks=state_data.get('streaming_chunks'),
                    logs=state_data.get('logs'),
                )
            except Exception as e:
                logger.error(f"Error saving state {session_id} to JSON: {e}")
                return False
        return False

    def _load_from_json(self, session_id: str) -> Optional[BacktestStateInfo]:
        """从 JSON 文件加载状态（回退）"""
        if self._json_state_manager:
            try:
                return self._json_state_manager.load_state(session_id)
            except Exception as e:
                logger.error(f"Error loading state {session_id} from JSON: {e}")
                return None
        return None

    def _load_raw_from_json(self, session_id: str) -> Optional[dict]:
        """从 JSON 文件加载原始状态（回退）"""
        if self._json_state_manager:
            try:
                return self._json_state_manager.load_raw_state(session_id)
            except Exception as e:
                logger.error(f"Error loading raw state {session_id} from JSON: {e}")
                return None
        return None

    def _delete_from_json(self, session_id: str):
        """从 JSON 文件删除状态（回退）"""
        if self._json_state_manager:
            try:
                self._json_state_manager.delete_state(session_id)
            except Exception as e:
                logger.error(f"Error deleting state {session_id} from JSON: {e}")

    def _list_from_json(self) -> List[BacktestStateInfo]:
        """从 JSON 文件列出所有会话（回退）"""
        if self._json_state_manager:
            try:
                return self._json_state_manager.list_all_states()
            except Exception as e:
                logger.error(f"Error listing states from JSON: {e}")
                return []
        return []


# 全局单例
_db_state_manager: Optional[DatabaseBacktestStateManager] = None


def get_db_backtest_state_manager() -> DatabaseBacktestStateManager:
    """获取数据库状态管理器单例"""
    global _db_state_manager
    if _db_state_manager is None:
        _db_state_manager = DatabaseBacktestStateManager()
    return _db_state_manager
