"""
数据库优先的 Training 状态持久化管理模块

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


class DatabaseTrainingStateManager:
    """数据库优先的 Training 状态管理器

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
        self._json_state_dir = self._get_training_state_dir()

        # 检查数据库可用性
        self._db_available = DATABASE_AVAILABLE
        if self._db_available:
            try:
                # 测试数据库连接
                pool = get_db_pool()
                result = pool.health_check()
                if result.get("healthy"):
                    logger.info("DatabaseTrainingStateManager initialized with database storage (JSON fallback=%s)" % self.fallback_to_json)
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

    def _get_training_state_dir(self) -> Path:
        """获取 training state 目录路径"""
        import os
        state_dir = (
            Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            / "training_state"
        )
        state_dir.mkdir(parents=True, exist_ok=True)
        return state_dir

    # ========== 主要操作方法 ==========

    def save_state(self, session_id: str, state: Dict[str, Any]) -> bool:
        """
        保存会话状态（优先数据库，失败时回退到 JSON）

        Args:
            session_id: 会话 ID
            state: 要保存的状态字典

        Returns:
            bool: 保存是否成功
        """
        if self._db_available:
            try:
                return self._save_to_database(session_id, state)
            except Exception as e:
                logger.error(f"Failed to save state to database: {e}")
                if self.fallback_to_json:
                    logger.info("Falling back to JSON storage")
                    return self._save_to_json(session_id, state)
                return False
        elif self.fallback_to_json:
            return self._save_to_json(session_id, state)
        else:
            logger.error("No storage backend available")
            return False

    def load_state(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        加载会话状态（优先数据库，失败时回退到 JSON）

        Args:
            session_id: 会话 ID

        Returns:
            Optional[Dict]: 加载的状态字典，不存在则返回 None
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

    def list_sessions(self) -> List[Dict[str, Any]]:
        """
        列出所有会话（优先数据库，失败时回退到 JSON）

        Returns:
            List[Dict]: 所有会话列表
        """
        if self._db_available:
            try:
                return self._list_from_database()
            except Exception as e:
                logger.error(f"Failed to list sessions from database: {e}")
                if self.fallback_to_json:
                    logger.info("Falling back to JSON storage")
                    return self._list_from_json()
                return []
        elif self.fallback_to_json:
            return self._list_from_json()
        else:
            logger.error("No storage backend available")
            return []

    # ========== 数据库操作 ==========

    def _save_to_database(self, session_id: str, state: Dict[str, Any]) -> bool:
        """保存状态到数据库"""
        pool = get_db_pool()

        # 提取配置
        config = state.get('config', {})
        stock_code = config.get('stock_code', '')

        # 准备数据
        session_data = {
            "session_id": session_id,
            "session_type": "training",
            "agent_type": "ppo",
            "stock_code": stock_code,
            "config_json": json.dumps(config, ensure_ascii=False),
            "status": state.get('status', 'running'),
            "current_episode": state.get('episode', 0),
            "current_step": state.get('step', 0),
            "total_episodes": state.get('total_episodes', 0),
            "total_steps": state.get('total_steps', 0),
            "best_reward": state.get('best_reward'),
            "final_reward": state.get('final_reward'),
            "error_message": state.get('error_message'),
            "checkpoint_path": state.get('checkpoint_path'),
        }

        # 处理 metrics
        metrics = {}
        for key in ['total_reward', 'avg_reward', 'sharpe_ratio', 'max_drawdown', 'win_rate']:
            if key in state:
                metrics[key] = state[key]
        if metrics:
            session_data["metrics_json"] = json.dumps(metrics, ensure_ascii=False)

        # 处理时间字段
        start_time = state.get('start_time')
        if start_time:
            if isinstance(start_time, (int, float)):
                session_data["start_time"] = datetime.fromtimestamp(start_time).isoformat()
            else:
                session_data["start_time"] = str(start_time)

        # 使用 INSERT ... ON DUPLICATE KEY UPDATE
        query = """
            INSERT INTO training_sessions (
                session_id, session_type, agent_type, stock_code, config_json,
                status, current_episode, current_step, total_episodes, total_steps,
                best_reward, final_reward, metrics_json,
                error_message, checkpoint_path, start_time
            ) VALUES (
                %(session_id)s, %(session_type)s, %(agent_type)s, %(stock_code)s, %(config_json)s,
                %(status)s, %(current_episode)s, %(current_step)s, %(total_episodes)s, %(total_steps)s,
                %(best_reward)s, %(final_reward)s, %(metrics_json)s,
                %(error_message)s, %(checkpoint_path)s, %(start_time)s
            )
            ON DUPLICATE KEY UPDATE
                status = VALUES(status),
                current_episode = VALUES(current_episode),
                current_step = VALUES(current_step),
                total_episodes = VALUES(total_episodes),
                total_steps = VALUES(total_steps),
                best_reward = VALUES(best_reward),
                final_reward = VALUES(final_reward),
                metrics_json = VALUES(metrics_json),
                error_message = VALUES(error_message),
                checkpoint_path = VALUES(checkpoint_path),
                end_time = IF(status IN ('completed', 'failed', 'stopped'), COALESCE(end_time, NOW()), end_time),
                updated_at = NOW()
        """

        pool.execute_update(query, session_data)
        return True

    def _load_from_database(self, session_id: str) -> Optional[Dict[str, Any]]:
        """从数据库加载状态"""
        pool = get_db_pool()

        query = "SELECT * FROM training_sessions WHERE session_id = %s AND session_type = 'training'"
        results = pool.execute_query(query, (session_id,))

        if not results:
            return None

        row = results[0]
        return self._row_to_state(row)

    def _delete_from_database(self, session_id: str):
        """从数据库删除状态"""
        pool = get_db_pool()
        query = "DELETE FROM training_sessions WHERE session_id = %s AND session_type = 'training'"
        pool.execute_update(query, (session_id,))

    def _list_from_database(self) -> List[Dict[str, Any]]:
        """从数据库列出所有会话"""
        pool = get_db_pool()

        query = "SELECT * FROM training_sessions WHERE session_type = 'training' ORDER BY start_time DESC"
        results = pool.execute_query(query)

        sessions = []
        for row in results:
            try:
                state = self._row_to_state(row)
                sessions.append(state)
            except Exception as e:
                logger.error(f"Failed to parse session {row.get('session_id')}: {e}")

        return sessions

    def _row_to_state(self, row: dict) -> Dict[str, Any]:
        """将数据库行转换为状态字典"""
        # 解析 JSON 字段
        config = json.loads(row["config_json"]) if row.get("config_json") else {}
        metrics = json.loads(row["metrics_json"]) if row.get("metrics_json") else {}

        # 处理时间字段
        start_time = row.get("start_time")
        if start_time:
            if isinstance(start_time, datetime):
                start_time = start_time.timestamp()
            elif isinstance(start_time, str):
                try:
                    start_time = datetime.fromisoformat(start_time).timestamp()
                except:
                    start_time = None

        state = {
            'session_id': row["session_id"],
            'config': config,
            'status': row["status"],
            'episode': row.get("current_episode", 0),
            'step': row.get("current_step", 0),
            'total_episodes': row.get("total_episodes", 0),
            'total_steps': row.get("total_steps", 0),
            'best_reward': row.get("best_reward"),
            'final_reward': row.get("final_reward"),
            'error_message': row.get("error_message"),
            'checkpoint_path': row.get("checkpoint_path"),
            'start_time': start_time,
        }

        # 添加 metrics
        state.update(metrics)

        return state

    # ========== JSON 操作（回退） ==========

    def _save_to_json(self, session_id: str, state: Dict[str, Any]) -> bool:
        """保存状态到 JSON 文件"""
        try:
            import time
            file_path = self._json_state_dir / f"{session_id}.json"
            state['last_updated'] = time.time()
            self._atomic_write_json(file_path, state)
            return True
        except Exception as e:
            logger.error(f"Error saving state {session_id} to JSON: {e}")
            return False

    def _load_from_json(self, session_id: str) -> Optional[Dict[str, Any]]:
        """从 JSON 文件加载状态"""
        try:
            file_path = self._json_state_dir / f"{session_id}.json"
            if not file_path.exists():
                return None
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data
        except Exception as e:
            logger.error(f"Error loading state {session_id} from JSON: {e}")
            return None

    def _delete_from_json(self, session_id: str):
        """从 JSON 文件删除状态"""
        file_path = self._json_state_dir / f"{session_id}.json"
        if file_path.exists():
            file_path.unlink()

    def _list_from_json(self) -> List[Dict[str, Any]]:
        """从 JSON 文件列出所有会话"""
        sessions = []
        try:
            for f in self._json_state_dir.glob("*.json"):
                try:
                    with open(f, "r", encoding="utf-8") as fh:
                        data = json.load(fh)
                    sessions.append(data)
                except Exception as e:
                    logger.error(f"Error loading {f.name} from JSON: {e}")
        except Exception as e:
            logger.error(f"Error listing sessions from JSON: {e}")

        # 按 start_time 降序排列
        sessions.sort(key=lambda s: s.get('start_time', 0) or 0, reverse=True)
        return sessions

    def _atomic_write_json(self, file_path: Path, data: dict):
        """原子写入 JSON 文件"""
        import os
        import time

        # 清理 inf/nan 值
        def clean_value(value):
            if isinstance(value, float):
                if value != value or value == float("inf") or value == float("-inf"):
                    return None
                return value
            elif isinstance(value, dict):
                return {k: clean_value(v) for k, v in value.items()}
            elif isinstance(value, list):
                return [clean_value(v) for v in value]
            return value

        cleaned_data = clean_value(data)
        temp_file = file_path.with_name(
            f"{file_path.name}.{os.getpid()}.{int(time.time() * 1000)}.tmp"
        )

        try:
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(cleaned_data, f, ensure_ascii=False, indent=2)
            temp_file.replace(file_path)
        finally:
            if temp_file.exists():
                try:
                    temp_file.unlink()
                except Exception:
                    pass


# 全局单例
_db_state_manager: Optional[DatabaseTrainingStateManager] = None


def get_db_training_state_manager() -> DatabaseTrainingStateManager:
    """获取数据库状态管理器单例"""
    global _db_state_manager
    if _db_state_manager is None:
        _db_state_manager = DatabaseTrainingStateManager()
    return _db_state_manager
