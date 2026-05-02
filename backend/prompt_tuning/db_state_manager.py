"""
数据库优先的 Prompt Tuning 状态持久化管理模块

支持 MySQL 数据库存储，保留 JSON 文件作为一次性导入源
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, List

from .models import TuningSession

logger = logging.getLogger(__name__)

# 环境变量控制是否启用 JSON 回退（默认启用）
ENABLE_JSON_FALLBACK = os.getenv("ENABLE_JSON_STATE_FALLBACK", "true").lower() in ("true", "1", "yes")

# 延迟导入数据库模块
try:
    from backend.core.db_pool import get_db_pool
    DATABASE_AVAILABLE = True
except ImportError:
    DATABASE_AVAILABLE = False
    if not ENABLE_JSON_FALLBACK:
        logger.warning("Database pool not available and JSON fallback disabled via ENABLE_JSON_STATE_FALLBACK")
    else:
        logger.warning("Database pool not available, falling back to JSON storage")


class DatabaseTuningStateManager:
    """数据库优先的 Prompt Tuning 状态管理器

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
        self._json_state_dir = self._get_tuning_state_dir()

        # 检查数据库可用性
        self._db_available = DATABASE_AVAILABLE
        if self._db_available:
            try:
                # 测试数据库连接
                pool = get_db_pool()
                pool.health_check()
                logger.info("DatabaseTuningStateManager initialized with database storage (JSON fallback=%s)" % self.fallback_to_json)
            except Exception as e:
                logger.warning(f"Database not available: {e}, JSON fallback={self.fallback_to_json}")
                self._db_available = False

        if not self._db_available and not self.fallback_to_json:
            raise RuntimeError(
                "Database not available and JSON fallback disabled. "
                "Set ENABLE_JSON_STATE_FALLBACK=true to enable fallback."
            )

    def _get_tuning_state_dir(self) -> Path:
        """获取 tuning state 目录路径"""
        import os
        state_dir = (
            Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            / "tuning_state"
        )
        state_dir.mkdir(parents=True, exist_ok=True)
        return state_dir

    def save_session(self, session: TuningSession) -> bool:
        """
        保存会话状态（优先数据库，失败时回退到 JSON）

        Args:
            session: 要保存的会话对象

        Returns:
            bool: 保存是否成功
        """
        if self._db_available:
            try:
                return self._save_to_database(session)
            except Exception as e:
                logger.error(f"Failed to save session to database: {e}")
                if self.fallback_to_json:
                    logger.info("Falling back to JSON storage")
                    return self._save_to_json(session)
                return False
        elif self.fallback_to_json:
            return self._save_to_json(session)
        else:
            logger.error("No storage backend available")
            return False

    async def async_save_session(self, session: TuningSession) -> bool:
        """Save session state asynchronously (non-blocking).

        Args:
            session: 要保存的会话对象

        Returns:
            bool: 保存是否成功
        """
        import asyncio

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.save_session, session)

    def load_session(self, session_id: str) -> Optional[TuningSession]:
        """
        加载会话状态（优先数据库，失败时回退到 JSON）

        Args:
            session_id: 会话 ID

        Returns:
            Optional[TuningSession]: 加载的会话对象，不存在则返回 None
        """
        if self._db_available:
            try:
                session = self._load_from_database(session_id)
                if session:
                    return session
                # 数据库中没有，尝试从 JSON 加载
                if self.fallback_to_json:
                    return self._load_from_json(session_id)
            except Exception as e:
                logger.error(f"Failed to load session from database: {e}")
                if self.fallback_to_json:
                    logger.info("Falling back to JSON storage")
                    return self._load_from_json(session_id)
                return None
        elif self.fallback_to_json:
            return self._load_from_json(session_id)
        else:
            logger.error("No storage backend available")
            return None

    def delete_session(self, session_id: str) -> bool:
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
                logger.error(f"Failed to delete session from database: {e}")
                success = False

        # 从 JSON 文件删除
        if self.fallback_to_json:
            try:
                self._delete_from_json(session_id)
            except Exception as e:
                logger.error(f"Failed to delete session from JSON: {e}")
                success = False

        return success

    def list_sessions(self) -> List[TuningSession]:
        """
        列出所有会话（优先数据库，失败时回退到 JSON）

        Returns:
            List[TuningSession]: 所有会话列表，按 created_at 降序排列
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

    def import_from_json(self, session_id: Optional[str] = None) -> int:
        """
        从 JSON 文件导入历史会话到数据库

        Args:
            session_id: 指定要导入的会话 ID，为 None 时导入所有

        Returns:
            int: 成功导入的会话数量
        """
        if not self._db_available:
            logger.warning("Database not available, cannot import from JSON")
            return 0

        imported_count = 0

        try:
            # 获取要导入的会话列表
            if session_id:
                json_sessions = []
                session = self._load_from_json(session_id)
                if session:
                    json_sessions.append(session)
            else:
                json_sessions = self._list_from_json()

            # 导入到数据库
            for session in json_sessions:
                try:
                    # 检查数据库中是否已存在
                    existing = self._load_from_database(session.session_id)
                    if existing:
                        logger.info(f"Session {session.session_id} already exists in database, skipping")
                        continue

                    # 保存到数据库
                    if self._save_to_database(session):
                        imported_count += 1
                        logger.info(f"Imported session {session.session_id} from JSON to database")
                except Exception as e:
                    logger.error(f"Failed to import session {session.session_id}: {e}")

            logger.info(f"Imported {imported_count} sessions from JSON to database")
        except Exception as e:
            logger.error(f"Failed to import from JSON: {e}")

        return imported_count

    # ========== 数据库操作 ==========

    def _save_to_database(self, session: TuningSession) -> bool:
        """保存会话到数据库"""
        pool = get_db_pool()

        # 准备数据
        session_data = {
            "session_id": session.session_id,
            "status": session.status,
            "process_type": session.process_type,
            "pid": session.pid,
            "config_json": json.dumps(session.config, ensure_ascii=False),
            "initial_prompt": session.initial_prompt,
            "current_round": session.current_round,
            "best_round": session.best_round,
            "best_score": session.best_score if session.best_score != float("-inf") else None,
            "best_prompt": session.best_prompt,
            "rounds_json": json.dumps([r.to_dict() for r in session.rounds], ensure_ascii=False),
            "progress_detail": session.progress_detail,
            "overall_progress_percent": session.overall_progress_percent,
            "error_message": session.error_message,
            "cancel_requested": session.cancel_requested,
            "created_at": session.created_at if session.created_at else datetime.now().isoformat(),
            "updated_at": session.updated_at if session.updated_at else datetime.now().isoformat(),
            "last_heartbeat": session.last_heartbeat if session.last_heartbeat else None,
        }

        # 使用 INSERT ... ON DUPLICATE KEY UPDATE
        query = """
            INSERT INTO prompt_tuning_sessions (
                session_id, status, process_type, pid, config_json, initial_prompt,
                current_round, best_round, best_score, best_prompt, rounds_json,
                progress_detail, overall_progress_percent, error_message, cancel_requested,
                created_at, updated_at, last_heartbeat
            ) VALUES (
                %(session_id)s, %(status)s, %(process_type)s, %(pid)s, %(config_json)s, %(initial_prompt)s,
                %(current_round)s, %(best_round)s, %(best_score)s, %(best_prompt)s, %(rounds_json)s,
                %(progress_detail)s, %(overall_progress_percent)s, %(error_message)s, %(cancel_requested)s,
                %(created_at)s, %(updated_at)s, %(last_heartbeat)s
            )
            ON DUPLICATE KEY UPDATE
                status = VALUES(status),
                process_type = VALUES(process_type),
                pid = VALUES(pid),
                config_json = VALUES(config_json),
                initial_prompt = VALUES(initial_prompt),
                current_round = VALUES(current_round),
                best_round = VALUES(best_round),
                best_score = VALUES(best_score),
                best_prompt = VALUES(best_prompt),
                rounds_json = VALUES(rounds_json),
                progress_detail = VALUES(progress_detail),
                overall_progress_percent = VALUES(overall_progress_percent),
                error_message = VALUES(error_message),
                cancel_requested = VALUES(cancel_requested),
                updated_at = VALUES(updated_at),
                last_heartbeat = VALUES(last_heartbeat)
        """

        pool.execute_update(query, session_data)
        return True

    def _load_from_database(self, session_id: str) -> Optional[TuningSession]:
        """从数据库加载会话"""
        pool = get_db_pool()

        query = "SELECT * FROM prompt_tuning_sessions WHERE session_id = %s"
        results = pool.execute_query(query, (session_id,))

        if not results:
            return None

        row = results[0]
        return self._row_to_session(row)

    def _delete_from_database(self, session_id: str):
        """从数据库删除会话"""
        pool = get_db_pool()
        query = "DELETE FROM prompt_tuning_sessions WHERE session_id = %s"
        pool.execute_update(query, (session_id,))

    def _list_from_database(self) -> List[TuningSession]:
        """从数据库列出所有会话"""
        pool = get_db_pool()

        query = "SELECT * FROM prompt_tuning_sessions ORDER BY created_at DESC"
        results = pool.execute_query(query)

        sessions = []
        for row in results:
            try:
                session = self._row_to_session(row)
                sessions.append(session)
            except Exception as e:
                logger.error(f"Failed to parse session {row.get('session_id')}: {e}")

        return sessions

    def _row_to_session(self, row: dict) -> TuningSession:
        """将数据库行转换为 TuningSession 对象"""
        # 解析 JSON 字段
        config = json.loads(row["config_json"]) if row.get("config_json") else {}
        rounds_data = json.loads(row["rounds_json"]) if row.get("rounds_json") else []

        return TuningSession(
            session_id=row["session_id"],
            status=row["status"],
            config=config,
            rounds=[TuningRound.from_dict(r) for r in rounds_data],
            current_round=row.get("current_round", 0),
            best_round=row.get("best_round", -1),
            best_score=row.get("best_score") if row.get("best_score") is not None else float("-inf"),
            best_prompt=row.get("best_prompt", ""),
            initial_prompt=row.get("initial_prompt", ""),
            progress_detail=row.get("progress_detail", ""),
            overall_progress_percent=row.get("overall_progress_percent", 0.0),
            error_message=row.get("error_message", ""),
            created_at=row.get("created_at", "").isoformat() if isinstance(row.get("created_at"), datetime) else row.get("created_at", ""),
            updated_at=row.get("updated_at", "").isoformat() if isinstance(row.get("updated_at"), datetime) else row.get("updated_at", ""),
            last_heartbeat=row.get("last_heartbeat", "").isoformat() if isinstance(row.get("last_heartbeat"), datetime) else row.get("last_heartbeat", ""),
            process_type=row.get("process_type", "subprocess"),
            pid=row.get("pid"),
            cancel_requested=bool(row.get("cancel_requested", False)),
        )

    # ========== JSON 操作（回退和导入） ==========

    def _save_to_json(self, session: TuningSession) -> bool:
        """保存会话到 JSON 文件"""
        try:
            file_path = self._json_state_dir / f"{session.session_id}.json"
            self._atomic_write_json(file_path, session.to_dict(view="compact"))
            return True
        except Exception as e:
            logger.error(f"Error saving session {session.session_id} to JSON: {e}")
            return False

    def _load_from_json(self, session_id: str) -> Optional[TuningSession]:
        """从 JSON 文件加载会话"""
        try:
            # 首先尝试加载主 session 文件
            file_path = self._json_state_dir / f"{session_id}.json"
            if not file_path.exists():
                # 回退：尝试加载 launch 启动配置文件
                file_path = self._json_state_dir / f"{session_id}_launch.json"
                if not file_path.exists():
                    return None
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return TuningSession.from_dict(data)
        except Exception as e:
            logger.error(f"Error loading session {session_id} from JSON: {e}")
            return None

    def _delete_from_json(self, session_id: str):
        """从 JSON 文件删除会话"""
        # 删除主 session 文件
        file_path = self._json_state_dir / f"{session_id}.json"
        if file_path.exists():
            file_path.unlink()

        # 同时删除启动配置文件（如果存在）
        launch_file_path = self._json_state_dir / f"{session_id}_launch.json"
        if launch_file_path.exists():
            launch_file_path.unlink()

    def _list_from_json(self) -> List[TuningSession]:
        """从 JSON 文件列出所有会话"""
        sessions = []
        try:
            for f in self._json_state_dir.glob("*.json"):
                # 跳过 *_launch.json 启动配置文件，这些是临时文件
                if f.name.endswith("_launch.json"):
                    continue
                # 跳过临时/测试文件
                if f.name.startswith("__") or f.name.startswith("."):
                    continue
                try:
                    with open(f, "r", encoding="utf-8") as fh:
                        data = json.load(fh)
                    session = TuningSession.from_dict(data)
                    if not session.session_id or session.session_id.startswith("__"):
                        continue
                    sessions.append(session)
                except Exception as e:
                    logger.error(f"Error loading {f.name} from JSON: {e}")
        except Exception as e:
            logger.error(f"Error listing sessions from JSON: {e}")

        # 按 created_at 降序排列
        sessions.sort(key=lambda s: s.created_at, reverse=True)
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


# 导入 TuningRound 用于 _row_to_session
from .models import TuningRound

# 全局单例
_db_state_manager: Optional[DatabaseTuningStateManager] = None


def get_db_tuning_state_manager() -> DatabaseTuningStateManager:
    """获取数据库状态管理器单例"""
    global _db_state_manager
    if _db_state_manager is None:
        _db_state_manager = DatabaseTuningStateManager()
    return _db_state_manager
