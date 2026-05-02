"""
LLM回测数据持久化管理器。

保存：
- Step0 完整 prompt
- 每个 step 的完整真实 prompt
- 每步 action 决策
- 完整回测结果（用于图表渲染）
- 断点恢复检查点

支持前端恢复回测数据和历史回测查看。
"""

import os
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import pandas as pd


def _convert_to_native_types(obj):
    """将 numpy/pandas 类型转换为 Python 原生类型"""
    if isinstance(obj, dict):
        return {k: _convert_to_native_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_to_native_types(item) for item in obj]
    elif isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, pd.Series):
        return obj.tolist()
    elif isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    else:
        return obj


# Default base directory - use absolute path based on this file's location
_DEFAULT_BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'llm_backtest_data')

_session_list_cache: Dict[str, Any] = {
    "signature": None,
    "sessions": []
}


def _invalidate_session_list_cache() -> None:
    """Invalidate cached session summaries."""
    _session_list_cache["signature"] = None
    _session_list_cache["sessions"] = []


def _build_session_signature(base_dir: Path) -> Tuple[Tuple[str, str, int, int], ...]:
    """Build a stable signature for session summary files."""
    if not base_dir.exists():
        return tuple()

    signature: List[Tuple[str, str, int, int]] = []
    for session_dir in base_dir.iterdir():
        if not session_dir.is_dir():
            continue

        result_path = session_dir / "backtest_result.json"
        metadata_path = session_dir / "metadata.json"
        stat_target = result_path if result_path.exists() else metadata_path if metadata_path.exists() else session_dir

        try:
            stat = stat_target.stat()
        except FileNotFoundError:
            continue

        signature.append((session_dir.name, stat_target.name, stat.st_mtime_ns, stat.st_size))

    signature.sort(key=lambda item: item[0])
    return tuple(signature)


class LLMDataSaver:
    """LLM回测数据保存器"""

    def __init__(self, session_id: str, base_dir: str = None, create_dir: bool = True):
        """初始化数据保存器

        Args:
            session_id: 会话ID
            base_dir: 数据保存基础目录，默认使用绝对路径
            create_dir: 是否创建数据目录（历史扫描场景可关闭）
        """
        self.session_id = session_id
        if base_dir is None:
            base_dir = _DEFAULT_BASE_DIR
        self.base_dir = Path(base_dir)
        self.data_dir = self.base_dir / session_id
        if create_dir:
            self.data_dir.mkdir(parents=True, exist_ok=True)

        # Debug模式相关
        self.debug_mode = False
        self.debug_dir = self.data_dir / "debug"

    def is_active(self) -> bool:
        """检查数据目录是否仍然存在。

        用于写入前守卫，若目录已被删除则跳过写入，避免重建已清理的目录。
        """
        return self.data_dir.exists()

    def set_debug_mode(self, enabled: bool) -> None:
        """启用或禁用debug模式

        Args:
            enabled: 是否启用debug模式
        """
        self.debug_mode = enabled
        if enabled:
            self.debug_dir.mkdir(parents=True, exist_ok=True)

    def save_first_prompt(self, prompt: str) -> str:
        """保存Step0完整prompt

        Args:
            prompt: 完整的prompt内容

        Returns:
            保存的文件路径
        """
        file_path = self.data_dir / "first_prompt.txt"
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(prompt)
        return str(file_path)

    def save_step_prompt(self, step_idx: int, prompt: str, max_length: Optional[int] = None) -> str:
        """保存step_idx的真实prompt。

        Args:
            step_idx: 步骤索引
            prompt: prompt内容
            max_length: 可选最大保存长度。默认None表示保存完整prompt，便于审计。

        Returns:
            保存的文件路径
        """
        truncated_prompt = prompt if max_length is None else prompt[:max_length]
        file_path = self.data_dir / f"step_{step_idx}_prompt.txt"
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(truncated_prompt)
        return str(file_path)

    def save_action(
        self,
        step_idx: int,
        action: float,
        action_type: str,
        price: float,
        reasoning: str = None,
        date: Optional[str] = None,
        parse_status: Optional[str] = None,
        parse_note: Optional[str] = None,
    ) -> None:
        """保存action决策（追加到jsonl文件）

        Args:
            step_idx: 步骤索引
            action: 动作值
            action_type: 动作类型 (buy/sell/hold)
            price: 当前价格
            reasoning: 模型推理结果（根据debug模式决定保存策略）
            date: 对应日期（YYYY-MM-DD）
            parse_status: LLM响应解析状态
            parse_note: LLM响应解析说明
        """
        if not self.is_active():
            return
        file_path = self.data_dir / "actions.jsonl"
        record = {
            "step": step_idx,
            "action": round(action, 4),
            "action_type": action_type,
            "price": round(price, 2)
        }

        if date:
            record = {"date": date, **record}

        if parse_status:
            record["parse_status"] = parse_status
        if parse_note:
            record["parse_note"] = parse_note

        # 根据debug模式决定reasoning保存策略
        if reasoning:
            if self.debug_mode:
                # Debug模式：保存完整reasoning
                record["reasoning"] = reasoning
            else:
                # 正常模式：仅保存最后250字符
                record["reasoning"] = reasoning[-250:] if len(reasoning) > 250 else reasoning

        with open(file_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def get_first_prompt(self) -> Optional[str]:
        """获取Step0完整prompt

        Returns:
            prompt内容，如果不存在则返回None
        """
        file_path = self.data_dir / "first_prompt.txt"
        if file_path.exists():
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        return None

    def save_system_prompt(self, system_prompt: str) -> str:
        """保存system_prompt到单独文件

        Args:
            system_prompt: System prompt内容

        Returns:
            保存的文件路径
        """
        file_path = self.data_dir / "system_prompt.txt"
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(system_prompt)
        return str(file_path)

    def get_system_prompt(self) -> Optional[str]:
        """获取system_prompt

        Returns:
            system_prompt内容，如果不存在则返回None
        """
        file_path = self.data_dir / "system_prompt.txt"
        if file_path.exists():
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        return None

    def get_step_prompt(self, step_idx: int) -> Optional[str]:
        """获取指定step的prompt

        Args:
            step_idx: 步骤索引

        Returns:
            prompt内容，如果不存在则返回None
        """
        file_path = self.data_dir / f"step_{step_idx}_prompt.txt"
        if file_path.exists():
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        return None

    def get_all_actions(self) -> List[Dict]:
        """获取所有保存的action记录

        Returns:
            action记录列表
        """
        file_path = self.data_dir / "actions.jsonl"
        if not file_path.exists():
            return []

        actions = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    actions.append(json.loads(line))
        return actions

    def get_actions_since(self, since_step: int = 0) -> List[Dict]:
        """Get actions since a specific step (for recovery after reconnection)

        Args:
            since_step: Only return actions from steps >= this step

        Returns:
            Filtered action records list
        """
        all_actions = self.get_all_actions()
        return [a for a in all_actions if a.get('step', 0) >= since_step]

    @staticmethod
    def _iter_jsonl_reverse(file_path: Path):
        """Iterate JSONL file lines in reverse order."""
        with open(file_path, 'rb') as f:
            f.seek(0, os.SEEK_END)
            pos = f.tell()
            buffer = b''

            while pos > 0:
                read_size = min(8192, pos)
                pos -= read_size
                f.seek(pos)
                chunk = f.read(read_size)
                buffer = chunk + buffer
                lines = buffer.split(b'\n')
                buffer = lines[0]

                for line in reversed(lines[1:]):
                    if line.strip():
                        yield line.decode('utf-8', errors='ignore')

            if buffer.strip():
                yield buffer.decode('utf-8', errors='ignore')

    def get_recent_actions(self, since_step: int = 0, limit: int = 200) -> List[Dict]:
        """Get recent action records with reverse scan optimization.

        Args:
            since_step: Only return actions from steps >= this step
            limit: Maximum number of records to return

        Returns:
            Action records in ascending step order
        """
        file_path = self.data_dir / "actions.jsonl"
        if not file_path.exists() or limit <= 0:
            return []

        records: List[Dict[str, Any]] = []
        try:
            for line in self._iter_jsonl_reverse(file_path):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue

                step = record.get('step', 0)
                if step < since_step:
                    # actions.jsonl is appended by step order, so older lines can stop early.
                    break

                records.append(record)
                if len(records) >= limit:
                    break
        except Exception:
            # Fallback to full scan if reverse reading fails unexpectedly.
            return self.get_actions_since(since_step=since_step)[:limit]

        records.reverse()
        return records

    def get_action_by_step(self, step_idx: int) -> Optional[Dict[str, Any]]:
        """Get action record for a specific step.

        Args:
            step_idx: Step index to retrieve

        Returns:
            Action record dict if found, otherwise None
        """
        file_path = self.data_dir / "actions.jsonl"
        if not file_path.exists():
            return None

        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    # Skip corrupted or partial lines (e.g., concurrent writes)
                    continue
                if record.get('step') == step_idx:
                    return record

        return None

    def get_all_step_indices(self) -> List[int]:
        """获取所有已保存的step索引

        Returns:
            step索引列表
        """
        indices = []
        for file_path in self.data_dir.glob("step_*_prompt.txt"):
            # 解析文件名: step_{idx}_prompt.txt
            filename = file_path.stem  # step_{idx}_prompt
            idx_str = filename.replace("step_", "").replace("_prompt", "")
            try:
                indices.append(int(idx_str))
            except ValueError:
                continue
        return sorted(indices)

    def get_saved_data(
        self,
        since_step: int = 0,
        limit: Optional[int] = None,
        include_first_prompt: bool = True,
        include_step_indices: bool = True
    ) -> Dict:
        """获取所有保存的数据，用于前端恢复

        Returns:
            包含first_prompt、actions、step_indices的字典
        """
        if limit is None:
            actions = self.get_actions_since(since_step=since_step)
        else:
            actions = self.get_recent_actions(since_step=since_step, limit=limit)

        return {
            "session_id": self.session_id,
            "first_prompt": self.get_first_prompt() if include_first_prompt else None,
            "actions": actions,
            "step_indices": self.get_all_step_indices() if include_step_indices else [],
            "data_dir": str(self.data_dir)
        }

    def delete(self) -> bool:
        """删除保存的数据目录

        Returns:
            是否删除成功
        """
        try:
            import shutil
            if self.data_dir.exists():
                shutil.rmtree(self.data_dir)
                _invalidate_session_list_cache()
            return True
        except Exception as e:
            print(f"[LLMDataSaver] Error deleting data for {self.session_id}: {e}")
            return False

    # ============== 新增：完整回测数据持久化方法 ==============

    def save_metadata(self, metadata: Dict[str, Any]) -> str:
        """保存元数据（配置、进程信息等）

        Args:
            metadata: 元数据字典

        Returns:
            保存的文件路径
        """
        file_path = self.data_dir / "metadata.json"
        metadata['last_updated'] = datetime.now().isoformat()
        # 转换 numpy/pandas 类型为 Python 原生类型
        metadata = _convert_to_native_types(metadata)
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        _invalidate_session_list_cache()
        return str(file_path)

    def get_metadata(self) -> Optional[Dict[str, Any]]:
        """获取元数据

        Returns:
            元数据字典，如果不存在则返回None
        """
        file_path = self.data_dir / "metadata.json"
        if file_path.exists():
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None

    def save_step_data(self, step_data: Dict[str, Any]) -> None:
        """保存单步详细数据（追加到jsonl文件，用于图表渲染）

        如果step_data包含reasoning字段，会被保存用于前端显示

        Args:
            step_data: 步骤数据，包含OHLC、资产、买卖信息等
        """
        if not self.is_active():
            return
        file_path = self.data_dir / "step_data.jsonl"
        # 确保reasoning字段被保存（保存最后250字符的结论性内容）
        if 'reasoning' in step_data and step_data['reasoning']:
            step_data['reasoning'] = step_data['reasoning'][-250:]
        with open(file_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(step_data, ensure_ascii=False) + "\n")

    def get_step_data(self, start: int = 0, limit: int = 10000) -> List[Dict]:
        """获取步骤数据

        Args:
            start: 起始步骤索引
            limit: 最大返回数量

        Returns:
            步骤数据列表
        """
        file_path = self.data_dir / "step_data.jsonl"
        if not file_path.exists():
            return []

        steps = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i < start:
                    continue
                if i >= start + limit:
                    break
                line = line.strip()
                if line:
                    steps.append(json.loads(line))

        return steps

    def save_backtest_result(self, result: Dict[str, Any]) -> str:
        """保存完整回测结果（包含指标）

        Args:
            result: 回测结果字典

        Returns:
            保存的文件路径
        """
        if not self.is_active():
            return ""
        file_path = self.data_dir / "backtest_result.json"
        result['saved_at'] = datetime.now().isoformat()
        # 转换 numpy/pandas 类型为 Python 原生类型
        result = _convert_to_native_types(result)
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        _invalidate_session_list_cache()
        return str(file_path)

    def get_backtest_result(self) -> Optional[Dict[str, Any]]:
        """获取回测结果（不含步骤数据）

        Returns:
            回测结果字典，如果不存在则返回None
        """
        file_path = self.data_dir / "backtest_result.json"
        if file_path.exists():
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None

    def get_full_result(self) -> Optional[Dict[str, Any]]:
        """获取完整回测结果（包含所有步骤数据，用于图表渲染）

        Returns:
            包含results字段的完整回测结果
        """
        result = self.get_backtest_result()
        if not result:
            return None

        # Backfill missing config fields for older results (from metadata if available)
        try:
            result_config = result.get('config')
            if not isinstance(result_config, dict):
                result_config = {}
                result['config'] = result_config

            metadata = self.get_metadata() or {}
            metadata_config = metadata.get('config', {})
            if isinstance(metadata_config, dict):
                # Keep result config self-contained for history replay on frontend.
                for field in (
                    'stock_code',
                    'start_date',
                    'end_date',
                    'dataset',
                    'agent_type',
                    'debug_mode'
                ):
                    if field in metadata_config and result_config.get(field) in (None, '', []):
                        result_config[field] = metadata_config.get(field)

                # Backfill top-level fields for compatibility with existing callers.
                if result.get('stock_code') in (None, '') and metadata_config.get('stock_code'):
                    result['stock_code'] = metadata_config.get('stock_code')
                if result.get('agent_type') in (None, '') and metadata_config.get('agent_type'):
                    result['agent_type'] = metadata_config.get('agent_type')
        except Exception:
            # Don't fail full result if metadata is missing or malformed
            pass

        # 加载所有步骤数据
        result['results'] = self.get_step_data(limit=100000)
        return result

    def save_checkpoint(self, current_step: int, balance: float,
                        stock_owned: int, current_price: float,
                        total_steps: int = 0) -> None:
        """保存检查点用于断点恢复

        Args:
            current_step: 当前步骤
            balance: 当前余额
            stock_owned: 持股数量
            current_price: 当前价格
            total_steps: 总步数
        """
        if not self.is_active():
            return
        metadata = self.get_metadata() or {}

        metadata['checkpoint'] = {
            'current_step': current_step,
            'total_steps': total_steps,
            'last_updated': datetime.now().isoformat(),
            'account_state': {
                'balance': round(balance, 2),
                'stock_owned': stock_owned,
                'current_price': round(current_price, 2)
            }
        }

        self.save_metadata(metadata)

    def load_checkpoint(self) -> Optional[Dict[str, Any]]:
        """加载检查点

        Returns:
            检查点数据，如果不存在则返回None
        """
        metadata = self.get_metadata()
        if metadata:
            return metadata.get('checkpoint')
        return None

    def has_complete_result(self) -> bool:
        """检查是否有完整的回测结果

        Returns:
            是否有完整结果
        """
        result_path = self.data_dir / "backtest_result.json"
        return result_path.exists()

    def get_summary(self) -> Optional[Dict[str, Any]]:
        """获取回测摘要信息（用于历史列表显示）

        Returns:
            摘要信息字典
        """
        result = None
        try:
            result = self.get_backtest_result()
        except Exception:
            pass  # 损坏的数据会被静默跳过

        if result:
            # 尝试从metadata获取完整的config信息
            metadata_config = {}
            metadata = None
            try:
                metadata = self.get_metadata()
                if metadata:
                    metadata_config = metadata.get('config', {})
                    if not isinstance(metadata_config, dict):
                        metadata_config = {}
            except Exception:
                pass

            # 合并result中的config和metadata中的config
            result_config = result.get('config', {})
            if not isinstance(result_config, dict):
                result_config = {}
            merged_config = {**metadata_config, **result_config}
            resolved_agent_type = (
                result.get('agent_type')
                or result_config.get('agent_type')
                or metadata_config.get('agent_type')
                or 'llm'
            )

            return {
                'session_id': self.session_id,
                'status': result.get('status', 'unknown'),
                'agent_type': resolved_agent_type,
                'stock_code': result.get('stock_code', merged_config.get('stock_code', '')),
                'start_time': result.get('start_time', ''),
                'end_time': result.get('end_time', ''),
                'metrics': result.get('metrics', {}),
                'config': merged_config,  # 包含start_date, end_date等
                'has_step_data': (self.data_dir / "step_data.jsonl").exists()
            }

        # 如果没有完整结果，尝试从metadata获取
        metadata = None
        try:
            metadata = self.get_metadata()
        except Exception:
            pass  # 损坏的数据会被静默跳过

        if metadata:
            checkpoint = metadata.get('checkpoint', {})
            metadata_config = metadata.get('config', {})
            if not isinstance(metadata_config, dict):
                metadata_config = {}
            resolved_agent_type = metadata_config.get('agent_type') or 'llm'
            return {
                'session_id': self.session_id,
                'status': 'incomplete',
                'agent_type': resolved_agent_type,
                'created_at': metadata.get('created_at', ''),
                'config': metadata_config,
                'checkpoint': checkpoint,
                'has_step_data': (self.data_dir / "step_data.jsonl").exists()
            }

        return None

    # ============== Debug模式专用方法 ==============

    def save_debug_step(self, step_idx: int, debug_data: Dict[str, Any]) -> None:
        """保存单步完整debug数据（仅在debug模式下调用）

        Args:
            step_idx: 步骤索引
            debug_data: 完整的调试数据
        """
        if not self.debug_mode:
            return

        file_path = self.debug_dir / f"step_{step_idx:04d}.json"
        debug_data['step'] = step_idx
        debug_data['timestamp'] = datetime.now().isoformat()

        # 转换numpy/pandas类型
        debug_data = _convert_to_native_types(debug_data)

        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(debug_data, f, ensure_ascii=False, indent=2)

    def get_debug_step(self, step_idx: int) -> Optional[Dict[str, Any]]:
        """获取指定step的完整debug数据

        Args:
            step_idx: 步骤索引

        Returns:
            Debug数据字典，如果不存在则返回None
        """
        file_path = self.debug_dir / f"step_{step_idx:04d}.json"
        if file_path.exists():
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None

    def get_all_debug_steps(self) -> List[Dict[str, Any]]:
        """获取所有debug步骤数据

        Returns:
            Debug步骤数据列表
        """
        if not self.debug_dir.exists():
            return []

        debug_steps = []
        for file_path in sorted(self.debug_dir.glob("step_*.json")):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    debug_steps.append(json.load(f))
            except Exception:
                continue

        return sorted(debug_steps, key=lambda x: x.get('step', 0))

    # ============== Streaming Chunks持久化方法（仅Debug模式） ==============

    def add_streaming_chunk(self, step_id: int, chunk: str, timestamp: float) -> None:
        """保存streaming chunk到debug/streaming.jsonl（仅Debug模式）

        Args:
            step_id: 步骤ID
            chunk: LLM推理输出片段
            timestamp: 时间戳
        """
        if not self.debug_mode:
            return

        streaming_file = self.debug_dir / "streaming.jsonl"
        streaming_file.parent.mkdir(parents=True, exist_ok=True)

        record = {
            'step_id': step_id,
            'chunk': chunk,
            'timestamp': timestamp
        }

        with open(streaming_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

    def get_streaming_chunks_since(self, since_step: int = 0) -> List[dict]:
        """读取指定步骤后的streaming chunks

        Args:
            since_step: 起始步骤ID（包含）

        Returns:
            streaming chunks列表
        """
        streaming_file = self.debug_dir / "streaming.jsonl"
        if not streaming_file.exists():
            return []

        chunks = []
        with open(streaming_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    if record.get('step_id', 0) >= since_step:
                        chunks.append(record)
                except json.JSONDecodeError:
                    continue

        return chunks


def _list_ppo_sessions(limit: int = 50) -> List[Dict[str, Any]]:
    """读取 PPO 回测会话列表

    Args:
        limit: 最大返回数量

    Returns:
        PPO 会话摘要列表
    """
    from pathlib import Path
    import json
    from backtest.state_manager import get_state_manager

    try:
        state_manager = get_state_manager()
        ppo_state_dir = Path(state_manager._state_dir) / "ppo"

        if not ppo_state_dir.exists():
            return []

        sessions = []
        for state_file in ppo_state_dir.glob("*.json"):
            try:
                with open(state_file, 'r', encoding='utf-8') as f:
                    state = json.load(f)

                # 转换为与 LLM 回测相同的格式
                config = state.get('config', {})
                result = state.get('result', {})
                metrics = result.get('metrics', {}) if result else {}

                summary = {
                    'session_id': state.get('session_id', state_file.stem),
                    'agent_type': 'ppo',
                    'status': state.get('status', 'unknown'),
                    'stock_code': config.get('stock_code', ''),
                    'start_time': state.get('start_time', ''),
                    'end_time': state.get('updated_at', '') if state.get('status') in ['completed', 'cancelled', 'failed'] else '',
                    'created_at': state.get('created_at', ''),
                    'metrics': {
                        'total_return': metrics.get('total_return'),
                        'max_drawdown': metrics.get('max_drawdown'),
                        'trading_days': metrics.get('trading_days'),
                        'baseline_return': metrics.get('baseline_return'),
                        'excess_return': metrics.get('excess_return'),
                    } if metrics else {},
                }
                sessions.append(summary)
            except Exception:
                continue  # 损坏的状态文件会被静默跳过

        # 按时间排序（最新的在前）
        sessions.sort(
            key=lambda x: x.get('end_time') or x.get('start_time') or x.get('created_at') or '',
            reverse=True
        )

        return sessions[:max(0, limit)]
    except Exception as e:
        print(f"[list_all_sessions] Error reading PPO sessions: {e}")
        return []


def list_all_sessions(agent_type: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
    """列出所有已保存的回测会话（包括 LLM 和 PPO）

    Args:
        agent_type: 过滤的agent类型 (llm/ppo 或 None表示全部)
        limit: 最大返回数量

    Returns:
        会话摘要列表
    """
    sessions: List[Dict[str, Any]] = []

    # 1. 读取 LLM 回测数据
    if not agent_type or agent_type == 'llm':
        base_dir = Path(_DEFAULT_BASE_DIR)
        if base_dir.exists():
            signature = _build_session_signature(base_dir)
            if _session_list_cache["signature"] != signature:
                llm_sessions = []
                for session_dir in base_dir.iterdir():
                    if not session_dir.is_dir():
                        continue

                    try:
                        saver = LLMDataSaver(session_dir.name, create_dir=False)
                        summary = saver.get_summary()
                    except Exception:
                        continue  # 损坏的session会被静默跳过

                    if summary:
                        llm_sessions.append(summary)

                # 按时间排序（最新的在前）
                llm_sessions.sort(
                    key=lambda x: x.get('end_time') or x.get('start_time') or x.get('created_at') or '',
                    reverse=True
                )

                _session_list_cache["signature"] = signature
                _session_list_cache["sessions"] = llm_sessions

            sessions.extend(_session_list_cache["sessions"])

    # 2. 读取 PPO 回测数据
    if not agent_type or agent_type == 'ppo':
        ppo_sessions = _list_ppo_sessions(limit * 2)  # 获取更多以便后续排序
        sessions.extend(ppo_sessions)

    # 3. 合并后按时间排序（最新的在前）
    sessions.sort(
        key=lambda x: x.get('end_time') or x.get('start_time') or x.get('created_at') or '',
        reverse=True
    )

    # 4. 如果指定了 agent_type，过滤结果
    if agent_type:
        sessions = [s for s in sessions if s.get('agent_type') == agent_type]

    return sessions[:max(0, limit)]


# Singleton accessors for common operations
_data_savers: Dict[str, 'LLMDataSaver'] = {}


def get_llm_data_saver(session_id: str) -> LLMDataSaver:
    """获取指定session的LLM数据保存器"""
    global _data_savers
    if session_id not in _data_savers:
        _data_savers[session_id] = LLMDataSaver(session_id)
    return _data_savers[session_id]


def delete_llm_data(session_id: str) -> bool:
    """删除指定session的LLM数据"""
    global _data_savers
    saver = _data_savers.pop(session_id, None)
    if saver:
        return saver.delete()
    # 如果不在缓存中，使用绝对路径直接删除目录
    data_dir = Path(_DEFAULT_BASE_DIR) / session_id
    if data_dir.exists():
        import shutil
        shutil.rmtree(data_dir)
        _invalidate_session_list_cache()
        print(f"[LLMDataSaver] Deleted data directory: {data_dir}")
        return True
    print(f"[LLMDataSaver] Data directory does not exist: {data_dir}")
    return False
