"""
Benchmark 结果持久化。

使用 JSON 文件存储，每个 run 一个文件。
"""

import os
import sys
from pathlib import Path
from typing import Optional, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from training.state_io import atomic_write_json, read_json_with_retry

STATE_DIR = Path(__file__).resolve().parent.parent / "benchmark_state"


def _ensure_dir():
    STATE_DIR.mkdir(parents=True, exist_ok=True)


def save_run(run_data: dict) -> None:
    """保存 benchmark run 结果"""
    _ensure_dir()
    run_id = run_data["run_id"]
    path = STATE_DIR / f"{run_id}.json"
    atomic_write_json(path, run_data, indent=2)


def load_run(run_id: str) -> Optional[dict]:
    """加载单个 benchmark run"""
    path = STATE_DIR / f"{run_id}.json"
    return read_json_with_retry(path, retries=2, delay_ms=20, context=run_id)


def list_runs() -> List[dict]:
    """列出所有 benchmark runs，按创建时间倒序"""
    _ensure_dir()
    runs = []
    for path in STATE_DIR.glob("*.json"):
        data = read_json_with_retry(path, retries=2, delay_ms=20, context=path.stem)
        if data:
            runs.append(data)
    runs.sort(key=lambda r: r.get("created_at", ""), reverse=True)
    return runs


def delete_run(run_id: str) -> bool:
    """删除 benchmark run"""
    path = STATE_DIR / f"{run_id}.json"
    try:
        if path.exists():
            path.unlink()
            return True
    except Exception:
        pass
    return False
