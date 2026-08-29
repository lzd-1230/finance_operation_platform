#!/usr/bin/env python3
"""Build a checkpoint inventory and optionally delete reviewed garbage ckpts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional


KEEP_SUFFIXES = ("_best.pth", "_best.pt", "_final.pt", "best_model.pt")
CHECKPOINT_SUFFIXES = ("_stage1_checkpoint.pth", "_checkpoint.pth", "checkpoint_10.pt")
DELETE_STATUSES = {"cancelled", "failed", "stale", "stopped"}
MODEL_EXTENSIONS = {".pth", ".pt", ".ckpt"}


def _match_suffix(path: Path) -> str:
    name = path.name
    for suffix in (*KEEP_SUFFIXES, *CHECKPOINT_SUFFIXES):
        if name.endswith(suffix):
            return suffix
    return path.suffix


def _session_id_from_name(path: Path, suffix: str) -> str:
    name = path.name
    if suffix in {"best_model.pt", "checkpoint_10.pt"}:
        return path.parent.name
    if suffix and name.endswith(suffix):
        return name[: -len(suffix)]
    return path.stem


def _load_state(root: Path, session_id: str) -> tuple[Optional[Dict[str, object]], Optional[Path]]:
    candidates = [
        root / f"{session_id}.json",
        root / f"{session_id.removesuffix('_stage1')}.json",
        root / f"{session_id.removesuffix('_final')}.json",
    ]
    for candidate in candidates:
        if not candidate.exists() or candidate.name.endswith("_best.json"):
            continue
        try:
            return json.loads(candidate.read_text(encoding="utf-8")), candidate
        except json.JSONDecodeError:
            return None, candidate
    return None, None


def _stock_code_from_state(state: Optional[Dict[str, object]]) -> Optional[str]:
    if not isinstance(state, dict):
        return None
    for key in ("stock_code", "current_stock_code"):
        if state.get(key):
            return str(state[key])
    config = state.get("config")
    if isinstance(config, dict):
        if config.get("stock_code"):
            return str(config["stock_code"])
        pool = config.get("stock_pool") or config.get("stock_configs") or []
        if len(pool) == 1:
            item = pool[0]
            if isinstance(item, dict) and item.get("code"):
                return str(item["code"])
            if isinstance(item, (list, tuple)) and item:
                return str(item[0])
    return None


def classify_checkpoint(status: Optional[str], suffix: str, linked: bool) -> Dict[str, str]:
    normalized_status = str(status or "").lower() or None
    if suffix in KEEP_SUFFIXES or suffix.endswith("_best.pth") or suffix.endswith("_best.pt") or suffix.endswith("_final.pt"):
        return {"recommendation": "keep", "reason": "protected_best_or_final"}
    if not linked:
        return {"recommendation": "orphan_review", "reason": "no_linked_state_json"}
    if normalized_status in DELETE_STATUSES and suffix in CHECKPOINT_SUFFIXES:
        return {"recommendation": "delete_candidate", "reason": f"terminal_status_{normalized_status}"}
    if suffix in CHECKPOINT_SUFFIXES:
        return {"recommendation": "review", "reason": "checkpoint_requires_manual_review"}
    return {"recommendation": "review", "reason": "unknown_model_file"}


def build_inventory(root: str | Path) -> List[Dict[str, object]]:
    root = Path(root)
    items: List[Dict[str, object]] = []
    if not root.exists():
        return items

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in MODEL_EXTENSIONS:
            continue
        suffix = _match_suffix(path)
        session_id = _session_id_from_name(path, suffix)
        state, state_path = _load_state(root, session_id)
        status = str(state.get("status", "")).lower() if isinstance(state, dict) and state.get("status") else None
        classification = classify_checkpoint(status=status, suffix=suffix, linked=state_path is not None)
        stat = path.stat()
        items.append(
            {
                "path": str(path),
                "session_id": session_id,
                "suffix": suffix,
                "linked_state_path": str(state_path) if state_path else None,
                "status": status,
                "stock_code": _stock_code_from_state(state),
                "size_bytes": int(stat.st_size),
                "mtime": float(stat.st_mtime),
                "recommendation": classification["recommendation"],
                "reason": classification["reason"],
            }
        )
    return items


def write_inventory(items: List[Dict[str, object]], output: str | Path) -> None:
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def delete_candidates(items: List[Dict[str, object]]) -> List[str]:
    deleted: List[str] = []
    for item in items:
        if item.get("recommendation") != "delete_candidate":
            continue
        path = Path(str(item["path"]))
        if path.exists():
            path.unlink()
            deleted.append(str(path))
    return deleted


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--delete", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    items = build_inventory(args.root)
    write_inventory(items, args.output)

    candidates = [item for item in items if item.get("recommendation") == "delete_candidate"]
    for item in candidates:
        print(f"rm -- {item['path']}")

    if args.delete:
        deleted = delete_candidates(items)
        print(f"deleted={len(deleted)}")
    else:
        print(f"delete_candidates={len(candidates)}; no files deleted without --delete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
