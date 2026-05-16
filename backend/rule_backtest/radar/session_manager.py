"""Strategy radar session management and full-universe scanning."""

from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from rule_backtest.backtest_engine import BacktestOrchestrator
from rule_backtest.data_loader import RuleBacktestDataLoader
from rule_backtest.schemas import BacktestRequest, ExecutionConfig, StrategySource
from rule_backtest.signal_engine import SignalEngine
from rule_backtest.strategy_templates import STRATEGY_TEMPLATES


STATE_DIR = Path(__file__).resolve().parents[2] / "rule_backtest_state" / "radar"
STATE_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = Path(__file__).resolve().parents[2] / "database"


def _now_iso() -> str:
    return datetime.now().isoformat()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except Exception:
        return default
    if math.isnan(result) or math.isinf(result):
        return default
    return result


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


@lru_cache(maxsize=1)
def _load_security_name_lookup() -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for filename in ("stocks_cache.json", "etfs_cache.json"):
        cache_path = DATA_DIR / filename
        if not cache_path.exists():
            continue
        try:
            with cache_path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
            items = payload.get("items", []) if isinstance(payload, dict) else payload
            for item in items:
                code = str(item.get("code", "")).strip()
                name = str(item.get("name", "")).strip()
                if code and name:
                    lookup[code.zfill(6)] = name
        except Exception as exc:
            print(f"[Radar] Failed to read name cache {cache_path}: {exc}")
    return lookup


def _security_name(code: str) -> str:
    normalized = str(code).strip().zfill(6)
    return _load_security_name_lookup().get(normalized, "")


class RadarSessionManager:
    """In-process radar scanner with JSON persistence."""

    def __init__(self):
        self._lock = threading.RLock()
        self._sessions: Dict[str, Dict[str, Any]] = {}
        self._cancel_flags: Dict[str, threading.Event] = {}
        self._load_existing()

    def start(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        session_id = f"radar_{uuid.uuid4().hex[:8]}"
        stock_codes = self._resolve_universe(payload)
        if not stock_codes:
            raise ValueError("没有可扫描的股票数据")

        session = {
            "session_id": session_id,
            "status": "running",
            "created_at": _now_iso(),
            "updated_at": _now_iso(),
            "completed_at": None,
            "payload": payload,
            "scan_mode": payload.get("scan_mode", "signal_scan"),
            "total": len(stock_codes),
            "completed": 0,
            "success": 0,
            "no_match": 0,
            "failed": 0,
            "current_stock": None,
            "elapsed_seconds": 0.0,
            "progress_pct": 0.0,
            "summary": {},
            "ranking": [],
            "failures": [],
            "events": [],
        }

        with self._lock:
            self._sessions[session_id] = session
            self._cancel_flags[session_id] = threading.Event()
            self._append_event_locked(session, "started", {"total": len(stock_codes)})
            self._save_locked(session)

        worker = threading.Thread(
            target=self._run_scan,
            args=(session_id, stock_codes),
            name=f"strategy-radar-{session_id}",
            daemon=True,
        )
        worker.start()

        return self.get_status(session_id)

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._lock:
            sessions = [self._status_view(s) for s in self._sessions.values()]
        return sorted(sessions, key=lambda s: s.get("created_at") or "", reverse=True)

    def get_status(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            session = self._get_locked(session_id)
            return self._status_view(session)

    def get_result(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            session = self._get_locked(session_id)
            return {
                **self._status_view(session),
                "summary": session.get("summary", {}),
                "ranking": session.get("ranking", []),
                "failures": session.get("failures", []),
            }

    def get_ranking(self, session_id: str, page: int = 1, page_size: int = 50) -> Dict[str, Any]:
        with self._lock:
            session = self._get_locked(session_id)
            ranking = session.get("ranking", [])
            start = max(page - 1, 0) * page_size
            end = start + page_size
            return {
                "session_id": session_id,
                "total": len(ranking),
                "page": page,
                "page_size": page_size,
                "items": ranking[start:end],
            }

    def get_events_since(self, session_id: str, last_index: int = 0) -> List[Dict[str, Any]]:
        with self._lock:
            session = self._get_locked(session_id)
            return session.get("events", [])[last_index:]

    def cancel(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            session = self._get_locked(session_id)
            flag = self._cancel_flags.get(session_id)
            if flag:
                flag.set()
            if session.get("status") == "running":
                session["status"] = "cancelling"
                session["updated_at"] = _now_iso()
                self._append_event_locked(session, "cancelling", {})
                self._save_locked(session)
            return self._status_view(session)

    def delete(self, session_id: str) -> bool:
        with self._lock:
            self._sessions.pop(session_id, None)
            flag = self._cancel_flags.pop(session_id, None)
            if flag:
                flag.set()
            path = STATE_DIR / f"{session_id}.json"
            if path.exists():
                path.unlink()
            return True

    def _run_scan(self, session_id: str, stock_codes: List[str]) -> None:
        started = time.time()
        orchestrator = BacktestOrchestrator()
        loader = RuleBacktestDataLoader()
        signal_engine = SignalEngine()
        with self._lock:
            session = self._sessions[session_id]
            payload = session["payload"]
            cancel_flag = self._cancel_flags[session_id]

        scan_mode = payload.get("scan_mode", "signal_scan")
        strategy_payload = payload["strategy"]
        execution_payload = payload.get("execution") or {}
        date_range = payload.get("date_range") or {}
        universe = payload.get("universe") or {}
        min_trading_days = int(universe.get("min_trading_days", 0) or 0)
        initial_balance = float(execution_payload.get("initial_balance", payload.get("initial_balance", 100000.0)))
        execution = ExecutionConfig(
            price_mode=execution_payload.get("price_mode", "next_open"),
            fee_rate=float(execution_payload.get("fee_rate", 0.0003)),
            stamp_tax_rate=float(execution_payload.get("stamp_tax_rate", 0.001)),
            slippage_rate=float(execution_payload.get("slippage_rate", 0.0005)),
            position_mode=execution_payload.get("position_mode", "all_in_all_out"),
            lot_size=int(execution_payload.get("lot_size", 100)),
        )
        concurrency = max(1, min(int(payload.get("concurrency", 4) or 4), 8))
        scan_date = date_range.get("scan_date") or date_range.get("end_date")

        def scan_one(code: str) -> Dict[str, Any]:
            stock_name = _security_name(code)
            if scan_mode == "signal_scan":
                return self._scan_signal_one(
                    code=code,
                    stock_name=stock_name,
                    loader=loader,
                    signal_engine=signal_engine,
                    strategy_payload=strategy_payload,
                    scan_date=scan_date,
                    min_trading_days=min_trading_days,
                )

            request = BacktestRequest(
                stock_code=code,
                start_date=date_range.get("start_date"),
                end_date=date_range.get("end_date"),
                initial_balance=initial_balance,
                execution=execution,
                strategy=StrategySource(**strategy_payload),
            )
            result = orchestrator.run(request)
            if result.status != "success" or not result.metrics:
                return {
                    "stock_code": code,
                    "stock_name": stock_name,
                    "status": "failed",
                    "error": "; ".join(result.warnings) or "回测失败",
                }
            if min_trading_days and len(result.equity_curve) < min_trading_days:
                return {
                    "stock_code": code,
                    "stock_name": stock_name,
                    "status": "failed",
                    "error": f"交易日不足: {len(result.equity_curve)} < {min_trading_days}",
                }
            metrics = result.metrics.model_dump() if hasattr(result.metrics, "model_dump") else result.metrics.dict()
            row = {
                "stock_code": code,
                "stock_name": stock_name or code,
                "strategy_name": result.strategy_name,
                "score": self._score(metrics),
                "radar": self._radar_scores(metrics),
                "metrics": metrics,
                "trade_count": metrics.get("trade_count", 0),
                "warnings": result.warnings,
            }
            return {"stock_code": code, "status": "success", "row": row}

        try:
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                future_map = {executor.submit(scan_one, code): code for code in stock_codes}
                for future in as_completed(future_map):
                    code = future_map[future]
                    if cancel_flag.is_set():
                        break
                    try:
                        item = future.result()
                    except Exception as exc:
                        item = {"stock_code": code, "status": "failed", "error": str(exc)}
                    self._record_item(session_id, item, started)

            with self._lock:
                session = self._sessions[session_id]
                if cancel_flag.is_set() or session.get("status") == "cancelling":
                    session["status"] = "cancelled"
                    event_type = "cancelled"
                else:
                    session["status"] = "completed"
                    event_type = "completed"
                session["completed_at"] = _now_iso()
                session["elapsed_seconds"] = round(time.time() - started, 2)
                self._finalize_summary_locked(session)
                self._append_event_locked(session, event_type, self._status_view(session))
                self._save_locked(session)
        except Exception as exc:
            with self._lock:
                session = self._sessions[session_id]
                session["status"] = "failed"
                session["completed_at"] = _now_iso()
                session["error"] = str(exc)
                self._append_event_locked(session, "error", {"error": str(exc)})
                self._save_locked(session)

    def _record_item(self, session_id: str, item: Dict[str, Any], started: float) -> None:
        with self._lock:
            session = self._sessions[session_id]
            session["completed"] += 1
            session["current_stock"] = item.get("stock_code")
            session["elapsed_seconds"] = round(time.time() - started, 2)
            session["progress_pct"] = round(session["completed"] / max(session["total"], 1) * 100, 2)
            session["updated_at"] = _now_iso()
            if item.get("status") == "success":
                if item.get("matched", True):
                    session["success"] += 1
                session["ranking"].append(item["row"])
                session["ranking"].sort(key=lambda r: r.get("score", 0), reverse=True)
            elif item.get("status") == "no_match":
                session["no_match"] = session.get("no_match", 0) + 1
            else:
                session["failed"] += 1
                session["failures"].append({
                    "stock_code": item.get("stock_code"),
                    "stock_name": item.get("stock_name") or _security_name(item.get("stock_code", "")),
                    "error": item.get("error", "unknown"),
                })
            if session["completed"] % 10 == 0 or session["completed"] == session["total"]:
                self._finalize_summary_locked(session)
                self._append_event_locked(session, "progress", self._status_view(session))
                self._save_locked(session)

    def _resolve_universe(self, payload: Dict[str, Any]) -> List[str]:
        loader = RuleBacktestDataLoader()
        universe = payload.get("universe") or {}
        stock_codes = universe.get("stock_codes") or []
        if not stock_codes:
            stock_codes = loader.list_available_stocks()
        stock_codes = [str(code).zfill(6) for code in stock_codes if str(code).strip()]
        max_stocks = universe.get("max_stocks")
        if max_stocks:
            stock_codes = stock_codes[: max(1, int(max_stocks))]
        return stock_codes

    def _scan_signal_one(
        self,
        code: str,
        stock_name: str,
        loader: RuleBacktestDataLoader,
        signal_engine: SignalEngine,
        strategy_payload: Dict[str, Any],
        scan_date: Optional[str],
        min_trading_days: int,
    ) -> Dict[str, Any]:
        template_id = strategy_payload.get("template_id")
        strategy = STRATEGY_TEMPLATES.get(template_id or "")
        if not strategy:
            return {
                "stock_code": code,
                "stock_name": stock_name,
                "status": "failed",
                "error": f"未知模板: {template_id}",
            }

        params = strategy_payload.get("params") or strategy.get_param_defaults()
        lookback_rows = self._signal_scan_lookback(template_id or "", params)

        # Signal scan only needs to answer: did the latest tradable bar not
        # later than scan_date trigger the template condition? Keep enough
        # warmup context but avoid replaying every historical bar per stock.
        df, total_rows = loader.load_signal_window(
            code,
            end_date=scan_date,
            lookback_rows=lookback_rows,
        )
        if min_trading_days and total_rows < min_trading_days:
            return {
                "stock_code": code,
                "stock_name": stock_name,
                "status": "failed",
                "error": f"历史K线不足: {total_rows} < {min_trading_days}",
            }
        if len(df) == 0:
            return {"stock_code": code, "stock_name": stock_name, "status": "failed", "error": "无可用数据"}

        latest_signal = signal_engine.generate_signal_at(df, code, strategy, params, len(df) - 1)
        signal_value = getattr(latest_signal.signal, "value", str(latest_signal.signal))
        if signal_value not in {"BUY", "SELL"}:
            return {"stock_code": code, "stock_name": stock_name, "status": "no_match"}

        latest_row = df.iloc[-1]
        date_col = "日期" if "日期" in df.columns else "date"
        close_col = "收盘" if "收盘" in df.columns else "close"
        open_col = "开盘" if "开盘" in df.columns else "open"
        high_col = "最高" if "最高" in df.columns else "high"
        low_col = "最低" if "最低" in df.columns else "low"
        volume_col = "成交量" if "成交量" in df.columns else "volume"
        signal_date = str(latest_row[date_col])
        price = _safe_float(latest_row[close_col])
        prev_close = _safe_float(df.iloc[-2][close_col], price) if len(df) >= 2 else price
        change_pct = ((price - prev_close) / prev_close * 100) if prev_close else 0.0
        score = 100.0 if signal_value == "BUY" else 80.0
        row = {
            "stock_code": code,
            "stock_name": stock_name or code,
            "strategy_name": strategy.name,
            "score": score,
            "signal": signal_value,
            "signal_text": "买入" if signal_value == "BUY" else "卖出",
            "signal_date": signal_date,
            "scan_date": scan_date,
            "price": round(price, 4),
            "change_pct": round(change_pct, 2),
            "reason": latest_signal.reason,
            "latest_bar": {
                "date": signal_date,
                "open": round(_safe_float(latest_row.get(open_col)), 4),
                "close": round(price, 4),
                "high": round(_safe_float(latest_row.get(high_col)), 4),
                "low": round(_safe_float(latest_row.get(low_col)), 4),
                "volume": _safe_float(latest_row.get(volume_col)),
            },
            "metrics": {},
            "trade_count": 0,
            "warnings": [],
        }
        return {
            "stock_code": code,
            "stock_name": stock_name,
            "status": "success",
            "matched": True,
            "row": row,
        }

    def _signal_scan_lookback(self, template_id: str, params: Dict[str, Any]) -> int:
        """Return enough recent rows for template condition calculation."""
        try:
            if template_id == "ma_cross":
                return max(int(params.get("long_window", 20)) + 5, 80)
            if template_id == "rsi_reversal":
                return max(int(params.get("period", 14)) + 5, 80)
            if template_id == "boll_breakout":
                return max(int(params.get("window", 20)) + 5, 80)
            if template_id == "volume_breakout":
                return max(int(params.get("ma_window", 20)) + 5, 80)
            if template_id == "macd_cross":
                slow = int(params.get("slow_period", 26))
                signal = int(params.get("signal_period", 9))
                return max(slow + signal + 10, 120)
        except Exception:
            pass
        return 260

    def _finalize_summary_locked(self, session: Dict[str, Any]) -> None:
        ranking = session.get("ranking", [])
        if session.get("scan_mode") == "signal_scan":
            counts = {"BUY": 0, "SELL": 0}
            actual_signal_dates = set()
            for row in ranking:
                signal = row.get("signal")
                if signal in counts:
                    counts[signal] += 1
                if row.get("signal_date"):
                    actual_signal_dates.add(row["signal_date"])
            session["summary"] = {
                "top10": ranking[:10],
                "averages": {},
                "distribution": {},
                "radar_average": {},
                "signal_counts": counts,
                "scan_date": (session.get("payload") or {}).get("date_range", {}).get("scan_date"),
                "actual_signal_dates": sorted(actual_signal_dates),
                "matched_count": len(ranking),
                "no_match_count": session.get("no_match", 0),
                "failed_count": session.get("failed", 0),
                "completed_count": session.get("completed", 0),
            }
            return
        if not ranking:
            session["summary"] = {
                "top10": [],
                "averages": {},
                "distribution": {},
                "radar_average": {},
                "signal_counts": {},
            }
            return
        metric_keys = ["total_return", "annual_return", "max_drawdown", "sharpe_ratio", "win_rate", "excess_return"]
        averages = {}
        for key in metric_keys:
            values = [_safe_float(r.get("metrics", {}).get(key)) for r in ranking]
            averages[key] = round(sum(values) / len(values), 4) if values else 0.0
        radar_keys = ["return", "risk", "stability", "win_rate", "excess"]
        radar_average = {}
        for key in radar_keys:
            values = [_safe_float(r.get("radar", {}).get(key)) for r in ranking]
            radar_average[key] = round(sum(values) / len(values), 2) if values else 0.0
        returns = [_safe_float(r.get("metrics", {}).get("total_return")) for r in ranking]
        session["summary"] = {
            "top10": ranking[:10],
            "averages": averages,
            "radar_average": radar_average,
            "distribution": self._distribution(returns),
        }

    def _score(self, metrics: Dict[str, Any]) -> float:
        total_return = _safe_float(metrics.get("total_return"))
        annual_return = _safe_float(metrics.get("annual_return"))
        sharpe = _safe_float(metrics.get("sharpe_ratio"))
        win_rate = _safe_float(metrics.get("win_rate"))
        max_drawdown = _safe_float(metrics.get("max_drawdown"))
        excess_return = _safe_float(metrics.get("excess_return"))
        score = (
            50
            + total_return * 0.35
            + annual_return * 0.25
            + sharpe * 8
            + (win_rate - 50) * 0.15
            + excess_return * 0.2
            - max_drawdown * 0.35
        )
        return round(_clamp(score), 2)

    def _radar_scores(self, metrics: Dict[str, Any]) -> Dict[str, float]:
        annual_return = _safe_float(metrics.get("annual_return"))
        sharpe = _safe_float(metrics.get("sharpe_ratio"))
        win_rate = _safe_float(metrics.get("win_rate"))
        max_drawdown = _safe_float(metrics.get("max_drawdown"))
        excess_return = _safe_float(metrics.get("excess_return"))
        return {
            "return": round(_clamp((annual_return + 20) / 70 * 100), 2),
            "risk": round(_clamp(100 - max_drawdown * 2), 2),
            "stability": round(_clamp((sharpe + 1) / 4 * 100), 2),
            "win_rate": round(_clamp(win_rate), 2),
            "excess": round(_clamp((excess_return + 30) / 80 * 100), 2),
        }

    def _distribution(self, values: List[float]) -> Dict[str, int]:
        buckets = {
            "<-20%": 0,
            "-20~-10%": 0,
            "-10~0%": 0,
            "0~10%": 0,
            "10~20%": 0,
            ">20%": 0,
        }
        for value in values:
            if value < -20:
                buckets["<-20%"] += 1
            elif value < -10:
                buckets["-20~-10%"] += 1
            elif value < 0:
                buckets["-10~0%"] += 1
            elif value < 10:
                buckets["0~10%"] += 1
            elif value < 20:
                buckets["10~20%"] += 1
            else:
                buckets[">20%"] += 1
        return buckets

    def _status_view(self, session: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "session_id": session["session_id"],
            "status": session["status"],
            "scan_mode": session.get("scan_mode", "signal_scan"),
            "scan_date": (session.get("payload") or {}).get("date_range", {}).get("scan_date"),
            "created_at": session.get("created_at"),
            "updated_at": session.get("updated_at"),
            "completed_at": session.get("completed_at"),
            "total": session.get("total", 0),
            "completed": session.get("completed", 0),
            "success": session.get("success", 0),
            "no_match": session.get("no_match", 0),
            "failed": session.get("failed", 0),
            "current_stock": session.get("current_stock"),
            "elapsed_seconds": session.get("elapsed_seconds", 0.0),
            "progress_pct": session.get("progress_pct", 0.0),
            "top": (session.get("ranking") or [])[:10],
            "error": session.get("error"),
        }

    def _append_event_locked(self, session: Dict[str, Any], event_type: str, payload: Dict[str, Any]) -> None:
        events = session.setdefault("events", [])
        events.append({
            "index": len(events),
            "type": event_type,
            "ts": int(time.time() * 1000),
            "payload": payload,
        })
        if len(events) > 500:
            del events[: len(events) - 500]

    def _get_locked(self, session_id: str) -> Dict[str, Any]:
        session = self._sessions.get(session_id)
        if not session:
            path = STATE_DIR / f"{session_id}.json"
            if path.exists():
                session = json.loads(path.read_text(encoding="utf-8"))
                self._sessions[session_id] = session
        if not session:
            raise KeyError(session_id)
        return session

    def _save_locked(self, session: Dict[str, Any]) -> None:
        path = STATE_DIR / f"{session['session_id']}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def _load_existing(self) -> None:
        for path in STATE_DIR.glob("radar_*.json"):
            try:
                session = json.loads(path.read_text(encoding="utf-8"))
                if session.get("status") in {"running", "cancelling"}:
                    session["status"] = "stale"
                    session["updated_at"] = _now_iso()
                self._sessions[session["session_id"]] = session
            except Exception:
                continue


_manager: Optional[RadarSessionManager] = None


def get_radar_session_manager() -> RadarSessionManager:
    global _manager
    if _manager is None:
        _manager = RadarSessionManager()
    return _manager
