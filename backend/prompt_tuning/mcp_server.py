"""
Backtest analysis tools for prompt tuning.

This module is used as an embedded MCP-like tool layer.
"""

import hashlib
import json
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from .models import BacktestCaseResult, TuningRound, TuningSession
from .session_manager import get_tuning_session_manager
from .state_manager import get_tuning_state_manager


def _parse_updated_at_epoch(value: Any) -> Optional[float]:
    if not value:
        return None
    try:
        if isinstance(value, datetime):
            dt = value
        else:
            dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt.timestamp()
    except Exception:
        return None


def _pick_fresher_session(
    manager_session: Optional[TuningSession],
    state_session: Optional[TuningSession],
) -> Tuple[Optional[TuningSession], str]:
    if manager_session is None and state_session is None:
        return None, "none"
    if manager_session is None:
        return state_session, "state"
    if state_session is None:
        return manager_session, "manager"

    manager_ts = _parse_updated_at_epoch(manager_session.updated_at)
    state_ts = _parse_updated_at_epoch(state_session.updated_at)
    if manager_ts is not None and state_ts is not None and manager_ts != state_ts:
        return (
            (manager_session, "manager")
            if manager_ts > state_ts
            else (state_session, "state")
        )
    if manager_ts is not None and state_ts is None:
        return manager_session, "manager"
    if state_ts is not None and manager_ts is None:
        return state_session, "state"

    manager_rounds = len(manager_session.rounds or [])
    state_rounds = len(state_session.rounds or [])
    if manager_rounds != state_rounds:
        return (
            (manager_session, "manager")
            if manager_rounds > state_rounds
            else (state_session, "state")
        )

    manager_current = int(manager_session.current_round or 0)
    state_current = int(state_session.current_round or 0)
    if manager_current != state_current:
        return (
            (manager_session, "manager")
            if manager_current > state_current
            else (state_session, "state")
        )

    # Tie-breaker: prefer file snapshot for subprocess-produced latest state.
    return state_session, "state"


def _load_session_candidates(
    session_id: str,
) -> Tuple[Optional[TuningSession], Optional[TuningSession]]:
    manager_session = get_tuning_session_manager().get_session(session_id)
    state_session = get_tuning_state_manager().load_session(session_id)
    return manager_session, state_session


def _load_session(session_id: str) -> TuningSession:
    manager_session, state_session = _load_session_candidates(session_id)
    session, _ = _pick_fresher_session(manager_session, state_session)
    if session is None:
        raise ValueError(f"Session not found: {session_id}")
    return session


def _round_range_error(
    round_num: int,
    source: str,
    session: Optional[TuningSession],
    manager_session: Optional[TuningSession],
    state_session: Optional[TuningSession],
) -> ValueError:
    available_rounds_count = len(session.rounds or []) if session else 0
    current_round = int(session.current_round or 0) if session else -1
    manager_rounds = len(manager_session.rounds or []) if manager_session else 0
    state_rounds = len(state_session.rounds or []) if state_session else 0
    return ValueError(
        f"Round out of range: {round_num} "
        f"(available_rounds_count={available_rounds_count}, current_round={current_round}, "
        f"source={source}, manager_rounds={manager_rounds}, state_rounds={state_rounds})"
    )


def _load_session_and_resolve_round(
    session_id: str,
    round_num: Optional[int] = None,
) -> Tuple[TuningSession, TuningRound]:
    manager_session, state_session = _load_session_candidates(session_id)
    session, source = _pick_fresher_session(manager_session, state_session)
    if session is None:
        raise ValueError(f"Session not found: {session_id}")

    try:
        return session, _resolve_round(session, round_num=round_num)
    except ValueError as exc:
        if round_num is None or "Round out of range" not in str(exc):
            raise

    fallback_candidates: List[Tuple[Optional[TuningSession], str]] = []
    if source != "state":
        fallback_candidates.append((state_session, "state"))
    if source != "manager":
        fallback_candidates.append((manager_session, "manager"))

    for candidate, candidate_source in fallback_candidates:
        if candidate is None:
            continue
        try:
            return candidate, _resolve_round(candidate, round_num=round_num)
        except ValueError:
            continue

    raise _round_range_error(
        round_num=round_num,
        source=source,
        session=session,
        manager_session=manager_session,
        state_session=state_session,
    )


def _resolve_round(session: TuningSession, round_num: Optional[int] = None) -> TuningRound:
    if not session.rounds:
        raise ValueError(f"Session {session.session_id} has no rounds")

    if round_num is None:
        completed = [r for r in session.rounds if r.status == "completed"]
        if completed:
            return completed[-1]
        idx = max(0, min(session.current_round, len(session.rounds) - 1))
        return session.rounds[idx]

    if round_num < 0 or round_num >= len(session.rounds):
        raise ValueError(f"Round out of range: {round_num}")
    return session.rounds[round_num]


def _hash_prompt(prompt: str) -> str:
    if not prompt:
        return ""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _list_cases(
    round_state: TuningRound,
    stock_code: Optional[str] = None,
    case_index: Optional[int] = None,
) -> List[BacktestCaseResult]:
    cases = list(round_state.backtest_results)
    if case_index is not None:
        try:
            idx = int(case_index)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid case_index: {case_index}")
        if idx < 0 or idx >= len(cases):
            raise ValueError(
                f"case_index out of range: {idx} (valid range: 0-{max(0, len(cases) - 1)})"
            )
        return [cases[idx]]

    if stock_code:
        matched = [c for c in cases if c.test_case.get("stock_code") == stock_code]
        if not matched:
            raise ValueError(f"Stock case not found in round: {stock_code}")
        return matched
    return cases


def _single_case(
    round_state: TuningRound,
    stock_code: Optional[str] = None,
    case_index: Optional[int] = None,
) -> BacktestCaseResult:
    cases = _list_cases(
        round_state,
        stock_code=stock_code,
        case_index=case_index,
    )
    if len(cases) == 1:
        return cases[0]
    if stock_code:
        raise ValueError(
            f"Multiple cases matched stock_code={stock_code}; please provide case_index"
        )
    raise ValueError("case_index is required when round contains multiple test cases")


def _resolve_case_index(round_state: TuningRound, case: BacktestCaseResult) -> Optional[int]:
    for idx, item in enumerate(round_state.backtest_results):
        if item is case:
            return idx
    return None


def _case_metrics_payload(
    round_state: TuningRound,
    case: BacktestCaseResult,
) -> Dict[str, Any]:
    return {
        "case_index": _resolve_case_index(round_state, case),
        "stock_code": case.test_case.get("stock_code"),
        "label": case.test_case.get("label", ""),
        "status": case.status,
        "total_return": case.total_return,
        "buy_and_hold_return": case.buy_and_hold_return,
        "excess_return": case.excess_return,
        "max_drawdown": case.max_drawdown,
        "composite_score": case.composite_score,
        "metrics": case.metrics,
        "detailed_metrics": case.detailed_metrics,
        "prompt_snapshot": case.prompt_snapshot,
        "detail_available": bool(case.step_records),
        "error": case.error,
    }


def _extract_gap(row: Dict[str, Any]) -> Tuple[float, float]:
    rel = row.get("relative_performance", {}) or {}
    gap = rel.get("asset_gap")
    gap_pct = rel.get("asset_gap_pct")
    if gap is None:
        acct = row.get("account_state", {}) or {}
        asset = float(acct.get("asset", 0.0) or 0.0)
        baseline = float(acct.get("baseline_asset", 0.0) or 0.0)
        gap = asset - baseline
        gap_pct = (gap / baseline * 100.0) if baseline else 0.0
    return float(gap), float(gap_pct or 0.0)


def _stable_hash(payload: Dict[str, Any]) -> str:
    try:
        serialized = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, default=str
        )
    except Exception:
        serialized = str(payload)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _reconstruct_step_input(
    round_state: TuningRound, case: BacktestCaseResult, target: Dict[str, Any]
) -> str:
    """Build a deterministic reconstructed input text from persisted step snapshot."""
    lines: List[str] = []
    lines.append(f"Round: {round_state.round_number}")
    lines.append(f"Stock: {case.test_case.get('stock_code')}")
    lines.append(f"Date: {target.get('date')}")
    lines.append("")
    lines.append("## Market Snapshot")
    lines.append(
        json.dumps(target.get("market_data", {}), ensure_ascii=False, sort_keys=True)
    )
    lines.append("")
    lines.append("## Account Snapshot")
    lines.append(
        json.dumps(target.get("account_state", {}), ensure_ascii=False, sort_keys=True)
    )
    lines.append("")
    lines.append("## Previous Action Context")
    lines.append(json.dumps(target.get("action", {}), ensure_ascii=False, sort_keys=True))
    return "\n".join(lines)


def _fingerprint_check(
    round_state: TuningRound, target: Dict[str, Any]
) -> Tuple[Dict[str, Any], str]:
    """
    Compare persisted input fingerprint against reconstructed fingerprint.

    Returns:
        (fingerprint_check_dict, reconstruction_status)
    """
    persisted = target.get("input_fingerprint", {}) or {}
    if not persisted:
        return {
            "match": False,
            "mismatch_fields": ["input_fingerprint_missing"],
            "persisted": {},
            "reconstructed": {},
        }, "partial_match"

    market_data = target.get("market_data", {}) or {}
    account_state = target.get("account_state", {}) or {}
    action = target.get("action", {}) or {}
    date_val = target.get("date")
    idx_val = target.get("index", target.get("step"))

    reconstructed = {
        "system_prompt_hash": _hash_prompt(round_state.system_prompt or ""),
        "prompt_builder_signature": "llm_prompt_builder_hybrid_v1",
        "data_signature": _stable_hash(
            {"date": date_val, "index": idx_val, "market_data": market_data}
        ),
        "state_signature": _stable_hash(
            {
                "date": date_val,
                "market_data": market_data,
                "account_state": account_state,
                "action": action,
            }
        ),
    }

    mismatch_fields: List[str] = []
    for key, value in reconstructed.items():
        if persisted.get(key) != value:
            mismatch_fields.append(key)

    matched = len(mismatch_fields) == 0
    if matched:
        status = "exact_match"
    elif "prompt_builder_signature" in mismatch_fields:
        status = "version_mismatch"
    else:
        status = "partial_match"

    return {
        "match": matched,
        "mismatch_fields": mismatch_fields,
        "persisted": persisted,
        "reconstructed": reconstructed,
    }, status


def _analyze_underperform(case: BacktestCaseResult, min_consecutive: int = 1) -> Dict[str, Any]:
    if not case.step_records:
        return {
            "first_underperform_step": None,
            "underperform_steps": [],
            "underperform_segments": [],
            "worst_gap_step": None,
            "worst_gap_asset": 0.0,
            "detail_available": False,
        }

    under_steps: List[int] = []
    segments: List[Dict[str, Any]] = []
    worst_step = None
    worst_gap = 0.0
    worst_gap_pct = 0.0

    seg_start = None
    seg_rows: List[Dict[str, Any]] = []
    for row in case.step_records:
        step = int(row.get("step", 0))
        gap, gap_pct = _extract_gap(row)
        if worst_step is None or gap < worst_gap:
            worst_step = step
            worst_gap = gap
            worst_gap_pct = gap_pct

        if gap < 0:
            under_steps.append(step)
            if seg_start is None:
                seg_start = step
                seg_rows = [row]
            else:
                seg_rows.append(row)
        elif seg_start is not None:
            if len(seg_rows) >= min_consecutive:
                gaps = [_extract_gap(r)[0] for r in seg_rows]
                gaps_pct = [_extract_gap(r)[1] for r in seg_rows]
                segments.append({
                    "start_step": seg_start,
                    "end_step": seg_rows[-1].get("step"),
                    "length": len(seg_rows),
                    "max_gap_asset": min(gaps),
                    "max_gap_pct": min(gaps_pct),
                })
            seg_start = None
            seg_rows = []

    if seg_start is not None and len(seg_rows) >= min_consecutive:
        gaps = [_extract_gap(r)[0] for r in seg_rows]
        gaps_pct = [_extract_gap(r)[1] for r in seg_rows]
        segments.append({
            "start_step": seg_start,
            "end_step": seg_rows[-1].get("step"),
            "length": len(seg_rows),
            "max_gap_asset": min(gaps),
            "max_gap_pct": min(gaps_pct),
        })

    return {
        "first_underperform_step": under_steps[0] if under_steps else None,
        "underperform_steps": under_steps,
        "underperform_segments": segments,
        "worst_gap_step": worst_step,
        "worst_gap_asset": worst_gap,
        "worst_gap_pct": worst_gap_pct,
        "detail_available": True,
    }


def get_case_metrics(
    session_id: str,
    round_num: Optional[int] = None,
    stock_code: Optional[str] = None,
    case_index: Optional[int] = None,
) -> Dict[str, Any]:
    _session, round_state = _load_session_and_resolve_round(
        session_id, round_num=round_num
    )
    cases = _list_cases(round_state, stock_code=stock_code, case_index=case_index)
    payload = [_case_metrics_payload(round_state, case) for case in cases]
    if len(payload) == 1:
        return {
            "session_id": session_id,
            "round_num": round_state.round_number,
            "case": payload[0],
        }
    return {
        "session_id": session_id,
        "round_num": round_state.round_number,
        "cases": payload,
    }


def get_underperform_steps(
    session_id: str,
    round_num: Optional[int] = None,
    stock_code: Optional[str] = None,
    case_index: Optional[int] = None,
    min_consecutive: int = 1,
) -> Dict[str, Any]:
    _session, round_state = _load_session_and_resolve_round(
        session_id, round_num=round_num
    )
    case = _single_case(round_state, stock_code=stock_code, case_index=case_index)
    analysis = _analyze_underperform(case, min_consecutive=max(1, min_consecutive))
    return {
        "session_id": session_id,
        "round_num": round_state.round_number,
        "case_index": _resolve_case_index(round_state, case),
        "stock_code": case.test_case.get("stock_code"),
        **analysis,
    }


def get_step_details(
    session_id: str,
    round_num: Optional[int] = None,
    stock_code: Optional[str] = None,
    case_index: Optional[int] = None,
    step: int = 0,
    include_prompt: bool = True,
) -> Dict[str, Any]:
    _session, round_state = _load_session_and_resolve_round(
        session_id, round_num=round_num
    )
    case = _single_case(round_state, stock_code=stock_code, case_index=case_index)
    if not case.step_records:
        raise ValueError("Step details are not available for this case")

    target = None
    for row in case.step_records:
        if int(row.get("step", -1)) == int(step):
            target = row
            break
    if target is None:
        raise ValueError(f"Step not found: {step}")

    prompt = None
    if include_prompt:
        prompt = case.prompt_snapshot.get("full_prompt") or case.prompt_snapshot.get(
            "preview"
        )

    gap, gap_pct = _extract_gap(target)
    reconstructed_input = _reconstruct_step_input(round_state, case, target)
    fingerprint_check, reconstruction_status = _fingerprint_check(round_state, target)
    llm_output = target.get("llm_output", {}) or {}
    llm_raw = llm_output.get("raw_text")
    if llm_raw is None:
        llm_raw = (target.get("output", {}) or {}).get("reasoning")

    persisted_input = (target.get("llm_input", {}) or {}).get("full_text")
    llm_input_full_text = None
    llm_input_source = "disabled"
    if include_prompt:
        if persisted_input:
            llm_input_full_text = str(persisted_input)
            llm_input_source = "persisted"
        else:
            prompt_text = str(prompt or "")
            if prompt_text:
                llm_input_full_text = (
                    f"{prompt_text}\n\n## Step Context\n{reconstructed_input}"
                )
            else:
                llm_input_full_text = reconstructed_input
            llm_input_source = "reconstructed"

    return {
        "session_id": session_id,
        "round_num": round_state.round_number,
        "case_index": _resolve_case_index(round_state, case),
        "stock_code": case.test_case.get("stock_code"),
        "step": target.get("step"),
        "date": target.get("date"),
        "market_data": target.get("market_data", {}),
        "account_state": target.get("account_state", {}),
        "action": target.get("action", {}),
        "input_snapshot": {
            "market_data": target.get("market_data", {}),
            "account_state": target.get("account_state", {}),
            "action": target.get("action", {}),
        },
        "reconstructed_input": reconstructed_input if include_prompt else None,
        "llm_input_full": {
            "text": llm_input_full_text if include_prompt else None,
            "source": llm_input_source,
            "prompt_hash": case.prompt_snapshot.get("sha256"),
            "prompt_truncated": bool(case.prompt_snapshot.get("prompt_truncated", False)),
        },
        "llm_output_full": {
            "raw_text": llm_raw,
            "parsed_action": llm_output.get("parsed_action"),
            "parsed_reasoning": llm_output.get("parsed_reasoning"),
            "parse_status": llm_output.get("parse_status"),
            "parse_note": llm_output.get("parse_note"),
            "raw_text_truncated": bool(llm_output.get("raw_text_truncated", False)),
        },
        "fingerprint_check": fingerprint_check,
        "reconstruction_status": reconstruction_status,
        "llm": {
            "reasoning": llm_output.get("parsed_reasoning")
            or (target.get("output", {}) or {}).get("reasoning"),
            "prompt": prompt,
            "prompt_hash": case.prompt_snapshot.get("sha256"),
        },
        "benchmark": {
            "baseline_asset": (target.get("account_state", {}) or {}).get("baseline_asset"),
            "asset_gap": gap,
            "asset_gap_pct": gap_pct,
            "is_underperform": gap < 0,
        },
    }


def compare_sessions_and_prompts(
    session_id: str,
    round_num: Optional[int] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    current, current_round = _load_session_and_resolve_round(
        session_id, round_num=round_num
    )

    all_sessions = get_tuning_session_manager().list_all_sessions()
    valid = [s for s in all_sessions if s.best_score != float("-inf")]
    valid.sort(key=lambda s: s.best_score, reverse=True)

    rank = None
    for idx, sess in enumerate(valid, start=1):
        if sess.session_id == session_id:
            rank = idx
            break

    global_best = valid[0] if valid else None
    top_rows = []
    for sess in valid[:max(1, top_k)]:
        top_rows.append({
            "session_id": sess.session_id,
            "best_score": sess.best_score,
            "best_round": sess.best_round,
            "best_prompt_hash": _hash_prompt(sess.best_prompt),
            "best_prompt_length": len(sess.best_prompt or ""),
            "created_at": sess.created_at,
            "updated_at": sess.updated_at,
        })

    round_rows = []
    for r in current.rounds:
        prompt = r.system_prompt or ""
        round_rows.append({
            "round": r.round_number,
            "avg_composite_score": r.avg_composite_score,
            "avg_excess_return": r.avg_excess_return,
            "avg_absolute_return": r.avg_absolute_return,
            "avg_max_drawdown": r.avg_max_drawdown,
            "prompt_hash": _hash_prompt(prompt),
            "prompt_length": len(prompt),
        })

    return {
        "session_id": session_id,
        "current_round": {
            "round": current_round.round_number,
            "avg_composite_score": current_round.avg_composite_score,
            "avg_excess_return": current_round.avg_excess_return,
            "avg_absolute_return": current_round.avg_absolute_return,
            "avg_max_drawdown": current_round.avg_max_drawdown,
            "prompt_hash": _hash_prompt(current_round.system_prompt or ""),
            "prompt_length": len(current_round.system_prompt or ""),
        },
        "current_best": {
            "best_score": current.best_score,
            "best_round": current.best_round,
            "best_prompt_hash": _hash_prompt(current.best_prompt or ""),
            "best_prompt_length": len(current.best_prompt or ""),
        },
        "global_rank": rank,
        "global_best": {
            "session_id": global_best.session_id if global_best else None,
            "best_score": global_best.best_score if global_best else None,
            "score_delta": (current.best_score - global_best.best_score) if global_best else None,
        },
        "top_sessions": top_rows,
        "intra_session_rounds": round_rows,
    }


def build_judge_context_summary(session_id: str, round_num: Optional[int] = None) -> str:
    """
    Build concise analytical context to append into Judge prompt.
    """
    session, round_state = _load_session_and_resolve_round(
        session_id, round_num=round_num
    )

    lines = []
    lines.append("## MCP分析摘要")
    lines.append(f"- 会话: {session.session_id}, 轮次: {round_state.round_number + 1}")

    for case in round_state.backtest_results[:3]:
        if case.status != "completed":
            lines.append(
                f"- {case.test_case.get('stock_code', 'N/A')}: 回测失败 ({case.error or 'unknown'})"
            )
            continue
        under = _analyze_underperform(case, min_consecutive=1)
        lines.append(
            f"- {case.test_case.get('stock_code', 'N/A')}: "
            f"超额={case.excess_return:.2f}%, "
            f"首次跑输step={under.get('first_underperform_step')}, "
            f"最差偏离step={under.get('worst_gap_step')}, "
            f"最差资产差={under.get('worst_gap_asset', 0.0):.2f}"
        )

    comp = compare_sessions_and_prompts(session_id, round_num=round_state.round_number, top_k=3)
    lines.append(
        f"- 历史排名: {comp.get('global_rank')} / {len(comp.get('top_sessions', []))} (Top样本视图)"
    )
    gb = comp.get("global_best", {})
    if gb.get("session_id"):
        lines.append(
            f"- 与历史最佳差距: session={gb.get('session_id')}, score_delta={gb.get('score_delta'):.6f}"
        )
    return "\n".join(lines)
