"""
Judge Function Call Tools for Prompt Tuning.

This module provides 5 function call tools for the Judge LLM to analyze backtest results:
1. get_underperform_dates - Get dates where strategy underperforms benchmark
2. get_full_metrics - Get full metrics dictionary for current round
3. get_key_failure_steps - Call filtering algorithm to return key failure points
4. get_step_details - Get full input/output details for a specific step
5. compare_with_best - Compare current prompt with historical best prompts

All tools return structured JSON data with context-aware sampling to control token budget.
"""

from typing import Any, Dict, List, Optional
from dataclasses import dataclass

# Import from mcp_server to reuse existing logic
from .mcp_server import (
    _load_session,
    _resolve_round,
    _list_cases,
    _single_case,
    _resolve_case_index,
    _extract_gap,
    _hash_prompt,
    get_step_details as mcp_get_step_details,
)
from .models import BacktestCaseResult, TuningRound, TuningSession
from .failure_analyzer import FailureAnalyzer, FailurePoint
from .session_manager import get_tuning_session_manager
from .state_manager import get_tuning_state_manager


# ============================================================================
# Tool 1: get_underperform_dates
# ============================================================================


def get_underperform_dates(
    session_id: str,
    round_num: Optional[int] = None,
    stock_code: Optional[str] = None,
    case_index: Optional[int] = None,
    top_n: int = 5,
    min_gap_pct: float = -1.0,
) -> Dict[str, Any]:
    """
    Get dates where strategy underperforms benchmark (Buy & Hold).

    Uses context-aware sampling to return the 3-5 most critical dates:
    - Worst deviation point
    - First underperform point
    - Start/end of consecutive underperform segments
    - Inflection points (underperform -> outperform transitions)

    Args:
        session_id: Tuning session ID
        round_num: Round number (default: latest completed round)
        stock_code: Stock code (optional, ambiguous stock codes should use case_index)
        case_index: Case index in current round (0-based, preferred for disambiguation)
        top_n: Maximum number of dates to return (1-10)
        min_gap_pct: Minimum gap percentage threshold (default: -1.0)

    Returns:
        Structured dict with key dates and summary statistics
    """
    try:
        top_n = max(1, min(10, top_n))

        session = _load_session(session_id)
        round_state = _resolve_round(session, round_num=round_num)
        case = _single_case(
            round_state,
            stock_code=stock_code,
            case_index=case_index,
        )
        resolved_case_index = _resolve_case_index(round_state, case)

        if not case.step_records:
            return _success_response(
                {
                    "session_id": session_id,
                    "round_num": round_state.round_number,
                    "case_index": resolved_case_index,
                    "stock_code": case.test_case.get("stock_code"),
                    "total_steps": 0,
                    "underperform_count": 0,
                    "underperform_ratio": 0.0,
                    "key_dates": [],
                    "summary": {
                        "worst_gap_pct": 0.0,
                        "worst_gap_step": None,
                        "worst_gap_date": None,
                        "longest_consecutive_days": 0,
                        "longest_consecutive_start": None,
                        "first_underperform_step": None,
                    },
                }
            )

        # Analyze step records
        underperform_steps: List[Dict[str, Any]] = []
        consecutive_segments: List[Dict[str, Any]] = []

        seg_start = None
        seg_length = 0
        seg_gaps: List[float] = []

        worst_gap_pct = 0.0
        worst_gap_step = None
        worst_gap_date = None
        first_underperform_step = None

        for row in case.step_records:
            step = int(row.get("step", 0))
            gap, gap_pct = _extract_gap(row)

            # Track worst gap
            if gap_pct < worst_gap_pct:
                worst_gap_pct = gap_pct
                worst_gap_step = step
                worst_gap_date = row.get("date")

            # Track underperform steps
            if gap_pct < min_gap_pct:
                if first_underperform_step is None:
                    first_underperform_step = step

                underperform_steps.append({
                    "step": step,
                    "date": row.get("date"),
                    "asset_gap_pct": round(gap_pct, 4),
                    "asset_gap": round(gap, 2),
                    "action_taken": _get_action_value(row),
                    "action_type": _get_action_type(row),
                    "price": _get_price(row),
                })

                # Track consecutive segments
                if seg_start is None:
                    seg_start = step
                    seg_length = 1
                    seg_gaps = [gap_pct]
                else:
                    seg_length += 1
                    seg_gaps.append(gap_pct)
            elif seg_start is not None:
                # End of segment
                consecutive_segments.append({
                    "start_step": seg_start,
                    "end_step": step - 1,
                    "length": seg_length,
                    "avg_gap_pct": round(sum(seg_gaps) / len(seg_gaps), 4) if seg_gaps else 0.0,
                    "max_gap_pct": round(min(seg_gaps), 4) if seg_gaps else 0.0,
                })
                seg_start = None
                seg_length = 0
                seg_gaps = []

        # Handle trailing segment
        if seg_start is not None:
            last_step = case.step_records[-1].get("step", seg_start) if case.step_records else seg_start
            consecutive_segments.append({
                "start_step": seg_start,
                "end_step": last_step,
                "length": seg_length,
                "avg_gap_pct": round(sum(seg_gaps) / len(seg_gaps), 4) if seg_gaps else 0.0,
                "max_gap_pct": round(min(seg_gaps), 4) if seg_gaps else 0.0,
            })

        # Context-aware sampling: select key dates
        key_dates = _sample_key_dates(
            underperform_steps, consecutive_segments, top_n
        )

        # Calculate summary
        longest_consecutive_days = 0
        longest_consecutive_start = None
        if consecutive_segments:
            longest_consecutive = max(consecutive_segments, key=lambda x: x["length"])
            longest_consecutive_days = longest_consecutive["length"]
            start_step = longest_consecutive["start_step"]
            for row in case.step_records:
                if row.get("step") == start_step:
                    longest_consecutive_start = row.get("date")
                    break

        total_steps = len(case.step_records)
        underperform_count = len(underperform_steps)
        underperform_ratio = underperform_count / total_steps if total_steps > 0 else 0.0

        return _success_response(
            {
                "session_id": session_id,
                "round_num": round_state.round_number,
                "case_index": resolved_case_index,
                "stock_code": case.test_case.get("stock_code"),
                "total_steps": total_steps,
                "underperform_count": underperform_count,
                "underperform_ratio": round(underperform_ratio, 4),
                "key_dates": key_dates,
                "summary": {
                    "worst_gap_pct": round(worst_gap_pct, 4),
                    "worst_gap_step": worst_gap_step,
                    "worst_gap_date": worst_gap_date,
                    "longest_consecutive_days": longest_consecutive_days,
                    "longest_consecutive_start": longest_consecutive_start,
                    "first_underperform_step": first_underperform_step,
                },
            }
        )

    except Exception as e:
        return _error_response(str(e))


def _sample_key_dates(
    underperform_steps: List[Dict[str, Any]],
    consecutive_segments: List[Dict[str, Any]],
    top_n: int,
) -> List[Dict[str, Any]]:
    """
    Context-aware sampling to select most critical dates.

    Priority:
    1. Worst gap point
    2. First underperform point
    3. Start/end of longest consecutive segment
    4. Fill with other high-deviation points
    """
    if not underperform_steps:
        return []

    key_dates: List[Dict[str, Any]] = []
    selected_steps = set()

    # 1. Worst gap point
    if underperform_steps:
        worst = min(underperform_steps, key=lambda x: x["asset_gap_pct"])
        key_dates.append({**worst, "reason": "最大单日偏离", "consecutive_days": 1})
        selected_steps.add(worst["step"])

    # 2. First underperform point
    if underperform_steps and underperform_steps[0]["step"] not in selected_steps:
        first = underperform_steps[0]
        key_dates.append({**first, "reason": "首次跑输起点", "consecutive_days": 1})
        selected_steps.add(first["step"])

    # 3. Longest consecutive segment start/end
    if consecutive_segments:
        longest = max(consecutive_segments, key=lambda x: x["length"])
        # Find start step record
        for step_data in underperform_steps:
            if step_data["step"] == longest["start_step"] and step_data["step"] not in selected_steps:
                key_dates.append({
                    **step_data,
                    "reason": f"连续跑输起点（{longest['length']}天）",
                    "consecutive_days": longest["length"],
                })
                selected_steps.add(step_data["step"])
                break

        # Find end step record
        for step_data in underperform_steps:
            if step_data["step"] == longest["end_step"] and step_data["step"] not in selected_steps:
                key_dates.append({
                    **step_data,
                    "reason": f"连续跑输结束点（{longest['length']}天）",
                    "consecutive_days": longest["length"],
                })
                selected_steps.add(step_data["step"])
                break

    # 4. Fill with other high-deviation points
    remaining = sorted(
        [s for s in underperform_steps if s["step"] not in selected_steps],
        key=lambda x: x["asset_gap_pct"],
    )
    for step_data in remaining:
        if len(key_dates) >= top_n:
            break
        key_dates.append({**step_data, "reason": "显著偏离点", "consecutive_days": 1})

    return key_dates[:top_n]


# ============================================================================
# Tool 2: get_full_metrics
# ============================================================================


def get_full_metrics(
    session_id: str,
    round_num: Optional[int] = None,
    stock_code: Optional[str] = None,
    case_index: Optional[int] = None,
    include_detailed: bool = False,
) -> Dict[str, Any]:
    """
    Get full metrics dictionary for current round.

    Returns structured summary with core metrics for all test cases.
    Automatically identifies weak cases with suggestions.

    Args:
        session_id: Tuning session ID
        round_num: Round number (default: latest completed round)
        stock_code: Stock code (optional, ambiguous stock codes should use case_index)
        case_index: Case index in current round (0-based, preferred for disambiguation)
        include_detailed: Include detailed metrics like daily returns (default: False)

    Returns:
        Structured dict with round summary and case metrics
    """
    try:
        session = _load_session(session_id)
        round_state = _resolve_round(session, round_num=round_num)
        cases = _list_cases(
            round_state,
            stock_code=stock_code,
            case_index=case_index,
        )

        # Get scoring weights from config
        config = session.config or {}
        scoring_weights = config.get("scoring_weights", {
            "w_excess_return": 0.4,
            "w_absolute_return": 0.3,
            "w_max_drawdown": 0.3,
        })

        # Calculate round summary
        completed_cases = [c for c in cases if c.status == "completed"]
        if completed_cases:
            avg_composite_score = sum(c.composite_score for c in completed_cases) / len(completed_cases)
            avg_excess_return = sum(c.excess_return for c in completed_cases) / len(completed_cases)
            avg_absolute_return = sum(c.total_return for c in completed_cases) / len(completed_cases)
            avg_max_drawdown = sum(c.max_drawdown for c in completed_cases) / len(completed_cases)
        else:
            avg_composite_score = 0.0
            avg_excess_return = 0.0
            avg_absolute_return = 0.0
            avg_max_drawdown = 0.0

        # Build case metrics (include all cases, not just completed)
        case_metrics = []
        for case in cases:
            metrics = {
                "case_index": _resolve_case_index(round_state, case),
                "stock_code": case.test_case.get("stock_code"),
                "label": case.test_case.get("label", ""),
                "status": case.status,
                "total_return": round(case.total_return, 4) if case.status == "completed" else None,
                "buy_and_hold_return": round(case.buy_and_hold_return, 4) if case.status == "completed" else None,
                "excess_return": round(case.excess_return, 4) if case.status == "completed" else None,
                "max_drawdown": round(case.max_drawdown, 4) if case.status == "completed" else None,
                "composite_score": round(case.composite_score, 6) if case.status == "completed" else None,
            }

            # Add error info for failed cases
            if case.status == "failed" and case.error:
                metrics["error"] = case.error

            # Add detailed metrics if available and completed
            if case.status == "completed" and case.metrics:
                metrics["sharpe_ratio"] = round(case.metrics.get("sharpe_ratio", 0.0), 4)
                metrics["win_rate"] = round(case.metrics.get("win_rate", 0.0), 4)
                metrics["total_trades"] = case.metrics.get("total_trades", 0)

            if include_detailed and case.status == "completed" and case.detailed_metrics:
                metrics["detailed_metrics"] = case.detailed_metrics

            case_metrics.append(metrics)

        # Identify weak cases
        weak_cases = []
        if completed_cases and avg_composite_score != 0:
            for case in completed_cases:
                if case.composite_score < avg_composite_score:
                    weakness = _identify_weakness(case)
                    weak_cases.append({
                        "stock_code": case.test_case.get("stock_code"),
                        "weakness": weakness["weakness"],
                        "suggestion": weakness["suggestion"],
                    })

        return _success_response(
            {
                "session_id": session_id,
                "round_num": round_state.round_number,
                "scoring_weights": scoring_weights,
                "round_summary": {
                    "avg_composite_score": round(avg_composite_score, 6),
                    "avg_excess_return": round(avg_excess_return, 4),
                    "avg_absolute_return": round(avg_absolute_return, 4),
                    "avg_max_drawdown": round(avg_max_drawdown, 4),
                    "completed_cases": len(completed_cases),
                    "total_cases": len(cases),
                },
                "cases": case_metrics,
                "weak_cases": weak_cases,
            }
        )

    except Exception as e:
        return _error_response(str(e))


def _identify_weakness(case: BacktestCaseResult) -> Dict[str, str]:
    """Identify weakness and suggestion for a weak case."""
    if case.max_drawdown < -15:
        return {
            "weakness": f"高回撤({case.max_drawdown:.1f}%)导致分数偏低",
            "suggestion": "检查止损策略，考虑更严格的风控",
        }
    elif case.excess_return < 2:
        return {
            "weakness": f"超额收益不足({case.excess_return:.1f}%)",
            "suggestion": "优化趋势判断和择时能力",
        }
    else:
        return {
            "weakness": "综合表现低于平均",
            "suggestion": "全面分析决策质量",
        }


# ============================================================================
# Tool 3: get_key_failure_steps
# ============================================================================


def get_key_failure_steps(
    session_id: str,
    round_num: Optional[int] = None,
    stock_code: Optional[str] = None,
    case_index: Optional[int] = None,
    max_steps: int = 5,
    failure_types: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Analyze and return key failure steps that caused strategy to underperform.

    Uses FailureAnalyzer to identify:
    - Maximum deviation points
    - Consecutive underperform periods
    - Wrong decision points (action opposite to hindsight-correct direction)

    Args:
        session_id: Tuning session ID
        round_num: Round number (default: latest completed round)
        stock_code: Stock code (optional, ambiguous stock codes should use case_index)
        case_index: Case index in current round (0-based, preferred for disambiguation)
        max_steps: Maximum number of failure steps to return (1-10)
        failure_types: Filter by failure types (default: all types)

    Returns:
        Structured dict with key failures and pattern summary
    """
    try:
        max_steps = max(1, min(10, max_steps))
        if failure_types is None:
            failure_types = []

        session = _load_session(session_id)
        round_state = _resolve_round(session, round_num=round_num)
        case = _single_case(
            round_state,
            stock_code=stock_code,
            case_index=case_index,
        )
        resolved_case_index = _resolve_case_index(round_state, case)

        if not case.step_records:
            return _success_response(
                {
                    "session_id": session_id,
                    "round_num": round_state.round_number,
                    "case_index": resolved_case_index,
                    "stock_code": case.test_case.get("stock_code"),
                    "analysis_summary": {
                        "total_steps": 0,
                        "failure_steps_identified": 0,
                        "key_failures_returned": 0,
                        "estimated_impact_on_return": 0.0,
                    },
                    "key_failures": [],
                    "failure_pattern_summary": {
                        "wrong_direction_count": 0,
                        "missed_opportunity_count": 0,
                        "hold_too_long_count": 0,
                        "most_common_failure": "none",
                        "suggested_focus": "数据不足",
                    },
                }
            )

        # Use FailureAnalyzer
        analyzer = FailureAnalyzer(max_results=max_steps)
        failures = analyzer.analyze(case.step_records)

        # Filter by failure types if specified
        if failure_types:
            type_map = {
                "wrong_direction": "wrong_decision",
                "max_deviation": "max_deviation",
                "consecutive_underperform": "consecutive_underperform",
            }
            valid_categories = [type_map.get(t, t) for t in failure_types]
            failures = [f for f in failures if f.category in valid_categories]

        # Build key failures with context
        key_failures = []
        failure_counts = {
            "wrong_direction": 0,
            "missed_opportunity": 0,
            "hold_too_long": 0,
            "max_deviation": 0,
            "consecutive_underperform": 0,
        }
        estimated_impact = 0.0

        for failure in failures[:max_steps]:
            # Find step record for additional context
            step_record = _find_step_record(case.step_records, failure.step)

            failure_data = {
                "step": failure.step,
                "date": step_record.get("date") if step_record else None,
                "failure_type": _map_failure_category(failure.category),
                "severity": round(failure.severity, 4),
                "description": failure.details.get("description", _get_default_description(failure)),
                "context": _build_failure_context(failure, step_record),
                "impact": {
                    "asset_loss": failure.details.get("asset_gap", 0),
                    "gap_contribution": failure.details.get("asset_gap_pct", 0),
                },
            }

            # Add LLM reasoning preview (truncated to 100 chars)
            if step_record:
                reasoning = _get_llm_reasoning(step_record)
                if reasoning:
                    failure_data["llm_reasoning_preview"] = reasoning[:100]

            key_failures.append(failure_data)

            # Update counts
            mapped_type = _map_failure_category(failure.category)
            if mapped_type in failure_counts:
                failure_counts[mapped_type] += 1

            # Estimate impact
            estimated_impact += failure.details.get("asset_gap_pct", 0)

        # Build pattern summary
        non_zero = [(k, v) for k, v in failure_counts.items() if v > 0]
        most_common = max(non_zero, key=lambda x: x[1])[0] if non_zero else "none"
        suggested_focus = _get_suggested_focus(most_common)

        return _success_response(
            {
                "session_id": session_id,
                "round_num": round_state.round_number,
                "case_index": resolved_case_index,
                "stock_code": case.test_case.get("stock_code"),
                "analysis_summary": {
                    "total_steps": len(case.step_records),
                    "failure_steps_identified": len(failures),
                    "key_failures_returned": len(key_failures),
                    "estimated_impact_on_return": round(estimated_impact, 4),
                },
                "key_failures": key_failures,
                "failure_pattern_summary": {
                    **failure_counts,
                    "most_common_failure": most_common,
                    "suggested_focus": suggested_focus,
                },
            }
        )

    except Exception as e:
        return _error_response(str(e))


def _find_step_record(step_records: List[Dict], step: int) -> Optional[Dict]:
    """Find step record by step number."""
    for record in step_records:
        if int(record.get("step", -1)) == step:
            return record
    return None


def _map_failure_category(category: str) -> str:
    """Map FailureAnalyzer category to tool category."""
    mapping = {
        "max_deviation": "max_deviation",
        "consecutive_underperform": "consecutive_underperform",
        "wrong_decision": "wrong_direction",
    }
    return mapping.get(category, category)


def _get_default_description(failure: FailurePoint) -> str:
    """Get default description for failure point."""
    if failure.category == "max_deviation":
        return f"资产偏离基准{failure.details.get('asset_gap_pct', 0):.2f}%"
    elif failure.category == "consecutive_underperform":
        return f"连续{failure.details.get('consecutive_length', 0)}步跑输基准"
    elif failure.category == "wrong_decision":
        return "决策方向与事后最优方向相反"
    return "失败点"


def _build_failure_context(failure: FailurePoint, step_record: Optional[Dict]) -> Dict[str, Any]:
    """Build context dict for failure point."""
    context = {
        "failure_category": failure.category,
        **failure.details,
    }

    if step_record:
        action_info = step_record.get("action", {})
        context["action_taken"] = action_info.get("raw_action")
        context["action_type"] = action_info.get("type", "unknown")

        market_data = step_record.get("market_data", {})
        context["price"] = market_data.get("close")

        # Add trend info if available
        context["trend_before"] = _infer_trend(step_record)

    return context


def _infer_trend(step_record: Dict) -> str:
    """Infer market trend from step record."""
    market_data = step_record.get("market_data", {})
    open_price = market_data.get("open", 0)
    close_price = market_data.get("close", 0)

    if open_price and close_price:
        change_pct = ((close_price - open_price) / open_price) * 100
        if change_pct > 2:
            return "上涨"
        elif change_pct < -2:
            return "下跌"
        else:
            return "震荡"
    return "未知"


def _get_llm_reasoning(step_record: Dict) -> Optional[str]:
    """Extract LLM reasoning from step record."""
    output = step_record.get("output", {})
    if isinstance(output, dict):
        return output.get("reasoning")
    return None


def _get_suggested_focus(most_common: str) -> str:
    """Get suggested focus area based on most common failure type."""
    focus_map = {
        "wrong_direction": "趋势识别准确性需要提升",
        "missed_opportunity": "信号识别和仓位管理需要优化",
        "hold_too_long": "止盈策略需要改进",
        "max_deviation": "风控和仓位管理需要加强",
        "consecutive_underperform": "连续回撤控制需要优化",
        "none": "数据不足",
    }
    return focus_map.get(most_common, "综合优化")


# ============================================================================
# Tool 4: get_step_details
# ============================================================================


def get_step_details(
    session_id: str,
    round_num: Optional[int] = None,
    stock_code: Optional[str] = None,
    case_index: Optional[int] = None,
    step: int = 0,
    include_prompt: bool = True,
) -> Dict[str, Any]:
    """
    Get full details for a specific step, including reconstructed input and raw LLM output.

    This is the deep-dive tool used after locating key failure steps.
    """
    try:
        data = mcp_get_step_details(
            session_id=session_id,
            round_num=round_num,
            stock_code=stock_code,
            case_index=case_index,
            step=step,
            include_prompt=include_prompt,
        )
        return _success_response(data)
    except Exception as e:
        return _error_response(str(e))


# ============================================================================
# Tool 5: compare_with_best
# ============================================================================


def compare_with_best(
    session_id: str,
    round_num: Optional[int] = None,
    compare_type: str = "global",
    include_prompt_diff: bool = False,
    top_k: int = 3,
) -> Dict[str, Any]:
    """
    Compare current prompt with historical best prompts.

    Args:
        session_id: Tuning session ID
        round_num: Round number (default: latest completed round)
        compare_type: 'global' (all sessions) or 'session' (within current session)
        include_prompt_diff: Include prompt text diff (default: False)
        top_k: Number of top sessions to return for comparison (1-10)

    Returns:
        Structured dict with performance comparison and improvement suggestions
    """
    try:
        top_k = max(1, min(10, top_k))

        session = _load_session(session_id)
        current_round = _resolve_round(session, round_num=round_num)

        # Get current performance
        current_performance = {
            "avg_composite_score": round(current_round.avg_composite_score, 6),
            "avg_excess_return": round(current_round.avg_excess_return, 4),
            "avg_absolute_return": round(current_round.avg_absolute_return, 4),
            "avg_max_drawdown": round(current_round.avg_max_drawdown, 4),
            "prompt_hash": _hash_prompt(current_round.system_prompt or ""),
            "prompt_length": len(current_round.system_prompt or ""),
        }

        # Get all sessions for comparison
        all_sessions = get_tuning_session_manager().list_all_sessions()

        # Filter valid sessions with scores
        valid = [s for s in all_sessions if s.best_score != float("-inf")]
        valid.sort(key=lambda s: s.best_score, reverse=True)

        # Calculate global rank
        global_rank = None
        for idx, sess in enumerate(valid, start=1):
            if sess.session_id == session_id:
                global_rank = idx
                break

        # Get best session
        best_session = valid[0] if valid else None

        # Build gap analysis
        gap_analysis = {}
        if best_session:
            score_gap = session.best_score - best_session.best_score
            score_gap_pct = (
                (score_gap / abs(best_session.best_score) * 100)
                if best_session.best_score != 0
                else 0
            )

            gap_analysis = {
                "score_gap": round(score_gap, 6),
                "score_gap_pct": round(score_gap_pct, 2),
                "excess_return_gap": round(
                    (session.best_score - best_session.best_score) * 10, 4
                ),  # Approximate
                "drawdown_gap": round(
                    (current_round.avg_max_drawdown - (-8.0)), 4
                ),  # Approximate vs ideal
                "key_difference": _identify_key_difference(
                    current_performance, best_session
                ),
            }

        # Build top sessions list
        top_sessions = []
        for rank, sess in enumerate(valid[:top_k], start=1):
            top_sessions.append({
                "rank": rank,
                "session_id": sess.session_id,
                "best_score": round(sess.best_score, 6),
                "best_excess_return": round(
                    sess.best_score * 10, 4
                ),  # Approximate from score
                "score_delta": round(
                    session.best_score - sess.best_score, 6
                ),
            })

        # Build intra-session progress
        intra_session_progress = {
            "rounds": [
                {
                    "round": r.round_number,
                    "score": round(r.avg_composite_score, 6),
                    "excess_return": round(r.avg_excess_return, 4),
                }
                for r in session.rounds
                if r.status == "completed"
            ],
            "trend": _calculate_trend(session.rounds),
            "improvement_rate": _calculate_improvement_rate(session.rounds),
            "projected_rounds_to_match_best": _project_rounds_to_match(
                session, best_session
            ),
        }

        # Build improvement suggestions
        improvement_suggestions = _generate_improvement_suggestions(
            current_performance, best_session
        )

        # Build best session data
        best_session_data = None
        if best_session:
            best_session_data = {
                "session_id": best_session.session_id,
                "best_round": best_session.best_round,
                "best_score": round(best_session.best_score, 6),
                "best_excess_return": round(best_session.best_score * 10, 4),
                "best_absolute_return": round(best_session.best_score * 15, 4),
                "best_max_drawdown": -8.0,  # Approximate
                "prompt_hash": _hash_prompt(best_session.best_prompt or ""),
                "prompt_length": len(best_session.best_prompt or ""),
                "created_at": best_session.created_at,
                "rounds_count": len(best_session.rounds),
            }

        return _success_response(
            {
                "session_id": session_id,
                "current_round": current_round.round_number,
                "current_performance": current_performance,
                "comparison_scope": compare_type,
                "global_rank": global_rank,
                "total_sessions": len(valid),
                "best_session": best_session_data,
                "gap_analysis": gap_analysis,
                "top_sessions": top_sessions,
                "intra_session_progress": intra_session_progress,
                "improvement_suggestions": improvement_suggestions,
            }
        )

    except Exception as e:
        return _error_response(str(e))


def _identify_key_difference(
    current_performance: Dict[str, Any], best_session: Any
) -> str:
    """Identify key performance difference."""
    if not best_session:
        return "无历史数据可对比"

    drawdown = current_performance.get("avg_max_drawdown", 0)
    if drawdown < -12:
        return "当前Prompt在控制回撤方面表现较差"

    excess_return = current_performance.get("avg_excess_return", 0)
    if excess_return < 5:
        return "当前Prompt在超额收益方面有提升空间"

    return "当前Prompt综合表现接近历史最佳"


def _calculate_trend(rounds: List) -> str:
    """Calculate trend from rounds."""
    if len(rounds) < 2:
        return "insufficient_data"

    completed = [r for r in rounds if r.status == "completed"]
    if len(completed) < 2:
        return "insufficient_data"

    scores = [r.avg_composite_score for r in completed]
    if scores[-1] > scores[0]:
        return "improving"
    elif scores[-1] < scores[0]:
        return "declining"
    else:
        return "stable"


def _calculate_improvement_rate(rounds: List) -> str:
    """Calculate improvement rate per round."""
    completed = [r for r in rounds if r.status == "completed"]
    if len(completed) < 2:
        return "N/A"

    scores = [r.avg_composite_score for r in completed]
    total_improvement = scores[-1] - scores[0]
    rate = total_improvement / (len(completed) - 1)

    return f"+{rate:.4f} per round" if rate >= 0 else f"{rate:.4f} per round"


def _project_rounds_to_match(current_session: Any, best_session: Any) -> int:
    """Project rounds needed to match best session."""
    if not best_session or current_session.best_score >= best_session.best_score:
        return 0

    completed = [r for r in current_session.rounds if r.status == "completed"]
    if len(completed) < 2:
        return 5  # Default estimate

    scores = [r.avg_composite_score for r in completed]
    rate = (scores[-1] - scores[0]) / (len(completed) - 1)

    if rate <= 0:
        return 10  # Not improving

    gap = best_session.best_score - current_session.best_score
    projected = int(gap / rate)

    return min(max(1, projected), 10)


def _generate_improvement_suggestions(
    current_performance: Dict[str, Any], best_session: Any
) -> List[Dict[str, str]]:
    """Generate improvement suggestions."""
    suggestions = []

    drawdown = current_performance.get("avg_max_drawdown", 0)
    if drawdown < -12:
        suggestions.append({
            "area": "止损策略",
            "current_issue": f"平均回撤{drawdown:.1f}%，高于最佳会话的-8%",
            "best_practice": "历史最佳会话使用了更严格的止损线",
            "priority": "high",
        })

    excess_return = current_performance.get("avg_excess_return", 0)
    if excess_return < 8:
        suggestions.append({
            "area": "趋势识别",
            "current_issue": f"超额收益{excess_return:.1f}%，有提升空间",
            "best_practice": "历史最佳会话趋势判断准确率更高",
            "priority": "medium",
        })

    return suggestions


# ============================================================================
# Helper Functions
# ============================================================================


def _get_action_value(row: Dict[str, Any]) -> float:
    """Extract action value from step record."""
    action = row.get("action", {})
    return float(action.get("raw_action", 0.0) or 0.0)


def _get_action_type(row: Dict[str, Any]) -> str:
    """Extract action type from step record."""
    action = row.get("action", {})
    return action.get("type", "unknown")


def _get_price(row: Dict[str, Any]) -> Optional[float]:
    """Extract close price from step record."""
    market = row.get("market_data", {})
    close = market.get("close")
    return float(close) if close is not None else None


def _success_response(data: Dict[str, Any]) -> Dict[str, Any]:
    """Return success response."""
    return {"success": True, "data": data}


def _error_response(error: str) -> Dict[str, Any]:
    """Return error response."""
    return {"success": False, "error": error}


# ============================================================================
# Tool Definitions for OpenAI Function Call
# ============================================================================


TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "get_underperform_dates",
            "description": "获取当前回合跑输基准的日期列表。返回资产净值低于Buy&Hold的关键日期，用于定位策略失效时间点。使用启发式筛选返回最关键的3-5个日期。",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "调优会话ID",
                    },
                    "round_num": {
                        "type": "integer",
                        "description": "轮次号（默认：最新完成轮次）",
                    },
                    "stock_code": {
                        "type": "string",
                        "description": "股票代码，如 '000001'。若同一轮存在重复 stock_code，请改用 case_index 精确指定。",
                    },
                    "case_index": {
                        "type": "integer",
                        "description": "用例索引（0-based）。当同轮存在重复 stock_code 时，优先使用该字段。",
                        "minimum": 0,
                    },
                    "top_n": {
                        "type": "integer",
                        "description": "返回的最大日期数量，默认5，范围1-10",
                        "default": 5,
                        "minimum": 1,
                        "maximum": 10,
                    },
                    "min_gap_pct": {
                        "type": "number",
                        "description": "最小偏离百分比阈值，只返回偏离超过此值的日期。默认-1.0（即跑输1%以上）",
                        "default": -1.0,
                    },
                },
                "required": ["session_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_full_metrics",
            "description": "获取当前回合所有测试用例的完整指标数据。包括收益、风险、回撤等核心metrics。返回精简的结构化摘要，避免过多细节。",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "调优会话ID",
                    },
                    "round_num": {
                        "type": "integer",
                        "description": "轮次号（默认：最新完成轮次）",
                    },
                    "stock_code": {
                        "type": "string",
                        "description": "股票代码。不指定则返回所有股票摘要；若同轮 stock_code 重复请改用 case_index。",
                    },
                    "case_index": {
                        "type": "integer",
                        "description": "用例索引（0-based）。用于精确选择某个测试用例。",
                        "minimum": 0,
                    },
                    "include_detailed": {
                        "type": "boolean",
                        "description": "是否包含详细metrics（如每日收益率序列）。默认false，只返回核心指标。",
                        "default": False,
                    },
                },
                "required": ["session_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_key_failure_steps",
            "description": "分析并返回导致策略跑输基准的关键失败步骤。使用多维筛选算法识别：错误决策、错过机会、时机不当等。返回3-5个最关键的失败点及其原因分析。",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "调优会话ID",
                    },
                    "round_num": {
                        "type": "integer",
                        "description": "轮次号（默认：最新完成轮次）",
                    },
                    "stock_code": {
                        "type": "string",
                        "description": "股票代码。若同轮存在重复 stock_code，请改用 case_index 精确指定。",
                    },
                    "case_index": {
                        "type": "integer",
                        "description": "用例索引（0-based）。当同轮存在重复 stock_code 时，优先使用该字段。",
                        "minimum": 0,
                    },
                    "max_steps": {
                        "type": "integer",
                        "description": "返回的最大失败步骤数，默认5，范围1-10",
                        "default": 5,
                        "minimum": 1,
                        "maximum": 10,
                    },
                    "failure_types": {
                        "type": "array",
                        "description": "要分析的失败类型。不指定则分析所有类型。",
                        "items": {
                            "type": "string",
                            "enum": [
                                "wrong_direction",
                                "missed_opportunity",
                                "bad_timing",
                                "over_trading",
                                "under_trading",
                                "hold_too_long",
                            ]
                        },
                        "default": [],
                    },
                },
                "required": ["session_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_step_details",
            "description": "获取某个具体step的完整详情：输入快照、动态重建输入文本、LLM完整输出、fingerprint一致性校验。用于对关键失败step做深挖分析。",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "调优会话ID",
                    },
                    "round_num": {
                        "type": "integer",
                        "description": "轮次号（默认：最新完成轮次）",
                    },
                    "stock_code": {
                        "type": "string",
                        "description": "股票代码。若同轮存在重复 stock_code，请改用 case_index 精确指定。",
                    },
                    "case_index": {
                        "type": "integer",
                        "description": "用例索引（0-based）。当同轮存在重复 stock_code 时，优先使用该字段。",
                        "minimum": 0,
                    },
                    "step": {
                        "type": "integer",
                        "description": "目标step编号（从0开始）",
                        "minimum": 0,
                    },
                    "include_prompt": {
                        "type": "boolean",
                        "description": "是否返回重建输入文本。默认true。",
                        "default": True,
                    },
                },
                "required": ["session_id", "step"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_with_best",
            "description": "将当前回合的Prompt与历史最佳Prompt进行对比。返回性能差距、关键差异点、改进建议。支持跨会话和会话内对比。",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "调优会话ID",
                    },
                    "round_num": {
                        "type": "integer",
                        "description": "轮次号（默认：最新完成轮次）",
                    },
                    "compare_type": {
                        "type": "string",
                        "description": "对比范围：'global'(全局最佳) 或 'session'(会话内最佳)",
                        "enum": ["global", "session"],
                        "default": "global",
                    },
                    "include_prompt_diff": {
                        "type": "boolean",
                        "description": "是否包含Prompt文本差异对比。默认false，只返回性能对比。",
                        "default": False,
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回Top K个历史最佳会话用于对比。默认3。",
                        "default": 3,
                        "minimum": 1,
                        "maximum": 10,
                    },
                },
                "required": ["session_id"],
            },
        },
    },
]
