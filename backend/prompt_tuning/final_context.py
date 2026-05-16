"""
Utilities for building final Judge synthesis context.

This module assembles a mixed context:
1) concise structured case summaries
2) per-case full analysis text
3) optional evidence snippets
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple


def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _build_evidence_line(item: Any) -> str:
    if not isinstance(item, dict):
        return _to_text(item).strip()
    parts: List[str] = []
    date = _to_text(item.get("date")).strip()
    step = item.get("step")
    issue = _to_text(item.get("issue")).strip()
    detail = _to_text(item.get("detail")).strip()
    if date:
        parts.append(f"date={date}")
    if step is not None and step != "":
        parts.append(f"step={step}")
    if issue:
        parts.append(f"issue={issue}")
    if detail:
        parts.append(f"detail={detail}")
    return ", ".join(parts).strip()


def build_case_summary_context(
    case_analyses: List[Dict[str, Any]],
    *,
    include_full_analysis: bool = True,
    max_total_chars: int = 18000,
    max_analysis_chars_per_case: int = 2600,
    max_evidence_items_per_case: int = 3,
) -> Tuple[str, Dict[str, Any]]:
    """Build mixed summary/full-analysis context for final Judge synthesis."""
    rows = [r for r in (case_analyses or []) if r.get("status") == "completed"]
    failed = [r for r in (case_analyses or []) if r.get("status") != "completed"]
    lines: List[str] = ["## 分案结构化摘要（本轮持久化记录）"]
    stats: Dict[str, Any] = {
        "completed_case_count": len(rows),
        "failed_case_count": len(failed),
        "full_analysis_cases_included": 0,
        "truncated": False,
    }

    if not rows and not failed:
        lines.append("- 无可用分案总结。")
        context = "\n".join(lines)
        stats["context_length"] = len(context)
        stats["contains_full_analysis"] = False
        return context, stats

    for row in rows:
        summary = row.get("case_summary", {}) or {}
        defects = summary.get("main_defects", []) or []
        roots = summary.get("root_causes", []) or []
        fixes = summary.get("fix_directions", []) or []
        evidence = summary.get("evidence", []) or []
        stock = _to_text(row.get("stock_code")).strip()
        label = _to_text(row.get("case_label")).strip()
        severity = _to_text(summary.get("severity") or "medium").strip()
        confidence = summary.get("confidence", 0.0)
        lines.append(
            f"- 用例[{row.get('case_index', '?')}] {stock} {label} | 严重度={severity} | 置信度={confidence}"
        )
        if defects:
            lines.append(f"  缺陷: {'；'.join(_to_text(x) for x in defects[:5])}")
        if roots:
            lines.append(f"  根因: {'；'.join(_to_text(x) for x in roots[:4])}")
        if fixes:
            lines.append(f"  方向: {'；'.join(_to_text(x) for x in fixes[:5])}")
        if evidence:
            evidence_lines = []
            for item in evidence[: max(1, max_evidence_items_per_case)]:
                text = _build_evidence_line(item)
                if text:
                    evidence_lines.append(text)
            if evidence_lines:
                lines.append(f"  证据: {' | '.join(evidence_lines)}")

    for row in failed:
        failure_type = (
            row.get("failure_type")
            or (row.get("judge_debug", {}) or {}).get("failure_type")
            or "case_analysis_unknown_failure"
        )
        lines.append(
            f"- 用例[{row.get('case_index', '?')}] {_to_text(row.get('stock_code')).strip()} 分析失败，原因={failure_type}"
        )

    if include_full_analysis and rows:
        lines.append("")
        lines.append("## 分案全文分析（按用例）")
        for row in rows:
            analysis = _to_text(row.get("analysis")).strip()
            if not analysis:
                continue
            case_index = row.get("case_index", "?")
            stock = _to_text(row.get("stock_code")).strip()
            label = _to_text(row.get("case_label")).strip()
            if len(analysis) > max_analysis_chars_per_case:
                analysis = (
                    analysis[: max(0, max_analysis_chars_per_case - 17)].rstrip()
                    + "\n[analysis已截断]"
                )
                stats["truncated"] = True
            lines.append(f"### 用例[{case_index}] {stock} {label}")
            lines.append(analysis)
            lines.append("")
            stats["full_analysis_cases_included"] += 1

    lines.append("请先归纳跨用例共性缺陷，再对对应章节进行系统性改写。")
    lines.append(
        "若缺陷涉及状态优先级/阈值/动作区间冲突，可全面重写相关规则，不要只做措辞微调。"
    )
    lines.append("请确保高严重度用例的 fix_directions 在 new_prompt 中有明确落地规则。")

    context = "\n".join(lines)
    if len(context) > max_total_chars:
        context = (
            context[: max(0, max_total_chars - 16)].rstrip()
            + "\n[上下文已截断]"
        )
        stats["truncated"] = True

    stats["context_length"] = len(context)
    stats["contains_full_analysis"] = "## 分案全文分析（按用例）" in context
    return context, stats

