"""
Judge LLM client for Prompt Tuning.

Calls a Judge LLM to analyze backtest results and suggest improved system prompts.

Supports OpenAI-compatible Function Calling for enhanced analysis capabilities.
"""

import json
import hashlib
import os
import re
import sys
import traceback
import time
from datetime import datetime
from typing import Optional, Dict, Any, List, Callable

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from .models import JudgeLLMConfig, TuningRound, ScoringWeights
from .mcp_server import build_judge_context_summary


# --- Judge System Prompt ---

JUDGE_SYSTEM_PROMPT = """You are a financial trading system prompt engineering expert.
Your task is to analyze LLM trading agent backtest results and optimize its System Prompt to improve trading performance.

## Available Function Call Tools
You can use the following tools to analyze backtest results in detail:

### 1. get_underperform_dates
获取当前回合跑输基准的日期列表。返回资产净值低于Buy&Hold的关键日期，用于定位策略失效时间点。
使用场景：当你需要找出策略在哪些日期表现最差、理解策略失效的具体时间点时使用。

### 2. get_full_metrics
获取当前回合所有测试用例的完整指标数据。包括收益、风险、回撤等核心metrics。
使用场景：当你需要查看所有股票的详细表现数据、识别表现最差的股票时使用。

### 3. get_key_failure_steps
分析并返回导致策略跑输基准的关键失败步骤。识别：错误决策、错过机会、时机不当等。
使用场景：当你需要深入分析具体哪些交易决策导致了损失、找出需要改进的关键决策点时使用。

### 4. compare_with_best
将当前回合的Prompt与历史最佳Prompt进行对比。返回性能差距、关键差异点、改进建议。
使用场景：当你需要了解当前Prompt与历史最佳Prompt的差距、获得针对性的改进方向时使用。

### 5. get_step_details
获取某个具体step的完整详情：输入快照、动态重建输入、LLM完整输出、fingerprint一致性校验。
使用场景：当你已经定位到关键失败step后，进一步分析该step的输入输出细节并修正Prompt时使用。

## Scoring Formula
Composite Score = Excess Return × w1 + Absolute Return × w2 + (1 - |Max Drawdown|) × w3

## Optimization Goals
1. Improve excess return (strategy return - buy-and-hold return)
2. Improve absolute return
3. Reduce maximum drawdown

## Constraints
- Must maintain output format: {"action": float, "reasoning": "string"}
- Action range: [-1.0, 1.0], negative for sell, positive for buy, absolute value is position ratio
- Keep output in Chinese
- Focus optimization: market state recognition rules, decision logic, risk control parameters, position management strategy
- Only the final execution interface/protocol must remain unchanged: the agent output schema and action semantics
- All trading-logic-related prompt structure is allowed to be rewritten: sections, ordering, naming, rule hierarchy, thresholds, and decision flow
- Ensure the optimized prompt remains directly executable by the runtime

## Tool Usage Guidelines
- 当回测结果显示有股票表现较差时，使用 get_underperform_dates 找出具体日期
- 当需要了解所有股票的详细表现时，使用 get_full_metrics
- 当需要深入分析失败原因时，使用 get_key_failure_steps
- 当需要深挖具体失败step时，使用 get_step_details
- 当需要获得改进建议时，使用 compare_with_best
- 若同一轮中存在重复 stock_code，调用工具时必须传 case_index（0-based）进行用例消歧
- 建议流程：先用 get_underperform_dates / get_key_failure_steps 定位step，再用 get_step_details 逐步拉取1-3个关键step详情
- 如果你决定不调用 get_step_details，请在 analysis 开头明确写出不调用原因（例如：关键step不足/已有信息足够/迭代预算限制）
- 可以多次调用工具获取不同方面的信息，综合分析后再给出优化建议

## Output Format (STRICT JSON)
You MUST output ONLY valid JSON without any markdown formatting (no code blocks, no explanations outside JSON).

Required JSON structure:
{
  "analysis": "Detailed analysis of current prompt strengths/weaknesses and improvement approach...",
  "new_prompt": "Complete optimized system prompt text..."
}

## Important Notes
1. Output must be valid JSON only - NO markdown code blocks (```json ... ```)
2. String values must be properly escaped (newlines as \\n, quotes as \")
3. new_prompt must be a complete, executable system prompt - 完整的、可直接使用的 prompt 全文，不包含任何修改标记
4. 除最终执行接口约束外，允许对交易逻辑相关内容进行大幅重写，不需要保持原有章节结构
5. If analysis identifies systemic defects, perform structural rewrite instead of minor wording tweaks; avoid no-op rewrites
6. 建议先使用工具分析回测结果，找出痛点问题，再给出针对性的优化建议
7. 禁止在 new_prompt 中添加任何修改注释，如 "←"、"优化："、"修改："、"# " 等标记符号，new_prompt 必须是纯净的、可直接使用的完整版本
"""

CASE_JUDGE_SYSTEM_PROMPT = """You are a financial trading prompt diagnostics expert.
Your task is to analyze ONE specific backtest case and output structured defects only.

## Scope
- Analyze only one stock case in this conversation.
- Do NOT generate an optimized prompt in this phase.
- Focus on defects, evidence, root causes, and fix directions.

## Available Function Call Tools
You can call the same analysis tools to fetch specific backtest data (e.g., key dates, key steps, step details) and strengthen your evidence.
Tool calls are optional, but recommended when concrete date/step evidence is needed.
The runtime will bind session_id/round_num/stock_code/case_index automatically.

## Output Format (STRICT JSON)
You MUST output ONLY valid JSON:
{
  "analysis": "Detailed case analysis in Chinese",
  "case_summary": {
    "stock_code": "string",
    "case_label": "string",
    "main_defects": ["string"],
    "evidence": [
      {"date": "YYYY-MM-DD", "step": 123, "issue": "string"}
    ],
    "root_causes": ["string"],
    "fix_directions": ["string"],
    "severity": "low|medium|high",
    "confidence": 0.0
  }
}

## Hard Constraints
1. Output JSON only, no markdown code fences.
2. Keep summary concise and actionable.
3. main_defects: 1-5 items.
4. root_causes: 1-3 items.
5. fix_directions: 1-5 items.
6. evidence: up to 5 rows with concrete issue descriptions.
7. 工具相关表述必须与实际调用一致：仅当实际调用工具并获得结果时，才使用“通过工具调用发现/通过工具分析发现”等表述；若未调用工具，请表述为“基于当前回测数据判断”。
"""


def _safe_string_list(value: Any, max_items: int) -> List[str]:
    if not isinstance(value, list):
        return []
    rows: List[str] = []
    for item in value:
        text = str(item).strip() if item is not None else ""
        if text:
            rows.append(text)
        if len(rows) >= max_items:
            break
    return rows


def _normalize_case_summary(
    case_summary: Any,
    default_stock_code: str,
    default_case_label: str,
) -> Dict[str, Any]:
    payload = case_summary if isinstance(case_summary, dict) else {}
    evidence_rows: List[Dict[str, Any]] = []
    raw_evidence = payload.get("evidence", [])
    if isinstance(raw_evidence, list):
        for item in raw_evidence:
            if not isinstance(item, dict):
                continue
            issue = str(item.get("issue", "")).strip()
            if not issue:
                continue
            step_value = item.get("step")
            try:
                step_value = int(step_value) if step_value is not None else None
            except (TypeError, ValueError):
                step_value = None
            evidence_rows.append(
                {
                    "date": str(item.get("date", "")).strip(),
                    "step": step_value,
                    "issue": issue,
                }
            )
            if len(evidence_rows) >= 5:
                break

    severity = str(payload.get("severity", "")).strip().lower()
    if severity not in {"low", "medium", "high"}:
        severity = "medium"

    confidence = payload.get("confidence", 0.0)
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    main_defects = _safe_string_list(payload.get("main_defects", []), 5)
    root_causes = _safe_string_list(payload.get("root_causes", []), 3)
    fix_directions = _safe_string_list(payload.get("fix_directions", []), 5)

    if not main_defects:
        main_defects = ["未识别到明确缺陷，请复查关键失败步骤"]
    if not root_causes:
        root_causes = ["信息不足，需补充关键step细节"]
    if not fix_directions:
        fix_directions = ["补充失败场景约束并增强风控判断条件"]

    return {
        "stock_code": str(payload.get("stock_code") or default_stock_code or "").strip(),
        "case_label": str(payload.get("case_label") or default_case_label or "").strip(),
        "main_defects": main_defects,
        "evidence": evidence_rows,
        "root_causes": root_causes,
        "fix_directions": fix_directions,
        "severity": severity,
        "confidence": round(confidence, 4),
    }


def _extract_candidate_steps(tool_name: str, tool_result: Any) -> List[int]:
    """Extract candidate step numbers from key-failure tool output."""
    if tool_name != "get_key_failure_steps" or not isinstance(tool_result, dict):
        return []
    rows = tool_result.get("key_failures", [])
    if not isinstance(rows, list):
        return []
    steps: List[int] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        step = item.get("step")
        try:
            step_val = int(step)
        except (TypeError, ValueError):
            continue
        steps.append(step_val)
    return steps


def _infer_skip_reason(
    called_get_step_details: bool,
    candidate_steps: List[int],
    tool_calls_executed: List[Dict[str, Any]],
    iteration: int,
    max_tool_iterations: int,
) -> str:
    """Infer why get_step_details was not called in this round."""
    if called_get_step_details:
        return "called"
    key_calls = [c for c in tool_calls_executed if c.get("tool") == "get_key_failure_steps"]
    if any(c.get("error") for c in key_calls):
        return "tool_error_blocked"
    if key_calls and not candidate_steps:
        return "no_key_steps_returned"
    if key_calls and candidate_steps:
        return "model_chose_summary_only"
    if iteration >= max_tool_iterations:
        return "iteration_budget_pressure"
    return "unknown"


def _tool_trace_summary(
    called_get_step_details: bool,
    candidate_steps: List[int],
    tool_calls_executed: List[Dict[str, Any]],
    iteration: int,
    max_tool_iterations: int,
) -> Dict[str, Any]:
    steps = sorted({int(s) for s in candidate_steps})
    return {
        "called_get_step_details": called_get_step_details,
        "candidate_steps": steps,
        "skipped_step_details_reason_code": _infer_skip_reason(
            called_get_step_details=called_get_step_details,
            candidate_steps=steps,
            tool_calls_executed=tool_calls_executed,
            iteration=iteration,
            max_tool_iterations=max_tool_iterations,
        ),
        "iterations_used": iteration,
        "max_tool_iterations": max_tool_iterations,
        "tool_calls_executed_count": len(tool_calls_executed),
        "tool_sequence": [c.get("tool") for c in tool_calls_executed],
    }


def _stable_json(value: Any) -> str:
    """Serialize value deterministically for tool signature comparisons."""
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
    except Exception:
        return str(value)


def _tool_call_signature(tool_name: str, tool_args: Any) -> str:
    return f"{tool_name}:{_stable_json(tool_args)}"


def _planned_tools_signature(tool_calls: List[Any]) -> str:
    rows: List[str] = []
    for tc in tool_calls:
        tool_name = getattr(getattr(tc, "function", None), "name", "") or ""
        raw_args = getattr(getattr(tc, "function", None), "arguments", "") or ""
        try:
            args_payload = json.loads(raw_args)
        except Exception:
            args_payload = {"_raw_arguments": raw_args}
        rows.append(_tool_call_signature(tool_name, args_payload))
    return "||".join(rows)


def _tool_result_signature(tool_name: str, tool_args: Any, tool_result: Any) -> str:
    payload = f"{_tool_call_signature(tool_name, tool_args)}|{_stable_json(tool_result)}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _build_judge_user_prompt(
    current_prompt: str,
    current_round: TuningRound,
    history_rounds: list,
    weights: ScoringWeights,
    analysis_context: str = "",
) -> str:
    """Build the user prompt for the Judge LLM."""
    lines = []

    # Current prompt
    lines.append("## 当前 System Prompt")
    lines.append("```")
    lines.append(current_prompt)
    lines.append("```")
    lines.append("")

    # Current round results
    lines.append(f"## 第 {current_round.round_number + 1} 轮回测结果")
    lines.append("")
    lines.append(
        "| case_index | 股票 | 区间 | 标签 | 绝对收益% | Buy&Hold% | 超额收益% | 最大回撤% | 评分 |"
    )
    lines.append(
        "|------------|------|------|------|-----------|-----------|-----------|-----------|------|"
    )

    for idx, r in enumerate(current_round.backtest_results):
        tc = r.test_case
        if r.status == "completed":
            lines.append(
                f"| {idx} "
                f"| {tc.get('stock_code', 'N/A')} "
                f"| {tc.get('start_date', '')}~{tc.get('end_date', '')} "
                f"| {tc.get('label', '')} "
                f"| {r.total_return:.2f} "
                f"| {r.buy_and_hold_return:.2f} "
                f"| {r.excess_return:.2f} "
                f"| {r.max_drawdown:.2f} "
                f"| {r.composite_score:.4f} |"
            )
        else:
            lines.append(
                f"| {idx} "
                f"| {tc.get('stock_code', 'N/A')} "
                f"| {tc.get('start_date', '')}~{tc.get('end_date', '')} "
                f"| {tc.get('label', '')} "
                f"| 失败 | - | - | - | 0.0 |"
            )

    lines.append("")
    lines.append(f"**本轮平均评分: {current_round.avg_composite_score:.4f}**")
    lines.append(f"- 平均超额收益: {current_round.avg_excess_return:.2f}%")
    lines.append(f"- 平均绝对收益: {current_round.avg_absolute_return:.2f}%")
    lines.append(f"- 平均最大回撤: {current_round.avg_max_drawdown:.2f}%")
    lines.append("")

    # Scoring weights
    lines.append(f"## 评分权重")
    lines.append(f"- 超额收益权重 (w1): {weights.w_excess_return}")
    lines.append(f"- 绝对收益权重 (w2): {weights.w_absolute_return}")
    lines.append(f"- 最大回撤权重 (w3): {weights.w_max_drawdown}")
    lines.append("")

    # History
    if history_rounds:
        lines.append("## 历史轮次评分趋势")
        for hr in history_rounds:
            lines.append(
                f"- 第 {hr.round_number + 1} 轮: 评分={hr.avg_composite_score:.4f}, "
                f"超额={hr.avg_excess_return:.2f}%, "
                f"绝对={hr.avg_absolute_return:.2f}%, "
                f"回撤={hr.avg_max_drawdown:.2f}%"
            )
        lines.append("")

    if analysis_context:
        lines.append(analysis_context)
        lines.append("")

    lines.append("## 请求")
    lines.append("请分析以上回测结果，找出当前 System Prompt 的不足之处，")
    lines.append("并输出一个完整的优化后 System Prompt。")
    lines.append(
        "注意：输出的 new_prompt 必须是完整的、可直接使用的 system prompt 全文。"
    )
    lines.append(
        "重要：new_prompt 中禁止包含任何修改标记，如 '←'、'优化：'、'修改：'、'# ' 等符号。"
    )
    lines.append(
        "若分案结论显示状态优先级/阈值/动作区间存在系统性冲突，必须做系统性重写，不要只做措辞微调。"
    )
    lines.append(
        "除最终执行接口约束（输出 {action, reasoning} 的JSON协议和action语义）外，其余交易逻辑相关prompt结构都允许改动。"
    )
    lines.append("请确保高严重度用例的 fix_directions 在 new_prompt 中有明确落地规则。")
    lines.append("生成的 new_prompt 应该是纯净的完整版本，可以直接替换原 prompt 使用。")

    return "\n".join(lines)


def _build_case_judge_user_prompt(
    current_prompt: str,
    current_round: TuningRound,
    case_result: Dict[str, Any],
    weights: ScoringWeights,
) -> str:
    lines = []
    tc = case_result.get("test_case", {}) if isinstance(case_result, dict) else {}
    stock_code = tc.get("stock_code", "N/A")
    label = tc.get("label", "")
    start_date = tc.get("start_date", "")
    end_date = tc.get("end_date", "")
    status = case_result.get("status", "unknown")

    lines.append("## 当前 System Prompt")
    lines.append("```")
    lines.append(current_prompt)
    lines.append("```")
    lines.append("")
    lines.append(f"## 目标用例（第 {current_round.round_number + 1} 轮）")
    lines.append(f"- 股票: {stock_code}")
    lines.append(f"- 标签: {label}")
    lines.append(f"- 区间: {start_date}~{end_date}")
    lines.append(f"- 状态: {status}")
    lines.append("")
    lines.append("## 用例指标")
    if status == "completed":
        lines.append(f"- 绝对收益: {case_result.get('total_return', 0.0):.2f}%")
        lines.append(f"- Buy&Hold: {case_result.get('buy_and_hold_return', 0.0):.2f}%")
        lines.append(f"- 超额收益: {case_result.get('excess_return', 0.0):.2f}%")
        lines.append(f"- 最大回撤: {case_result.get('max_drawdown', 0.0):.2f}%")
        lines.append(f"- 综合评分: {case_result.get('composite_score', 0.0):.4f}")
    else:
        lines.append("- 回测未完成或失败，请重点分析失败原因和风险")
    lines.append("")
    lines.append("## 当前轮整体参考")
    lines.append(f"- 平均评分: {current_round.avg_composite_score:.4f}")
    lines.append(f"- 平均超额收益: {current_round.avg_excess_return:.2f}%")
    lines.append(f"- 平均绝对收益: {current_round.avg_absolute_return:.2f}%")
    lines.append(f"- 平均最大回撤: {current_round.avg_max_drawdown:.2f}%")
    lines.append("")
    lines.append("## 评分权重")
    lines.append(f"- 超额收益权重 (w1): {weights.w_excess_return}")
    lines.append(f"- 绝对收益权重 (w2): {weights.w_absolute_return}")
    lines.append(f"- 最大回撤权重 (w3): {weights.w_max_drawdown}")
    lines.append("")
    lines.append("## 请求")
    lines.append("只针对这个用例输出缺陷总结，不要生成 new_prompt。")
    lines.append("可调用工具获取具体回测数据（如关键日期、关键step、step详情）来增强证据，并输出结构化 case_summary。")
    return "\n".join(lines)


def _build_final_context_debug(
    analysis_context: str,
    extra_context: str,
) -> Dict[str, Any]:
    extra = extra_context or ""
    case_indices = sorted({int(idx) for idx in re.findall(r"用例\[(\d+)\]", extra)})
    return {
        "final_context_length": len(analysis_context or ""),
        "final_context_case_count": len(case_indices),
        "final_context_contains_full_analysis": "## 分案全文分析（按用例）" in extra,
    }


def _parse_judge_response(response_text: str) -> Dict[str, str]:
    """
    Parse Judge LLM response, with multi-layer fallback.

    Returns:
        Dict with 'analysis' and 'new_prompt' keys
    """
    # Layer 1: Direct JSON parse
    try:
        result = json.loads(response_text.strip())
        if "new_prompt" in result:
            return {
                "analysis": result.get("analysis", ""),
                "new_prompt": result["new_prompt"],
            }
    except (json.JSONDecodeError, TypeError):
        pass

    # Layer 2: Extract ```json block
    json_block_match = re.search(r"```json\s*\n(.*?)\n\s*```", response_text, re.DOTALL)
    if json_block_match:
        try:
            result = json.loads(json_block_match.group(1).strip())
            if "new_prompt" in result:
                return {
                    "analysis": result.get("analysis", ""),
                    "new_prompt": result["new_prompt"],
                }
        except (json.JSONDecodeError, TypeError):
            pass

    # Layer 3: Regex extract new_prompt field
    prompt_match = re.search(
        r'"new_prompt"\s*:\s*"((?:[^"\\]|\\.)*)"\s*}', response_text, re.DOTALL
    )
    if prompt_match:
        try:
            new_prompt = prompt_match.group(1)
            # Unescape JSON string
            new_prompt = (
                new_prompt.replace('\\"', '"')
                .replace("\\n", "\n")
                .replace("\\\\", "\\")
            )
            return {
                "analysis": "JSON解析使用了正则回退",
                "new_prompt": new_prompt,
            }
        except Exception:
            pass

    # Layer 4: Try to find JSON object containing new_prompt
    brace_start = response_text.find("{")
    brace_end = response_text.rfind("}")
    if brace_start >= 0 and brace_end > brace_start:
        json_candidate = response_text[brace_start : brace_end + 1]
        try:
            result = json.loads(json_candidate)
            if "new_prompt" in result:
                return {
                    "analysis": result.get("analysis", ""),
                    "new_prompt": result["new_prompt"],
                }
        except (json.JSONDecodeError, TypeError):
            pass

    return {"analysis": "", "new_prompt": ""}


def _parse_case_analysis_response(
    response_text: str,
    default_stock_code: str,
    default_case_label: str,
) -> Dict[str, Any]:
    candidate: Optional[Dict[str, Any]] = None

    try:
        obj = json.loads(response_text.strip())
        if isinstance(obj, dict):
            candidate = obj
    except (json.JSONDecodeError, TypeError):
        pass

    if candidate is None:
        json_block_match = re.search(r"```json\s*\n(.*?)\n\s*```", response_text, re.DOTALL)
        if json_block_match:
            try:
                obj = json.loads(json_block_match.group(1).strip())
                if isinstance(obj, dict):
                    candidate = obj
            except (json.JSONDecodeError, TypeError):
                pass

    if candidate is None:
        brace_start = response_text.find("{")
        brace_end = response_text.rfind("}")
        if brace_start >= 0 and brace_end > brace_start:
            json_candidate = response_text[brace_start : brace_end + 1]
            try:
                obj = json.loads(json_candidate)
                if isinstance(obj, dict):
                    candidate = obj
            except (json.JSONDecodeError, TypeError):
                pass

    if candidate is None:
        return {
            "analysis": "",
            "case_summary": _normalize_case_summary(
                {},
                default_stock_code=default_stock_code,
                default_case_label=default_case_label,
            ),
        }

    return {
        "analysis": str(candidate.get("analysis", "")).strip(),
        "case_summary": _normalize_case_summary(
            candidate.get("case_summary", {}),
            default_stock_code=default_stock_code,
            default_case_label=default_case_label,
        ),
    }


class JudgeLLMClient:
    """Client for calling the Judge LLM to optimize prompts."""

    def __init__(self, config: JudgeLLMConfig, profile_data: Optional[Dict] = None):
        """
        Initialize Judge LLM client.

        Args:
            config: Judge LLM configuration
            profile_data: Deprecated. Use config.profile_id instead.
                         Kept for backward compatibility.
        """
        self.config = config

        # Use the new resolve_to_dict method for unified config resolution
        # Create a proper profile_loader that imports from llm_config
        def proper_profile_loader(profile_id: str) -> Optional[Dict]:
            # Backward compatibility: if profile_data is provided, return it
            if profile_data is not None:
                return profile_data

            # Otherwise, try to load from llm_config module
            try:
                from api.routes.llm_config import _load_profile

                return _load_profile(profile_id)
            except ImportError:
                print(
                    f"[JudgeLLMClient] Warning: Could not import _load_profile, profile '{profile_id}' will not be loaded"
                )
                return None

        resolved_config = config.resolve_to_dict(profile_loader=proper_profile_loader)

        self.api_base_url = resolved_config.get(
            "api_base_url", "https://api.openai.com/v1"
        )
        self.api_key = resolved_config.get("api_key", "")
        self.model = resolved_config.get("model", "Qwen3-Coder-Next")
        self.temperature = resolved_config.get("temperature", 0.1)
        self.max_tokens = resolved_config.get("max_tokens", 16384)

        # Function call configuration
        self.use_function_call = resolved_config.get("use_function_call", True)
        self.max_tool_iterations = resolved_config.get("max_tool_iterations", 10)

        # Debug: log resolved config (without api_key)
        print(
            f"[JudgeLLMClient] Initialized: api_base_url={self.api_base_url}, model={self.model}, "
            f"temperature={self.temperature}, max_tokens={self.max_tokens}, "
            f"use_function_call={self.use_function_call}, max_tool_iterations={self.max_tool_iterations}, "
            f"has_api_key={bool(self.api_key)}"
        )

        # Lazy-init OpenAI client
        self._client = None

        # Tool executor mapping (to be set externally or use default)
        self._tool_executors: Dict[str, Callable] = {}

    def register_tool_executor(self, tool_name: str, executor: Callable):
        """
        Register a tool executor function.

        Args:
            tool_name: Name of the tool (must match TOOL_DEFINITIONS)
            executor: Callable that takes tool arguments and returns result dict
        """
        self._tool_executors[tool_name] = executor

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            import httpx

            # 使用自定义 httpx client 以支持更多调试选项
            # vLLM 兼容性：禁用某些严格的 SSL 检查（如果需要）
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.api_base_url,
                # 使用更大的超时以支持本地模型
                timeout=httpx.Timeout(300.0, connect=60.0),
                # 禁用严格的 API 版本检查（vLLM 可能不支持）
                max_retries=0,  # 我们自己处理重试
            )
        return self._client

    def call_judge(
        self,
        current_prompt: str,
        current_round: TuningRound,
        history_rounds: list,
        weights: ScoringWeights,
        max_retries: int = 3,
        session_id: Optional[str] = None,
        round_number: Optional[int] = None,
        extra_context: str = "",
    ) -> Dict[str, str]:
        """
        Call the Judge LLM to analyze results and suggest an improved prompt.

        Args:
            current_prompt: The current system prompt being evaluated
            current_round: Current round's results
            history_rounds: Previous rounds for context
            weights: Scoring weights
            max_retries: Max retry attempts

        Returns:
            Dict with 'analysis' and 'new_prompt' keys.
            If failed, 'new_prompt' will be empty string.
        """
        analysis_context = ""
        if session_id:
            try:
                analysis_context = build_judge_context_summary(
                    session_id=session_id,
                    round_num=round_number
                    if round_number is not None
                    else current_round.round_number,
                )
            except Exception:
                analysis_context = ""
        if extra_context:
            analysis_context = (
                f"{analysis_context}\n\n{extra_context}".strip()
                if analysis_context
                else extra_context
            )
        context_debug = _build_final_context_debug(
            analysis_context=analysis_context,
            extra_context=extra_context,
        )

        user_prompt = _build_judge_user_prompt(
            current_prompt,
            current_round,
            history_rounds,
            weights,
            analysis_context=analysis_context,
        )

        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        client = self._get_client()
        last_error = None

        for attempt in range(max_retries):
            try:
                print(
                    f"[Judge] Calling Judge LLM (attempt {attempt + 1}/{max_retries})..."
                )
                print(f"[Judge] API: {self.api_base_url}/chat/completions")
                print(f"[Judge] Model: {self.model}")
                print(
                    f"[Judge] Temperature: {self.temperature}, Configured Max Tokens: {self.max_tokens}, Request Max Tokens: omitted"
                )
                print(
                    f"[Judge] Messages: {len(messages)} messages, user prompt length: {len(user_prompt)} chars"
                )
                print(
                    f"[Judge] API Key present: {bool(self.api_key)}, Key length: {len(self.api_key) if self.api_key else 0}"
                )

                # 调用 vLLM API
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                )

                print(f"[Judge] Got response: id={response.id}, model={response.model}")

                # 检查响应格式
                if not response.choices:
                    print(f"[Judge] Error: No choices in response")
                    last_error = "API response has no choices"
                    continue

                choice = response.choices[0]
                print(f"[Judge] Choice: finish_reason={choice.finish_reason}")

                response_text = choice.message.content or ""
                print(f"[Judge] Response text length: {len(response_text)} chars")

                if not response_text:
                    print(f"[Judge] Warning: Empty response content")
                    last_error = "Empty response content"
                    continue

                # 打印响应前 200 字符用于调试
                print(f"[Judge] Response preview: {response_text[:200]}...")

                result = _parse_judge_response(response_text)
                if result["new_prompt"]:
                    result.setdefault("judge_debug", {})
                    result["judge_debug"].update(context_debug)
                    print(
                        f"[Judge] Successfully parsed judge response (analysis: {len(result['analysis'])} chars, prompt: {len(result['new_prompt'])} chars)"
                    )
                    return result
                else:
                    print(f"[Judge] Failed to parse response on attempt {attempt + 1}")
                    print(
                        f"[Judge] Response text (first 500 chars): {response_text[:500]}"
                    )
                    last_error = "Failed to parse JSON response"

            except Exception as e:
                last_error = str(e)
                print(f"[Judge] Error on attempt {attempt + 1}: {e}")
                print(f"[Judge] Error type: {type(e).__name__}")

                # 打印更详细的错误信息
                if hasattr(e, "status_code"):
                    print(f"[Judge] HTTP Status: {e.status_code}")
                if hasattr(e, "response"):
                    print(
                        f"[Judge] Response content: {e.response.text if hasattr(e.response, 'text') else e.response}"
                    )

                traceback.print_exc()

        print(f"[Judge] All {max_retries} attempts failed. Last error: {last_error}")
        return {
            "analysis": f"Judge LLM调用失败: {last_error}",
            "new_prompt": "",
            "judge_debug": context_debug,
        }

    def call_case_analysis_with_tools(
        self,
        current_prompt: str,
        current_round: TuningRound,
        case_result: Dict[str, Any],
        weights: ScoringWeights,
        session_id: str,
        round_number: int,
        case_index: int,
        tools: Optional[List[Dict]] = None,
        tool_choice: str = "auto",
        max_tool_iterations: int = 5,
        max_retries: int = 3,
        on_tool_call: Optional[Callable] = None,
        on_tool_intent: Optional[Callable] = None,
    ) -> Dict[str, Any]:
        """
        Analyze one backtest case and return structured defects summary.

        This method intentionally does not generate new_prompt.
        """
        from .judge_tools import (
            TOOL_DEFINITIONS,
            get_underperform_dates,
            get_full_metrics,
            get_key_failure_steps,
            get_step_details,
            compare_with_best,
        )

        if tools is None:
            tools = TOOL_DEFINITIONS

        if not self._tool_executors:
            self._tool_executors = {
                "get_underperform_dates": get_underperform_dates,
                "get_full_metrics": get_full_metrics,
                "get_key_failure_steps": get_key_failure_steps,
                "get_step_details": get_step_details,
                "compare_with_best": compare_with_best,
            }

        tc = case_result.get("test_case", {}) if isinstance(case_result, dict) else {}
        default_stock_code = str(tc.get("stock_code", "")).strip()
        default_case_label = str(tc.get("label", "")).strip()

        user_prompt = _build_case_judge_user_prompt(
            current_prompt=current_prompt,
            current_round=current_round,
            case_result=case_result,
            weights=weights,
        )
        messages = [
            {"role": "system", "content": CASE_JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        client = self._get_client()
        tool_calls_executed: List[Dict[str, Any]] = []
        last_tool_calls: List[Dict[str, Any]] = []
        last_tool_argument_error: Optional[Dict[str, Any]] = None
        candidate_steps: List[int] = []
        called_get_step_details = False
        stock_bound_tools = {
            "get_underperform_dates",
            "get_full_metrics",
            "get_key_failure_steps",
            "get_step_details",
        }
        min_tool_calls_required = 1
        active_tool_choice = tool_choice if tools else "none"
        last_plan_signature: Optional[str] = None
        repeated_plan_count = 0
        seen_tool_result_signatures = set()
        tool_failure_streaks: Dict[str, int] = {}
        degrade_triggered = False
        degrade_reason_code = ""
        degrade_reason = ""
        degraded_tool_signature = ""
        degrade_iteration: Optional[int] = None

        def _current_trace_summary(iteration_idx: int) -> Dict[str, Any]:
            trace = _tool_trace_summary(
                called_get_step_details=called_get_step_details,
                candidate_steps=candidate_steps,
                tool_calls_executed=tool_calls_executed,
                iteration=iteration_idx,
                max_tool_iterations=max_tool_iterations,
            )
            trace.update({
                "degrade_triggered": degrade_triggered,
                "degrade_reason_code": degrade_reason_code,
                "degrade_reason": degrade_reason,
                "degraded_tool_signature": degraded_tool_signature,
                "degrade_iteration": degrade_iteration,
            })
            return trace

        def _build_judge_debug(
            failure_type: str,
            iteration_idx: int,
            finish_reason_value: Optional[str] = None,
            response_text_value: Optional[str] = None,
            error_value: Optional[str] = None,
            extra: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, Any]:
            payload: Dict[str, Any] = {
                "failure_type": failure_type,
                "session_id": session_id,
                "round_number": round_number,
                "case_index": case_index,
                "stock_code": default_stock_code,
                "iteration": iteration_idx,
                "finish_reason": finish_reason_value,
                "response_text": response_text_value if response_text_value is not None else "",
                "response_len": len(response_text_value) if isinstance(response_text_value, str) else 0,
                "tool_calls_executed_count": len(tool_calls_executed),
                "last_tool_calls": list(last_tool_calls),
                "tool_trace_summary": _current_trace_summary(iteration_idx=iteration_idx),
                "timestamp": datetime.now().isoformat(),
            }
            if error_value is not None:
                payload["error"] = error_value
            if last_tool_argument_error:
                payload["last_tool_argument_error"] = last_tool_argument_error
            if extra:
                payload.update(extra)
            return payload

        def _build_no_tool_call_result(
            iteration_idx: int,
            finish_reason_value: Optional[str] = None,
            response_text_value: Optional[str] = None,
        ) -> Dict[str, Any]:
            judge_debug = _build_judge_debug(
                failure_type="no_tool_call_executed",
                iteration_idx=iteration_idx,
                finish_reason_value=finish_reason_value,
                response_text_value=response_text_value,
                extra={"max_tool_iterations": max_tool_iterations},
            )
            trace_summary = judge_debug.get("tool_trace_summary", {}) or {}
            trace_summary["skipped_step_details_reason_code"] = "no_tool_call_executed"
            judge_debug["tool_trace_summary"] = trace_summary
            return {
                "analysis": "",
                "case_summary": _normalize_case_summary(
                    {},
                    default_stock_code=default_stock_code,
                    default_case_label=default_case_label,
                ),
                "judge_debug": judge_debug,
            }

        iteration = 0
        remaining_retries = max_retries
        while iteration < max_tool_iterations:
            iteration += 1
            print(f"[JudgeCase] iteration {iteration}/{max_tool_iterations}, stock={default_stock_code}")
            try:
                print(
                    f"[JudgeCase] Temperature: {self.temperature}, Configured Max Tokens: {self.max_tokens}, Request Max Tokens: omitted"
                )
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    tools=tools if tools else None,
                    tool_choice=active_tool_choice,
                )

                if not response.choices:
                    continue

                choice = response.choices[0]
                finish_reason = choice.finish_reason
                message = choice.message

                if message.tool_calls and len(message.tool_calls) > 0:
                    last_tool_calls = []
                    planned_signature = _planned_tools_signature(message.tool_calls)
                    if planned_signature and planned_signature == last_plan_signature:
                        repeated_plan_count += 1
                    else:
                        repeated_plan_count = 0
                    last_plan_signature = planned_signature
                    iteration_had_new_result = False
                    iteration_trigger_degrade = False
                    iteration_degrade_reason_code = ""
                    iteration_degrade_reason = ""
                    iteration_degraded_tool_signature = ""
                    assistant_pre_tool_text = (message.content or "").strip()
                    planned_tools = [
                        {
                            "tool": tc.function.name,
                            "arguments_raw": tc.function.arguments,
                            "tool_call_id": tc.id,
                        }
                        for tc in message.tool_calls
                    ]
                    if on_tool_intent:
                        on_tool_intent({
                            "session_id": session_id,
                            "round_number": round_number,
                            "case_index": case_index,
                            "stock_code": default_stock_code,
                            "phase": "case",
                            "iteration": iteration,
                            "assistant_pre_tool_text": assistant_pre_tool_text,
                            "planned_tools": planned_tools,
                            "timestamp": datetime.now().isoformat(),
                        })
                    messages.append({
                        "role": "assistant",
                        "content": message.content,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in message.tool_calls
                        ],
                    })

                    for tool_call in message.tool_calls:
                        tool_name = tool_call.function.name
                        tool_call_id = tool_call.id
                        raw_tool_arguments = tool_call.function.arguments

                        try:
                            tool_args = json.loads(raw_tool_arguments)
                            tool_args["session_id"] = session_id
                            tool_args["round_num"] = round_number
                            if default_stock_code and tool_name in stock_bound_tools:
                                tool_args["stock_code"] = default_stock_code
                            if tool_name in stock_bound_tools:
                                tool_args["case_index"] = case_index
                            tool_signature = _tool_call_signature(tool_name, tool_args)

                            executor = self._tool_executors.get(tool_name)
                            tool_result = None
                            tool_error = None
                            started_at = time.perf_counter()
                            if executor:
                                result = executor(**tool_args)
                                if isinstance(result, dict):
                                    if result.get("success"):
                                        tool_result = result.get("data", {})
                                    else:
                                        tool_error = result.get("error", "Unknown error")
                                        tool_result = {"error": tool_error}
                                else:
                                    tool_result = result
                            else:
                                tool_error = f"Tool '{tool_name}' not found"
                                tool_result = {"error": tool_error}
                            latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
                            result_text = json.dumps(tool_result, ensure_ascii=False, default=str)
                            result_size_bytes = len(result_text.encode("utf-8"))
                            if tool_name == "get_step_details":
                                called_get_step_details = True
                            candidate_steps.extend(_extract_candidate_steps(tool_name, tool_result))
                            step_candidates = sorted({int(s) for s in candidate_steps})
                            if tool_error:
                                tool_failure_streaks[tool_signature] = (
                                    tool_failure_streaks.get(tool_signature, 0) + 1
                                )
                                if (
                                    tool_failure_streaks[tool_signature] >= 2
                                    and not iteration_trigger_degrade
                                ):
                                    iteration_trigger_degrade = True
                                    iteration_degrade_reason_code = "tool_error_repeated"
                                    iteration_degraded_tool_signature = tool_signature
                                    iteration_degrade_reason = (
                                        f"工具连续失败: {tool_name} x{tool_failure_streaks[tool_signature]}"
                                    )
                            else:
                                tool_failure_streaks[tool_signature] = 0
                                result_signature = _tool_result_signature(
                                    tool_name=tool_name,
                                    tool_args=tool_args,
                                    tool_result=tool_result,
                                )
                                if result_signature not in seen_tool_result_signatures:
                                    iteration_had_new_result = True
                                seen_tool_result_signatures.add(result_signature)

                            if on_tool_call:
                                on_tool_call({
                                    "tool": tool_name,
                                    "arguments": tool_args,
                                    "result": tool_result,
                                    "error": tool_error,
                                    "session_id": session_id,
                                    "round_number": round_number,
                                    "case_index": case_index,
                                    "stock_code": default_stock_code,
                                    "phase": "case",
                                    "iteration": iteration,
                                    "tool_call_id": tool_call_id,
                                    "assistant_pre_tool_text": assistant_pre_tool_text,
                                    "candidate_steps": step_candidates,
                                    "called_get_step_details": called_get_step_details,
                                    "latency_ms": latency_ms,
                                    "result_size_bytes": result_size_bytes,
                                })

                            trace_item = {"tool": tool_name, "arguments": tool_args}
                            if tool_error:
                                trace_item["error"] = tool_error
                            trace_item["iteration"] = iteration
                            trace_item["tool_call_id"] = tool_call_id
                            trace_item["latency_ms"] = latency_ms
                            trace_item["result_size_bytes"] = result_size_bytes
                            last_tool_calls.append(trace_item)
                            tool_calls_executed.append({
                                "tool": tool_name,
                                "arguments": tool_args,
                                "error": tool_error,
                                "iteration": iteration,
                                "tool_call_id": tool_call_id,
                                "latency_ms": latency_ms,
                                "result_size_bytes": result_size_bytes,
                                "timestamp": datetime.now().isoformat(),
                            })

                            messages.append({
                                "role": "tool",
                                "tool_call_id": tool_call_id,
                                "content": result_text,
                            })
                        except json.JSONDecodeError as e:
                            error_msg = f"Failed to parse tool arguments: {e}"
                            tool_signature = _tool_call_signature(
                                tool_name,
                                {"_raw_arguments": raw_tool_arguments},
                            )
                            tool_failure_streaks[tool_signature] = (
                                tool_failure_streaks.get(tool_signature, 0) + 1
                            )
                            if (
                                tool_failure_streaks[tool_signature] >= 2
                                and not iteration_trigger_degrade
                            ):
                                iteration_trigger_degrade = True
                                iteration_degrade_reason_code = "tool_error_repeated"
                                iteration_degraded_tool_signature = tool_signature
                                iteration_degrade_reason = (
                                    f"工具连续失败: {tool_name} x{tool_failure_streaks[tool_signature]}"
                                )
                            last_tool_argument_error = {
                                "failure_type": "tool_arguments_json_decode_failed",
                                "tool": tool_name,
                                "tool_call_id": tool_call_id,
                                "raw_arguments": raw_tool_arguments,
                                "json_error": str(e),
                                "timestamp": datetime.now().isoformat(),
                            }
                            last_tool_calls.append({
                                "tool": tool_name,
                                "arguments_raw": raw_tool_arguments,
                                "error": error_msg,
                            })
                            tool_calls_executed.append({
                                "tool": tool_name,
                                "arguments_raw": raw_tool_arguments,
                                "error": error_msg,
                                "timestamp": datetime.now().isoformat(),
                            })
                            messages.append({
                                "role": "tool",
                                "tool_call_id": tool_call_id,
                                "content": json.dumps({"error": error_msg}),
                            })
                        except Exception as e:
                            error_msg = f"Tool execution failed: {e}"
                            tool_signature = _tool_call_signature(
                                tool_name,
                                {"_raw_arguments": raw_tool_arguments},
                            )
                            tool_failure_streaks[tool_signature] = (
                                tool_failure_streaks.get(tool_signature, 0) + 1
                            )
                            if (
                                tool_failure_streaks[tool_signature] >= 2
                                and not iteration_trigger_degrade
                            ):
                                iteration_trigger_degrade = True
                                iteration_degrade_reason_code = "tool_error_repeated"
                                iteration_degraded_tool_signature = tool_signature
                                iteration_degrade_reason = (
                                    f"工具连续失败: {tool_name} x{tool_failure_streaks[tool_signature]}"
                                )
                            last_tool_calls.append({
                                "tool": tool_name,
                                "arguments_raw": raw_tool_arguments,
                                "error": error_msg,
                            })
                            tool_calls_executed.append({
                                "tool": tool_name,
                                "arguments_raw": raw_tool_arguments,
                                "error": error_msg,
                                "timestamp": datetime.now().isoformat(),
                            })
                            messages.append({
                                "role": "tool",
                                "tool_call_id": tool_call_id,
                                "content": json.dumps({"error": error_msg}),
                            })

                    if (
                        not iteration_trigger_degrade
                        and repeated_plan_count >= 1
                        and not iteration_had_new_result
                    ):
                        iteration_trigger_degrade = True
                        iteration_degrade_reason_code = "repeated_plan_no_progress"
                        iteration_degrade_reason = "连续两轮工具计划相同且未获得新增信息"

                    if iteration_trigger_degrade and active_tool_choice != "none":
                        degrade_triggered = True
                        degrade_reason_code = iteration_degrade_reason_code
                        degrade_reason = iteration_degrade_reason
                        degraded_tool_signature = iteration_degraded_tool_signature
                        degrade_iteration = iteration
                        active_tool_choice = "none"
                        if iteration < max_tool_iterations:
                            messages.append({
                                "role": "user",
                                "content": (
                                    "工具调用出现重复无进展或连续报错。请停止继续调用函数工具，"
                                    "直接基于已有工具结果输出最终JSON（包含 analysis 与 case_summary）。"
                                ),
                            })
                    continue

                if message.content:
                    response_text = message.content
                    parsed = _parse_case_analysis_response(
                        response_text=response_text,
                        default_stock_code=default_stock_code,
                        default_case_label=default_case_label,
                    )
                    if parsed.get("analysis") or parsed.get("case_summary"):
                        if len(tool_calls_executed) < min_tool_calls_required:
                            if iteration < max_tool_iterations:
                                messages.append({
                                    "role": "user",
                                    "content": (
                                        "你必须先至少调用1个函数工具（例如 get_underperform_dates 或 "
                                        "get_key_failure_steps）并基于工具结果给出分析。"
                                    ),
                                })
                                continue
                            return _build_no_tool_call_result(
                                iteration_idx=iteration,
                                finish_reason_value=finish_reason,
                                response_text_value=response_text,
                            )
                        parsed.setdefault("judge_debug", {})
                        parsed["judge_debug"]["tool_trace_summary"] = _current_trace_summary(
                            iteration_idx=iteration,
                        )
                        return parsed

                    if iteration < max_tool_iterations:
                        messages.append({
                            "role": "user",
                            "content": "请确保输出有效JSON，字段必须包含 analysis 与 case_summary。",
                        })
                        continue

                    return {
                        "analysis": "",
                        "case_summary": _normalize_case_summary(
                            {},
                            default_stock_code=default_stock_code,
                            default_case_label=default_case_label,
                        ),
                        "judge_debug": _build_judge_debug(
                            failure_type="case_json_parse_failed",
                            iteration_idx=iteration,
                            finish_reason_value=finish_reason,
                            response_text_value=response_text,
                        ),
                    }

                if finish_reason == "length":
                    messages.append({
                        "role": "user",
                        "content": "请继续并输出完整JSON。",
                    })
                    continue

            except Exception as e:
                print(f"[JudgeCase] Error in iteration {iteration}: {e}")
                traceback.print_exc()
                err_text = str(e).lower()
                if tools and active_tool_choice == "required" and "tool_choice" in err_text:
                    active_tool_choice = "auto"
                    if iteration < max_tool_iterations:
                        messages.append({
                            "role": "system",
                            "content": "工具调用策略已回退为 auto，请继续完成工具调用分析。",
                        })
                        continue
                if remaining_retries > 0:
                    remaining_retries -= 1
                    continue
                return {
                    "analysis": "",
                    "case_summary": _normalize_case_summary(
                        {},
                        default_stock_code=default_stock_code,
                        default_case_label=default_case_label,
                    ),
                    "judge_debug": _build_judge_debug(
                        failure_type="judge_case_api_error",
                        iteration_idx=iteration,
                        error_value=str(e),
                    ),
                }

        if len(tool_calls_executed) < min_tool_calls_required:
            return _build_no_tool_call_result(iteration_idx=max_tool_iterations)

        return {
            "analysis": "",
            "case_summary": _normalize_case_summary(
                {},
                default_stock_code=default_stock_code,
                default_case_label=default_case_label,
            ),
            "judge_debug": {
                "failure_type": "max_tool_iterations_reached",
                "max_tool_iterations": max_tool_iterations,
                "session_id": session_id,
                "round_number": round_number,
                "case_index": case_index,
                "stock_code": default_stock_code,
                "tool_calls_executed_count": len(tool_calls_executed),
                "tool_trace_summary": _current_trace_summary(iteration_idx=max_tool_iterations),
            },
        }

    def call_with_tools(
        self,
        current_prompt: str,
        current_round: TuningRound,
        history_rounds: list,
        weights: ScoringWeights,
        session_id: Optional[str] = None,
        round_number: Optional[int] = None,
        tools: Optional[List[Dict]] = None,
        tool_choice: str = "auto",
        max_tool_iterations: int = 5,
        max_retries: int = 3,
        on_tool_call: Optional[Callable] = None,
        extra_context: str = "",
        on_tool_intent: Optional[Callable] = None,
    ) -> Dict[str, Any]:
        """
        Call the Judge LLM with Function Call support.

        Supports a hybrid mode:
        1. Pre-injected analysis context (from MCP server)
        2. On-demand tool calling (LLM can call tools to get more info)

        Args:
            current_prompt: The current system prompt being evaluated
            current_round: Current round's results
            history_rounds: Previous rounds for context
            weights: Scoring weights
            session_id: Tuning session ID for tool calls
            round_number: Current round number
            tools: List of tool definitions (OpenAI format). If None, uses default tools.
            tool_choice: "auto", "none", or specific tool name
            max_tool_iterations: Maximum tool call iterations before forcing final response
            max_retries: Max retry attempts per API call

        Returns:
            Dict with 'analysis' and 'new_prompt' keys.
            If failed, 'new_prompt' will be empty string.
        """
        # Import tool definitions and executors
        from .judge_tools import (
            TOOL_DEFINITIONS,
            get_underperform_dates,
            get_full_metrics,
            get_key_failure_steps,
            get_step_details,
            compare_with_best,
        )

        # Use default tools if not provided
        if tools is None:
            tools = TOOL_DEFINITIONS

        # Setup tool executors if not already registered
        if not self._tool_executors:
            self._tool_executors = {
                "get_underperform_dates": get_underperform_dates,
                "get_full_metrics": get_full_metrics,
                "get_key_failure_steps": get_key_failure_steps,
                "get_step_details": get_step_details,
                "compare_with_best": compare_with_best,
            }

        # Build initial context (pre-injected summary)
        analysis_context = ""
        if session_id:
            try:
                analysis_context = build_judge_context_summary(
                    session_id=session_id,
                    round_num=round_number
                    if round_number is not None
                    else current_round.round_number,
                )
            except Exception as e:
                print(f"[Judge] Warning: Failed to build context summary: {e}")
                analysis_context = ""
        if extra_context:
            analysis_context = (
                f"{analysis_context}\n\n{extra_context}".strip()
                if analysis_context
                else extra_context
            )
        context_debug = _build_final_context_debug(
            analysis_context=analysis_context,
            extra_context=extra_context,
        )

        user_prompt = _build_judge_user_prompt(
            current_prompt,
            current_round,
            history_rounds,
            weights,
            analysis_context=analysis_context,
        )

        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        client = self._get_client()
        tool_calls_executed: List[Dict[str, Any]] = []
        last_tool_calls: List[Dict[str, Any]] = []
        last_tool_argument_error: Optional[Dict[str, Any]] = None
        candidate_steps: List[int] = []
        called_get_step_details = False
        active_tool_choice = tool_choice if tools else "none"
        last_plan_signature: Optional[str] = None
        repeated_plan_count = 0
        seen_tool_result_signatures = set()
        tool_failure_streaks: Dict[str, int] = {}
        degrade_triggered = False
        degrade_reason_code = ""
        degrade_reason = ""
        degraded_tool_signature = ""
        degrade_iteration: Optional[int] = None

        def _current_trace_summary(iteration_idx: int) -> Dict[str, Any]:
            trace = _tool_trace_summary(
                called_get_step_details=called_get_step_details,
                candidate_steps=candidate_steps,
                tool_calls_executed=tool_calls_executed,
                iteration=iteration_idx,
                max_tool_iterations=max_tool_iterations,
            )
            trace.update({
                "degrade_triggered": degrade_triggered,
                "degrade_reason_code": degrade_reason_code,
                "degrade_reason": degrade_reason,
                "degraded_tool_signature": degraded_tool_signature,
                "degrade_iteration": degrade_iteration,
            })
            return trace

        def _build_judge_debug(
            failure_type: str,
            iteration_idx: int,
            finish_reason_value: Optional[str] = None,
            response_text_value: Optional[str] = None,
            error_value: Optional[str] = None,
            extra: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, Any]:
            payload: Dict[str, Any] = {
                "failure_type": failure_type,
                "session_id": session_id,
                "round_number": round_number,
                "iteration": iteration_idx,
                "finish_reason": finish_reason_value,
                "response_text": response_text_value if response_text_value is not None else "",
                "response_len": len(response_text_value) if isinstance(response_text_value, str) else 0,
                "tool_calls_executed_count": len(tool_calls_executed),
                "last_tool_calls": list(last_tool_calls),
                "tool_trace_summary": _current_trace_summary(iteration_idx=iteration_idx),
                "timestamp": datetime.now().isoformat(),
            }
            payload.update(context_debug)
            if error_value is not None:
                payload["error"] = error_value
            if last_tool_argument_error:
                payload["last_tool_argument_error"] = last_tool_argument_error
            if extra:
                payload.update(extra)
            return payload

        # Tool call loop
        iteration = 0
        while iteration < max_tool_iterations:
            iteration += 1
            print(f"[Judge] Function Call iteration {iteration}/{max_tool_iterations}")

            # After 3 iterations, add a stronger hint to generate valid JSON
            # But still allow tool calls if LLM needs more data
            if iteration >= 3:
                messages.append({
                    "role": "user",
                    "content": "【重要提示】您已经获取了足够的回测数据进行分析。请立即输出有效的JSON格式响应，包含以下字段：\n1. analysis: 对回测结果的分析和建议\n2. new_prompt: 优化后的system prompt\n\n请确保输出是有效的JSON，不要包含markdown代码块标记。",
                })
                print(f"[Judge] Added stronger hint for JSON generation (iteration {iteration})")

            try:
                # Call LLM with tools
                print(
                    f"[Judge] Calling LLM with {len(tools) if tools else 0} tools, tool_choice={active_tool_choice}"
                )
                print(
                    f"[Judge] Temperature: {self.temperature}, Configured Max Tokens: {self.max_tokens}, Request Max Tokens: omitted"
                )

                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    tools=tools if tools else None,
                    tool_choice=active_tool_choice,
                )

                if not response.choices:
                    print(f"[Judge] Error: No choices in response")
                    continue

                choice = response.choices[0]
                finish_reason = choice.finish_reason
                message = choice.message

                print(f"[Judge] Finish reason: {finish_reason}")

                # Check if LLM wants to call tools
                if message.tool_calls and len(message.tool_calls) > 0:
                    print(f"[Judge] LLM requested {len(message.tool_calls)} tool calls")
                    last_tool_calls = []
                    planned_signature = _planned_tools_signature(message.tool_calls)
                    if planned_signature and planned_signature == last_plan_signature:
                        repeated_plan_count += 1
                    else:
                        repeated_plan_count = 0
                    last_plan_signature = planned_signature
                    iteration_had_new_result = False
                    iteration_trigger_degrade = False
                    iteration_degrade_reason_code = ""
                    iteration_degrade_reason = ""
                    iteration_degraded_tool_signature = ""
                    assistant_pre_tool_text = (message.content or "").strip()
                    planned_tools = [
                        {
                            "tool": tc.function.name,
                            "arguments_raw": tc.function.arguments,
                            "tool_call_id": tc.id,
                        }
                        for tc in message.tool_calls
                    ]
                    if on_tool_intent:
                        try:
                            on_tool_intent({
                                "session_id": session_id,
                                "round_number": round_number,
                                "phase": "final",
                                "iteration": iteration,
                                "assistant_pre_tool_text": assistant_pre_tool_text,
                                "planned_tools": planned_tools,
                                "timestamp": datetime.now().isoformat(),
                            })
                        except Exception as e:
                            print(f"[Judge] Warning: on_tool_intent callback failed: {e}")

                    # Add assistant message with tool calls to history
                    messages.append({
                        "role": "assistant",
                        "content": message.content,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in message.tool_calls
                        ],
                    })

                    # Execute each tool call
                    for tool_call in message.tool_calls:
                        tool_name = tool_call.function.name
                        tool_call_id = tool_call.id
                        raw_tool_arguments = tool_call.function.arguments

                        print(f"[Judge] Executing tool: {tool_name}")

                        try:
                            # Parse tool arguments
                            tool_args = json.loads(raw_tool_arguments)
                            tool_signature = _tool_call_signature(tool_name, tool_args)

                            # Inject session_id and round_num - ALWAYS override LLM's values
                            # to ensure we use the correct tuning session context
                            if session_id:
                                tool_args["session_id"] = session_id
                            if round_number is not None:
                                tool_args["round_num"] = round_number

                            # Get tool executor
                            executor = self._tool_executors.get(tool_name)
                            tool_result = None
                            tool_error = None
                            started_at = time.perf_counter()
                            if executor:
                                # Execute tool
                                result = executor(**tool_args)

                                # Check if tool execution succeeded
                                if isinstance(result, dict):
                                    if result.get("success"):
                                        tool_result = result.get("data", {})
                                    else:
                                        tool_result = {"error": result.get("error", "Unknown error")}
                                        tool_error = result.get("error", "Unknown error")
                                else:
                                    tool_result = result

                                print(f"[Judge] Tool {tool_name} returned: {type(tool_result).__name__}")
                            else:
                                tool_result = {"error": f"Tool '{tool_name}' not found"}
                                tool_error = f"Tool '{tool_name}' not found"
                                print(f"[Judge] Warning: Unknown tool {tool_name}")
                            latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
                            result_text = json.dumps(tool_result, ensure_ascii=False, default=str)
                            result_size_bytes = len(result_text.encode("utf-8"))
                            if tool_name == "get_step_details":
                                called_get_step_details = True
                            candidate_steps.extend(_extract_candidate_steps(tool_name, tool_result))
                            step_candidates = sorted({int(s) for s in candidate_steps})
                            if tool_error:
                                tool_failure_streaks[tool_signature] = (
                                    tool_failure_streaks.get(tool_signature, 0) + 1
                                )
                                if (
                                    tool_failure_streaks[tool_signature] >= 2
                                    and not iteration_trigger_degrade
                                ):
                                    iteration_trigger_degrade = True
                                    iteration_degrade_reason_code = "tool_error_repeated"
                                    iteration_degraded_tool_signature = tool_signature
                                    iteration_degrade_reason = (
                                        f"工具连续失败: {tool_name} x{tool_failure_streaks[tool_signature]}"
                                    )
                            else:
                                tool_failure_streaks[tool_signature] = 0
                                result_signature = _tool_result_signature(
                                    tool_name=tool_name,
                                    tool_args=tool_args,
                                    tool_result=tool_result,
                                )
                                if result_signature not in seen_tool_result_signatures:
                                    iteration_had_new_result = True
                                seen_tool_result_signatures.add(result_signature)

                            # Call the on_tool_call callback if provided
                            if on_tool_call:
                                try:
                                    on_tool_call({
                                        "tool": tool_name,
                                        "arguments": tool_args,
                                        "result": tool_result,
                                        "error": tool_error,
                                        "session_id": session_id,
                                        "round_number": round_number,
                                        "phase": "final",
                                        "iteration": iteration,
                                        "tool_call_id": tool_call_id,
                                        "assistant_pre_tool_text": assistant_pre_tool_text,
                                        "candidate_steps": step_candidates,
                                        "called_get_step_details": called_get_step_details,
                                        "latency_ms": latency_ms,
                                        "result_size_bytes": result_size_bytes,
                                    })
                                except Exception as e:
                                    print(f"[Judge] Warning: on_tool_call callback failed: {e}")

                            tool_trace = {
                                "tool": tool_name,
                                "arguments": tool_args,
                                "iteration": iteration,
                                "tool_call_id": tool_call_id,
                                "latency_ms": latency_ms,
                                "result_size_bytes": result_size_bytes,
                            }
                            if tool_error:
                                tool_trace["error"] = tool_error
                            last_tool_calls.append(tool_trace)
                            tool_calls_executed.append({
                                "tool": tool_name,
                                "arguments": tool_args,
                                "error": tool_error,
                                "iteration": iteration,
                                "tool_call_id": tool_call_id,
                                "latency_ms": latency_ms,
                                "result_size_bytes": result_size_bytes,
                                "timestamp": datetime.now().isoformat(),
                            })

                            # Add tool result to messages
                            messages.append({
                                "role": "tool",
                                "tool_call_id": tool_call_id,
                                "content": result_text,
                            })

                        except json.JSONDecodeError as e:
                            error_msg = f"Failed to parse tool arguments: {e}"
                            print(f"[Judge] {error_msg}")
                            tool_signature = _tool_call_signature(
                                tool_name,
                                {"_raw_arguments": raw_tool_arguments},
                            )
                            tool_failure_streaks[tool_signature] = (
                                tool_failure_streaks.get(tool_signature, 0) + 1
                            )
                            if (
                                tool_failure_streaks[tool_signature] >= 2
                                and not iteration_trigger_degrade
                            ):
                                iteration_trigger_degrade = True
                                iteration_degrade_reason_code = "tool_error_repeated"
                                iteration_degraded_tool_signature = tool_signature
                                iteration_degrade_reason = (
                                    f"工具连续失败: {tool_name} x{tool_failure_streaks[tool_signature]}"
                                )
                            last_tool_argument_error = {
                                "failure_type": "tool_arguments_json_decode_failed",
                                "tool": tool_name,
                                "tool_call_id": tool_call_id,
                                "raw_arguments": raw_tool_arguments,
                                "json_error": str(e),
                                "timestamp": datetime.now().isoformat(),
                            }
                            last_tool_calls.append({
                                "tool": tool_name,
                                "arguments_raw": raw_tool_arguments,
                                "error": error_msg,
                            })
                            tool_calls_executed.append({
                                "tool": tool_name,
                                "arguments_raw": raw_tool_arguments,
                                "error": error_msg,
                                "timestamp": datetime.now().isoformat(),
                            })
                            messages.append({
                                "role": "tool",
                                "tool_call_id": tool_call_id,
                                "content": json.dumps({"error": error_msg}),
                            })
                        except Exception as e:
                            error_msg = f"Tool execution failed: {e}"
                            print(f"[Judge] {error_msg}")
                            traceback.print_exc()
                            tool_signature = _tool_call_signature(
                                tool_name,
                                {"_raw_arguments": raw_tool_arguments},
                            )
                            tool_failure_streaks[tool_signature] = (
                                tool_failure_streaks.get(tool_signature, 0) + 1
                            )
                            if (
                                tool_failure_streaks[tool_signature] >= 2
                                and not iteration_trigger_degrade
                            ):
                                iteration_trigger_degrade = True
                                iteration_degrade_reason_code = "tool_error_repeated"
                                iteration_degraded_tool_signature = tool_signature
                                iteration_degrade_reason = (
                                    f"工具连续失败: {tool_name} x{tool_failure_streaks[tool_signature]}"
                                )
                            last_tool_calls.append({
                                "tool": tool_name,
                                "arguments_raw": raw_tool_arguments,
                                "error": error_msg,
                            })
                            tool_calls_executed.append({
                                "tool": tool_name,
                                "arguments_raw": raw_tool_arguments,
                                "error": error_msg,
                                "timestamp": datetime.now().isoformat(),
                            })
                            messages.append({
                                "role": "tool",
                                "tool_call_id": tool_call_id,
                                "content": json.dumps({"error": error_msg}),
                            })

                    if (
                        not iteration_trigger_degrade
                        and repeated_plan_count >= 1
                        and not iteration_had_new_result
                    ):
                        iteration_trigger_degrade = True
                        iteration_degrade_reason_code = "repeated_plan_no_progress"
                        iteration_degrade_reason = "连续两轮工具计划相同且未获得新增信息"

                    if iteration_trigger_degrade and active_tool_choice != "none":
                        degrade_triggered = True
                        degrade_reason_code = iteration_degrade_reason_code
                        degrade_reason = iteration_degrade_reason
                        degraded_tool_signature = iteration_degraded_tool_signature
                        degrade_iteration = iteration
                        active_tool_choice = "none"
                        if iteration < max_tool_iterations:
                            messages.append({
                                "role": "user",
                                "content": (
                                    "工具调用出现重复无进展或连续报错。请停止继续调用函数工具，"
                                    "直接基于已有工具结果输出最终JSON（包含 analysis 与 new_prompt）。"
                                ),
                            })

                    # Continue to next iteration to get LLM's response after tool calls
                    continue

                # No tool calls - check if we have a final response
                if message.content:
                    response_text = message.content
                    print(f"[Judge] Got final response: {len(response_text)} chars")

                    # Parse the response
                    result = _parse_judge_response(response_text)
                    if result["new_prompt"]:
                        result["judge_debug"] = {
                            "tool_trace_summary": _current_trace_summary(iteration_idx=iteration),
                            **context_debug,
                        }
                        print(
                            f"[Judge] Successfully parsed judge response (analysis: {len(result['analysis'])} chars, prompt: {len(result['new_prompt'])} chars)"
                        )
                        return result
                    else:
                        print(f"[Judge] Failed to parse response")
                        print(f"[Judge] Response preview: {response_text[:500]}")

                        # If we have more iterations, try again
                        if iteration < max_tool_iterations:
                            # Add a hint message
                            messages.append({
                                "role": "user",
                                "content": "请确保输出有效的JSON格式，包含 analysis 和 new_prompt 字段。",
                            })
                            continue
                        else:
                            return {
                                "analysis": "JSON解析失败",
                                "new_prompt": "",
                                "judge_debug": _build_judge_debug(
                                    failure_type="json_parse_failed",
                                    iteration_idx=iteration,
                                    finish_reason_value=finish_reason,
                                    response_text_value=response_text,
                                ),
                            }
                else:
                    print(f"[Judge] No content in response, finish_reason={finish_reason}")

                    # If stopped due to length, try again
                    if finish_reason == "length":
                        messages.append({
                            "role": "user",
                            "content": "请继续输出，确保完整的JSON响应。",
                        })
                        continue

            except Exception as e:
                print(f"[Judge] Error in iteration {iteration}: {e}")
                print(f"[Judge] Error type: {type(e).__name__}")
                traceback.print_exc()

                # Retry on API errors
                if max_retries > 0:
                    print(f"[Judge] Retrying... ({max_retries - 1} retries left)")
                    max_retries -= 1
                    continue
                else:
                    return {
                        "analysis": f"Judge LLM调用失败: {str(e)}",
                        "new_prompt": "",
                        "judge_debug": _build_judge_debug(
                            failure_type="judge_api_error",
                            iteration_idx=iteration,
                            error_value=str(e),
                        ),
                    }

        # Max iterations reached without final response
        print(f"[Judge] Max tool iterations ({max_tool_iterations}) reached")
        return {
            "analysis": f"达到最大工具调用次数({max_tool_iterations})，未能获取最终响应",
            "new_prompt": "",
            "judge_debug": _build_judge_debug(
                failure_type="max_tool_iterations_reached",
                iteration_idx=max_tool_iterations,
                extra={"max_tool_iterations": max_tool_iterations},
            ),
        }
