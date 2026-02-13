"""
Judge LLM client for Prompt Tuning.

Calls a Judge LLM to analyze backtest results and suggest improved system prompts.
"""

import json
import os
import re
import sys
import traceback
from typing import Optional, Dict, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from .models import JudgeLLMConfig, TuningRound, ScoringWeights
from .mcp_server import build_judge_context_summary


# --- Judge System Prompt ---

JUDGE_SYSTEM_PROMPT = """You are a financial trading system prompt engineering expert.
Your task is to analyze LLM trading agent backtest results and optimize its System Prompt to improve trading performance.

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
- Do not delete Input Data Schema section structure definitions
- Maintain prompt executability and clarity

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
3. new_prompt must be a complete, executable system prompt
4. Keep prompts clear and executable
5. Focus optimization on: market state recognition, decision logic, risk control, position management
"""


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
        "| 股票 | 区间 | 标签 | 绝对收益% | Buy&Hold% | 超额收益% | 最大回撤% | 评分 |"
    )
    lines.append(
        "|------|------|------|-----------|-----------|-----------|-----------|------|"
    )

    for r in current_round.backtest_results:
        tc = r.test_case
        if r.status == "completed":
            lines.append(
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

    return "\n".join(lines)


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

        # Debug: log resolved config (without api_key)
        print(
            f"[JudgeLLMClient] Initialized: api_base_url={self.api_base_url}, model={self.model}, "
            f"temperature={self.temperature}, max_tokens={self.max_tokens}, "
            f"has_api_key={bool(self.api_key)}"
        )

        # Lazy-init OpenAI client
        self._client = None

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
                    f"[Judge] Temperature: {self.temperature}, Max Tokens: {self.max_tokens}"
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
                    max_tokens=self.max_tokens,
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
        }
