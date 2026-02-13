"""
Analyze LLM backtest action traces for position progression and rule consistency.

Usage:
  python backend/scripts/analyze_llm_case_actions.py --input cases.jsonl --initial-position 65.9
  cat cases.jsonl | python backend/scripts/analyze_llm_case_actions.py --initial-position 65.9
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass
class ActionCase:
    date: str
    step: int
    action: float
    action_type: str
    price: float
    reasoning: str


STATE_RULES: Dict[str, Tuple[float, float]] = {
    # From backend/core/config.py LLMConfig.system_prompt
    "A": (0.9, 1.0),    # 主升浪突破
    "B": (0.3, 0.5),    # 黄金坑低吸
    "C": (-1.0, -1.0),  # 趋势破位（策略定义为清仓）
    "D": (-0.15, 0.15), # 震荡持有
    "F": (-0.15, 0.15), # 超买整理持有
}


def _normalize_reasoning(raw: str) -> str:
    raw = (raw or "").strip()
    if not raw:
        return ""
    # Some traces store nested JSON string in "reasoning".
    if raw.startswith("{") and '"reasoning"' in raw:
        try:
            data = json.loads(raw)
            nested = data.get("reasoning")
            if isinstance(nested, str) and nested.strip():
                return nested.strip()
        except Exception:
            pass
    return raw


def load_cases(lines: Iterable[str]) -> List[ActionCase]:
    cases: List[ActionCase] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        data = json.loads(line)
        cases.append(
            ActionCase(
                date=str(data.get("date", "")),
                step=int(data.get("step", 0)),
                action=float(data.get("action", 0.0)),
                action_type=str(data.get("action_type", "")),
                price=float(data.get("price", 0.0)),
                reasoning=_normalize_reasoning(str(data.get("reasoning", ""))),
            )
        )
    return sorted(cases, key=lambda x: x.step)


def infer_state(reasoning: str) -> Optional[str]:
    m = re.search(r"状态\s*([A-F])", reasoning, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return None


def simulate_position_ratio(initial_ratio: float, actions: List[float]) -> List[float]:
    """
    Simulate position ratio under env semantics:
    - buy: spend action% of remaining cash
    - sell: sell |action|% of current holdings
    """
    pos = max(0.0, min(1.0, initial_ratio / 100.0))
    out: List[float] = []
    for a in actions:
        if a > 0:
            pos = pos + a * (1.0 - pos)
        elif a < 0:
            pos = pos * (1.0 - abs(a))
        pos = max(0.0, min(1.0, pos))
        out.append(pos * 100.0)
    return out


def check_rule_mismatches(cases: List[ActionCase]) -> List[str]:
    issues: List[str] = []
    for c in cases:
        state = infer_state(c.reasoning)
        if state and state in STATE_RULES:
            lo, hi = STATE_RULES[state]
            if not (lo <= c.action <= hi):
                issues.append(
                    f"[step {c.step} {c.date}] 状态{state}建议动作区间[{lo}, {hi}]，"
                    f"但实际action={c.action:.3f}"
                )

        if "主升浪" in c.reasoning and c.action < 0.8:
            issues.append(
                f"[step {c.step} {c.date}] 推理提到'主升浪'，但action={c.action:.3f}未达到积极加仓阈值(>=0.8)"
            )

        # Catch obvious numeric contradiction:
        # "价格x < SMA-60(y) 但 > SMA-30(z)" while x <= z
        m = re.search(
            r"价格\s*([-\d.]+)\s*<\s*SMA-60[（(]\s*([-\d.]+)\s*[)）]\s*但\s*>\s*SMA-30[（(]\s*([-\d.]+)\s*[)）]",
            c.reasoning,
        )
        if m:
            price = float(m.group(1))
            sma30 = float(m.group(3))
            if not (price > sma30):
                issues.append(
                    f"[step {c.step} {c.date}] 推理数值自相矛盾: 声称价格>{sma30:.4f}(SMA-30) "
                    f"但价格仅{price:.4f}"
                )
    return issues


def run_analysis(cases: List[ActionCase], initial_position: float) -> str:
    actions = [c.action for c in cases]
    pos_path = simulate_position_ratio(initial_position, actions)
    max_pos = max(pos_path) if pos_path else initial_position
    issues = check_rule_mismatches(cases)

    lines: List[str] = []
    lines.append("=== LLM Action Case Analysis ===")
    lines.append(f"样本数: {len(cases)}")
    lines.append(f"初始仓位: {initial_position:.2f}%")
    lines.append("")
    lines.append("步骤复盘 (action按环境语义执行):")
    lines.append("step  date        action   state  仓位(执行后)")

    for c, pos in zip(cases, pos_path):
        state = infer_state(c.reasoning) or "-"
        lines.append(f"{c.step:>4}  {c.date:<10}  {c.action:>+6.2f}   {state:^5}  {pos:>8.2f}%")

    lines.append("")
    lines.append(f"最高仓位: {max_pos:.2f}%")
    lines.append("结论: 当前序列未满仓的直接原因是动作序列本身没有持续给出接近1.0的买入，且中途有-0.5减仓。")
    lines.append("      在该环境中 action=0.4 仅表示“使用40%剩余现金买入”，不是“把总仓位调到40%或100%”。")

    if issues:
        lines.append("")
        lines.append("规则一致性告警:")
        for item in issues:
            lines.append(f"- {item}")
    else:
        lines.append("")
        lines.append("规则一致性检查: 未发现明显冲突。")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze LLM backtest action traces.")
    parser.add_argument(
        "--input",
        type=str,
        default="",
        help="JSONL file path. If omitted, read JSONL from stdin.",
    )
    parser.add_argument(
        "--initial-position",
        type=float,
        default=0.0,
        help="Initial position ratio in percent (e.g. 65.9).",
    )
    args = parser.parse_args()

    if args.input:
        with open(args.input, "r", encoding="utf-8") as f:
            lines = f.readlines()
    else:
        lines = sys.stdin.read().splitlines()

    if not lines:
        print("No input data. Provide --input JSONL or pipe JSONL via stdin.", file=sys.stderr)
        return 2

    cases = load_cases(lines)
    report = run_analysis(cases, args.initial_position)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
