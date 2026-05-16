"""
Failure Analyzer for Prompt Tuning.

Identifies critical failure points from step records for prompt optimization.

Analyzes three dimensions:
1. Maximum Deviation: Steps where asset deviates most from baseline
2. Consecutive Underperformance: Periods of 3+ consecutive underperforming steps
3. Wrong Decision: Steps where action direction opposes hindsight-correct direction
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import math


@dataclass
class FailurePoint:
    """Represents a single critical failure point."""

    step: int
    category: str  # "max_deviation", "consecutive_underperform", "wrong_decision"
    severity: float  # 0.0 to 1.0, higher is worse
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "category": self.category,
            "severity": self.severity,
            "details": self.details,
        }


class FailureAnalyzer:
    """Analyzes step records to identify critical failure points."""

    def __init__(
        self,
        max_results: int = 5,
        deviation_threshold: float = -0.02,  # -2% deviation considered significant
        consecutive_min_steps: int = 3,
        consecutive_threshold: float = 0.0,  # Any underperformance counts
        wrong_decision_threshold: float = 0.02,  # 2% opposite move
    ):
        """
        Initialize the analyzer.

        Args:
            max_results: Maximum number of failure points to return per case
            deviation_threshold: Minimum negative gap percentage to consider
            consecutive_min_steps: Minimum consecutive underperforming steps
            consecutive_threshold: Threshold for considering a step as underperforming
            wrong_decision_threshold: Minimum price change to determine correct direction
        """
        self.max_results = max_results
        self.deviation_threshold = deviation_threshold
        self.consecutive_min_steps = consecutive_min_steps
        self.consecutive_threshold = consecutive_threshold
        self.wrong_decision_threshold = wrong_decision_threshold

    def analyze(self, step_records: List[Dict[str, Any]]) -> List[FailurePoint]:
        """
        Analyze step records and return top failure points.

        Args:
            step_records: List of step record dictionaries containing:
                - step: int
                - account_state: {asset, baseline_asset, ...}
                - relative_performance: {asset_gap, asset_gap_pct, is_underperform, ...}
                - action: {raw_action, type, ...}
                - market_data: {open, close, high, low, volume}
                - output: {reasoning}

        Returns:
            List of FailurePoint sorted by severity (highest first), max_results items
        """
        if not step_records:
            return []

        all_failures: List[FailurePoint] = []

        # 1. Find maximum deviation points
        deviation_failures = self._find_max_deviation_points(step_records)
        all_failures.extend(deviation_failures)

        # 2. Find consecutive underperformance periods
        consecutive_failures = self._find_consecutive_underperform_periods(
            step_records
        )
        all_failures.extend(consecutive_failures)

        # 3. Find wrong decision points
        wrong_decision_failures = self._find_wrong_decision_points(step_records)
        all_failures.extend(wrong_decision_failures)

        # Remove duplicates (keep highest severity for each step)
        step_to_failure: Dict[int, FailurePoint] = {}
        for failure in all_failures:
            if failure.step not in step_to_failure:
                step_to_failure[failure.step] = failure
            elif failure.severity > step_to_failure[failure.step].severity:
                step_to_failure[failure.step] = failure

        # Sort by severity descending and return top results
        sorted_failures = sorted(
            step_to_failure.values(), key=lambda f: f.severity, reverse=True
        )
        return sorted_failures[: self.max_results]

    def _find_max_deviation_points(
        self, step_records: List[Dict[str, Any]]
    ) -> List[FailurePoint]:
        """Find steps with maximum asset deviation from baseline."""
        failures: List[FailurePoint] = []

        # Calculate deviations for all steps
        deviations: List[Tuple[int, float, Dict[str, Any]]] = []
        for record in step_records:
            rel_perf = record.get("relative_performance", {})
            gap_pct = rel_perf.get("asset_gap_pct", 0.0)

            if isinstance(gap_pct, (int, float)) and gap_pct < self.deviation_threshold:
                deviations.append((record["step"], gap_pct, rel_perf))

        if not deviations:
            return failures

        # Sort by gap (most negative first)
        deviations.sort(key=lambda x: x[1])

        # Find min and max deviations for severity calculation
        min_gap = deviations[0][1] if deviations else 0
        max_gap = max(d[1] for d in deviations) if deviations else 0
        gap_range = max(abs(min_gap), abs(max_gap), 0.01)

        # Take top 2 most deviating steps
        for step, gap_pct, rel_perf in deviations[:2]:
            # Severity based on relative gap magnitude
            severity = min(1.0, abs(gap_pct) / gap_range)

            failures.append(
                FailurePoint(
                    step=step,
                    category="max_deviation",
                    severity=severity,
                    details={
                        "asset_gap_pct": round(gap_pct, 4),
                        "asset_gap": rel_perf.get("asset_gap", 0),
                        "is_underperform": rel_perf.get("is_underperform", True),
                    },
                )
            )

        return failures

    def _find_consecutive_underperform_periods(
        self, step_records: List[Dict[str, Any]]
    ) -> List[FailurePoint]:
        """Find periods of consecutive underperformance."""
        failures: List[FailurePoint] = []

        # Find consecutive underperforming sequences
        sequences: List[Tuple[int, int, float]] = []  # (start_step, length, avg_gap)
        current_start: Optional[int] = None
        current_length = 0
        current_gaps: List[float] = []

        for i, record in enumerate(step_records):
            rel_perf = record.get("relative_performance", {})
            gap_pct = rel_perf.get("asset_gap_pct", 0.0)

            is_underperform = (
                isinstance(gap_pct, (int, float))
                and gap_pct < self.consecutive_threshold
            )

            if is_underperform:
                if current_start is None:
                    current_start = record["step"]
                    current_length = 1
                    current_gaps = [gap_pct]
                else:
                    current_length += 1
                    current_gaps.append(gap_pct)
            else:
                # End of sequence
                if (
                    current_start is not None
                    and current_length >= self.consecutive_min_steps
                ):
                    avg_gap = sum(current_gaps) / len(current_gaps)
                    sequences.append((current_start, current_length, avg_gap))
                current_start = None
                current_length = 0
                current_gaps = []

        # Handle sequence at end
        if current_start is not None and current_length >= self.consecutive_min_steps:
            avg_gap = sum(current_gaps) / len(current_gaps)
            sequences.append((current_start, current_length, avg_gap))

        if not sequences:
            return failures

        # Calculate severity
        max_length = max(s[1] for s in sequences)
        max_avg_gap = max(abs(s[2]) for s in sequences)

        # Take top 2 worst sequences (by combined length and severity)
        sequences.sort(key=lambda x: x[1] * abs(x[2]), reverse=True)

        for start_step, length, avg_gap in sequences[:2]:
            # Severity combines length and average gap
            length_factor = min(1.0, length / max(1, max_length))
            gap_factor = min(1.0, abs(avg_gap) / max(0.01, max_avg_gap))
            severity = (length_factor + gap_factor) / 2

            failures.append(
                FailurePoint(
                    step=start_step,
                    category="consecutive_underperform",
                    severity=severity,
                    details={
                        "consecutive_length": length,
                        "avg_gap_pct": round(avg_gap, 4),
                        "description": f"连续{length}步跑输基准，平均偏离{abs(avg_gap):.2f}%",
                    },
                )
            )

        return failures

    def _find_wrong_decision_points(
        self, step_records: List[Dict[str, Any]]
    ) -> List[FailurePoint]:
        """
        Find steps where action direction was opposite to hindsight-correct direction.

        Correct direction is determined by subsequent price movement:
        - If price rose significantly after this step, correct action would be buy (positive)
        - If price fell significantly, correct action would be sell (negative)
        """
        failures: List[FailurePoint] = []

        for i, record in enumerate(step_records):
            action_info = record.get("action", {})
            raw_action = action_info.get("raw_action")

            if raw_action is None:
                continue

            # Normalize raw_action to [-1, 1] range
            if isinstance(raw_action, (int, float)):
                action = float(raw_action)
            else:
                continue

            # Determine hindsight-correct direction from next day's price change
            next_price_change = self._get_next_price_change(step_records, i)

            if next_price_change is None:
                continue

            # Determine correct action based on price movement
            if abs(next_price_change) < self.wrong_decision_threshold:
                # Price change too small to determine correct direction
                continue

            correct_action = 1.0 if next_price_change > 0 else -1.0

            # Check if action was in wrong direction
            # Wrong if: action and correct_action have opposite signs AND action is non-trivial
            if action * correct_action < 0 and abs(action) > 0.1:
                # Calculate severity based on:
                # 1. Magnitude of wrong action
                # 2. Magnitude of price change missed
                action_magnitude = abs(action)
                opportunity_cost = abs(next_price_change)

                # Normalize severity
                severity = min(1.0, (action_magnitude + opportunity_cost) / 2)

                failures.append(
                    FailurePoint(
                        step=record["step"],
                        category="wrong_decision",
                        severity=severity,
                        details={
                            "actual_action": round(action, 4),
                            "action_type": action_info.get("type", "unknown"),
                            "correct_direction": "buy" if correct_action > 0 else "sell",
                            "next_price_change_pct": round(next_price_change * 100, 2),
                            "opportunity_cost": round(opportunity_cost, 4),
                            "description": f"策略{self._action_to_desc(action)}，但次日股价{'上涨' if next_price_change > 0 else '下跌'}{abs(next_price_change)*100:.2f}%",
                        },
                    )
                )

        # Sort by severity and take top 2
        failures.sort(key=lambda f: f.severity, reverse=True)
        return failures[:2]

    def _get_next_price_change(
        self, step_records: List[Dict[str, Any]], current_index: int
    ) -> Optional[float]:
        """
        Get the price change percentage from current step to next step.

        Returns:
            Float representing percentage change (e.g., 0.05 = 5% increase)
            None if cannot be determined
        """
        if current_index >= len(step_records) - 1:
            return None

        current_record = step_records[current_index]
        next_record = step_records[current_index + 1]

        current_market = current_record.get("market_data", {})
        next_market = next_record.get("market_data", {})

        current_close = current_market.get("close")
        next_close = next_market.get("close")

        if current_close is None or next_close is None:
            return None

        if not isinstance(current_close, (int, float)) or not isinstance(
            next_close, (int, float)
        ):
            return None

        if current_close == 0:
            return None

        return (next_close - current_close) / current_close

    def _action_to_desc(self, action: float) -> str:
        """Convert action value to Chinese description."""
        if action > 0.3:
            return "大幅买入"
        elif action > 0.1:
            return "小幅买入"
        elif action < -0.3:
            return "大幅卖出"
        elif action < -0.1:
            return "小幅卖出"
        else:
            return "持有"


def analyze_case_failures(
    step_records: List[Dict[str, Any]], max_results: int = 5
) -> List[Dict[str, Any]]:
    """
    Convenience function to analyze a single case.

    Args:
        step_records: List of step record dictionaries
        max_results: Maximum number of failure points to return

    Returns:
        List of failure point dictionaries
    """
    analyzer = FailureAnalyzer(max_results=max_results)
    failures = analyzer.analyze(step_records)
    return [f.to_dict() for f in failures]
