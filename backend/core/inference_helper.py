"""
Unified inference helper module for PPO model prediction.

This module provides a consistent inference interface used by both validation
and backtest pages, ensuring identical prediction logic across the application.

Key features:
- Uncertainty estimation using input perturbation
- Configurable deterministic/stochastic inference
- Action interpretation (buy/sell/hold)
- State normalization integration
"""

import numpy as np
import torch
from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Dict, Any, TYPE_CHECKING

from .uncertainty import UncertaintyEstimator, UncertaintyConfig
from .state_space import ActionSpaceConfig

if TYPE_CHECKING:
    from agents.ppo import PPOAgent


@dataclass
class InferenceConfig:
    """Configuration for model inference."""

    deterministic: bool = True
    """Whether to use deterministic policy (mean action) or sample from distribution."""

    uncertainty_enabled: bool = True
    """Whether to enable uncertainty estimation."""

    perturbation_ratio: float = 0.02
    """Perturbation ratio for uncertainty estimation (±2% by default)."""

    shrink_factor: float = 1.0
    """Shrink factor for action adjustment under uncertainty."""

    num_perturbations: int = 10
    """Number of perturbed states for uncertainty estimation."""


@dataclass
class InferenceResult:
    """Result of a single inference step."""

    action: float
    """The action value in [-1, 1] range."""

    original_action: float
    """The original action before uncertainty adjustment."""

    action_type: str
    """Action type: 'buy', 'sell', or 'hold'."""

    action_description: str
    """Human-readable action description."""

    action_percentage: int
    """Action percentage (0-100)."""

    uncertainty: float = 0.0
    """Uncertainty value in [0, 1] range. Higher means less confident."""

    confidence_level: str = "high"
    """Confidence level: 'high', 'medium', or 'low'."""

    confidence_note: str = ""
    """Human-readable confidence explanation."""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API response."""
        return {
            "action": self.action,
            "original_action": self.original_action,
            "action_type": self.action_type,
            "action_description": self.action_description,
            "action_percentage": self.action_percentage,
            "uncertainty": self.uncertainty,
            "confidence_level": self.confidence_level,
            "confidence_note": self.confidence_note
        }


class InferenceHelper:
    """
    Unified PPO model inference helper class.

    Provides consistent inference logic with uncertainty estimation,
    matching the behavior used in backtesting.

    Usage:
        helper = InferenceHelper(agent, InferenceConfig())
        result = helper.infer(state)
        print(f"Action: {result.action_description}, Confidence: {result.confidence_level}")
    """

    def __init__(self, agent: 'PPOAgent', config: InferenceConfig):
        """
        Initialize inference helper.

        Args:
            agent: The PPO agent with loaded model
            config: Inference configuration
        """
        self.agent = agent
        self.config = config

        # Initialize uncertainty estimator if enabled
        self.uncertainty_estimator: Optional[UncertaintyEstimator] = None
        if config.uncertainty_enabled:
            uncertainty_config = UncertaintyConfig(
                enabled=True,
                perturbation_ratio=config.perturbation_ratio,
                shrink_factor=config.shrink_factor,
                num_perturbations=config.num_perturbations
            )
            self.uncertainty_estimator = UncertaintyEstimator(
                uncertainty_config,
                agent.device
            )
            self.uncertainty_estimator.set_policy(agent.policy_old)

    def infer(self, state: np.ndarray) -> InferenceResult:
        """
        Perform inference on a state with optional uncertainty estimation.

        Args:
            state: State array with shape (seq_length, num_features)

        Returns:
            InferenceResult containing action and uncertainty information
        """
        # Get action from agent
        original_action = self.agent.select_action(state, deterministic=self.config.deterministic)
        original_action = float(original_action)

        # Apply uncertainty adjustment if enabled
        uncertainty = 0.0
        adjusted_action = original_action

        if self.uncertainty_estimator is not None and self.config.uncertainty_enabled:
            uncertainty, adjusted_action = self.uncertainty_estimator.estimate_and_adjust(
                state, original_action
            )

        # Interpret action
        action_info = self._interpret_action(adjusted_action)

        # Determine confidence level
        confidence_level, confidence_note = self._get_confidence_info(uncertainty, action_info['type'])

        return InferenceResult(
            action=float(adjusted_action),
            original_action=original_action,
            action_type=action_info['type'],
            action_description=action_info['description'],
            action_percentage=action_info['percentage'],
            uncertainty=float(uncertainty),
            confidence_level=confidence_level,
            confidence_note=confidence_note
        )

    def infer_batch(self, states: List[np.ndarray]) -> List[InferenceResult]:
        """
        Perform inference on multiple states.

        Args:
            states: List of state arrays

        Returns:
            List of InferenceResult objects
        """
        return [self.infer(state) for state in states]

    def _interpret_action(self, action: float) -> Dict[str, Any]:
        """
        Interpret continuous action value.

        Args:
            action: Action value in [-1, 1]

        Returns:
            Dictionary with type, description, and percentage
        """
        if ActionSpaceConfig.is_hold_action(action):
            return {
                "type": "hold",
                "description": "持仓观望",
                "percentage": 0
            }
        elif ActionSpaceConfig.is_buy_action(action):
            percentage = int(action * 100)
            return {
                "type": "buy",
                "description": f"买入 {percentage}% 仓位",
                "percentage": percentage
            }
        else:
            percentage = int(abs(action) * 100)
            return {
                "type": "sell",
                "description": f"卖出 {percentage}% 仓位",
                "percentage": percentage
            }

    def _get_confidence_info(self, uncertainty: float, action_type: str) -> Tuple[str, str]:
        """
        Determine confidence level and generate explanation.

        Args:
            uncertainty: Uncertainty value in [0, 1]
            action_type: The type of action

        Returns:
            Tuple of (confidence_level, confidence_note)
        """
        if uncertainty < 0.2:
            level = "high"
            note = "模型对此决策具有高置信度"
        elif uncertainty < 0.5:
            level = "medium"
            note = "模型置信度中等，建议谨慎"
        else:
            level = "low"
            note = "模型置信度较低，不确定性较高，建议观望"

        # Add action-specific context
        if action_type == "hold":
            if uncertainty > 0.3:
                note += "。由于不确定性，动作已被调整为观望"
        elif uncertainty > 0.5:
            note += f"。原始{action_type}信号因不确定性已被削弱"

        return level, note


def create_inference_helper(
    agent: 'PPOAgent',
    deterministic: bool = True,
    uncertainty_enabled: bool = True,
    perturbation_ratio: float = 0.02,
    shrink_factor: float = 1.0
) -> InferenceHelper:
    """
    Factory function to create an InferenceHelper.

    This is the recommended way to create an InferenceHelper instance,
    matching the backtest page's inference configuration.

    Args:
        agent: PPO agent with loaded model
        deterministic: Use deterministic policy
        uncertainty_enabled: Enable uncertainty estimation
        perturbation_ratio: Perturbation ratio (±percentage)
        shrink_factor: Shrink factor for action adjustment

    Returns:
        Configured InferenceHelper instance
    """
    config = InferenceConfig(
        deterministic=deterministic,
        uncertainty_enabled=uncertainty_enabled,
        perturbation_ratio=perturbation_ratio,
        shrink_factor=shrink_factor
    )
    return InferenceHelper(agent, config)


# Utility function for quick action description (backwards compatibility)
def get_action_description(action) -> dict:
    """
    Convert action number to description.

    This is a standalone utility for cases where InferenceHelper is not used.

    Args:
        action: int (discrete 0-20) or float (continuous -1 to 1)

    Returns:
        Dictionary with type, description, and percentage
    """
    # Handle continuous action (float in [-1, 1])
    if isinstance(action, float) or (isinstance(action, (int, float)) and -1.0 <= action <= 1.0 and not isinstance(action, bool)):
        if ActionSpaceConfig.is_hold_action(float(action)):
            return {"type": "hold", "description": "持仓观望", "percentage": 0}
        elif ActionSpaceConfig.is_buy_action(float(action)):
            percentage = int(action * 100)
            return {"type": "buy", "description": f"买入 {percentage}% 仓位", "percentage": percentage}
        else:
            percentage = int(abs(action) * 100)
            return {"type": "sell", "description": f"卖出 {percentage}% 仓位", "percentage": percentage}

    # Handle discrete action (int 0-20)
    action = int(action)
    if action == 0:
        return {"type": "hold", "description": "持仓观望", "percentage": 0}
    elif 1 <= action <= 10:
        percentage = action * 10
        return {"type": "buy", "description": f"买入 {percentage}% 仓位", "percentage": percentage}
    elif 11 <= action <= 20:
        percentage = (action - 10) * 10
        return {"type": "sell", "description": f"卖出 {percentage}% 仓位", "percentage": percentage}
    else:
        return {"type": "unknown", "description": "未知操作", "percentage": 0}
