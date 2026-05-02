"""
Uncertainty-aware action adjustment module.

This module implements uncertainty estimation for RL trading decisions by
perturbing input features and measuring output action variance. High uncertainty
leads to action shrinkage, making trades more likely to fall into the dead zone.

Key concept:
    原始状态 → 生成扰动状态集 → 批量推理 → 计算动作标准差 → 调整原始动作
         ↓           ↓              ↓            ↓              ↓
      [state]   [state±2%]    [actions]   [uncertainty]   [adjusted_action]

Shrink adjustment formula:
    adjusted_action = action * (1 - shrink_factor * uncertainty)
"""

import numpy as np
import torch
from dataclasses import dataclass
from typing import Tuple, Optional, List, TYPE_CHECKING

if TYPE_CHECKING:
    from models.networks import ContinuousActorCritic


@dataclass
class UncertaintyConfig:
    """Configuration for uncertainty estimation."""

    enabled: bool = True
    """Whether uncertainty estimation is enabled."""

    perturbation_ratio: float = 0.02
    """Perturbation ratio for input features (±2% by default)."""

    shrink_factor: float = 1.0
    """
    Shrink factor for action adjustment.
    Higher values cause more aggressive shrinkage under uncertainty.

    Formula: adjusted = action * (1 - shrink_factor * uncertainty)

    Example with shrink_factor=1.0:
        action=0.8, uncertainty=0.5 → adjusted = 0.8 * 0.5 = 0.4
        action=0.8, uncertainty=0.2 → adjusted = 0.8 * 0.8 = 0.64
    """

    num_perturbations: int = 10
    """Number of perturbed states to generate for uncertainty estimation."""

    skip_account_features: bool = True
    """
    Whether to skip perturbing account state features (stock_owned, balance).
    These are deterministic values that shouldn't be perturbed.
    """

    account_feature_indices: List[int] = None
    """
    Indices of account features in the state vector (last 2 columns by default).
    Set automatically based on state shape if not provided.
    """


class UncertaintyEstimator:
    """
    Estimates uncertainty in policy decisions by analyzing action variance
    under input perturbations.

    Usage:
        estimator = UncertaintyEstimator(config, device)
        estimator.set_policy(agent.policy_old)

        # During step:
        uncertainty, adjusted_action = estimator.estimate_and_adjust(state, original_action)
    """

    def __init__(self, config: UncertaintyConfig, device: torch.device):
        """
        Initialize uncertainty estimator.

        Args:
            config: Uncertainty configuration
            device: Torch device for inference
        """
        self.config = config
        self.device = device
        self.policy: Optional['ContinuousActorCritic'] = None

        # Cache for perturbation masks (lazily initialized based on state shape)
        self._perturbation_mask: Optional[np.ndarray] = None
        self._state_shape: Optional[Tuple[int, ...]] = None

    def set_policy(self, policy: 'ContinuousActorCritic') -> None:
        """
        Set the policy network for uncertainty estimation.

        Args:
            policy: The policy network (typically agent.policy_old)
        """
        self.policy = policy

    def _init_perturbation_mask(self, state: np.ndarray) -> None:
        """
        Initialize perturbation mask based on state shape.

        The mask indicates which features should be perturbed:
        - 1.0 for features that should be perturbed
        - 0.0 for features that should not be perturbed (e.g., account state)

        Args:
            state: Example state array with shape (seq_length, num_features)
        """
        self._state_shape = state.shape

        # Create mask with all 1s initially
        self._perturbation_mask = np.ones(state.shape, dtype=np.float32)

        if self.config.skip_account_features:
            # By default, last 2 columns are account features (stock_owned, balance)
            # These shouldn't be perturbed as they represent deterministic account state
            if self.config.account_feature_indices is not None:
                indices = self.config.account_feature_indices
            else:
                # Default: last 2 columns
                indices = [-2, -1]

            for idx in indices:
                self._perturbation_mask[:, idx] = 0.0

    def generate_perturbed_states(self, state: np.ndarray) -> np.ndarray:
        """
        Generate multiple perturbed versions of the input state.

        Each perturbed state has features modified by ±perturbation_ratio.
        Account features (if skip_account_features is True) are not perturbed.

        Args:
            state: Original state array with shape (seq_length, num_features)

        Returns:
            Array of perturbed states with shape (num_perturbations, seq_length, num_features)
        """
        # Initialize mask if needed
        if self._perturbation_mask is None or self._state_shape != state.shape:
            self._init_perturbation_mask(state)

        num_perturbations = self.config.num_perturbations
        ratio = self.config.perturbation_ratio

        # Generate random perturbations: uniform in [-ratio, +ratio]
        perturbations = np.random.uniform(
            -ratio, ratio,
            size=(num_perturbations,) + state.shape
        ).astype(np.float32)

        # Apply mask to avoid perturbing account features
        perturbations = perturbations * self._perturbation_mask

        # Create perturbed states: state * (1 + perturbation)
        # This is relative perturbation, appropriate for price-like features
        perturbed_states = state * (1 + perturbations)

        return perturbed_states

    def estimate_uncertainty(self, state: np.ndarray, original_action: float) -> Tuple[float, float]:
        """
        Estimate uncertainty by measuring action variance under perturbations.

        Args:
            state: Original state array with shape (seq_length, num_features)
            original_action: The action selected by the policy for the original state

        Returns:
            Tuple of (uncertainty, adjusted_action) where:
            - uncertainty: Normalized uncertainty in [0, 1]
            - adjusted_action: Action after applying shrinkage based on uncertainty
        """
        if self.policy is None:
            # No policy set, return original action unchanged
            return 0.0, original_action

        if not self.config.enabled:
            return 0.0, original_action

        # Generate perturbed states
        perturbed_states = self.generate_perturbed_states(state)

        # Batch inference
        with torch.no_grad():
            # Convert to tensor: (num_perturbations, seq_length, num_features)
            states_tensor = torch.FloatTensor(perturbed_states).to(self.device)

            # Set policy to eval mode for consistent results
            self.policy.eval()

            # Get mean actions (deterministic) for all perturbed states
            # Using get_action_mean_std to get the policy mean without sampling
            try:
                mu, _ = self.policy.get_action_mean_std(states_tensor)
                actions = mu.cpu().numpy().flatten()
            except AttributeError:
                # Fallback: use act with deterministic=True
                actions_list = []
                for i in range(len(states_tensor)):
                    single_state = states_tensor[i:i+1]
                    action, _, _ = self.policy.act(single_state, deterministic=True)
                    actions_list.append(action.cpu().numpy().flatten()[0])
                actions = np.array(actions_list)

            # Restore training mode
            self.policy.train()

        # Calculate action standard deviation as uncertainty measure
        action_std = np.std(actions)
        action_mean = np.mean(actions)

        # Normalize uncertainty to [0, 1]
        # Use coefficient of variation (std / |mean|) as uncertainty measure
        # This is scale-invariant and handles different action magnitudes
        if abs(action_mean) > 1e-6:
            raw_uncertainty = action_std / abs(action_mean)
        else:
            # When mean is near zero, use absolute std
            raw_uncertainty = action_std

        # Clamp uncertainty to [0, 1] using tanh-like transformation
        # Typical raw_uncertainty values: 0.1 (low) to 1.0+ (high)
        uncertainty = min(1.0, raw_uncertainty)

        # Apply shrinkage adjustment
        # adjusted = action * (1 - shrink_factor * uncertainty)
        shrink_multiplier = 1.0 - self.config.shrink_factor * uncertainty
        shrink_multiplier = max(0.0, min(1.0, shrink_multiplier))  # Clamp to [0, 1]

        adjusted_action = original_action * shrink_multiplier

        return uncertainty, adjusted_action

    def estimate_and_adjust(self, state: np.ndarray, original_action: float) -> Tuple[float, float]:
        """
        Convenience method: estimate uncertainty and return adjusted action.

        This is the main entry point for use during environment step.

        Args:
            state: Original state array
            original_action: Action selected by policy

        Returns:
            Tuple of (uncertainty, adjusted_action)
        """
        return self.estimate_uncertainty(state, original_action)


def create_uncertainty_estimator(
    enabled: bool = True,
    perturbation_ratio: float = 0.02,
    shrink_factor: float = 1.0,
    device: Optional[torch.device] = None
) -> UncertaintyEstimator:
    """
    Factory function to create an UncertaintyEstimator.

    Args:
        enabled: Whether uncertainty estimation is enabled
        perturbation_ratio: Perturbation ratio (±percentage)
        shrink_factor: Shrink factor for action adjustment
        device: Torch device (defaults to CUDA if available)

    Returns:
        Configured UncertaintyEstimator instance
    """
    config = UncertaintyConfig(
        enabled=enabled,
        perturbation_ratio=perturbation_ratio,
        shrink_factor=shrink_factor
    )

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    return UncertaintyEstimator(config, device)


if __name__ == "__main__":
    # Simple test
    import torch

    print("Testing UncertaintyEstimator...")

    # Create estimator
    config = UncertaintyConfig(
        enabled=True,
        perturbation_ratio=0.02,
        shrink_factor=1.0,
        num_perturbations=10
    )
    device = torch.device('cpu')
    estimator = UncertaintyEstimator(config, device)

    # Test perturbation generation
    test_state = np.random.randn(10, 20).astype(np.float32)  # (seq_length=10, features=20)
    perturbed = estimator.generate_perturbed_states(test_state)

    print(f"Original state shape: {test_state.shape}")
    print(f"Perturbed states shape: {perturbed.shape}")
    print(f"Number of perturbations: {config.num_perturbations}")

    # Check that last 2 columns (account features) are not perturbed
    for i in range(config.num_perturbations):
        assert np.allclose(perturbed[i, :, -2], test_state[:, -2]), "Account feature was perturbed!"
        assert np.allclose(perturbed[i, :, -1], test_state[:, -1]), "Account feature was perturbed!"

    print("✓ Account features correctly preserved")
    print("✓ All tests passed!")
