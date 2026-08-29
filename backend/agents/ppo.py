"""
PPO (Proximal Policy Optimization) Agent implementation.
"""

import os
import sys
import copy
from dataclasses import asdict, fields, is_dataclass
from typing import Optional, Callable, Dict, Any, List
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.config import TrainingConfig, ModelConfig, ReturnPredictionConfig
from models.networks import ActorCritic, ContinuousActorCritic
from agents.buffer import RolloutBuffer
from models.losses import (
    ReturnPredictionLoss,
    ReturnPredictionFocalLoss,
    ReturnPredictionTriClassLoss,
    ReturnPredictionValueLoss,
)
from training.normalization import RunningMeanStd, normalize_returns_for_value_loss


# Device configuration
def get_device() -> torch.device:
    """Get available device (CUDA if available, else CPU)."""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        torch.cuda.empty_cache()
        print(f"Device: {torch.cuda.get_device_name(device)}")
    else:
        device = torch.device('cpu')
        print("Device: CPU")
    return device


class TrainingCallback:
    """Base class for training callbacks."""
    
    def on_step(self, step: int, info: Dict[str, Any]) -> None:
        """Called after each environment step."""
        pass
    
    def on_update(self, metrics: Dict[str, float]) -> None:
        """Called after each policy update."""
        pass
    
    def on_episode_end(self, episode: int, total_reward: float) -> None:
        """Called at the end of each episode."""
        pass


class PPOAgent:
    """
    Proximal Policy Optimization agent.
    
    Implements the PPO-Clip algorithm for discrete action spaces.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int = 21,
        training_config: Optional[TrainingConfig] = None,
        model_config: Optional[ModelConfig] = None,
        device: Optional[torch.device] = None,
        continuous: bool = False,
        return_prediction_config = None
    ):
        """
        Initialize PPO agent.

        Args:
            state_dim: Dimension of state space
            action_dim: Number of discrete actions (ignored if continuous=True)
            training_config: Training hyperparameters
            model_config: Model architecture configuration
            device: Torch device
            continuous: Use continuous action space [-1, 1]
            return_prediction_config: Optional ReturnPredictionConfig for auxiliary task
        """
        self.training_config = training_config or TrainingConfig()
        self.model_config = model_config or ModelConfig()
        self.model_config = model_config or ModelConfig()
        self.device = device or get_device()
        self.state_dim = state_dim
        self.feature_names = None  # To be set by training process
        self._partial_load_warning = False  # Flag for partial weight loading

        # Return Prediction Auxiliary Task settings
        self.return_prediction_config = return_prediction_config
        self.use_return_prediction = return_prediction_config is not None and return_prediction_config.enabled
        if self.use_return_prediction:
            self.return_pred_target_mode = str(
                getattr(return_prediction_config, 'target_mode', 'direction_value')
            ).lower()
            raw_horizons = tuple(getattr(return_prediction_config, 'horizons', (20, -20)))
            raw_weights = tuple(getattr(return_prediction_config, 'horizon_weights', (1.0,) * len(raw_horizons)))
            if self.return_pred_target_mode == 'large_trend_binary':
                positive_horizons = tuple(int(h) for h in raw_horizons if int(h) > 0)
                horizon = positive_horizons[0] if positive_horizons else abs(int(raw_horizons[0]))
                self.return_pred_horizons = (horizon,)
                return_pred_loss_weights = (1.0,)
            elif self.return_pred_target_mode in {'event_triclass', 'threshold_triclass', 'pivot_event_triclass'}:
                self.return_pred_horizons = raw_horizons
                return_pred_loss_weights = (1.0, 1.0, 1.0)
            else:
                self.return_pred_horizons = raw_horizons
                return_pred_loss_weights = raw_weights
            aux_loss_type = getattr(return_prediction_config, 'aux_loss_type', 'bce')
            self.return_pred_aux_loss_type = str(aux_loss_type).lower()
            if self.return_pred_target_mode == 'direction_value':
                self.return_pred_loss_fn = ReturnPredictionValueLoss()
                self.return_pred_aux_loss_type = 'smooth_l1'
            elif self.return_pred_target_mode in {'event_triclass', 'threshold_triclass', 'pivot_event_triclass'}:
                if self.return_pred_aux_loss_type not in {'cross_entropy', 'ce', 'focal'}:
                    self.return_pred_aux_loss_type = 'cross_entropy'
                focal_gamma = (
                    getattr(return_prediction_config, 'focal_gamma', 2.0)
                    if self.return_pred_aux_loss_type == 'focal'
                    else 0.0
                )
                self.return_pred_loss_fn = ReturnPredictionTriClassLoss(
                    class_weights=getattr(
                        return_prediction_config,
                        'triclass_class_weights',
                        (3.0, 1.0, 3.0),
                    ),
                    class_weight_mode=getattr(
                        return_prediction_config,
                        'triclass_class_weight_mode',
                        'balanced',
                    ),
                    focal_gamma=focal_gamma,
                    max_class_weight=getattr(
                        return_prediction_config,
                        'triclass_max_class_weight',
                        8.0,
                    ),
                    neutral_false_positive_weight=getattr(
                        return_prediction_config,
                        'triclass_neutral_false_positive_weight',
                        0.75,
                    ),
                )
            elif self.return_pred_aux_loss_type == 'focal':
                self.return_pred_loss_fn = ReturnPredictionFocalLoss(
                    horizons=self.return_pred_horizons,
                    horizon_weights=return_pred_loss_weights,
                    gamma=getattr(return_prediction_config, 'focal_gamma', 2.0),
                    alpha_mode=getattr(return_prediction_config, 'focal_alpha_mode', 'auto'),
                    alpha=getattr(return_prediction_config, 'focal_alpha', 0.25)
                )
            else:
                if self.return_pred_target_mode == 'large_trend_binary':
                    self.return_pred_aux_loss_type = 'bce'
                self.return_pred_loss_fn = ReturnPredictionLoss(
                    horizons=self.return_pred_horizons,
                    horizon_weights=return_pred_loss_weights
                )
            self.return_pred_initial_weight = return_prediction_config.loss_weight_initial
            self.return_pred_final_weight = return_prediction_config.loss_weight_final
            self.return_pred_aux_weight_min = getattr(return_prediction_config, 'aux_weight_min', 0.05)
            self.return_pred_training_stage = getattr(return_prediction_config, 'training_stage', 'two_stage')
            self.return_pred_stage1_steps = int(getattr(return_prediction_config, 'stage1_steps', 20000))
            self.return_pred_stage1_policy_coef = float(getattr(return_prediction_config, 'stage1_policy_coef', 0.0))
            self.return_pred_stage1_freeze_critic = bool(getattr(return_prediction_config, 'stage1_freeze_critic', True))
            self.return_pred_stage2_aux_decay_steps = int(getattr(return_prediction_config, 'stage2_aux_decay_steps', 100000))
            self.return_pred_stage2_aux_update_mode = self._resolve_stage2_aux_update_mode(
                getattr(return_prediction_config, 'stage2_aux_update_mode', 'auto')
            )
            self.return_pred_stage2_aux_max_policy_ratio = float(
                getattr(return_prediction_config, 'stage2_aux_max_policy_ratio', 0.10)
            )
            self.return_pred_stage2_aux_policy_ratio_floor = float(
                getattr(return_prediction_config, 'stage2_aux_policy_ratio_floor', 1e-4)
            )
            self.return_pred_stage2_aux_backbone_grad = bool(getattr(return_prediction_config, 'stage2_aux_backbone_grad', False))
            self.stage2_imitation_enabled = bool(getattr(return_prediction_config, 'stage2_imitation_enabled', True))
            self.stage2_imitation_weight_initial = float(getattr(return_prediction_config, 'stage2_imitation_weight_initial', 0.08))
            self.stage2_imitation_weight_final = float(getattr(return_prediction_config, 'stage2_imitation_weight_final', 0.01))
            self.stage2_imitation_decay_steps = int(getattr(return_prediction_config, 'stage2_imitation_decay_steps', 80000))
        else:
            self.return_pred_horizons = ()
            self.return_pred_target_mode = 'threshold_binary'
            self.return_pred_loss_fn = None
            self.return_pred_aux_loss_type = 'bce'
            self.return_pred_aux_weight_min = 0.0
            self.return_pred_training_stage = 'joint'
            self.return_pred_stage1_steps = 0
            self.return_pred_stage1_policy_coef = 1.0
            self.return_pred_stage1_freeze_critic = False
            self.return_pred_stage2_aux_decay_steps = 0
            self.return_pred_stage2_aux_update_mode = 'online'
            self.return_pred_stage2_aux_max_policy_ratio = 0.0
            self.return_pred_stage2_aux_policy_ratio_floor = 1e-4
            self.return_pred_stage2_aux_backbone_grad = False
            self.stage2_imitation_enabled = False
            self.stage2_imitation_weight_initial = 0.0
            self.stage2_imitation_weight_final = 0.0
            self.stage2_imitation_decay_steps = 0

        # Extract hyperparameters
        self.gamma = self.training_config.gamma
        self.eps_clip = self.training_config.eps_clip
        self.K_epochs = self.training_config.K_epochs

        # MHV (Multi-Head Value) settings
        self.use_mhv = getattr(self.training_config, 'use_mhv', False)
        self.num_value_heads = getattr(self.training_config, 'num_value_heads', 5) if self.use_mhv else 1
        self.value_head_weights = getattr(self.training_config, 'value_head_weights', (1.0, 1.0, 1.0, 1.0, 1.0))
        self.mhv_head_names = getattr(self.training_config, 'mhv_head_names', ("Return", "Risk", "Alpha", "Efficiency", "Cost"))

        # Initialize buffer with MHV support and return prediction support
        self.buffer = RolloutBuffer(
            num_reward_components=self.num_value_heads if self.use_mhv else 0,
            store_return_targets=self.use_return_prediction
        )
        
        # Initialize PER buffer if enabled
        self.use_per = self.training_config.use_per
        if self.use_per:
            from agents.priority_buffer import PrioritizedReplayBuffer
            self.per_buffer = PrioritizedReplayBuffer(
                capacity=self.training_config.per_capacity,
                alpha=self.training_config.per_alpha,
                beta=self.training_config.per_beta
            )
        self.per_batch_size = self.training_config.per_batch_size
        
        # Large Buffer Mode settings
        self.large_buffer_mode = getattr(self.training_config, 'large_buffer_mode', False)
        self.buffer_size = getattr(self.training_config, 'buffer_size', 2048)
        self.mini_batch_size = getattr(self.training_config, 'mini_batch_size', 64)
        self.use_gae = getattr(self.training_config, 'use_gae', True)
        self.gae_lambda = getattr(self.training_config, 'gae_lambda', 0.95)
        self.normalize_advantage = getattr(self.training_config, 'normalize_advantage', True)
        self.normalize_returns = bool(getattr(self.training_config, 'normalize_returns', False))
        self.return_normalization_mode = str(
            getattr(self.training_config, 'return_normalization_mode', 'std') or 'std'
        ).lower()
        self.return_normalization_clip = float(
            getattr(self.training_config, 'return_normalization_clip', 10.0)
        )
        self.return_rms = RunningMeanStd()
        
        # Store continuous mode flag
        self.continuous = continuous
        self._explicit_training_stage = ""
        self.stage2_imitation_anchor = None
        
        # Initialize networks based on action space type
        if continuous:
            # Continuous action space: output single value in [-1, 1]
            self.policy = ContinuousActorCritic(
                state_dim,
                hidden_dim=self.model_config.hidden_dim,
                num_residual_lstm=self.model_config.residual_num_lstm,
                num_residual_fc=self.model_config.residual_num_fc,
                dropout=self.model_config.dropout,
                architecture=self.model_config.architecture,
                seq_len=getattr(self.model_config, 'seq_len', 10),
                n_heads=self.model_config.n_heads,
                d_ff=self.model_config.d_ff,
                e_layers=self.model_config.e_layers,
                init_log_std=getattr(self.model_config, 'init_log_std', -0.7),
                num_value_heads=self.num_value_heads,
                value_head_weights=self.value_head_weights,
                use_return_prediction=self.use_return_prediction,
                return_pred_horizons=self.return_pred_horizons if self.use_return_prediction else (20, -20),
                return_pred_target_mode=self.return_pred_target_mode,
            ).to(self.device)

            # 分离的优化器：actor 和 critic 使用独立的学习率
            self.optimizer_actor = torch.optim.Adam(
                self.policy.get_actor_parameters(),
                lr=self.training_config.lr_actor
            )
            self.optimizer_critic = torch.optim.Adam(
                self.policy.get_critic_parameters(),
                lr=self.training_config.lr_critic
            )

            # Old policy for PPO update
            self.policy_old = ContinuousActorCritic(
                state_dim,
                hidden_dim=self.model_config.hidden_dim,
                num_residual_lstm=self.model_config.residual_num_lstm,
                num_residual_fc=self.model_config.residual_num_fc,
                dropout=self.model_config.dropout,
                architecture=self.model_config.architecture,
                seq_len=getattr(self.model_config, 'seq_len', 10),
                n_heads=self.model_config.n_heads,
                d_ff=self.model_config.d_ff,
                e_layers=self.model_config.e_layers,
                init_log_std=getattr(self.model_config, 'init_log_std', -0.7),
                num_value_heads=self.num_value_heads,
                value_head_weights=self.value_head_weights,
                use_return_prediction=self.use_return_prediction,
                return_pred_horizons=self.return_pred_horizons if self.use_return_prediction else (20, -20),
                return_pred_target_mode=self.return_pred_target_mode,
            ).to(self.device)
            self.policy_old.load_state_dict(self.policy.state_dict())
        else:
            # Discrete action space: original implementation
            self.policy = ActorCritic(
                state_dim,
                action_dim,
                hidden_dim=self.model_config.hidden_dim,
                num_residual_lstm=self.model_config.residual_num_lstm,
                num_residual_fc=self.model_config.residual_num_fc,
                dropout=self.model_config.dropout_lstm
            ).to(self.device)
            
            # Optimizer
            self.optimizer = torch.optim.Adam([
                {'params': self.policy.actor.parameters(), 'lr': self.training_config.lr_actor},
                {'params': self.policy.critic.parameters(), 'lr': self.training_config.lr_critic}
            ])
            
            # Old policy for PPO update
            self.policy_old = ActorCritic(
                state_dim,
                action_dim,
                hidden_dim=self.model_config.hidden_dim,
                num_residual_lstm=self.model_config.residual_num_lstm,
                num_residual_fc=self.model_config.residual_num_fc,
                dropout=self.model_config.dropout_lstm
            ).to(self.device)
            self.policy_old.load_state_dict(self.policy.state_dict())
        
        # Loss function
        self.MseLoss = nn.MSELoss(reduction='none')  # Changed for PER weighting
        
        # Callbacks
        self.callbacks: List[TrainingCallback] = []
        
        # Training state
        self.total_steps = 0
        self.total_updates = 0

        # Entropy coefficient with annealing (from TrainingConfig)
        if training_config is not None:
            self.entropy_coef = training_config.entropy_coef
            self.entropy_coef_end = training_config.entropy_coef_end
            self.entropy_decay_steps = training_config.entropy_decay_steps
        else:
            self.entropy_coef = 0.05
            self.entropy_coef_end = 0.01
            self.entropy_decay_steps = 500000
    
    def _get_current_entropy_coef(self) -> float:
        """Get current entropy coefficient with linear annealing based on total_updates."""
        if self.entropy_decay_steps <= 0:
            return self.entropy_coef
        progress = min(1.0, self.total_updates / self.entropy_decay_steps)
        return self.entropy_coef_end + (self.entropy_coef - self.entropy_coef_end) * (1.0 - progress)

    def set_stage2_imitation_anchor_from_current(self) -> bool:
        """Freeze the current policy as the Stage2 behavior teacher."""
        if not self.continuous or not self.stage2_imitation_enabled:
            self.stage2_imitation_anchor = None
            return False

        self.stage2_imitation_anchor = copy.deepcopy(self.policy).to(self.device)
        self.stage2_imitation_anchor.eval()
        for param in self.stage2_imitation_anchor.parameters():
            param.requires_grad_(False)
        return True

    def set_stage2_imitation_anchor_from_checkpoint(self, checkpoint_path: str) -> bool:
        """Load the Stage1 actor into a frozen Stage2 behavior teacher."""
        if not self.continuous or not self.stage2_imitation_enabled:
            self.stage2_imitation_anchor = None
            return False

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        anchor = copy.deepcopy(self.policy).to(self.device)
        if isinstance(checkpoint, dict) and "actor_state_dict" in checkpoint:
            anchor.load_actor_state_dict(checkpoint["actor_state_dict"])
        elif isinstance(checkpoint, dict) and "policy_state_dict" in checkpoint:
            anchor.load_state_dict(checkpoint["policy_state_dict"], strict=False)
        else:
            anchor.load_state_dict(checkpoint, strict=False)

        anchor.eval()
        for param in anchor.parameters():
            param.requires_grad_(False)
        self.stage2_imitation_anchor = anchor
        return True

    def _get_stage2_imitation_weight(self, stage1_active: bool) -> float:
        if (
            stage1_active
            or not self.continuous
            or not self.stage2_imitation_enabled
            or self.stage2_imitation_anchor is None
        ):
            return 0.0

        decay_steps = max(0, int(self.stage2_imitation_decay_steps))
        if decay_steps <= 0:
            return max(0.0, float(self.stage2_imitation_weight_final))

        stage2_steps = max(0, int(self.total_steps) - max(0, int(self.return_pred_stage1_steps)))
        progress = min(1.0, stage2_steps / float(decay_steps))
        weight = float(self.stage2_imitation_weight_initial) + (
            float(self.stage2_imitation_weight_final) - float(self.stage2_imitation_weight_initial)
        ) * progress
        return max(0.0, weight)

    def _compute_stage2_imitation_anchor_loss(
        self,
        states: torch.Tensor,
        weight: float,
        policy_loss_value: float,
    ) -> tuple:
        if weight <= 0.0 or self.stage2_imitation_anchor is None:
            return torch.tensor(0.0, device=self.device), {}

        with torch.no_grad():
            _, target_mean, _ = self.stage2_imitation_anchor.actor_forward(states)
        _, action_mean, _ = self.policy.actor_forward(states)
        raw_loss = F.smooth_l1_loss(action_mean, target_mean.detach())
        weighted_loss = float(weight) * raw_loss
        mae = (action_mean - target_mean.detach()).abs().mean()
        metrics = {
            "stage2_imitation_loss": float(weighted_loss.detach().item()),
            "stage2_imitation_raw_loss": float(raw_loss.detach().item()),
            "stage2_imitation_weight": float(weight),
            "stage2_imitation_mae": float(mae.detach().item()),
            "stage2_imitation_policy_ratio": float(
                weighted_loss.detach().item() / (abs(float(policy_loss_value)) + 1e-8)
            ),
            "stage2_imitation_action_mean": float(action_mean.detach().mean().item()),
            "stage2_imitation_target_mean": float(target_mean.detach().mean().item()),
        }
        return weighted_loss, metrics
    
    def add_callback(self, callback: TrainingCallback) -> None:
        """Add a training callback."""
        self.callbacks.append(callback)
    
    def select_action(self, state: np.ndarray, deterministic: bool = False, return_dist: bool = False):
        """
        Select action using current policy.
        
        Args:
            state: Current state (numpy array)
            deterministic: If True, use greedy action selection (for backtest/evaluation)
            
        Returns:
            Selected action (int for discrete, float for continuous)
            If return_dist is True, returns (action, dist_params_dict)
        """
        # Set model mode
        if deterministic:
            self.policy_old.eval()  # Disable dropout for consistent results
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).to(self.device)
            
            # Handle state dimensions
            if state_tensor.dim() == 2:
                state_tensor = state_tensor.unsqueeze(0)  # Add batch dimension
            
            action, action_logprob, state_val = self.policy_old.act(state_tensor, deterministic=deterministic)
            
            dist_params = None
            if return_dist:
                if self.continuous:
                    # For continuous, mu is the mean
                    mu, _ = self.policy_old.get_action_mean_std(state_tensor)
                else:
                    # For discrete, mu is the probability distribution
                    # ActorCritic.actor returns softmax probabilities
                    mu = self.policy_old.actor(state_tensor)
                
                dist_params = {
                    'log_prob': action_logprob.item(),
                    'mu': mu.cpu().numpy(), 
                    'state_val': state_val.item()
                }
        
        # Restore training mode
        if deterministic:
            self.policy_old.train()
        
        # Only store in buffer during training (non-deterministic mode)
        if not deterministic:
            self.buffer.states.append(state_tensor)
            self.buffer.actions.append(action)
            self.buffer.logprobs.append(action_logprob)
            self.buffer.state_values.append(state_val)
        
        # Return appropriate type based on action space
        if self.continuous:
            # Continuous: return float in [-1, 1]
            result = action.squeeze().item()
        else:
            # Discrete: return integer action
            result = action.item()
            
        if return_dist:
            return result, dist_params
        return result

    def get_action_prob_from_mu(self, mu, n):
        """
        Sample n actions from the distribution defined by mu for Reward Machine optimization.
        """
        # Ensure mu is tensor
        if not isinstance(mu, torch.Tensor):
            mu = torch.FloatTensor(mu).to(self.device)
            
        if self.continuous:
            # mu is mean. Std comes from current policy log_std.
            clamped_log_std = torch.clamp(self.policy.log_std, self.policy.min_log_std, self.policy.max_log_std)
            std = clamped_log_std.exp().expand_as(mu)
            
            dist = torch.distributions.Normal(mu, std)
            actions = dist.sample((n,)) 
            # actions shape: [n, batch(1), action_dim] -> squeeze batch if 1
            if actions.dim() == 3 and actions.shape[1] == 1:
                actions = actions.squeeze(1)
                
            log_probs = dist.log_prob(actions).sum(dim=-1)
            
            return actions, log_probs
        else:
            # mu is probabilities
            dist = torch.distributions.Categorical(probs=mu)
            actions = dist.sample((n,))
            log_probs = dist.log_prob(actions)
            # For discrete, actions are just indices [n]
            # If reward model expects embeddings, we might need OneHot or similar? 
            # But Reference Reward Function handles index input?
            # Reference `Reward.forward` uses `ActionEncoder` -> `nn.Linear(input_dim)`.
            # If input_dim is 1 (discrete action index), it expects float input like [Index].
            if actions.dim() == 1:
                actions = actions.unsqueeze(-1).float()
            
            return actions, log_probs
    
    def store_reward(self, reward: float, done: bool, reward_components: np.ndarray = None,
                     return_targets: np.ndarray = None, return_masks: np.ndarray = None) -> None:
        """
        Store reward and terminal flag.

        Args:
            reward: Reward received (total)
            done: Whether episode ended
            reward_components: Optional array of individual reward components for MHV
            return_targets: Optional array of return prediction targets
            return_masks: Optional array of return prediction masks
        """
        self.buffer.rewards.append(reward)
        self.buffer.is_terminals.append(done)

        # MHV: Store reward components if provided and MHV is enabled
        if self.use_mhv and reward_components is not None:
            self.buffer.reward_components.append(reward_components)

        # Return Prediction: Store targets and masks if provided
        if self.use_return_prediction and return_targets is not None:
            self.buffer.return_targets.append(return_targets)
            self.buffer.return_masks.append(return_masks if return_masks is not None else np.ones_like(return_targets))

        # Track global step count for stage scheduling and aux weight schedule.
        self.total_steps += 1

    def _is_stage1_active(self) -> bool:
        """Whether return-prediction is currently in Stage1 auxiliary-focused training."""
        if not self.use_return_prediction:
            return False

        explicit_stage = str(getattr(self, "_explicit_training_stage", "") or "").lower()
        if explicit_stage == "stage1":
            return True
        if explicit_stage == "stage2":
            return False

        mode = str(self.return_pred_training_stage).lower()
        if mode in ('stage1_aux',):
            return True
        if mode in ('stage2_joint', 'joint'):
            return False
        # Default two-stage behavior
        return self.total_steps < max(0, self.return_pred_stage1_steps)

    def _resolve_stage2_aux_update_mode(self, raw_mode: str) -> str:
        """Resolve Stage2 return-head update mode from config."""
        mode = str(raw_mode or "auto").lower()
        if mode == "auto":
            if self.return_pred_target_mode == "pivot_event_triclass":
                return "online"
            if self.return_pred_target_mode in {"event_triclass", "threshold_triclass"}:
                return "frozen"
            return "online"
        if mode not in {"online", "frozen"}:
            return "frozen"
        return mode

    def _get_return_pred_aux_weight(self, stage1_active: bool) -> float:
        """Return the current classification auxiliary loss weight."""
        if stage1_active:
            return 1.0
        if getattr(self, "return_pred_stage2_aux_update_mode", "online") == "frozen":
            return 0.0

        decay_steps = max(0, int(getattr(self, "return_pred_stage2_aux_decay_steps", 0)))
        if decay_steps <= 0:
            weight = float(self.return_pred_final_weight)
        else:
            stage2_steps = max(0, int(self.total_steps) - max(0, int(self.return_pred_stage1_steps)))
            progress = min(1.0, stage2_steps / float(decay_steps))
            weight = float(self.return_pred_initial_weight) + (
                float(self.return_pred_final_weight) - float(self.return_pred_initial_weight)
            ) * progress

        return max(weight, float(self.return_pred_aux_weight_min))

    def _cap_stage2_aux_weight_by_policy_ratio(
        self,
        scheduled_weight: float,
        raw_aux_loss: float,
        policy_loss_value: float,
        stage1_active: bool,
    ) -> float:
        """Limit Stage2 auxiliary-head gradient scale relative to PPO policy loss."""
        if stage1_active:
            return float(scheduled_weight)
        max_ratio = float(getattr(self, "return_pred_stage2_aux_max_policy_ratio", 0.0))
        if max_ratio <= 0.0 or scheduled_weight <= 0.0 or raw_aux_loss <= 0.0:
            return float(scheduled_weight)

        denom_floor = max(0.0, float(getattr(self, "return_pred_stage2_aux_policy_ratio_floor", 1e-4)))
        policy_scale = max(abs(float(policy_loss_value)), denom_floor)
        max_weight = max_ratio * policy_scale / max(float(raw_aux_loss), 1e-12)
        return float(min(float(scheduled_weight), max_weight))

    def _return_pred_detach_backbone(self, stage1_active: bool) -> bool:
        """Detach classification features from actor backbone during Stage2 by default."""
        return (
            self.use_return_prediction
            and self.continuous
            and not stage1_active
            and not bool(getattr(self, "return_pred_stage2_aux_backbone_grad", False))
        )

    @staticmethod
    def _compute_confusion_stats(pred_probs: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor, horizons: tuple):
        """
        Compute per-horizon confusion statistics with automatic threshold (max F1).
        Returns dict of scalar metrics for logging.
        """
        metrics = {}
        if pred_probs is None or targets is None or masks is None or pred_probs.numel() == 0:
            return metrics

        pred_np = pred_probs.detach().float().cpu().numpy()
        tgt_np = targets.detach().float().cpu().numpy()
        msk_np = masks.detach().float().cpu().numpy()

        num_h = pred_np.shape[-1]
        thresholds = np.arange(0.05, 1.0, 0.05)

        for i in range(num_h):
            h = horizons[i] if i < len(horizons) else i + 1
            p = pred_np[..., i].reshape(-1)
            t = tgt_np[..., i].reshape(-1)
            m = msk_np[..., i].reshape(-1) > 0
            if not np.any(m):
                metrics[f'return_pred_threshold_h{h}'] = 0.5
                metrics[f'return_pred_tp_h{h}'] = 0.0
                metrics[f'return_pred_fp_h{h}'] = 0.0
                metrics[f'return_pred_fn_h{h}'] = 0.0
                metrics[f'return_pred_precision_h{h}'] = 0.0
                metrics[f'return_pred_recall_h{h}'] = 0.0
                metrics[f'return_pred_f1_h{h}'] = 0.0
                continue

            pv = p[m]
            tv = t[m] >= 0.5

            best = None
            for thr in thresholds:
                pred_pos = pv >= thr
                tp = float(np.sum(pred_pos & tv))
                fp = float(np.sum(pred_pos & (~tv)))
                fn = float(np.sum((~pred_pos) & tv))
                precision = tp / (tp + fp + 1e-8)
                recall = tp / (tp + fn + 1e-8)
                f1 = 2.0 * precision * recall / (precision + recall + 1e-8)

                score = (f1, precision, recall, -abs(thr - 0.5))
                if best is None or score > best['score']:
                    best = {
                        'score': score,
                        'thr': float(thr),
                        'tp': tp,
                        'fp': fp,
                        'fn': fn,
                        'precision': float(precision),
                        'recall': float(recall),
                        'f1': float(f1)
                    }

            metrics[f'return_pred_threshold_h{h}'] = best['thr']
            metrics[f'return_pred_tp_h{h}'] = best['tp']
            metrics[f'return_pred_fp_h{h}'] = best['fp']
            metrics[f'return_pred_fn_h{h}'] = best['fn']
            metrics[f'return_pred_precision_h{h}'] = best['precision']
            metrics[f'return_pred_recall_h{h}'] = best['recall']
            metrics[f'return_pred_f1_h{h}'] = best['f1']
        return metrics

    @staticmethod
    def _compute_direction_value_stats(pred_values: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor):
        """Compute regression-style metrics for scalar tanh direction values."""
        metrics = {}
        if pred_values is None or targets is None or masks is None or pred_values.numel() == 0:
            return metrics

        pred_np = pred_values.detach().float().cpu().numpy().reshape(-1)
        tgt_np = targets.detach().float().cpu().numpy().reshape(-1)
        msk_np = masks.detach().float().cpu().numpy().reshape(-1) > 0
        if not np.any(msk_np):
            return {
                "return_pred_direction_valid_count": 0.0,
                "return_pred_direction_mae": 0.0,
                "return_pred_direction_sign_acc": 0.0,
                "return_pred_direction_corr": 0.0,
                "return_pred_direction_pred_mean": 0.0,
                "return_pred_direction_target_mean": 0.0,
            }

        pv = pred_np[msk_np]
        tv = tgt_np[msk_np]
        pred_sign = np.sign(pv)
        target_sign = np.sign(tv)
        sign_mask = np.abs(tv) >= 1e-6
        sign_acc = float(np.mean(pred_sign[sign_mask] == target_sign[sign_mask])) if np.any(sign_mask) else 0.0
        corr = 0.0
        if len(pv) > 1 and np.std(pv) > 1e-8 and np.std(tv) > 1e-8:
            corr = float(np.corrcoef(pv, tv)[0, 1])

        metrics["return_pred_direction_valid_count"] = float(len(pv))
        metrics["return_pred_direction_mae"] = float(np.mean(np.abs(pv - tv)))
        metrics["return_pred_direction_sign_acc"] = sign_acc
        metrics["return_pred_direction_corr"] = corr
        metrics["return_pred_direction_pred_mean"] = float(np.mean(pv))
        metrics["return_pred_direction_target_mean"] = float(np.mean(tv))
        return metrics

    @staticmethod
    def _compute_large_trend_binary_stats(pred_logits: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor):
        """Compute single-logit large-trend classification metrics."""
        empty = {
            "return_pred_large_trend_valid_count": 0.0,
            "return_pred_large_trend_pos_rate": 0.0,
            "return_pred_large_trend_majority_baseline_acc": 0.0,
            "return_pred_large_trend_acc": 0.0,
            "return_pred_large_trend_balanced_acc": 0.0,
            "return_pred_large_trend_precision": 0.0,
            "return_pred_large_trend_recall": 0.0,
            "return_pred_large_trend_f1": 0.0,
            "return_pred_large_trend_prob_mean": 0.0,
            "return_pred_large_trend_prob_std": 0.0,
        }
        if pred_logits is None or targets is None or masks is None or pred_logits.numel() == 0:
            return empty

        probs = torch.sigmoid(pred_logits).detach().float().cpu().numpy().reshape(-1)
        tgt_np = targets.detach().float().cpu().numpy().reshape(-1)
        msk_np = masks.detach().float().cpu().numpy().reshape(-1) > 0
        if not np.any(msk_np):
            return empty

        pv = probs[msk_np]
        tv = tgt_np[msk_np] >= 0.5
        pred_pos = pv >= 0.5
        pred_neg = ~pred_pos
        true_pos = tv
        true_neg = ~tv

        tp = float(np.sum(pred_pos & true_pos))
        tn = float(np.sum(pred_neg & true_neg))
        fp = float(np.sum(pred_pos & true_neg))
        fn = float(np.sum(pred_neg & true_pos))
        valid = float(len(tv))
        pos_rate = float(np.mean(tv))
        neg_rate = 1.0 - pos_rate
        acc = float((tp + tn) / max(valid, 1.0))
        recall_pos = tp / (tp + fn + 1e-8)
        recall_neg = tn / (tn + fp + 1e-8)
        precision = tp / (tp + fp + 1e-8)
        recall = recall_pos
        f1 = 2.0 * precision * recall / (precision + recall + 1e-8)

        return {
            "return_pred_large_trend_valid_count": valid,
            "return_pred_large_trend_pos_rate": pos_rate,
            "return_pred_large_trend_majority_baseline_acc": float(max(pos_rate, neg_rate)),
            "return_pred_large_trend_acc": acc,
            "return_pred_large_trend_balanced_acc": float(0.5 * (recall_pos + recall_neg)),
            "return_pred_large_trend_precision": float(precision),
            "return_pred_large_trend_recall": float(recall),
            "return_pred_large_trend_f1": float(f1),
            "return_pred_large_trend_prob_mean": float(np.mean(pv)),
            "return_pred_large_trend_prob_std": float(np.std(pv)),
        }

    @staticmethod
    def _compute_event_triclass_stats(pred_logits: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor):
        """Compute mutually-exclusive down/neutral/up classification metrics."""
        empty = {
            "return_pred_event_triclass_valid_count": 0.0,
            "return_pred_event_triclass_acc": 0.0,
            "return_pred_event_triclass_down_rate": 0.0,
            "return_pred_event_triclass_neutral_rate": 0.0,
            "return_pred_event_triclass_up_rate": 0.0,
            "return_pred_event_triclass_pred_down_rate": 0.0,
            "return_pred_event_triclass_pred_neutral_rate": 0.0,
            "return_pred_event_triclass_pred_up_rate": 0.0,
            "return_pred_event_triclass_alert_rate": 0.0,
            "return_pred_event_triclass_neutral_false_positive_rate": 0.0,
            "return_pred_event_triclass_neutral_false_alert_prob_mean": 0.0,
            "return_pred_event_triclass_down_f1": 0.0,
            "return_pred_event_triclass_neutral_f1": 0.0,
            "return_pred_event_triclass_up_f1": 0.0,
        }
        if pred_logits is None or targets is None or masks is None or pred_logits.numel() == 0:
            return empty
        if pred_logits.shape[-1] != 3 or targets.shape[-1] != 3:
            return empty

        probs = torch.softmax(pred_logits.detach().float(), dim=-1).cpu().numpy().reshape(-1, 3)
        target_np = targets.detach().float().cpu().numpy().reshape(-1, 3)
        mask_np = masks.detach().float().cpu().numpy().reshape(-1, 3)
        valid = mask_np.sum(axis=-1) > 0
        if not np.any(valid):
            return empty

        pv = probs[valid]
        tv = np.argmax(target_np[valid], axis=-1)
        pred = np.argmax(pv, axis=-1)
        metrics = dict(empty)
        metrics["return_pred_event_triclass_valid_count"] = float(len(tv))
        metrics["return_pred_event_triclass_acc"] = float(np.mean(pred == tv))
        pred_alert = pred != 1
        true_neutral = tv == 1
        metrics["return_pred_event_triclass_alert_rate"] = float(np.mean(pred_alert))
        if np.any(true_neutral):
            metrics["return_pred_event_triclass_neutral_false_positive_rate"] = float(
                np.mean(pred_alert[true_neutral])
            )
            metrics["return_pred_event_triclass_neutral_false_alert_prob_mean"] = float(
                np.mean(pv[true_neutral, 0] + pv[true_neutral, 2])
            )

        names = ("down", "neutral", "up")
        for idx, name in enumerate(names):
            true_cls = tv == idx
            pred_cls = pred == idx
            tp = float(np.sum(true_cls & pred_cls))
            fp = float(np.sum((~true_cls) & pred_cls))
            fn = float(np.sum(true_cls & (~pred_cls)))
            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            f1 = 2.0 * precision * recall / (precision + recall + 1e-8)
            metrics[f"return_pred_event_triclass_{name}_rate"] = float(np.mean(true_cls))
            metrics[f"return_pred_event_triclass_pred_{name}_rate"] = float(np.mean(pred_cls))
            metrics[f"return_pred_event_triclass_{name}_f1"] = float(f1)
            metrics[f"return_pred_event_triclass_{name}_prob_mean"] = float(np.mean(pv[:, idx]))
        return metrics

    def _compute_return_prediction_stats(self, predictions: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor):
        if self.return_pred_target_mode == "direction_value":
            return self._compute_direction_value_stats(predictions, targets, masks)
        if self.return_pred_target_mode == "large_trend_binary":
            return self._compute_large_trend_binary_stats(predictions, targets, masks)
        if self.return_pred_target_mode in {"event_triclass", "threshold_triclass", "pivot_event_triclass"}:
            return self._compute_event_triclass_stats(predictions, targets, masks)
        return self._compute_confusion_stats(
            torch.sigmoid(predictions),
            targets,
            masks,
            self.return_pred_horizons
        )

    @staticmethod
    def _compute_explained_variance(targets: torch.Tensor, predictions: torch.Tensor) -> float:
        """Return critic explained variance on the same scale as PPO returns."""
        targets = torch.squeeze(targets.detach()).float()
        predictions = torch.squeeze(predictions.detach()).float()
        target_var = torch.var(targets)
        if target_var <= 1e-8:
            return 0.0
        return float(1.0 - torch.var(targets - predictions) / target_var)

    def _variance_normalized_mse(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """MSE scaled by target variance so MHV heads with larger reward ranges do not dominate."""
        predictions = torch.squeeze(predictions).float()
        targets = torch.squeeze(targets).float()
        raw_loss = self.MseLoss(predictions, targets).mean()
        target_var = torch.var(targets.detach(), unbiased=False)
        scale = torch.clamp(target_var, min=1.0)
        return raw_loss / scale, raw_loss, scale

    def _normalize_returns_for_value_loss(
        self,
        returns: torch.Tensor,
        *,
        update: bool = True,
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        """Return critic targets on the configured value-loss scale."""
        return normalize_returns_for_value_loss(
            returns,
            enabled=self.normalize_returns,
            rms=self.return_rms,
            mode=self.return_normalization_mode,
            clip=self.return_normalization_clip,
            update=update,
        )

    def _compute_mhv_head_explained_variance(
        self,
        component_returns: Optional[torch.Tensor],
        head_values: Optional[torch.Tensor],
    ) -> Dict[str, float]:
        """Compute explained variance per MHV value head on raw component-return scale."""
        if component_returns is None or head_values is None:
            return {}
        metrics: Dict[str, float] = {}
        num_heads = min(component_returns.shape[-1], head_values.shape[-1], len(self.mhv_head_names))
        for i in range(num_heads):
            head_name = self.mhv_head_names[i]
            metrics[f'explained_variance_{head_name}'] = self._compute_explained_variance(
                component_returns[:, i],
                head_values[:, i],
            )
        return metrics

    def update(self) -> Dict[str, float]:
        """
        Perform PPO policy update.

        Supports Multi-Head Value (MHV) when enabled:
        - Each value head learns to predict its corresponding reward component
        - Total value is the weighted sum of all heads
        - Advantages are computed from total value for policy update

        Returns:
            Dictionary of training metrics
        """
        # Compute discounted returns
        returns = self.buffer.compute_returns(self.gamma, self.device)

        # ========== MHV: Compute component returns if enabled ==========
        component_returns = None
        if self.use_mhv and self.buffer.reward_components:
            component_returns = self.buffer.compute_component_returns(self.gamma, self.device)
        # ================================================================

        # Get stored tensors
        old_states, old_actions, old_logprobs, old_state_values = \
            self.buffer.get_tensors(self.device)
        value_returns, return_norm_metrics = self._normalize_returns_for_value_loss(returns)

        # Compute advantages（使用原始尺度的 returns）
        advantages = returns.detach() - old_state_values.detach()

        # ========== Advantage 归一化（只归一化 advantage，不归一化 returns）==========
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        # =============================================================================

        # Training metrics
        total_loss = 0
        policy_losses = []
        value_losses = []
        mhv_component_value_losses = []
        mhv_scalar_value_losses = []
        mhv_component_value_losses_normalized = []
        mhv_scalar_value_losses_normalized = []
        mhv_target_scales_all = {name: [] for name in self.mhv_head_names} if self.use_mhv else {}
        entropy_losses = []
        return_pred_losses = []  # Return prediction auxiliary task losses
        return_pred_raw_losses = []
        return_pred_weights = []
        return_pred_policy_ratios = []
        stage2_imitation_metrics_accum = []
        # MHV: Track individual head losses
        head_losses_all = {name: [] for name in self.mhv_head_names} if self.use_mhv else {}
        # Rollout metrics accumulators
        approx_kl_list = []
        clip_frac_list = []

        # Prepare return prediction targets if enabled
        return_pred_targets = None
        return_pred_masks = None
        if self.use_return_prediction and self.buffer.return_targets:
            return_pred_targets = torch.tensor(
                np.array(self.buffer.return_targets), dtype=torch.float32, device=self.device
            )
            return_pred_masks = torch.tensor(
                np.array(self.buffer.return_masks), dtype=torch.float32, device=self.device
            )

        stage1_active = self._is_stage1_active()
        return_pred_stats_last = {}

        # PPO epochs
        for _ in range(self.K_epochs):
            # Evaluate current policy
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)
            state_values = torch.squeeze(state_values)

            # Compute ratios
            ratios = torch.exp(logprobs - old_logprobs.detach())

            # Rollout metrics: approx_kl and clip_fraction
            with torch.no_grad():
                approx_kl = 0.5 * ((ratios - 1.0) - (logprobs - old_logprobs.detach())).mean()
                clip_frac = ((ratios - 1.0).abs() > self.eps_clip).float().mean()
            approx_kl_list.append(approx_kl.item())
            clip_frac_list.append(clip_frac.item())

            # Surrogate losses
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

            # Policy loss
            policy_loss = -torch.min(surr1, surr2)

            # ========== Value Loss: MHV vs Single Head ==========
            if self.use_mhv and component_returns is not None and self.continuous:
                # MHV mode: compute loss for each head separately, while also
                # anchoring the summed value to the scalar PPO return target.
                total_value, head_values = self.policy.get_multi_head_value(old_states)  # [batch, 1], [batch, num_heads]

                head_losses = []
                raw_head_losses = []
                for i in range(self.num_value_heads):
                    head_value = head_values[:, i]
                    head_target = component_returns[:, i]
                    head_loss, raw_head_loss, target_scale = self._variance_normalized_mse(head_value, head_target)
                    head_losses.append(head_loss)
                    raw_head_losses.append(raw_head_loss)

                    # Track for logging
                    if i < len(self.mhv_head_names):
                        head_name = self.mhv_head_names[i]
                        head_losses_all[head_name].append(raw_head_loss.item())
                        mhv_target_scales_all[head_name].append(target_scale.item())

                component_value_loss = sum(head_losses) / len(head_losses)
                raw_component_value_loss = sum(raw_head_losses) / len(raw_head_losses)
                scalar_value_loss, raw_scalar_value_loss, _ = self._variance_normalized_mse(
                    torch.squeeze(total_value),
                    value_returns,
                )
                value_loss = 0.5 * (component_value_loss + scalar_value_loss)
                mhv_component_value_losses.append(raw_component_value_loss.item())
                mhv_scalar_value_losses.append(raw_scalar_value_loss.item())
                mhv_component_value_losses_normalized.append(component_value_loss.item())
                mhv_scalar_value_losses_normalized.append(scalar_value_loss.item())
            else:
                # Single head mode (original behavior)
                value_loss = 0.5 * self.MseLoss(state_values, value_returns).mean()
            # =====================================================

            entropy_loss = -self._get_current_entropy_coef() * dist_entropy

            # ========== Return Prediction Auxiliary Loss ==========
            return_pred_loss = torch.tensor(0.0, device=self.device)
            if self.use_return_prediction and return_pred_targets is not None and self.continuous:
                pred_logits = self.policy.predict_returns(
                    old_states,
                    detach_backbone=self._return_pred_detach_backbone(stage1_active),
                )
                if pred_logits is not None:
                    aux_loss = self.return_pred_loss_fn(
                        pred_logits, return_pred_targets, return_pred_masks
                    )
                    lambda_pred = self._get_return_pred_aux_weight(stage1_active)
                    lambda_pred = self._cap_stage2_aux_weight_by_policy_ratio(
                        scheduled_weight=lambda_pred,
                        raw_aux_loss=aux_loss.item(),
                        policy_loss_value=policy_loss.mean().item(),
                        stage1_active=stage1_active,
                    )
                    return_pred_loss = lambda_pred * aux_loss
                    return_pred_losses.append(return_pred_loss.item())
                    return_pred_raw_losses.append(aux_loss.item())
                    return_pred_weights.append(lambda_pred)
                    return_pred_policy_ratios.append(
                        return_pred_loss.item() / (abs(policy_loss.mean().item()) + 1e-8)
                    )
                    return_pred_stats_last = self._compute_return_prediction_stats(
                        pred_logits,
                        return_pred_targets,
                        return_pred_masks
                    )
            # ======================================================

            stage2_imitation_loss = torch.tensor(0.0, device=self.device)
            stage2_imitation_weight = self._get_stage2_imitation_weight(stage1_active)
            if stage2_imitation_weight > 0.0:
                stage2_imitation_loss, stage2_imitation_metrics = (
                    self._compute_stage2_imitation_anchor_loss(
                        old_states,
                        stage2_imitation_weight,
                        policy_loss.mean().item(),
                    )
                )
                stage2_imitation_metrics_accum.append(stage2_imitation_metrics)

            # 分离 actor 和 critic 的损失
            if stage1_active:
                actor_loss = self.return_pred_stage1_policy_coef * policy_loss.mean() + return_pred_loss
            else:
                actor_loss = policy_loss.mean() + return_pred_loss + stage2_imitation_loss + entropy_loss.mean()
            critic_loss = value_loss

            # 分别更新 actor 和 critic
            if self.continuous:
                self.optimizer_actor.zero_grad()
                if not (stage1_active and self.return_pred_stage1_freeze_critic):
                    self.optimizer_critic.zero_grad()

                actor_loss.backward(retain_graph=not (stage1_active and self.return_pred_stage1_freeze_critic))
                if not (stage1_active and self.return_pred_stage1_freeze_critic):
                    critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.get_actor_parameters(), max_norm=0.5)
                self.optimizer_actor.step()
                if not (stage1_active and self.return_pred_stage1_freeze_critic):
                    torch.nn.utils.clip_grad_norm_(self.policy.get_critic_parameters(), max_norm=5.0)
                    self.optimizer_critic.step()
                    loss = actor_loss + critic_loss  # For logging
                else:
                    loss = actor_loss
            else:
                # 离散动作空间使用原来的单一优化器
                loss = actor_loss + critic_loss
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
                self.optimizer.step()

            # Record metrics
            policy_losses.append(policy_loss.mean().item())
            value_losses.append(value_loss.item())
            entropy_losses.append(entropy_loss.mean().item())
            total_loss += loss.item()

        # Update old policy
        self.policy_old.load_state_dict(self.policy.state_dict())

        # Clear buffer
        self.buffer.clear()
        
        # Update counter
        self.total_updates += 1

        with torch.no_grad():
            _, updated_state_values, _ = self.policy.evaluate(old_states, old_actions)
            updated_state_values = torch.squeeze(updated_state_values)
            updated_head_values = None
            if self.use_mhv and component_returns is not None and self.continuous:
                _, updated_head_values = self.policy.get_multi_head_value(old_states)
        explained_var = self._compute_explained_variance(value_returns, updated_state_values)
        explained_var_old = self._compute_explained_variance(value_returns, old_state_values)

        # Compute metrics
        avg_approx_kl = float(np.mean(approx_kl_list)) if approx_kl_list else 0.0
        avg_clip_frac = float(np.mean(clip_frac_list)) if clip_frac_list else 0.0

        metrics = {
            'total_loss': total_loss / self.K_epochs,
            'policy_loss': np.mean(policy_losses),
            'value_loss': np.mean(value_losses),
            'entropy_loss': np.mean(entropy_losses),
            'update_count': self.total_updates,
            'approx_kl': avg_approx_kl,
            'clip_fraction': avg_clip_frac,
            'explained_variance': float(explained_var),
            'explained_variance_old': float(explained_var_old),
        }
        metrics.update(return_norm_metrics)
        if mhv_component_value_losses:
            metrics['mhv_component_value_loss'] = float(np.mean(mhv_component_value_losses))
        if mhv_scalar_value_losses:
            metrics['mhv_scalar_value_loss'] = float(np.mean(mhv_scalar_value_losses))
        if mhv_component_value_losses_normalized:
            metrics['mhv_component_value_loss_normalized'] = float(np.mean(mhv_component_value_losses_normalized))
        if mhv_scalar_value_losses_normalized:
            metrics['mhv_scalar_value_loss_normalized'] = float(np.mean(mhv_scalar_value_losses_normalized))
        metrics.update(self._compute_mhv_head_explained_variance(component_returns, updated_head_values))

        # Return Prediction: Add auxiliary loss to metrics
        if return_pred_losses:
            metrics['return_pred_loss'] = np.mean(return_pred_losses)
            metrics['return_pred_raw_loss'] = np.mean(return_pred_raw_losses) if return_pred_raw_losses else 0.0
            metrics['return_pred_weight'] = np.mean(return_pred_weights) if return_pred_weights else 0.0
            metrics['return_pred_aux_policy_ratio'] = (
                np.mean(return_pred_policy_ratios) if return_pred_policy_ratios else 0.0
            )
            metrics['return_pred_backbone_detached'] = (
                1.0 if self._return_pred_detach_backbone(stage1_active) else 0.0
            )
            metrics['return_pred_stage'] = 1.0 if stage1_active else 2.0
            metrics['return_pred_stage2_aux_update_enabled'] = (
                1.0 if stage1_active or getattr(self, "return_pred_stage2_aux_update_mode", "online") == "online" else 0.0
            )
            metrics.update(return_pred_stats_last)

        if stage2_imitation_metrics_accum:
            for key in stage2_imitation_metrics_accum[0].keys():
                metrics[key] = float(np.mean([m.get(key, 0.0) for m in stage2_imitation_metrics_accum]))

        # MHV: Add individual head losses to metrics
        if self.use_mhv and head_losses_all:
            for head_name, losses in head_losses_all.items():
                if losses:
                    metrics[f'head_loss_{head_name}'] = np.mean(losses)
                scales = mhv_target_scales_all.get(head_name) if mhv_target_scales_all else None
                if scales:
                    metrics[f'head_target_var_{head_name}'] = np.mean(scales)

        # Notify callbacks
        for callback in self.callbacks:
            callback.on_update(metrics)

        return metrics
    
    def should_update(self) -> bool:
        """Check if agent should update policy."""
        if self.large_buffer_mode:
            return len(self.buffer) >= self.buffer_size
        else:
            return len(self.buffer) >= self.training_config.update_num
            
    def perform_update(self, stage: Optional[str] = None) -> Dict[str, float]:
        """
        Perform update based on configuration and requested training stage.

        Args:
            stage: Optional explicit stage selector: "stage1" (aux-only) | "stage2" (RL).
        """
        normalized_stage = (stage or "").strip().lower()
        self._explicit_training_stage = normalized_stage
        try:
            if normalized_stage == 'stage1':
                return self.update_aux_only()

            if self.large_buffer_mode:
                return self.update_large_buffer()
            elif self.use_per:
                # Use Prioritized Experience Replay
                metrics = self.update_with_per()
                # Clear standard buffer to track steps for next update and prevent memory leak
                self.buffer.clear()
                return metrics
            else:
                return self.update()
        finally:
            self._explicit_training_stage = ""

    def update_aux_only(self) -> Dict[str, float]:
        """
        Stage1 auxiliary-only update.

        Only trains actor backbone + return prediction head, without PPO policy/value losses.
        """
        if not self.use_return_prediction or not self.continuous:
            self.buffer.clear()
            self.total_updates += 1
            return {
                'total_loss': 0.0,
                'return_pred_loss': 0.0,
                'policy_loss': None,
                'value_loss': None,
                'entropy_loss': None,
                'return_pred_stage': 1.0,
                'update_count': self.total_updates
            }

        if not self.buffer.return_targets:
            self.buffer.clear()
            self.total_updates += 1
            return {
                'total_loss': 0.0,
                'return_pred_loss': 0.0,
                'policy_loss': None,
                'value_loss': None,
                'entropy_loss': None,
                'return_pred_stage': 1.0,
                'update_count': self.total_updates
            }

        old_states, _, _, _ = self.buffer.get_tensors(self.device)
        if old_states.dim() == 2:
            old_states = old_states.unsqueeze(0)
        elif old_states.dim() == 1:
            old_states = old_states.unsqueeze(0).unsqueeze(0)

        return_pred_targets = torch.tensor(
            np.array(self.buffer.return_targets), dtype=torch.float32, device=self.device
        )
        return_pred_masks = torch.tensor(
            np.array(self.buffer.return_masks), dtype=torch.float32, device=self.device
        )
        if return_pred_targets.dim() == 1:
            return_pred_targets = return_pred_targets.unsqueeze(0)
            return_pred_masks = return_pred_masks.unsqueeze(0)

        # Keep mini-batch memory behavior consistent with large buffer mode.
        effective_mini_batch = min(self.mini_batch_size, 512) if self.large_buffer_mode else len(self.buffer)
        loss_values = []
        stats_accum = []

        for _ in range(self.K_epochs):
            if self.large_buffer_mode:
                batches = self.buffer.get_mini_batches(effective_mini_batch, self.device)
            else:
                # Build one full-batch iterator compatible with mini-batch logic.
                full_indices = np.arange(len(self.buffer))
                batches = [(
                    old_states,
                    None,
                    None,
                    None,
                    full_indices
                )]

            for batch in batches:
                states = batch[0]
                indices = batch[4]
                batch_targets = return_pred_targets[indices]
                batch_masks = return_pred_masks[indices]
                if states.dim() == 2:
                    states = states.unsqueeze(0)
                if batch_targets.dim() == 1:
                    batch_targets = batch_targets.unsqueeze(0)
                    batch_masks = batch_masks.unsqueeze(0)

                pred_logits = self.policy.predict_returns(states)
                if pred_logits is None:
                    continue

                aux_loss = self.return_pred_loss_fn(pred_logits, batch_targets, batch_masks)
                self.optimizer_actor.zero_grad()
                aux_loss.backward()
                self.optimizer_actor.step()

                loss_values.append(aux_loss.item())
                stats_accum.append(
                    self._compute_return_prediction_stats(
                        pred_logits,
                        batch_targets,
                        batch_masks
                    )
                )

        self.policy_old.load_state_dict(self.policy.state_dict())
        self.buffer.clear()
        self.total_updates += 1

        mean_loss = float(np.mean(loss_values)) if loss_values else 0.0
        metrics = {
            'total_loss': mean_loss,
            'return_pred_loss': mean_loss,
            'policy_loss': None,
            'value_loss': None,
            'entropy_loss': None,
            'return_pred_stage': 1.0,
            'update_count': self.total_updates
        }
        if stats_accum:
            stat_keys = stats_accum[0].keys()
            for k in stat_keys:
                metrics[k] = float(np.mean([d.get(k, 0.0) for d in stats_accum]))

        for callback in self.callbacks:
            callback.on_update(metrics)

        return metrics

    def _compute_imitation_metrics(
        self,
        states: torch.Tensor,
        action_targets: Optional[torch.Tensor],
        action_masks: Optional[torch.Tensor],
    ) -> Dict[str, Any]:
        if action_targets is None or not self.continuous:
            return {}

        if action_targets.dim() == 1:
            action_targets = action_targets.unsqueeze(-1)
        if action_masks is None:
            action_masks = torch.ones_like(action_targets)
        elif action_masks.dim() == 1:
            action_masks = action_masks.unsqueeze(-1)

        _, action_mean, _ = self.policy.actor_forward(states)
        loss_per_item = F.smooth_l1_loss(action_mean, action_targets, reduction="none")
        valid_count = torch.clamp(action_masks.sum(), min=1.0)
        imitation_loss = (loss_per_item * action_masks).sum() / valid_count
        imitation_mae = ((action_mean - action_targets).abs() * action_masks).sum() / valid_count
        return {
            "loss": imitation_loss,
            "metrics": {
                "imitation_loss": float(imitation_loss.detach().item()),
                "imitation_mae": float(imitation_mae.detach().item()),
                "imitation_valid_ratio": float(action_masks.detach().mean().item()),
                "imitation_action_mean": float(action_mean.detach().mean().item()),
                "imitation_target_mean": float(
                    ((action_targets * action_masks).sum() / valid_count).detach().item()
                ),
            },
        }

    def aux_train_batch_step(
        self,
        states_batch: np.ndarray,
        targets_batch: np.ndarray,
        masks_batch: np.ndarray,
        action_targets_batch: Optional[np.ndarray] = None,
        action_masks_batch: Optional[np.ndarray] = None,
        imitation_weight: float = 0.0,
    ) -> Dict[str, float]:
        """
        Run one supervised Stage1 optimization step on one batch.

        Optimizes return classification and, when labels are provided, a
        rule-policy imitation loss on the continuous actor mean.
        Used by pure stage1 training where 1 step = 1 batch forward+backward.
        """
        has_imitation = action_targets_batch is not None and self.continuous
        if (not self.use_return_prediction and not has_imitation) or not self.continuous:
            return {
                'total_loss': 0.0,
                'return_pred_loss': 0.0,
                'imitation_loss': 0.0,
                'policy_loss': None,
                'value_loss': None,
                'entropy_loss': None,
                'return_pred_stage': 1.0,
                'update_count': self.total_updates
            }

        states = torch.tensor(states_batch, dtype=torch.float32, device=self.device)
        targets = torch.tensor(targets_batch, dtype=torch.float32, device=self.device)
        masks = torch.tensor(masks_batch, dtype=torch.float32, device=self.device)
        action_targets = None
        action_masks = None
        if action_targets_batch is not None:
            action_targets = torch.tensor(action_targets_batch, dtype=torch.float32, device=self.device)
            if action_masks_batch is not None:
                action_masks = torch.tensor(action_masks_batch, dtype=torch.float32, device=self.device)

        if states.dim() == 2:
            states = states.unsqueeze(0)
        if targets.dim() == 1:
            targets = targets.unsqueeze(0)
            masks = masks.unsqueeze(0)

        pred_logits = self.policy.predict_returns(states) if self.use_return_prediction else None
        return_pred_loss = torch.tensor(0.0, device=self.device)
        total_supervised_loss = torch.tensor(0.0, device=self.device)
        has_loss = False
        if pred_logits is not None and self.return_pred_loss_fn is not None:
            return_pred_loss = self.return_pred_loss_fn(pred_logits, targets, masks)
            total_supervised_loss = total_supervised_loss + return_pred_loss
            has_loss = True

        imitation_info = {}
        if action_targets is not None:
            imitation_info = self._compute_imitation_metrics(states, action_targets, action_masks)
            imitation_loss = imitation_info.get("loss")
            if imitation_loss is not None:
                total_supervised_loss = total_supervised_loss + float(imitation_weight) * imitation_loss
                has_loss = True

        if not has_loss:
            return {
                'total_loss': 0.0,
                'return_pred_loss': 0.0,
                'imitation_loss': 0.0,
                'policy_loss': None,
                'value_loss': None,
                'entropy_loss': None,
                'return_pred_stage': 1.0,
                'update_count': self.total_updates
            }

        self.optimizer_actor.zero_grad()
        total_supervised_loss.backward()
        self.optimizer_actor.step()
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.total_updates += 1

        metrics = {
            'total_loss': float(total_supervised_loss.item()),
            'return_pred_loss': float(return_pred_loss.item()),
            'policy_loss': None,
            'value_loss': None,
            'entropy_loss': None,
            'return_pred_stage': 1.0,
            'update_count': self.total_updates
        }
        if imitation_info:
            metrics.update(imitation_info.get("metrics", {}))
        if pred_logits is not None:
            metrics.update(
                self._compute_return_prediction_stats(
                    pred_logits,
                    targets,
                    masks
                )
            )

        for callback in self.callbacks:
            callback.on_update(metrics)
        return metrics

    def aux_eval_on_batches(
        self,
        batches: List[Dict[str, np.ndarray]],
        imitation_weight: float = 0.0,
    ) -> Dict[str, float]:
        """
        Evaluate supervised Stage1 metrics on fixed batches without optimizer updates.
        """
        if not self.use_return_prediction or not self.continuous or not batches:
            return {
                'total_loss': 0.0,
                'return_pred_loss': 0.0,
                'imitation_loss': 0.0,
                'policy_loss': None,
                'value_loss': None,
                'entropy_loss': None,
                'return_pred_stage': 1.0,
                'update_count': self.total_updates,
                'eval_batch_count': 0
            }

        running_pos_rate_snapshot = None
        if hasattr(self.return_pred_loss_fn, 'running_pos_rate'):
            running_pos_rate_snapshot = self.return_pred_loss_fn.running_pos_rate.detach().clone()

        was_training = self.policy.training
        self.policy.eval()

        losses = []
        pred_probs_all = []
        targets_all = []
        masks_all = []
        imitation_losses = []
        imitation_maes = []
        imitation_valid_ratios = []
        imitation_action_means = []
        imitation_target_means = []

        try:
            with torch.no_grad():
                for batch in batches:
                    states_batch = batch.get('states')
                    targets_batch = batch.get('targets')
                    masks_batch = batch.get('masks')
                    if states_batch is None or targets_batch is None or masks_batch is None:
                        continue

                    states = torch.tensor(states_batch, dtype=torch.float32, device=self.device)
                    targets = torch.tensor(targets_batch, dtype=torch.float32, device=self.device)
                    masks = torch.tensor(masks_batch, dtype=torch.float32, device=self.device)
                    action_targets = None
                    action_masks = None
                    if batch.get('action_targets') is not None:
                        action_targets = torch.tensor(batch.get('action_targets'), dtype=torch.float32, device=self.device)
                        if batch.get('action_masks') is not None:
                            action_masks = torch.tensor(batch.get('action_masks'), dtype=torch.float32, device=self.device)

                    if states.dim() == 2:
                        states = states.unsqueeze(0)
                    if targets.dim() == 1:
                        targets = targets.unsqueeze(0)
                        masks = masks.unsqueeze(0)

                    pred_logits = self.policy.predict_returns(states)
                    if pred_logits is None:
                        continue

                    aux_loss = self.return_pred_loss_fn(pred_logits, targets, masks)
                    losses.append(float(aux_loss.item()))
                    if action_targets is not None:
                        imitation_info = self._compute_imitation_metrics(states, action_targets, action_masks)
                        if imitation_info:
                            imitation_metrics = imitation_info.get("metrics", {})
                            imitation_losses.append(float(imitation_metrics.get("imitation_loss", 0.0)))
                            imitation_maes.append(float(imitation_metrics.get("imitation_mae", 0.0)))
                            imitation_valid_ratios.append(float(imitation_metrics.get("imitation_valid_ratio", 0.0)))
                            imitation_action_means.append(float(imitation_metrics.get("imitation_action_mean", 0.0)))
                            imitation_target_means.append(float(imitation_metrics.get("imitation_target_mean", 0.0)))

                    pred_probs_all.append(pred_logits.detach().cpu())
                    targets_all.append(targets.detach().cpu())
                    masks_all.append(masks.detach().cpu())
        finally:
            if running_pos_rate_snapshot is not None and hasattr(self.return_pred_loss_fn, 'running_pos_rate'):
                self.return_pred_loss_fn.running_pos_rate.copy_(
                    running_pos_rate_snapshot.to(self.return_pred_loss_fn.running_pos_rate.device)
                )
            if was_training:
                self.policy.train()

        mean_loss = float(np.mean(losses)) if losses else 0.0
        mean_imitation_loss = float(np.mean(imitation_losses)) if imitation_losses else 0.0
        metrics = {
            'total_loss': mean_loss + float(imitation_weight) * mean_imitation_loss,
            'return_pred_loss': mean_loss,
            'imitation_loss': mean_imitation_loss,
            'policy_loss': None,
            'value_loss': None,
            'entropy_loss': None,
            'return_pred_stage': 1.0,
            'update_count': self.total_updates,
            'eval_batch_count': len(losses)
        }
        if imitation_losses:
            metrics['imitation_mae'] = float(np.mean(imitation_maes))
            metrics['imitation_valid_ratio'] = float(np.mean(imitation_valid_ratios))
            metrics['imitation_action_mean'] = float(np.mean(imitation_action_means))
            metrics['imitation_target_mean'] = float(np.mean(imitation_target_means))
        if pred_probs_all:
            pred_probs_cat = torch.cat(pred_probs_all, dim=0)
            targets_cat = torch.cat(targets_all, dim=0)
            masks_cat = torch.cat(masks_all, dim=0)
            metrics.update(
                self._compute_return_prediction_stats(
                    pred_probs_cat,
                    targets_cat,
                    masks_cat
                )
            )

        return metrics

    def update_large_buffer(self) -> Dict[str, float]:
        """
        Perform PPO update with Large Buffer Mode (Mini-batches + GAE).
        Supports Multi-Head Value (MHV) when enabled.
        """
        # ========== Mini-batch size 上限检查（防止显存爆炸）==========
        MAX_MINI_BATCH_SIZE = 512  # 硬上限，防止单批次过大
        effective_mini_batch = min(self.mini_batch_size, MAX_MINI_BATCH_SIZE)
        if self.mini_batch_size > MAX_MINI_BATCH_SIZE:
            print(f"[PPO WARNING] mini_batch_size {self.mini_batch_size} 过大，已自动限制为 {MAX_MINI_BATCH_SIZE}")
            print(f"[PPO WARNING] 建议在配置中将 mini_batch_size 设置为 256-512 以获得最佳性能")

        # 显存监控（帮助诊断问题）
        if torch.cuda.is_available():
            allocated_gb = torch.cuda.memory_allocated() / 1e9
            reserved_gb = torch.cuda.memory_reserved() / 1e9
            print(f"[GPU] Update 开始前 - 已分配: {allocated_gb:.2f} GB, 已预留: {reserved_gb:.2f} GB")
        # ================================================================

        # Calculate advantages and returns
        if self.use_gae:
            returns, advantages = self.buffer.compute_gae(
                self.gamma, self.gae_lambda, self.device
            )
        else:
            returns = self.buffer.compute_returns(self.gamma, self.device)
            # Basic advantage = Return - Value
            _, _, _, old_state_values = self.buffer.get_tensors(self.device)
            advantages = returns - old_state_values.detach()

        # Keep the full rollout tensors for post-update diagnostics. Large
        # buffer mini-batches only expose slices, and the buffer is cleared
        # before metrics are returned.
        old_states, old_actions, _, old_state_values = self.buffer.get_tensors(self.device)
        value_returns, return_norm_metrics = self._normalize_returns_for_value_loss(returns)

        # ========== MHV: Compute component returns if enabled ==========
        component_returns = None
        if self.use_mhv and self.buffer.reward_components:
            component_returns = self.buffer.compute_component_returns(self.gamma, self.device)
        # ================================================================

        # ========== Advantage 归一化（只归一化 advantage，不归一化 returns）==========
        if self.normalize_advantage:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        # =============================================================================

        # Training metrics tracking
        total_loss = 0
        policy_losses = []
        value_losses = []
        mhv_component_value_losses = []
        mhv_scalar_value_losses = []
        mhv_component_value_losses_normalized = []
        mhv_scalar_value_losses_normalized = []
        mhv_target_scales_all = {name: [] for name in self.mhv_head_names} if self.use_mhv else {}
        entropy_losses = []
        return_pred_losses = []  # Return Prediction 损失跟踪
        return_pred_raw_losses = []
        return_pred_weights = []
        return_pred_policy_ratios = []
        stage2_imitation_metrics_accum = []
        # MHV: Track individual head losses
        head_losses_all = {name: [] for name in self.mhv_head_names} if self.use_mhv else {}
        # Rollout metrics accumulators
        approx_kl_list = []
        clip_frac_list = []

        # ========== Return Prediction: 准备 targets 和 masks ==========
        return_pred_targets = None
        return_pred_masks = None
        if self.use_return_prediction and self.buffer.return_targets:
            return_pred_targets = torch.tensor(
                np.array(self.buffer.return_targets), dtype=torch.float32, device=self.device
            )
            return_pred_masks = torch.tensor(
                np.array(self.buffer.return_masks), dtype=torch.float32, device=self.device
            )
            print(f"[PPO] Return pred buffer size: {len(self.buffer.return_targets)}, use_return_prediction: {self.use_return_prediction}")
        # ================================================================

        stage1_active = self._is_stage1_active()
        return_pred_stats_accum = []

        # Optimize for K epochs using mini-batches
        for _ in range(self.K_epochs):
            # Iterate over mini-batches (使用 effective_mini_batch 防止显存爆炸)
            for batch in self.buffer.get_mini_batches(effective_mini_batch, self.device):
                states, actions, old_logprobs, _, indices = batch

                # Get returns and advantages for this batch
                batch_returns = value_returns[indices]
                batch_advantages = advantages[indices]

                # Evaluate policy
                logprobs, state_values, dist_entropy = self.policy.evaluate(states, actions)
                state_values = torch.squeeze(state_values)

                # Calculate ratios
                ratios = torch.exp(logprobs - old_logprobs)

                # Rollout metrics: approx_kl and clip_fraction
                with torch.no_grad():
                    approx_kl = 0.5 * ((ratios - 1.0) - (logprobs - old_logprobs)).mean()
                    clip_frac = ((ratios - 1.0).abs() > self.eps_clip).float().mean()
                approx_kl_list.append(approx_kl.item())
                clip_frac_list.append(clip_frac.item())

                # Surrogate Loss
                surr1 = ratios * batch_advantages
                surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * batch_advantages

                policy_loss = -torch.min(surr1, surr2).mean()

                # ========== Value Loss: MHV vs Single Head ==========
                if self.use_mhv and component_returns is not None and self.continuous:
                    # MHV mode: compute loss for each head separately, while also
                    # anchoring the summed value to the scalar PPO return target.
                    total_value, head_values = self.policy.get_multi_head_value(states)  # [batch, 1], [batch, num_heads]

                    # Get batch component returns
                    batch_comp_returns = component_returns[indices]  # [batch, num_heads]

                    head_losses = []
                    raw_head_losses = []
                    for i in range(self.num_value_heads):
                        head_value = head_values[:, i]
                        head_target = batch_comp_returns[:, i]
                        head_loss, raw_head_loss, target_scale = self._variance_normalized_mse(head_value, head_target)
                        head_losses.append(head_loss)
                        raw_head_losses.append(raw_head_loss)

                        # Track for logging
                        if i < len(self.mhv_head_names):
                            head_name = self.mhv_head_names[i]
                            head_losses_all[head_name].append(raw_head_loss.item())
                            mhv_target_scales_all[head_name].append(target_scale.item())

                    component_value_loss = sum(head_losses) / len(head_losses)
                    raw_component_value_loss = sum(raw_head_losses) / len(raw_head_losses)
                    scalar_value_loss, raw_scalar_value_loss, _ = self._variance_normalized_mse(
                        torch.squeeze(total_value),
                        batch_returns,
                    )
                    value_loss = 0.5 * (component_value_loss + scalar_value_loss)
                    mhv_component_value_losses.append(raw_component_value_loss.item())
                    mhv_scalar_value_losses.append(raw_scalar_value_loss.item())
                    mhv_component_value_losses_normalized.append(component_value_loss.item())
                    mhv_scalar_value_losses_normalized.append(scalar_value_loss.item())
                else:
                    # Single head mode (original behavior)
                    value_loss = 0.5 * self.MseLoss(state_values, batch_returns).mean()
                # =====================================================

                # Entropy Loss
                entropy_loss = -self._get_current_entropy_coef() * dist_entropy.mean()

                # ========== Return Prediction Auxiliary Loss ==========
                return_pred_loss = torch.tensor(0.0, device=self.device)
                if self.use_return_prediction and return_pred_targets is not None and self.continuous:
                    # 获取 batch 的 return targets 和 masks
                    batch_return_targets = return_pred_targets[indices]
                    batch_return_masks = return_pred_masks[indices]

                    pred_logits = self.policy.predict_returns(
                        states,
                        detach_backbone=self._return_pred_detach_backbone(stage1_active),
                    )
                    # ===== 诊断代码 =====
                    if not hasattr(self, '_return_pred_debug_printed'):
                        self._return_pred_debug_printed = True
                        if self.return_pred_target_mode == "direction_value":
                            pred_probs = pred_logits
                        elif self.return_pred_target_mode in {"event_triclass", "threshold_triclass", "pivot_event_triclass"}:
                            pred_probs = torch.softmax(pred_logits, dim=-1)
                        else:
                            pred_probs = torch.sigmoid(pred_logits)
                        print(f"[DEBUG] pred_logits mean: {pred_logits.mean().item():.6f}, std: {pred_logits.std().item():.6f}")
                        print(f"[DEBUG] pred_logits min: {pred_logits.min().item():.6f}, max: {pred_logits.max().item():.6f}")
                        print(f"[DEBUG] pred_values mean: {pred_probs.mean().item():.6f}, std: {pred_probs.std().item():.6f}")
                        print(f"[DEBUG] pred_values sample values: {pred_probs[:5, 0].tolist()}")
                        print(f"[DEBUG] batch_return_targets mean: {batch_return_targets.mean().item():.6f}, std: {batch_return_targets.std().item():.6f}")
                        print(f"[DEBUG] batch_return_targets sample values: {batch_return_targets[:5, 0].tolist()}")
                        print(f"[DEBUG] batch_return_masks sum: {batch_return_masks.sum().item():.0f} / {batch_return_masks.numel()}")
                        print(f"[DEBUG] batch_return_masks mean: {batch_return_masks.mean().item():.6f}")
                    # ====================
                    if pred_logits is not None:
                        aux_loss = self.return_pred_loss_fn(
                            pred_logits, batch_return_targets, batch_return_masks
                        )
                        lambda_pred = self._get_return_pred_aux_weight(stage1_active)
                        lambda_pred = self._cap_stage2_aux_weight_by_policy_ratio(
                            scheduled_weight=lambda_pred,
                            raw_aux_loss=aux_loss.item(),
                            policy_loss_value=policy_loss.item(),
                            stage1_active=stage1_active,
                        )
                        return_pred_loss = lambda_pred * aux_loss
                        return_pred_losses.append(return_pred_loss.item())
                        return_pred_raw_losses.append(aux_loss.item())
                        return_pred_weights.append(lambda_pred)
                        return_pred_policy_ratios.append(
                            return_pred_loss.item() / (abs(policy_loss.item()) + 1e-8)
                        )
                        return_pred_stats_accum.append(
                            self._compute_return_prediction_stats(
                                pred_logits,
                                batch_return_targets,
                                batch_return_masks
                            )
                        )
                # ======================================================

                stage2_imitation_loss = torch.tensor(0.0, device=self.device)
                stage2_imitation_weight = self._get_stage2_imitation_weight(stage1_active)
                if stage2_imitation_weight > 0.0:
                    stage2_imitation_loss, stage2_imitation_metrics = (
                        self._compute_stage2_imitation_anchor_loss(
                            states,
                            stage2_imitation_weight,
                            policy_loss.item(),
                        )
                    )
                    stage2_imitation_metrics_accum.append(stage2_imitation_metrics)

                # 分离 actor 和 critic 的损失
                if stage1_active:
                    actor_loss = self.return_pred_stage1_policy_coef * policy_loss + return_pred_loss
                else:
                    actor_loss = policy_loss + return_pred_loss + stage2_imitation_loss + entropy_loss
                critic_loss = value_loss

                # 分别更新 actor 和 critic
                if self.continuous:
                    self.optimizer_actor.zero_grad()
                    if not (stage1_active and self.return_pred_stage1_freeze_critic):
                        self.optimizer_critic.zero_grad()
                    actor_loss.backward(retain_graph=not (stage1_active and self.return_pred_stage1_freeze_critic))
                    if not (stage1_active and self.return_pred_stage1_freeze_critic):
                        critic_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.policy.get_actor_parameters(), max_norm=0.5)
                    self.optimizer_actor.step()
                    if not (stage1_active and self.return_pred_stage1_freeze_critic):
                        torch.nn.utils.clip_grad_norm_(self.policy.get_critic_parameters(), max_norm=5.0)
                        self.optimizer_critic.step()
                        # 计算总损失用于日志
                        total_step_loss = actor_loss + critic_loss
                    else:
                        total_step_loss = actor_loss
                else:
                    # 离散动作空间使用原来的单一优化器
                    loss = actor_loss + critic_loss
                    self.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
                    self.optimizer.step()
                    total_step_loss = loss

                # Track metrics
                total_loss += total_step_loss.item()
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropy_losses.append(entropy_loss.item())

        # Update old policy
        self.policy_old.load_state_dict(self.policy.state_dict())

        # Clear buffer
        self.buffer.clear()

        self.total_updates += 1

        # Calculate average metrics
        num_batches = len(policy_losses)

        with torch.no_grad():
            _, updated_state_values, _ = self.policy.evaluate(old_states, old_actions)
            updated_state_values = torch.squeeze(updated_state_values)
            updated_head_values = None
            if self.use_mhv and component_returns is not None and self.continuous:
                _, updated_head_values = self.policy.get_multi_head_value(old_states)
        explained_var = self._compute_explained_variance(value_returns, updated_state_values)
        explained_var_old = self._compute_explained_variance(value_returns, old_state_values)

        avg_approx_kl = float(np.mean(approx_kl_list)) if approx_kl_list else 0.0
        avg_clip_frac = float(np.mean(clip_frac_list)) if clip_frac_list else 0.0

        metrics = {
            'total_loss': total_loss / num_batches if num_batches > 0 else 0,
            'policy_loss': np.mean(policy_losses) if policy_losses else 0,
            'value_loss': np.mean(value_losses) if value_losses else 0,
            'entropy_loss': np.mean(entropy_losses) if entropy_losses else 0,
            'update_count': self.total_updates,
            'approx_kl': avg_approx_kl,
            'clip_fraction': avg_clip_frac,
            'explained_variance': float(explained_var),
            'explained_variance_old': float(explained_var_old),
        }
        metrics.update(return_norm_metrics)
        if mhv_component_value_losses:
            metrics['mhv_component_value_loss'] = float(np.mean(mhv_component_value_losses))
        if mhv_scalar_value_losses:
            metrics['mhv_scalar_value_loss'] = float(np.mean(mhv_scalar_value_losses))
        if mhv_component_value_losses_normalized:
            metrics['mhv_component_value_loss_normalized'] = float(np.mean(mhv_component_value_losses_normalized))
        if mhv_scalar_value_losses_normalized:
            metrics['mhv_scalar_value_loss_normalized'] = float(np.mean(mhv_scalar_value_losses_normalized))
        metrics.update(self._compute_mhv_head_explained_variance(component_returns, updated_head_values))

        # Return Prediction: 添加损失到 metrics
        if return_pred_losses:
            metrics['return_pred_loss'] = np.mean(return_pred_losses)
            metrics['return_pred_raw_loss'] = np.mean(return_pred_raw_losses) if return_pred_raw_losses else 0.0
            metrics['return_pred_weight'] = np.mean(return_pred_weights) if return_pred_weights else 0.0
            metrics['return_pred_aux_policy_ratio'] = (
                np.mean(return_pred_policy_ratios) if return_pred_policy_ratios else 0.0
            )
            metrics['return_pred_backbone_detached'] = (
                1.0 if self._return_pred_detach_backbone(stage1_active) else 0.0
            )
            metrics['return_pred_stage'] = 1.0 if stage1_active else 2.0
            metrics['return_pred_stage2_aux_update_enabled'] = (
                1.0 if stage1_active or getattr(self, "return_pred_stage2_aux_update_mode", "online") == "online" else 0.0
            )
            if return_pred_stats_accum:
                stat_keys = return_pred_stats_accum[0].keys()
                for k in stat_keys:
                    metrics[k] = float(np.mean([d.get(k, 0.0) for d in return_pred_stats_accum]))

        if stage2_imitation_metrics_accum:
            for key in stage2_imitation_metrics_accum[0].keys():
                metrics[key] = float(np.mean([m.get(key, 0.0) for m in stage2_imitation_metrics_accum]))

        # MHV: Add individual head losses to metrics
        if self.use_mhv and head_losses_all:
            for head_name, losses in head_losses_all.items():
                if losses:
                    metrics[f'head_loss_{head_name}'] = np.mean(losses)
                scales = mhv_target_scales_all.get(head_name) if mhv_target_scales_all else None
                if scales:
                    metrics[f'head_target_var_{head_name}'] = np.mean(scales)

        # Notify callbacks
        for callback in self.callbacks:
            callback.on_update(metrics)
            
        return metrics

    def store_transition_per(
        self, 
        state: np.ndarray, 
        action: int, 
        reward: float, 
        next_state: np.ndarray,
        done: bool,
        logprob: float,
        state_value: float
    ) -> None:
        """
        Store transition in PER buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode ended
            logprob: Log probability of action
            state_value: Value estimate
        """
        if not self.use_per:
            return
        
        self.per_buffer.store(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
            logprob=logprob,
            state_value=state_value
        )

    def reset_per_buffer(self) -> None:
        """Reset PER buffer to avoid cross-stage contamination."""
        if not self.use_per:
            return
        from agents.priority_buffer import PrioritizedReplayBuffer
        self.per_buffer = PrioritizedReplayBuffer(
            capacity=self.training_config.per_capacity,
            alpha=self.training_config.per_alpha,
            beta=self.training_config.per_beta
        )
    
    def update_with_per(self) -> Dict[str, float]:
        """
        Update policy using Prioritized Experience Replay.
        
        Returns:
            Dictionary of training metrics
        """
        if not self.use_per or not self.per_buffer.is_ready:
            return {'total_loss': 0, 'policy_loss': 0, 'value_loss': 0}
        
        # Sample from PER buffer
        batch, indices, weights = self.per_buffer.sample(self.per_batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(batch['states']).to(self.device)
        actions = torch.LongTensor(batch['actions']).to(self.device)
        rewards = torch.FloatTensor(batch['rewards']).to(self.device)
        next_states = torch.FloatTensor(batch['next_states']).to(self.device)
        dones = torch.FloatTensor(batch['dones']).to(self.device)
        old_logprobs = torch.FloatTensor(batch['logprobs']).to(self.device)
        is_weights = torch.FloatTensor(weights).to(self.device)
        
        # Handle state dimensions
        if states.dim() == 3:
            pass  # Already (batch, seq, features)
        elif states.dim() == 2:
            states = states.unsqueeze(1)
            next_states = next_states.unsqueeze(1)
        
        # Training metrics
        total_loss = 0
        policy_losses = []
        value_losses = []
        td_errors_all = []
        
        # PPO epochs
        for _ in range(self.K_epochs):
            # Evaluate current policy
            logprobs, state_values, dist_entropy = self.policy.evaluate(states, actions)
            state_values = torch.squeeze(state_values)
            
            # Compute TD targets
            with torch.no_grad():
                next_state_values = self.policy.critic(next_states).squeeze()
            td_targets = rewards + self.gamma * next_state_values * (1 - dones)
            
            # TD errors for priority update
            td_errors = (td_targets - state_values).detach().cpu().numpy()
            td_errors_all = td_errors
            
            # Compute advantages
            advantages = (td_targets - state_values).detach()
            
            # Normalize advantages
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            
            # Compute ratios
            ratios = torch.exp(logprobs - old_logprobs.detach())
            
            # Surrogate losses
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            
            # Policy and value losses (element-wise for IS weighting)
            policy_loss = -torch.min(surr1, surr2)
            value_loss = self.MseLoss(state_values, td_targets)
            entropy_loss = -self._get_current_entropy_coef() * dist_entropy
            
            # Apply importance sampling weights
            weighted_policy_loss = (policy_loss * is_weights).mean()
            weighted_value_loss = (value_loss * is_weights).mean()
            weighted_entropy_loss = (entropy_loss * is_weights).mean()
            
            loss = weighted_policy_loss + 0.5 * weighted_value_loss + weighted_entropy_loss
            
            # Gradient step
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()
            
            # Record metrics
            policy_losses.append(weighted_policy_loss.item())
            value_losses.append(weighted_value_loss.item())
            total_loss += loss.item()
        
        # Update priorities based on TD errors
        self.per_buffer.update_priorities(indices, td_errors_all)
        
        # Update old policy
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        # Update counter
        self.total_updates += 1
        
        # Compute metrics
        metrics = {
            'total_loss': total_loss / self.K_epochs,
            'policy_loss': np.mean(policy_losses),
            'value_loss': np.mean(value_losses),
            'per_buffer_size': len(self.per_buffer),
            'update_count': self.total_updates
        }
        
        # Notify callbacks
        for callback in self.callbacks:
            callback.on_update(metrics)
        
        return metrics
    
    def save(self, checkpoint_path: str) -> None:
        """
        Save model checkpoint.
        保存完整的 actor + critic 状态，支持后续只加载 actor 用于回测。

        Args:
            checkpoint_path: Path to save checkpoint
        """
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        return_prediction_config = None
        if self.return_prediction_config is not None:
            if is_dataclass(self.return_prediction_config):
                return_prediction_config = asdict(self.return_prediction_config)
            elif isinstance(self.return_prediction_config, dict):
                return_prediction_config = dict(self.return_prediction_config)

        if self.continuous:
            # 分离的 actor-critic 保存格式
            torch.save({
                'actor_state_dict': self.policy_old.actor_state_dict(),
                'critic_state_dict': self.policy_old.critic_state_dict(),
                'optimizer_actor_state_dict': self.optimizer_actor.state_dict(),
                'optimizer_critic_state_dict': self.optimizer_critic.state_dict(),
                'return_rms_state': self.return_rms.state_dict(),
                'total_steps': self.total_steps,
                'total_updates': self.total_updates,
                'model_config': {
                    'architecture': getattr(self.model_config, 'architecture', 'lstm_base'),
                    'hidden_dim': self.model_config.hidden_dim,
                    'dropout': self.model_config.dropout,
                    'residual_num_lstm': self.model_config.residual_num_lstm,
                    'residual_num_fc': self.model_config.residual_num_fc,
                    'n_heads': getattr(self.model_config, 'n_heads', 8),
                    'd_ff': getattr(self.model_config, 'd_ff', 512),
                    'e_layers': getattr(self.model_config, 'e_layers', 3),
                    'seq_len': getattr(self.model_config, 'seq_len', 10),
                    'continuous': self.continuous,
                    'input_dim': getattr(self, 'state_dim', None),
                    'feature_names': getattr(self, 'feature_names', None),
                    'use_return_prediction': self.use_return_prediction,
                    'return_prediction_config': return_prediction_config,
                    'normalize_returns': self.normalize_returns,
                    'return_normalization_mode': self.return_normalization_mode,
                    'return_normalization_clip': self.return_normalization_clip,
                    'separate_actor_critic': True  # 标记为分离架构
                }
            }, checkpoint_path)
        else:
            # 离散动作空间保持原有格式
            torch.save({
                'policy_state_dict': self.policy_old.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'return_rms_state': self.return_rms.state_dict(),
                'total_steps': self.total_steps,
                'total_updates': self.total_updates,
                'model_config': {
                    'architecture': getattr(self.model_config, 'architecture', 'lstm_base'),
                    'hidden_dim': self.model_config.hidden_dim,
                    'dropout': self.model_config.dropout,
                    'residual_num_lstm': self.model_config.residual_num_lstm,
                    'residual_num_fc': self.model_config.residual_num_fc,
                    'n_heads': getattr(self.model_config, 'n_heads', 8),
                    'd_ff': getattr(self.model_config, 'd_ff', 512),
                    'e_layers': getattr(self.model_config, 'e_layers', 3),
                    'seq_len': getattr(self.model_config, 'seq_len', 10),
                    'continuous': self.continuous,
                    'input_dim': getattr(self, 'state_dim', None),
                    'feature_names': getattr(self, 'feature_names', None),
                    'use_return_prediction': self.use_return_prediction,
                    'return_prediction_config': return_prediction_config,
                    'normalize_returns': self.normalize_returns,
                    'return_normalization_mode': self.return_normalization_mode,
                    'return_normalization_clip': self.return_normalization_clip
                }
            }, checkpoint_path)
        print(f"Model saved to {checkpoint_path}")
    
    @staticmethod
    def load_config_from_checkpoint(checkpoint_path: str) -> dict:
        """
        Load model config from checkpoint without loading weights.
        
        Args:
            checkpoint_path: Path to checkpoint
            
        Returns:
            Dict with model config or None if not found
        """
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        if isinstance(checkpoint, dict) and 'model_config' in checkpoint:
            return checkpoint['model_config']
        return None

    @staticmethod
    def return_prediction_config_from_checkpoint(model_config_dict: Optional[dict]):
        """Rebuild ReturnPredictionConfig metadata saved in a checkpoint."""
        if not model_config_dict:
            return None
        raw_config = model_config_dict.get("return_prediction_config")
        if raw_config is None and model_config_dict.get("use_return_prediction"):
            raw_config = {"enabled": True}
        if not isinstance(raw_config, dict) or not raw_config.get("enabled", False):
            return None

        allowed_fields = {field.name for field in fields(ReturnPredictionConfig)}
        normalized = {
            key: value for key, value in raw_config.items() if key in allowed_fields
        }
        for tuple_key in ("horizons", "horizon_weights"):
            if tuple_key in normalized and isinstance(normalized[tuple_key], list):
                normalized[tuple_key] = tuple(normalized[tuple_key])
        return ReturnPredictionConfig(**normalized)
    
    def load(
        self,
        checkpoint_path: str,
        load_actor_only: bool = False,
        reset_return_pred_head: bool = False,
    ) -> None:
        """
        Load model checkpoint.

        Args:
            checkpoint_path: Path to checkpoint
            load_actor_only: If True, only load actor parameters (for backtesting)
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if isinstance(checkpoint, dict):
            # 检查是否为分离架构的 checkpoint
            is_separate = checkpoint.get('model_config', {}).get('separate_actor_critic', False)
            has_actor_state = 'actor_state_dict' in checkpoint

            if is_separate and has_actor_state and self.continuous:
                # 新的分离架构格式
                if load_actor_only:
                    # 只加载 actor 用于回测，使用 strict=False 支持特征维度变化
                    print(f"[PPOAgent] Loading actor only from {checkpoint_path}")
                    self.policy_old.load_actor_state_dict(
                        checkpoint['actor_state_dict'],
                        reset_return_pred_head=reset_return_pred_head,
                    )
                    self.policy.load_actor_state_dict(
                        checkpoint['actor_state_dict'],
                        reset_return_pred_head=reset_return_pred_head,
                    )
                else:
                    # 完整加载 actor + critic，使用 strict=False 支持特征维度变化
                    print(f"[PPOAgent] Loading full actor-critic from {checkpoint_path}")
                    self.policy_old.load_actor_state_dict(
                        checkpoint['actor_state_dict'],
                        reset_return_pred_head=reset_return_pred_head,
                    )
                    self.policy_old.load_critic_state_dict(checkpoint['critic_state_dict'])
                    self.policy.load_actor_state_dict(
                        checkpoint['actor_state_dict'],
                        reset_return_pred_head=reset_return_pred_head,
                    )
                    self.policy.load_critic_state_dict(checkpoint['critic_state_dict'])
                    if reset_return_pred_head:
                        print("[PPOAgent] Return prediction head reset; loaded backbone/actor/critic weights only.")
                        if (
                            getattr(self.policy, "return_pred_head", None) is not None
                            and getattr(self.policy_old, "return_pred_head", None) is not None
                        ):
                            self.policy_old.return_pred_head.load_state_dict(
                                self.policy.return_pred_head.state_dict()
                            )

                    # 检查是否有未匹配的 key
                    # ContinuousActorCritic 使用 actor_backbone/actor_mean_head 和 critic_backbone/critic_value_head
                    current_policy_keys = set(self.policy.state_dict().keys())
                    loaded_actor_keys = set(checkpoint['actor_state_dict'].keys())
                    loaded_critic_keys = set(checkpoint['critic_state_dict'].keys())

                    actor_missing = loaded_actor_keys - current_policy_keys
                    critic_missing = loaded_critic_keys - current_policy_keys

                    if actor_missing or critic_missing:
                        print(f"[PPOAgent] Warning: Partial weight load detected in actor-critic format.")
                        print(f"  Actor new layers: {list(actor_missing)[:3]}{'...' if len(actor_missing) > 3 else ''}")
                        print(f"  Critic new layers: {list(critic_missing)[:3]}{'...' if len(critic_missing) > 3 else ''}")
                        self._partial_load_warning = True

                    # 检查 MHV 配置是否匹配，决定是否加载优化器状态
                    # 如果 checkpoint 的 value head 数量与当前模型不匹配，跳过优化器加载
                    saved_num_heads = checkpoint.get('critic_state_dict', {}).get('num_value_heads', 1)
                    current_num_heads = self.num_value_heads

                    # 检查是否有部分权重加载（新增层如 return_pred_head）
                    # 如果有部分加载，优化器参数组大小可能不匹配，需要跳过优化器加载
                    skip_optimizer_load = bool(reset_return_pred_head)
                    skip_reason = []
                    if reset_return_pred_head:
                        skip_reason.append("return prediction head reset")

                    if saved_num_heads != current_num_heads:
                        skip_optimizer_load = True
                        skip_reason.append(f"MHV config mismatch: checkpoint has {saved_num_heads} heads, model has {current_num_heads} heads")

                    # 检查 actor 优化器参数组大小是否匹配
                    if 'optimizer_actor_state_dict' in checkpoint and not skip_optimizer_load:
                        saved_actor_opt = checkpoint['optimizer_actor_state_dict']
                        if 'param_groups' in saved_actor_opt:
                            saved_actor_param_count = sum(len(g['params']) for g in saved_actor_opt['param_groups'])
                            current_actor_param_count = sum(len(g['params']) for g in self.optimizer_actor.param_groups)
                            if saved_actor_param_count != current_actor_param_count:
                                skip_optimizer_load = True
                                skip_reason.append(f"Actor optimizer param count mismatch: checkpoint has {saved_actor_param_count}, model has {current_actor_param_count}")

                    # 检查 critic 优化器参数组大小是否匹配
                    if 'optimizer_critic_state_dict' in checkpoint and not skip_optimizer_load:
                        saved_critic_opt = checkpoint['optimizer_critic_state_dict']
                        if 'param_groups' in saved_critic_opt:
                            saved_critic_param_count = sum(len(g['params']) for g in saved_critic_opt['param_groups'])
                            current_critic_param_count = sum(len(g['params']) for g in self.optimizer_critic.param_groups)
                            if saved_critic_param_count != current_critic_param_count:
                                skip_optimizer_load = True
                                skip_reason.append(f"Critic optimizer param count mismatch: checkpoint has {saved_critic_param_count}, model has {current_critic_param_count}")

                    if not skip_optimizer_load:
                        # 配置匹配，可以安全加载优化器状态
                        if 'optimizer_actor_state_dict' in checkpoint:
                            self.optimizer_actor.load_state_dict(checkpoint['optimizer_actor_state_dict'])
                        if 'optimizer_critic_state_dict' in checkpoint:
                            self.optimizer_critic.load_state_dict(checkpoint['optimizer_critic_state_dict'])
                    else:
                        # 配置不匹配，跳过优化器加载（会使用新初始化的优化器状态）
                        print(f"[PPOAgent] Skipping optimizer state load due to:")
                        for reason in skip_reason:
                            print(f"  - {reason}")
                        print(f"[PPOAgent] Model weights loaded successfully. Optimizer will start fresh.")

                self.total_steps = checkpoint.get('total_steps', 0)
                self.total_updates = checkpoint.get('total_updates', 0)
                self.return_rms.load_state_dict(checkpoint.get('return_rms_state'))

            elif 'policy_state_dict' in checkpoint:
                # 旧格式或离散动作空间格式
                # 手动处理尺寸不匹配问题（PyTorch的strict=False不处理尺寸不匹配）
                policy_sd = checkpoint['policy_state_dict']
                current_policy_sd = self.policy.state_dict()

                # 过滤出不匹配的键（尺寸不同的键）
                filtered_policy_sd = {}
                for key in policy_sd:
                    if key in current_policy_sd:
                        if policy_sd[key].shape == current_policy_sd[key].shape:
                            filtered_policy_sd[key] = policy_sd[key]

                if filtered_policy_sd:
                    self.policy.load_state_dict(filtered_policy_sd, strict=False)
                    self.policy_old.load_state_dict(filtered_policy_sd, strict=False)

                # 检查是否有未匹配的 key
                loaded_keys = set(policy_sd.keys())
                current_keys = set(current_policy_sd.keys())
                missing_keys = loaded_keys - current_keys
                unexpected_keys = current_keys - loaded_keys
                shape_mismatched = set(policy_sd.keys()) - set(filtered_policy_sd.keys())

                if missing_keys or unexpected_keys or shape_mismatched:
                    print(f"[PPOAgent] Warning: Partial weight load detected.")
                    if shape_mismatched:
                        print(f"  Shape mismatched (skipped): {list(shape_mismatched)[:3]}{'...' if len(shape_mismatched) > 3 else ''}")
                    if missing_keys:
                        print(f"  Missing in current model: {list(missing_keys)[:3]}{'...' if len(missing_keys) > 3 else ''}")
                    if unexpected_keys:
                        print(f"  New random initialized: {list(unexpected_keys)[:3]}{'...' if len(unexpected_keys) > 3 else ''}")
                    print(f"  Suggestion: Consider retraining for optimal performance with new features.")
                    self._partial_load_warning = True  # 标记部分加载

                if 'optimizer_state_dict' in checkpoint:
                    self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                self.total_steps = checkpoint.get('total_steps', 0)
                self.total_updates = checkpoint.get('total_updates', 0)
                self.return_rms.load_state_dict(checkpoint.get('return_rms_state'))
            else:
                # 完全旧格式 - 直接加载 state dict，使用 strict=False
                self.policy_old.load_state_dict(checkpoint, strict=False)
                self.policy.load_state_dict(checkpoint, strict=False)
                print(f"[PPOAgent] Warning: Legacy checkpoint format loaded with partial compatibility.")
        else:
            # 遗留格式：直接是 state dict
            self.policy_old.load_state_dict(checkpoint)
            self.policy.load_state_dict(checkpoint)

        print(f"Model loaded from {checkpoint_path}")
    
    def get_state(self) -> Dict[str, Any]:
        """Get current agent state for serialization."""
        return {
            'total_steps': self.total_steps,
            'total_updates': self.total_updates,
            'buffer_size': len(self.buffer),
            'return_rms_state': self.return_rms.state_dict()
        }


class WebSocketCallback(TrainingCallback):
    """Callback for sending training updates via WebSocket."""
    
    def __init__(self, send_func: Callable[[Dict[str, Any]], None]):
        self.send_func = send_func
    
    def on_step(self, step: int, info: Dict[str, Any]) -> None:
        self.send_func({'type': 'step', 'step': step, **info})
    
    def on_update(self, metrics: Dict[str, float]) -> None:
        self.send_func({'type': 'update', **metrics})
    
    def on_episode_end(self, episode: int, total_reward: float) -> None:
        self.send_func({'type': 'episode_end', 'episode': episode, 'reward': total_reward})


if __name__ == "__main__":
    # Test PPO agent
    import gymnasium as gym
    
    env = gym.make("CartPole-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # Use simple config for testing
    training_config = TrainingConfig(K_epochs=10, update_num=50)
    model_config = ModelConfig(hidden_dim=64, residual_num_lstm=1, residual_num_fc=1)
    
    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        training_config=training_config,
        model_config=model_config
    )
    
    # Run a few episodes
    for episode in range(3):
        state, _ = env.reset()
        total_reward = 0
        
        for step in range(200):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.store_reward(reward, done)
            total_reward += reward
            state = next_state
            
            if len(agent.buffer) >= training_config.update_num:
                metrics = agent.update()
                print(f"Update: {metrics}")
            
            if done:
                break
        
        print(f"Episode {episode}: Total Reward = {total_reward}")
    
    env.close()
