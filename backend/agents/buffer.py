"""
Experience replay buffer for PPO algorithm.
"""

from typing import List, Optional, Tuple
import torch
import numpy as np


class RolloutBuffer:
    """
    Rollout buffer for storing trajectories during PPO training.
    Stores states, actions, log probabilities, rewards, and terminal flags.

    MHV (Multi-Head Value) Support:
    When using MHV, also stores reward_components for each step,
    allowing separate value estimation for each reward type.

    Return Prediction Auxiliary Task Support:
    When store_return_targets=True, stores return prediction targets
    and masks for auxiliary supervised learning.
    """

    def __init__(self, num_reward_components: int = 0, store_return_targets: bool = False):
        """Initialize empty buffer.

        Args:
            num_reward_components: Number of reward components for MHV.
                                   0 means MHV is disabled (single head mode).
            store_return_targets: Whether to store return prediction targets.
        """
        self.num_reward_components = num_reward_components
        self.store_return_targets = store_return_targets
        self.states: List[torch.Tensor] = []
        self.actions: List[torch.Tensor] = []
        self.logprobs: List[torch.Tensor] = []
        self.rewards: List[float] = []
        self.state_values: List[torch.Tensor] = []
        self.is_terminals: List[bool] = []
        # MHV: Store individual reward components
        self.reward_components: List[np.ndarray] = []
        # Return Prediction: Store targets and masks
        self.return_targets: List[np.ndarray] = []
        self.return_masks: List[np.ndarray] = []

    def add(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        logprob: torch.Tensor,
        reward: float,
        state_value: torch.Tensor,
        is_terminal: bool,
        reward_components: np.ndarray = None,
        return_targets: np.ndarray = None,
        return_masks: np.ndarray = None
    ) -> None:
        """
        Add a transition to the buffer.

        Args:
            state: Current state
            action: Action taken
            logprob: Log probability of action
            reward: Reward received (total reward)
            state_value: Estimated state value
            is_terminal: Whether episode ended
            reward_components: Optional array of individual reward components for MHV
            return_targets: Optional array of return prediction targets
            return_masks: Optional array of return prediction masks
        """
        self.states.append(state)
        self.actions.append(action)
        self.logprobs.append(logprob)
        self.rewards.append(reward)
        self.state_values.append(state_value)
        self.is_terminals.append(is_terminal)

        # MHV: Store reward components if provided
        if reward_components is not None:
            self.reward_components.append(reward_components)

        # Return Prediction: Store targets and masks if provided
        if self.store_return_targets and return_targets is not None:
            self.return_targets.append(return_targets)
            self.return_masks.append(return_masks if return_masks is not None else np.ones_like(return_targets))

    def clear(self) -> None:
        """Clear all stored data."""
        del self.states[:]
        del self.actions[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.state_values[:]
        del self.is_terminals[:]
        del self.reward_components[:]
        del self.return_targets[:]
        del self.return_masks[:]
    
    def __len__(self) -> int:
        """Return buffer size."""
        return len(self.rewards)
    
    def get_tensors(self, device: torch.device):
        """
        Convert stored data to tensors.
        
        Args:
            device: Device to place tensors on
            
        Returns:
            Tuple of (states, actions, logprobs, rewards, state_values, is_terminals)
        """
        states = torch.squeeze(torch.stack(self.states, dim=0)).detach().to(device)
        actions = torch.squeeze(torch.stack(self.actions, dim=0)).detach().to(device)
        logprobs = torch.squeeze(torch.stack(self.logprobs, dim=0)).detach().to(device)
        state_values = torch.squeeze(torch.stack(self.state_values, dim=0)).detach().to(device)
        
        return states, actions, logprobs, state_values
    
    def compute_returns(self, gamma: float, device: torch.device) -> torch.Tensor:
        """
        Compute discounted returns.
        
        Args:
            gamma: Discount factor
            device: Device for tensor
            
        Returns:
            Tensor of discounted returns
        """
        returns = []
        discounted_reward = 0
        
        for reward, is_terminal in zip(
            reversed(self.rewards),
            reversed(self.is_terminals)
        ):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + gamma * discounted_reward
            returns.insert(0, discounted_reward)
        
        returns = torch.tensor(returns, dtype=torch.float32).to(device)
        # 修复: 不在这里归一化，由PPO.update()统一处理
        # 避免双重归一化导致跨episode信息丢失
        # returns = (returns - returns.mean()) / (returns.std() + 1e-7)

        return returns

    def compute_component_returns(self, gamma: float, device: torch.device) -> torch.Tensor:
        """
        Compute discounted returns for each reward component (MHV support).

        Each component's return is calculated independently using the same
        discount factor. This allows each value head to learn the expected
        cumulative reward for its specific component.

        Args:
            gamma: Discount factor
            device: Device for tensor

        Returns:
            Tensor of shape [T, num_components] where T is buffer length
            Returns None if no reward_components were stored
        """
        if not self.reward_components:
            return None

        num_components = len(self.reward_components[0])
        all_component_returns = []

        # Calculate returns for each component
        for comp_idx in range(num_components):
            returns = []
            discounted_reward = 0

            for step_idx in reversed(range(len(self.reward_components))):
                if self.is_terminals[step_idx]:
                    discounted_reward = 0

                # Get this component's reward for this step
                comp_reward = self.reward_components[step_idx][comp_idx]
                discounted_reward = comp_reward + gamma * discounted_reward
                returns.insert(0, discounted_reward)

            all_component_returns.append(returns)

        # Convert to tensor: [num_components, T] -> transpose to [T, num_components]
        component_returns = torch.tensor(
            all_component_returns, dtype=torch.float32, device=device
        ).T  # [T, num_components]

        return component_returns

    def compute_gae(self, gamma: float, gae_lambda: float, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Generalized Advantage Estimation (GAE).
        
        Args:
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
            device: Device for tensor
            
        Returns:
            Tuple of (returns, advantages)
        """
        rewards = torch.tensor(self.rewards, dtype=torch.float32).to(device)
        is_terminals = torch.tensor(self.is_terminals, dtype=torch.float32).to(device)
        state_values = torch.squeeze(torch.stack(self.state_values, dim=0)).detach().to(device)
        
        # Append 0 for the value of the state after the last step
        state_values = torch.cat([state_values, torch.zeros(1, device=device)])
        
        returns = []
        gae = 0
        
        for i in reversed(range(len(rewards))):
            delta = rewards[i] + gamma * state_values[i + 1] * (1 - is_terminals[i]) - state_values[i]
            gae = delta + gamma * gae_lambda * (1 - is_terminals[i]) * gae
            returns.insert(0, gae + state_values[i])
            
        returns = torch.tensor(returns, dtype=torch.float32).to(device)
        advantages = returns - state_values[:-1]
        
        return returns, advantages

    def get_mini_batches(self, batch_size: int, device: torch.device):
        """
        Generate mini-batches from buffer.
        
        Args:
            batch_size: Mini-batch size
            device: Device to place tensors on
            
        Yields:
             Tuple of (states, actions, logprobs, returns, state_values, advantages)
        """
        states, actions, logprobs, old_state_values = self.get_tensors(device)
        
        data_len = len(self.rewards)
        indices = np.random.permutation(data_len)
        
        # Helper to get range
        start_idx = 0
        while start_idx < data_len:
            curr_indices = indices[start_idx:start_idx + batch_size]
            
            yield (
                states[curr_indices], 
                actions[curr_indices], 
                logprobs[curr_indices], 
                old_state_values[curr_indices],
                curr_indices # Return indices to allow outside GAE/Returns mapping
            )
            
            start_idx += batch_size


class PrioritizedReplayBuffer(RolloutBuffer):
    """
    Prioritized experience replay buffer.
    Extends RolloutBuffer with priority-based sampling.
    """
    
    def __init__(self, alpha: float = 0.6, beta: float = 0.4):
        """
        Initialize prioritized buffer.
        
        Args:
            alpha: Priority exponent (0 = uniform, 1 = full prioritization)
            beta: Importance sampling exponent
        """
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.priorities: List[float] = []
        self.max_priority = 1.0
    
    def add(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        logprob: torch.Tensor,
        reward: float,
        state_value: torch.Tensor,
        is_terminal: bool,
        priority: Optional[float] = None
    ) -> None:
        """Add transition with priority."""
        super().add(state, action, logprob, reward, state_value, is_terminal)
        self.priorities.append(priority if priority else self.max_priority)
    
    def update_priorities(self, indices: List[int], priorities: List[float]) -> None:
        """Update priorities for given indices."""
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority
            self.max_priority = max(self.max_priority, priority)
    
    def sample(self, batch_size: int, device: torch.device):
        """
        Sample a batch with prioritized sampling.
        
        Args:
            batch_size: Number of samples
            device: Device for tensors
            
        Returns:
            Tuple of (indices, samples, importance_weights)
        """
        n = len(self.rewards)
        
        # Compute sampling probabilities
        probs = np.array(self.priorities) ** self.alpha
        probs = probs / probs.sum()
        
        # Sample indices
        indices = np.random.choice(n, batch_size, p=probs, replace=False)
        
        # Compute importance sampling weights
        weights = (n * probs[indices]) ** (-self.beta)
        weights = weights / weights.max()
        weights = torch.tensor(weights, dtype=torch.float32).to(device)
        
        # Gather samples
        states = torch.stack([self.states[i] for i in indices]).to(device)
        actions = torch.stack([self.actions[i] for i in indices]).to(device)
        logprobs = torch.stack([self.logprobs[i] for i in indices]).to(device)
        rewards = torch.tensor([self.rewards[i] for i in indices]).to(device)
        
        return indices, (states, actions, logprobs, rewards), weights
    
    def clear(self) -> None:
        """Clear buffer including priorities."""
        super().clear()
        del self.priorities[:]
        self.max_priority = 1.0
