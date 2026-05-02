"""
Prioritized Experience Replay Buffer implementation.

Uses Sum Tree for O(log n) priority-based sampling.
"""

import numpy as np
from typing import Tuple, List, Any, Dict


class SumTree:
    """
    Sum Tree data structure for efficient priority-based sampling.
    
    The tree is stored as an array where:
    - Leaf nodes (indices [capacity-1, 2*capacity-1)) store priorities
    - Internal nodes store sum of children
    - Root is at index 0
    """
    
    def __init__(self, capacity: int):
        """
        Initialize Sum Tree.
        
        Args:
            capacity: Maximum number of transitions to store
        """
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.data = [None] * capacity
        self.write_idx = 0
        self.n_entries = 0
    
    def _propagate(self, idx: int, change: float):
        """Propagate priority change up to root."""
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)
    
    def _retrieve(self, idx: int, s: float) -> int:
        """
        Find leaf node index for cumulative sum s.
        
        Args:
            idx: Current node index
            s: Cumulative sum to find
            
        Returns:
            Leaf index
        """
        left = 2 * idx + 1
        right = left + 1
        
        if left >= len(self.tree):
            return idx
        
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])
    
    def total(self) -> float:
        """Get total priority (root value)."""
        return self.tree[0]
    
    def add(self, priority: float, data: Any):
        """
        Add new data with given priority.
        
        Args:
            priority: Priority value (must be positive)
            data: Data to store
        """
        tree_idx = self.write_idx + self.capacity - 1
        
        self.data[self.write_idx] = data
        self.update(tree_idx, priority)
        
        self.write_idx = (self.write_idx + 1) % self.capacity
        if self.n_entries < self.capacity:
            self.n_entries += 1
    
    def update(self, tree_idx: int, priority: float):
        """
        Update priority at given tree index.
        
        Args:
            tree_idx: Tree index (not data index)
            priority: New priority value
        """
        change = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority
        self._propagate(tree_idx, change)
    
    def get(self, s: float) -> Tuple[int, float, Any]:
        """
        Get data by cumulative priority.
        
        Args:
            s: Cumulative sum value in [0, total())
            
        Returns:
            Tuple of (tree_index, priority, data)
        """
        tree_idx = self._retrieve(0, s)
        data_idx = tree_idx - self.capacity + 1
        
        return tree_idx, self.tree[tree_idx], self.data[data_idx]
    
    @property
    def min_priority(self) -> float:
        """Get minimum priority among stored entries."""
        if self.n_entries == 0:
            return 0.0
        leaf_start = self.capacity - 1
        leaf_end = leaf_start + self.n_entries
        return np.min(self.tree[leaf_start:leaf_end])


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay Buffer.
    
    Stores transitions and samples them based on TD-error priority.
    Uses importance sampling weights to correct for sampling bias.
    """
    
    def __init__(
        self,
        capacity: int,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_increment: float = 0.001,
        epsilon: float = 1e-6
    ):
        """
        Initialize PER buffer.
        
        Args:
            capacity: Maximum number of transitions
            alpha: Priority exponent (0 = uniform, 1 = full priority)
            beta: Importance sampling exponent (increases to 1)
            beta_increment: Amount to increase beta per sample
            epsilon: Small constant to prevent zero priority
        """
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.epsilon = epsilon
        self.max_priority = 1.0
    
    def store(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        logprob: float = 0.0,
        state_value: float = 0.0
    ):
        """
        Store a transition with maximum priority.
        
        New transitions get max priority to ensure they are sampled at least once.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode ended
            logprob: Log probability of action (for PPO)
            state_value: Value estimate (for PPO)
        """
        transition = {
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'done': done,
            'logprob': logprob,
            'state_value': state_value
        }
        
        # Use max priority for new transitions
        priority = self.max_priority ** self.alpha
        self.tree.add(priority, transition)
    
    def sample(self, batch_size: int) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """
        Sample a batch based on priorities.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Tuple of (batch_dict, tree_indices, IS_weights)
        """
        batch = []
        indices = np.zeros(batch_size, dtype=np.int32)
        priorities = np.zeros(batch_size, dtype=np.float64)
        
        # Divide priority range into segments for stratified sampling
        segment = self.tree.total() / batch_size
        
        # Increase beta
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        for i in range(batch_size):
            # Sample from segment
            low = segment * i
            high = segment * (i + 1)
            s = np.random.uniform(low, high)
            
            tree_idx, priority, data = self.tree.get(s)
            
            if data is None:
                # Buffer not full enough, resample
                s = np.random.uniform(0, self.tree.total())
                tree_idx, priority, data = self.tree.get(s)
            
            indices[i] = tree_idx
            priorities[i] = priority
            batch.append(data)
        
        # Compute importance sampling weights
        min_priority = self.tree.min_priority
        if min_priority == 0:
            min_priority = self.epsilon
        
        # P(i) = p_i / sum(p)
        sampling_probs = priorities / self.tree.total()
        
        # w_i = (N * P(i))^(-beta)
        weights = (self.tree.n_entries * sampling_probs) ** (-self.beta)
        
        # Normalize weights by max weight
        max_weight = (self.tree.n_entries * min_priority / self.tree.total()) ** (-self.beta)
        weights = weights / max_weight
        
        # Convert batch to arrays
        batch_dict = {
            'states': np.array([t['state'] for t in batch]),
            'actions': np.array([t['action'] for t in batch]),
            'rewards': np.array([t['reward'] for t in batch]),
            'next_states': np.array([t['next_state'] for t in batch]),
            'dones': np.array([t['done'] for t in batch]),
            'logprobs': np.array([t['logprob'] for t in batch]),
            'state_values': np.array([t['state_value'] for t in batch])
        }
        
        return batch_dict, indices, weights
    
    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        """
        Update priorities based on TD errors.
        
        Args:
            indices: Tree indices of sampled transitions
            td_errors: New TD errors for these transitions
        """
        for idx, td_error in zip(indices, td_errors):
            priority = (np.abs(td_error) + self.epsilon) ** self.alpha
            self.tree.update(idx, priority)
            self.max_priority = max(self.max_priority, priority)
    
    def __len__(self) -> int:
        """Return number of stored transitions."""
        return self.tree.n_entries
    
    @property
    def is_ready(self) -> bool:
        """Check if buffer has enough samples."""
        return self.tree.n_entries >= 256  # Minimum batch size
