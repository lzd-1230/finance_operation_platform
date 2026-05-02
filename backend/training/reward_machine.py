import torch
import torch.nn as nn
import os
import numpy as np
import torch.optim as optim
from collections import deque, namedtuple
from .reward_model import Critic, Reward, SequenceCritic

# Define Transition namedtuple for consistency
Transition = namedtuple('Transition', ['state', 'action', 'reward', 'log_probs', 'mu', 'overline_V'])

class LearnableRewardFunction:
    def __init__(self, state_dim, action_dim, device, args=None):
        """
        Initialize the reward function used for upper-level optimization

        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            device: "cpu" or "cuda"
            args: Configuration object (namespace or dict-like)
        """
        
        # Default hyperparameters if not provided in args
        self.hidden_dim = getattr(args, 'reward_hidden_dim', None) or getattr(args, 'hidden_dim', 256)
        self.encode_dim = (
            getattr(args, 'reward_encode_dim', None)
            or getattr(args, 'encode_dim', None)
            or 64
        )
        self.gamma = getattr(args, 'gamma', 0.99)
        self.lr = getattr(args, 'reward_lr', 1e-4) # Learning rate for reward network
        self.buffer_size = getattr(args, 'reward_buffer_size', 100)
        self.n_samples = getattr(args, 'n_samples', 16)
        self.seq_len = getattr(args, 'seq_length', None) or getattr(args, 'seq_len', None) or 1

        # Sequence encoder (Transformer) settings
        self.use_transformer = getattr(args, 'reward_use_transformer', True)
        self.transformer_n_heads = getattr(args, 'reward_transformer_heads', 4)
        self.transformer_n_layers = getattr(args, 'reward_transformer_layers', 1)
        self.transformer_dropout = getattr(args, 'reward_transformer_dropout', 0.1)
        self.transformer_pooling = getattr(args, 'reward_transformer_pooling', 'mean')

        # Ensure transformer heads divides hidden_dim
        if self.hidden_dim % self.transformer_n_heads != 0:
            for h in range(self.transformer_n_heads, 0, -1):
                if self.hidden_dim % h == 0:
                    self.transformer_n_heads = h
                    break
        
        activation_map = {
            "relu": torch.relu,
            "sigmoid": torch.sigmoid,
            "tanh": torch.tanh,
            "None": None
        }
        
        act_func_name = getattr(args, 'activate_function', 'tanh')
        self.activate_function = activation_map.get(act_func_name, torch.tanh)
        
        # Last activation usually None for regression
        self.last_activate_function = None 

        self.device = device
        
        # Ensure dims are integers
        if isinstance(state_dim, (tuple, list)):
            state_dim = state_dim[0]
        if isinstance(action_dim, (tuple, list)):
            action_dim = action_dim[0]
            
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Value function V(s) used to approximate standard state values (Outer Loop Critic)
        if self.use_transformer:
            self.value_function = SequenceCritic(
                input_dim=self.state_dim,
                hidden_dim=self.hidden_dim,
                encode_dim=self.encode_dim,
                seq_len=self.seq_len,
                activation_function=self.activate_function,
                n_heads=self.transformer_n_heads,
                n_layers=self.transformer_n_layers,
                dropout=self.transformer_dropout,
                pooling=self.transformer_pooling
            ).to(device=self.device)
        else:
            self.value_function = Critic(
                layer_num=3, 
                input_dim=self.state_dim, 
                output_dim=1,
                hidden_dim=self.hidden_dim, 
                activation_function=self.activate_function, 
                last_activation=None
            ).to(device=self.device)
        
        self.value_function_optimizer = optim.Adam(self.value_function.parameters(), lr=self.lr)
        
        # Reward function R(s, a) (The Learnable Reward)
        self.reward_function = Reward(
            state_dim=self.state_dim, 
            action_dim=self.action_dim, 
            hidden_dim=self.hidden_dim, 
            encode_dim=self.encode_dim,
            output_dim=1,
            activation_function=self.activate_function,
            last_activation=self.last_activate_function,
            use_sequence_encoder=self.use_transformer,
            seq_len=self.seq_len,
            transformer_n_heads=self.transformer_n_heads,
            transformer_n_layers=self.transformer_n_layers,
            transformer_dropout=self.transformer_dropout,
            transformer_pooling=self.transformer_pooling
        ).to(self.device)
        
        self.reward_function_optimizer = optim.Adam(self.reward_function.parameters(), lr=self.lr)
        
        self.D_xi = deque(maxlen=self.buffer_size) # Trajectory buffer
        
        # Temporary storage for current episode
        self.current_episode_data = []

    def _prepare_state_sequence(self, state):
        """
        Normalize state to a 2D sequence [T, F] for transformer encoding.
        If seq_len is set, pad/trim to match it.
        """
        if isinstance(state, torch.Tensor):
            arr = state.detach().cpu().numpy()
        else:
            arr = np.array(state)

        if arr.ndim == 3:
            # [B, T, F] -> use first batch
            arr = arr[0]
        elif arr.ndim == 2:
            # [T, F]
            pass
        elif arr.ndim == 1:
            # Try to reshape flat vector into sequence if possible
            if self.seq_len and arr.shape[0] == self.seq_len * self.state_dim:
                arr = arr.reshape(self.seq_len, self.state_dim)
            else:
                arr = arr.reshape(1, -1)
        else:
            arr = arr.reshape(1, -1)

        # Ensure feature dimension matches state_dim
        if arr.shape[-1] != self.state_dim:
            # Fallback: truncate or pad feature dimension
            if arr.shape[-1] > self.state_dim:
                arr = arr[:, -self.state_dim:]
            else:
                pad_width = self.state_dim - arr.shape[-1]
                arr = np.pad(arr, ((0, 0), (0, pad_width)), mode='constant')

        # Pad/trim sequence length
        if self.seq_len:
            if arr.shape[0] > self.seq_len:
                arr = arr[-self.seq_len:, :]
            elif arr.shape[0] < self.seq_len:
                pad_len = self.seq_len - arr.shape[0]
                first_row = arr[0:1, :] if arr.shape[0] > 0 else np.zeros((1, self.state_dim))
                pad = np.repeat(first_row, pad_len, axis=0)
                arr = np.concatenate([pad, arr], axis=0)

        return arr

    def _pool_state_vector(self, state_seq):
        """Pool sequence [T, F] into a single feature vector [F]."""
        if state_seq.ndim == 1:
            return state_seq
        if self.transformer_pooling == "last":
            return state_seq[-1]
        # default mean
        return state_seq.mean(axis=0)

    def observe_reward(self, state, action):
        """
        Give the current reward function on a given state-action pair
        
        Args:
            state: Current state
            action: Taken action
            
        Returns:
            Reward signal (scalar float)
        """
        with torch.no_grad():
            state_seq = self._prepare_state_sequence(state)
            if self.use_transformer:
                state_t = torch.FloatTensor(state_seq).to(self.device)
                if state_t.dim() == 2:
                    state_t = state_t.unsqueeze(0) # [1, T, F]
            else:
                state_vec = self._pool_state_vector(state_seq)
                state_t = torch.FloatTensor(state_vec).to(self.device).unsqueeze(0) # [1, F]
            
            # Action handling
            if isinstance(action, (int, float, np.number)):
                action_t = torch.FloatTensor([action]).to(self.device).unsqueeze(0)
            elif isinstance(action, (list, np.ndarray)):
                action_t = torch.FloatTensor(action).to(self.device).unsqueeze(0)
            else:
                action_t = action # Assume tensor
                if action_t.dim() == 1:
                    action_t = action_t.unsqueeze(0)

            reward = self.reward_function.forward(state_t, action_t)
            return reward.item()

    def store_transition(self, state, action, reward, log_probs, mu):
        """
        Store transition for later optimization.
        """
        state_seq = self._prepare_state_sequence(state)
        state_vec = state_seq if self.use_transformer else self._pool_state_vector(state_seq)
        transition = Transition(
            state=state_vec, 
            action=action, 
            reward=reward, 
            log_probs=log_probs, 
            mu=mu, 
            overline_V=0.0 # Will be computed later
        )
        self.current_episode_data.append(transition)

    def finish_episode(self):
        """
        Compute overline_V for the finished episode and store in D_xi
        """
        if not self.current_episode_data:
            return
            
        processed_episode = self.store_V(self.current_episode_data)
        self.D_xi.append(processed_episode)
        self.current_episode_data = []

    def optimize_reward(self, agent):
        """
        Perform the upper-level optimization step to update the reward function

        Returns:
            dict: 包含 reward_loss, value_loss, meta_loss 的字典
        """
        if len(self.D_xi) == 0:
            return {'reward_loss': 0, 'value_loss': 0, 'meta_loss': 0}

        print("[LearnableReward] Optimizing Reward Function...")

        # Decompose trajectories in D into individual transitions
        D_new = [step for traj in self.D_xi for step in traj]
        np.random.shuffle(D_new)

        # Limit sample size to avoid OOM if D_xi is large
        if len(D_new) > 2048:
            D_new = D_new[:2048]

        states_batch, overline_V_batch = [], []
        accumulator_1, accumulator_2 = [], []

        # 存储损失值用于返回
        reward_loss_val = 0
        value_loss_val = 0
        meta_loss_val = 0

        for step in D_new:
            s, a, reward_hat, log_probs, mu, overline_V = step

            states_batch.append(s)
            overline_V_batch.append(overline_V)

            # --- Gradient Computation Logic (adapted from reference) ---

            # 1. Compute π(a|s) using the stored log_probs
            if isinstance(log_probs, torch.Tensor):
                prob_a = torch.exp(log_probs).to(self.device)
            else:
                prob_a = torch.exp(torch.tensor(log_probs)).to(self.device)

            # 2. Estimate state value V(s) using our Meta-Critic
            s_tensor = torch.FloatTensor(s).to(self.device)
            if s_tensor.dim() == 1:
                s_tensor = s_tensor.unsqueeze(0)
            elif s_tensor.dim() == 2:
                s_tensor = s_tensor.unsqueeze(0)
            V_s = self.value_function(s_tensor).detach().squeeze()

            # 3. Compute the first term of the gradient
            term2 = prob_a * (overline_V - V_s)
            accumulator_2.append(term2)

            # Convert mu to tensor if needed
            if not isinstance(mu, torch.Tensor):
                mu_tensor = torch.FloatTensor(mu).to(self.device)
            else:
                mu_tensor = mu.to(self.device)

            if mu_tensor.dim() == 1:
                mu_tensor = mu_tensor.unsqueeze(0)

            # Helper: get sampled actions and their log probs
            action_bs, log_probs_action_bs = agent.get_action_prob_from_mu(mu_tensor, self.n_samples)

            # Compute reward for sampled actions
            if s_tensor.dim() == 3:
                s_expanded = s_tensor.repeat(self.n_samples, 1, 1)
            else:
                s_expanded = s_tensor.repeat(self.n_samples, 1)
            reward_bs = self.reward_function(s_expanded, action_bs).squeeze()

            # Estimate the reward center (Expected Reward)
            probs_action_bs = torch.exp(log_probs_action_bs).squeeze()
            reward_center = torch.sum(probs_action_bs * reward_bs, dim=0)

            # Compute the second term
            term1 = torch.tensor(reward_hat, device=self.device) - reward_center
            accumulator_1.append(term1)

        # Optimize Value Function (Critic) independently
        value_loss_val = self.optimize_value_function(np.array(states_batch), np.array(overline_V_batch))

        # Compute Meta-Gradient Loss
        if len(accumulator_2) > 0:
            loss = torch.mean(torch.stack(accumulator_2)) * torch.mean(torch.stack(accumulator_1))
            meta_loss_val = loss.item()

            # Update Reward Function
            self.reward_function_optimizer.zero_grad()
            loss.backward()
            self.reward_function_optimizer.step()

            reward_loss_val = loss.item()

            print(f"[LearnableReward] Optimized. Loss: {loss.item():.6f}")

        # 返回损失值字典
        return {
            'reward_loss': reward_loss_val,
            'value_loss': value_loss_val,
            'meta_loss': meta_loss_val
        }

    def optimize_value_function(self, states_batch, overline_V_batch):
        """
        Optimize the value function V(s) to regress toward the standardized return overline_V

        Returns:
            float: The loss value
        """
        states_batch = torch.FloatTensor(states_batch).to(self.device)
        if not self.use_transformer and states_batch.dim() == 3:
            # Fallback to last timestep for non-sequence value function
            states_batch = states_batch[:, -1, :]
        overline_V_batch = torch.FloatTensor(overline_V_batch).to(self.device)

        pred_batch = self.value_function.forward(states_batch).squeeze()
        loss = torch.nn.functional.smooth_l1_loss(pred_batch, overline_V_batch)

        self.value_function_optimizer.zero_grad()
        loss.backward()
        self.value_function_optimizer.step()

        return loss.item()

    def store_V(self, epidata):
        """
        Calculate and store standardized return overline_V for each step in a trajectory
        This acts as the "True Reward" reference for the outer loop.
        
        In financial context, 'overline_V' should be the actual return (or utility) 
        we want to maximize.
        """
        new_epidata = []
        overline_V = 0
        
        # Calculate returns (Monte Carlo)
        # We use the explicitly stored 'reward' in transition which, 
        # crucially, should be the 'financial reward' or 'proxy' used for meta-training,
        # NOT necessarily the 'learned reward'.
        # However, observe_reward normally returns the learned reward.
        # Wait, step.reward comes from store_transition.
        # If we want to align with "True Financial Goal", step.reward here 
        # MUST BE the External (Env) Reward, not the Learned Reward.
        # We need to ensure we pass the ENV reward to store_transition.
        
        for step in reversed(epidata):
            # Standard GAE-like return calculation
            overline_V = step.reward + self.gamma * overline_V
            updated_step = step._replace(overline_V=overline_V)
            new_epidata.insert(0, updated_step)
            
        return new_epidata
