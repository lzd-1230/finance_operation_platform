import torch
import torch.nn as nn
from abc import ABCMeta, abstractmethod

class NetworkBase(nn.Module, metaclass=ABCMeta):
    @abstractmethod
    def __init__(self):
        super(NetworkBase, self).__init__()
    @abstractmethod
    def forward(self, x):
        return x

class Network(NetworkBase):
    def __init__(self, layer_num, input_dim, output_dim, hidden_dim,
                 activation_function = torch.relu, last_activation = None):
        """
        Full-connected layer network

        Args:
            layer_num: number of hidden layer
            input_dim: input feature dimension
            output_dim: output dimension
            hidden_dim: hidden layer size
            activation_function: activation function for hidden layers
            last_activation: activation after final layer, optimal
        """
        super(Network, self).__init__()
        self.activation = activation_function
        self.last_activation = last_activation
        
        # sizes of each layer
        layers_unit = [input_dim]+ [hidden_dim]*(layer_num-1) 
        
        # hidden layers
        layers = ([nn.Linear(layers_unit[idx],layers_unit[idx+1]) for idx in range(len(layers_unit)-1)])
        self.layers = nn.ModuleList(layers)
        
        # output layer
        self.last_layer = nn.Linear(layers_unit[-1],output_dim)
        
        # orthogonal initialization
        self.network_init()
        
    def forward(self, x):
        return self._forward(x)
    
    def _forward(self, x):
        for layer in self.layers:
            x = self.activation(layer(x))
        x = self.last_layer(x)
        if self.last_activation != None:
            x = self.last_activation(x)
        return x
    
    def network_init(self):
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight)
                layer.bias.data.zero_()


class Critic(Network):
    def __init__(self, layer_num, input_dim, output_dim, hidden_dim, activation_function, last_activation = None):
        """
        critic network for value estimation in reward machine
        """
        super(Critic, self).__init__(layer_num, input_dim, output_dim, hidden_dim, activation_function, last_activation)
        
    def forward(self, *x):
        x = torch.cat(x,-1)
        return self._forward(x)


# ======================================================
# Encoder network for state to embedding
# ======================================================
class StateEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, encode_dim, activation_function=torch.relu):
        super(StateEncoder, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, encode_dim)
        self.activation_function = activation_function

    def forward(self, state):
        x = self.activation_function(self.fc1(state))
        x = self.activation_function(self.fc2(x))
        state_embedding = self.activation_function(self.fc3(x))
        return state_embedding

# ======================================================
# Positional encoding (learnable) for sequence modeling
# ======================================================
class LearnablePositionalEncoding(nn.Module):
    def __init__(self, max_len: int, dim: int):
        super(LearnablePositionalEncoding, self).__init__()
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_len, dim))
        nn.init.normal_(self.pos_embedding, mean=0.0, std=0.02)

    def forward(self, x):
        # x: [B, T, D]
        seq_len = x.size(1)
        return x + self.pos_embedding[:, :seq_len, :]

# ======================================================
# Sequence encoder for state using a lightweight Transformer
# ======================================================
class SequenceStateEncoder(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        encode_dim,
        seq_len,
        n_heads=4,
        n_layers=1,
        dropout=0.1,
        activation_function=torch.relu,
        pooling="mean"
    ):
        super(SequenceStateEncoder, self).__init__()
        self.seq_len = seq_len
        self.pooling = pooling
        self.activation_function = activation_function

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_encoding = LearnablePositionalEncoding(max_len=seq_len, dim=hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=True,
            activation='relu'
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.output_proj = nn.Linear(hidden_dim, encode_dim)

    def _pad_or_trim(self, x):
        # x: [B, T, F]
        if self.seq_len is None:
            return x
        t = x.size(1)
        if t == self.seq_len:
            return x
        if t > self.seq_len:
            return x[:, -self.seq_len:, :]
        # Pad at the beginning with first timestep (or zeros if empty)
        if t == 0:
            pad = torch.zeros(x.size(0), self.seq_len, x.size(2), device=x.device, dtype=x.dtype)
        else:
            pad_len = self.seq_len - t
            first = x[:, 0:1, :].repeat(1, pad_len, 1)
            pad = torch.cat([first, x], dim=1)
        return pad

    def forward(self, state):
        # state: [B, T, F] or [T, F] or [F]
        if state.dim() == 1:
            state = state.unsqueeze(0).unsqueeze(0)
        elif state.dim() == 2:
            state = state.unsqueeze(0)
        # Ensure [B, T, F]
        state = self._pad_or_trim(state)

        x = self.input_proj(state)
        x = self.pos_encoding(x)
        x = self.encoder(x)

        if self.pooling == "last":
            pooled = x[:, -1, :]
        else:
            pooled = x.mean(dim=1)

        return self.activation_function(self.output_proj(pooled))

# ======================================================
# Encoder network for action to embedding
# ======================================================
class ActionEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, encode_dim, activation_function=torch.relu):
        super(ActionEncoder, self).__init__()
        # Ensure input_dim is an integer, even if a tuple like (1,) was passed
        if isinstance(input_dim, (tuple, list)):
            input_dim = input_dim[0]
            
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, encode_dim)
        self.activation_function = activation_function

    def forward(self, action):
        # Ensure action has correct shape [Batch, Dim]
        if action.dim() == 1:
            action = action.unsqueeze(1)
            
        x = self.activation_function(self.fc1(action))
        x = self.activation_function(self.fc2(x))
        action_embedding = self.activation_function(self.fc3(x))
        return action_embedding


# ======================================================
# Predicts reward from state and action embeddings
# ======================================================
class ForwardModel(nn.Module):
    def __init__(self, encode_dim, output_dim, last_activation=None):
        super(ForwardModel, self).__init__()
        self.last_fc = nn.Linear(encode_dim * 2, output_dim) 
        self.last_activation = last_activation

    def forward(self, state_embedding, action_embedding):
        x = torch.cat([state_embedding, action_embedding], dim=-1)  
        reward = self.last_fc(x)
        if self.last_activation is not None:
            reward = self.last_activation(reward)
        return reward

# ======================================================
# Full Reward Model: R(s, a), including a state encoder, action encoder, and forward model
# ======================================================
class Reward(nn.Module):
    def __init__(
        self,
        state_dim,
        action_dim,
        hidden_dim,
        encode_dim,
        output_dim=1,
        activation_function=torch.relu,
        last_activation=None,
        use_sequence_encoder=False,
        seq_len=None,
        transformer_n_heads=4,
        transformer_n_layers=1,
        transformer_dropout=0.1,
        transformer_pooling="mean"
    ):
        super(Reward, self).__init__()
        
        # Handle tuple dimensions if passed
        if isinstance(state_dim, (tuple, list)):
            state_dim = state_dim[0]
        if isinstance(action_dim, (tuple, list)):
            action_dim = action_dim[0]

        if use_sequence_encoder:
            self.state_encoder = SequenceStateEncoder(
                input_dim=state_dim,
                hidden_dim=hidden_dim,
                encode_dim=encode_dim,
                seq_len=seq_len,
                n_heads=transformer_n_heads,
                n_layers=transformer_n_layers,
                dropout=transformer_dropout,
                activation_function=activation_function,
                pooling=transformer_pooling
            )
        else:
            self.state_encoder = StateEncoder(state_dim, hidden_dim, encode_dim, activation_function)

        self.action_encoder = ActionEncoder(action_dim, hidden_dim, encode_dim, activation_function)
        self.forward_model = ForwardModel(encode_dim, output_dim, last_activation)

    def forward(self, state, action):
        state_embedding = self.state_encoder(state)
        action_embedding = self.action_encoder(action)
        reward = self.forward_model(state_embedding, action_embedding)
        return reward


# ======================================================
# Sequence-aware critic for value estimation
# ======================================================
class SequenceCritic(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        encode_dim,
        seq_len,
        activation_function=torch.relu,
        n_heads=4,
        n_layers=1,
        dropout=0.1,
        pooling="mean"
    ):
        super(SequenceCritic, self).__init__()
        self.state_encoder = SequenceStateEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            encode_dim=encode_dim,
            seq_len=seq_len,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
            activation_function=activation_function,
            pooling=pooling
        )
        self.value_head = nn.Linear(encode_dim, 1)

    def forward(self, state):
        state_embedding = self.state_encoder(state)
        return self.value_head(state_embedding)
