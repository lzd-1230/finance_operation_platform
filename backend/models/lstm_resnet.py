"""
LSTM-ResNet neural network architectures.
Provides residual LSTM and fully connected blocks for sequential data processing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any

from models.base_backbone import BaseBackbone


class ResidualBlock(nn.Module):
    """Residual fully connected block."""
    
    def __init__(self, in_dim: int, out_dim: int):
        """
        Initialize residual block.
        
        Args:
            in_dim: Input dimension
            out_dim: Output dimension
        """
        super(ResidualBlock, self).__init__()
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(out_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connection."""
        residual = x
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out += residual  # Residual connection
        return self.relu(out)


class ResidualLSTM(nn.Module):
    """Stacked residual LSTM layers."""
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 3,
        dropout: float = 0.2
    ):
        """
        Initialize residual LSTM.
        
        Args:
            input_size: Input feature dimension
            hidden_size: Hidden state dimension
            num_layers: Number of residual LSTM layers
            dropout: Dropout rate
        """
        super(ResidualLSTM, self).__init__()
        self.lstm_layers = nn.ModuleList([
            nn.LSTM(
                input_size if i == 0 else hidden_size,
                hidden_size,
                batch_first=True,
                num_layers=2,
                dropout=dropout
            )
            for i in range(num_layers)
        ])
        
        # Projection layer for first LSTM if input_size != hidden_size
        self.input_proj = None
        if input_size != hidden_size:
            self.input_proj = nn.Linear(input_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with residual connections.
        
        Args:
            x: Input tensor of shape (batch, seq_len, input_size)
            
        Returns:
            Output tensor of shape (batch, seq_len, hidden_size)
        """
        for i, lstm in enumerate(self.lstm_layers):
            out, _ = lstm(x)
            
            # Add residual connection
            if i == 0 and self.input_proj is not None:
                x = out + self.input_proj(x)
            else:
                x = out + x
        
        return x


class LSTMResNet(BaseBackbone):
    """
    Combined LSTM-ResNet architecture.
    Uses LSTM layers for sequential processing followed by residual FC blocks.
    
    Implements BaseBackbone interface for use with ModelRegistry.
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 256,
        num_residual_lstm: int = 3,
        num_residual_fc: int = 3,
        dropout: float = 0.2
    ):
        """
        Initialize LSTMResNet.
        
        Args:
            input_dim: Input feature dimension
            output_dim: Output dimension
            hidden_dim: Hidden layer dimension
            num_residual_lstm: Number of residual LSTM blocks
            num_residual_fc: Number of residual FC blocks
            dropout: Dropout rate
        """
        super(LSTMResNet, self).__init__()
        
        # Store config for serialization
        self._config = {
            'input_dim': input_dim,
            'output_dim': output_dim,
            'hidden_dim': hidden_dim,
            'num_residual_lstm': num_residual_lstm,
            'num_residual_fc': num_residual_fc,
            'dropout': dropout
        }
        
        # Initial LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True
        )
        
        # Residual LSTM layers
        self.residual_lstm = ResidualLSTM(
            hidden_dim,
            hidden_dim,
            num_layers=num_residual_lstm,
            dropout=dropout
        )
        
        self.hidden_dim = hidden_dim
        self._output_dim = output_dim
        
        # Residual FC blocks
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, hidden_dim)
            for _ in range(num_residual_fc)
        ])
        
        # Output layer
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        x: torch.Tensor,
        h0: torch.Tensor = None,
        c0: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, seq_len, input_dim)
            h0: Initial hidden state (optional)
            c0: Initial cell state (optional)
            
        Returns:
            Output tensor of shape (batch, output_dim)
        """
        batch_size = x.size(0)
        
        # Initialize hidden states if not provided
        if h0 is None or c0 is None:
            h0 = torch.zeros(1, batch_size, self.hidden_dim).to(x.device)
            c0 = torch.zeros(1, batch_size, self.hidden_dim).to(x.device)
        
        # LSTM processing
        x, (hn, cn) = self.lstm(x, (h0, c0))
        lstm_out = self.residual_lstm(x)
        
        # Take the last time step
        out = lstm_out[:, -1, :]
        
        # Residual FC blocks
        for block in self.residual_blocks:
            out = block(out)
        
        # Output projection
        out = self.fc(out)
        
        return out
    
    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> 'LSTMResNet':
        """
        Factory method to create LSTMResNet from config dict.
        
        Args:
            config: Configuration dictionary containing:
                - input_dim: Number of input features
                - output_dim: Output dimension for actor-critic heads
                - hidden_dim: Hidden layer dimension
                - residual_num_lstm / num_residual_lstm: Number of LSTM layers
                - residual_num_fc / num_residual_fc: Number of FC blocks
                - dropout / dropout_lstm: Dropout rate
                
        Returns:
            Configured LSTMResNet instance
        """
        return cls(
            input_dim=config.get('input_dim', 6),
            output_dim=config.get('output_dim', 256),
            hidden_dim=config.get('hidden_dim', 256),
            num_residual_lstm=config.get('num_residual_lstm', config.get('residual_num_lstm', 3)),
            num_residual_fc=config.get('num_residual_fc', config.get('residual_num_fc', 3)),
            dropout=config.get('dropout', config.get('dropout_lstm', 0.2))
        )
    
    def get_output_dim(self) -> int:
        """Return the output feature dimension."""
        return self._output_dim
    
    def get_config(self) -> Dict[str, Any]:
        """Get backbone configuration for serialization."""
        return self._config.copy()


# Register with ModelRegistry (import here to avoid circular import)
try:
    from backend.models.model_registry import ModelRegistry
    ModelRegistry.register("lstm_base")(LSTMResNet)
except ImportError:
    pass  # Registry not available, skip registration


def create_lstm_resnet(config) -> LSTMResNet:
    """
    Factory function to create LSTMResNet from config.
    
    Args:
        config: ModelConfig object with architecture parameters
        
    Returns:
        Configured LSTMResNet instance
    """
    return LSTMResNet(
        input_dim=config.input_dim if hasattr(config, 'input_dim') else 6,
        output_dim=config.output_dim if hasattr(config, 'output_dim') else 21,
        hidden_dim=config.hidden_dim,
        num_residual_lstm=config.residual_num_lstm,
        num_residual_fc=config.residual_num_fc,
        dropout=config.dropout_lstm
    )


if __name__ == "__main__":
    # Test the model
    batch_size = 4
    seq_length = 10
    input_dim = 6
    output_dim = 21
    
    model = LSTMResNet(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dim=256,
        num_residual_lstm=3,
        num_residual_fc=3
    )
    
    # Test forward pass
    x = torch.randn(batch_size, seq_length, input_dim)
    out = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test from_config
    config = {'input_dim': 6, 'output_dim': 21, 'hidden_dim': 256}
    model2 = LSTMResNet.from_config(config)
    print(f"from_config works: {model2 is not None}")
