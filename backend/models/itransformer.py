"""
iTransformer Backbone for Time Series Feature Extraction.

Ported from: https://github.com/thuml/iTransformer
Paper: "iTransformer: Inverted Transformers Are Effective for Time Series Forecasting" (ICLR 2024)

Key innovation: Inverts the conventional Transformer structure.
- Each variate (time series) is treated as a token
- Attention captures multivariate correlations
- FFN learns series representations
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
from typing import Dict, Any

from models.base_backbone import BaseBackbone


class FullAttention(nn.Module):
    """Standard scaled dot-product attention."""
    
    def __init__(self, mask_flag=False, attention_dropout=0.1, output_attention=False):
        super(FullAttention, self).__init__()
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask=None):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = 1. / sqrt(E)

        scores = torch.einsum("blhe,bshe->bhls", queries, keys)

        if self.mask_flag and attn_mask is not None:
            scores.masked_fill_(attn_mask, -float('inf'))

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)

        if self.output_attention:
            return V.contiguous(), A
        else:
            return V.contiguous(), None


class AttentionLayer(nn.Module):
    """Multi-head attention layer with projections."""
    
    def __init__(self, d_model, n_heads, d_keys=None, d_values=None, attention_dropout=0.1):
        super(AttentionLayer, self).__init__()

        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_attention = FullAttention(
            mask_flag=False, 
            attention_dropout=attention_dropout,
            output_attention=False
        )
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask=None):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)

        out, attn = self.inner_attention(queries, keys, values, attn_mask)
        out = out.view(B, L, -1)

        return self.out_projection(out), attn


class EncoderLayer(nn.Module):
    """Single encoder layer with attention and FFN."""
    
    def __init__(self, d_model, n_heads, d_ff=None, dropout=0.1, activation="relu"):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        
        self.attention = AttentionLayer(d_model, n_heads, attention_dropout=dropout)
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None):
        # Self-attention
        new_x, attn = self.attention(x, x, x, attn_mask=attn_mask)
        x = x + self.dropout(new_x)
        y = x = self.norm1(x)
        
        # FFN (using Conv1d for efficiency)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        
        return self.norm2(x + y), attn


class Encoder(nn.Module):
    """Stack of encoder layers."""
    
    def __init__(self, layers, norm_layer=None):
        super(Encoder, self).__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer

    def forward(self, x, attn_mask=None):
        attns = []
        for layer in self.layers:
            x, attn = layer(x, attn_mask=attn_mask)
            attns.append(attn)

        if self.norm is not None:
            x = self.norm(x)

        return x, attns


class DataEmbeddingInverted(nn.Module):
    """
    Inverted embedding: embeds each variate's time series into a token.
    Input: (B, T, N) -> Output: (B, N, D)
    where B=batch, T=seq_len, N=variates, D=d_model
    """
    
    def __init__(self, seq_len, d_model, dropout=0.1):
        super(DataEmbeddingInverted, self).__init__()
        self.value_embedding = nn.Linear(seq_len, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        # x: (B, T, N) -> permute to (B, N, T) -> embed to (B, N, D)
        x = x.permute(0, 2, 1)
        x = self.value_embedding(x)
        return self.dropout(x)


class iTransformerBackbone(BaseBackbone):
    """
    iTransformer backbone for RL feature extraction.
    
    Takes time series input and outputs a fixed-size feature vector.
    Unlike the original iTransformer which predicts future series,
    this version outputs features for actor-critic heads.
    
    Implements BaseBackbone interface for use with ModelRegistry.
    
    Input: (B, T, N) where T=seq_len, N=input_dim (features)
    Output: (B, hidden_dim)
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        seq_len: int = 10,
        d_model: int = 256,
        n_heads: int = 8,
        e_layers: int = 3,
        d_ff: int = 512,
        dropout: float = 0.2,
        activation: str = "gelu",
        use_norm: bool = True
    ):
        """
        Args:
            input_dim: Number of input features (variates)
            output_dim: Output dimension for actor-critic heads
            seq_len: Sequence length (lookback window)
            d_model: Model dimension (token embedding size)
            n_heads: Number of attention heads
            e_layers: Number of encoder layers
            d_ff: Feed-forward dimension
            dropout: Dropout rate
            activation: Activation function ("relu" or "gelu")
            use_norm: Whether to use instance normalization
        """
        super(iTransformerBackbone, self).__init__()
        
        self.seq_len = seq_len
        self.input_dim = input_dim
        self.use_norm = use_norm
        
        # Embedding: (B, T, N) -> (B, N, D)
        self.enc_embedding = DataEmbeddingInverted(seq_len, d_model, dropout)
        
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    activation=activation
                ) for _ in range(e_layers)
            ],
            norm_layer=nn.LayerNorm(d_model)
        )
        
        # Aggregate variate tokens to a single vector
        # Option 1: Mean pooling over variates then project
        self.aggregator = nn.Sequential(
            nn.Linear(d_model, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU()
        )
        
        # Store config for serialization
        self._output_dim = output_dim
        self._config = {
            'input_dim': input_dim,
            'output_dim': output_dim,
            'seq_len': seq_len,
            'd_model': d_model,
            'n_heads': n_heads,
            'e_layers': e_layers,
            'd_ff': d_ff,
            'dropout': dropout,
            'activation': activation,
            'use_norm': use_norm
        }
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, T, N) or (B, T, N) 
               where B=batch, T=seq_len, N=input_dim
               
        Returns:
            Feature tensor of shape (B, output_dim)
        """
        # Instance normalization (from Non-stationary Transformer)
        if self.use_norm:
            means = x.mean(1, keepdim=True).detach()
            x = x - means
            stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x = x / stdev
        
        # Embedding: (B, T, N) -> (B, N, D)
        enc_out = self.enc_embedding(x)
        
        # Encoder: (B, N, D) -> (B, N, D)
        enc_out, _ = self.encoder(enc_out)
        
        # Aggregate: mean over variates then project
        # (B, N, D) -> (B, D) -> (B, output_dim)
        pooled = enc_out.mean(dim=1)  # Mean over variate tokens
        output = self.aggregator(pooled)
        
        return output
    
    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> 'iTransformerBackbone':
        """
        Factory method to create iTransformerBackbone from config dict.
        
        Args:
            config: Configuration dictionary containing:
                - input_dim: Number of input features
                - output_dim: Output dimension for actor-critic heads
                - seq_len: Sequence length
                - hidden_dim / d_model: Model dimension
                - n_heads: Number of attention heads
                - e_layers: Number of encoder layers
                - d_ff: Feed-forward dimension
                - dropout: Dropout rate
                
        Returns:
            Configured iTransformerBackbone instance
        """
        return cls(
            input_dim=config.get('input_dim', 6),
            output_dim=config.get('output_dim', config.get('hidden_dim', 256)),
            seq_len=config.get('seq_len', 10),
            d_model=config.get('d_model', config.get('hidden_dim', 256)),
            n_heads=config.get('n_heads', 8),
            e_layers=config.get('e_layers', 3),
            d_ff=config.get('d_ff', 512),
            dropout=config.get('dropout', 0.2)
        )
    
    def get_output_dim(self) -> int:
        """Return the output feature dimension."""
        return self._output_dim
    
    def get_config(self) -> Dict[str, Any]:
        """Get backbone configuration for serialization."""
        return self._config.copy()


# Register with ModelRegistry
try:
    from models.model_registry import ModelRegistry
    ModelRegistry.register("itransformer")(iTransformerBackbone)
except ImportError:
    pass  # Registry not available


if __name__ == "__main__":
    # Test the backbone
    batch_size = 4
    seq_len = 10
    input_dim = 6  # Number of features
    output_dim = 256
    
    model = iTransformerBackbone(
        input_dim=input_dim,
        output_dim=output_dim,
        seq_len=seq_len,
        d_model=128,
        n_heads=4,
        e_layers=2,
        d_ff=256,
        dropout=0.1
    )
    
    x = torch.randn(batch_size, seq_len, input_dim)
    out = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
