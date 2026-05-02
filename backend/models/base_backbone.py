"""
Base Backbone Module - Abstract interface for all model architectures.

This module defines the common interface that all backbone architectures must implement.
Using ABC (Abstract Base Class) ensures consistent API across different architectures.
"""

from abc import ABC, abstractmethod
import torch
import torch.nn as nn
from typing import Dict, Any


class BaseBackbone(nn.Module, ABC):
    """
    Abstract base class for all backbone architectures.
    
    All backbone implementations must inherit from this class and implement:
    - forward(): Extract features from input state
    - from_config(): Factory method to create backbone from config dict
    - get_output_dim(): Return output feature dimension
    - get_config(): Return config dict for serialization
    """
    
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from input state.
        
        Args:
            x: Input tensor of shape (B, T, N) where:
               B = batch size
               T = sequence length
               N = input features (variates)
               
        Returns:
            Feature tensor of shape (B, output_dim)
        """
        pass
    
    @classmethod
    @abstractmethod
    def from_config(cls, config: Dict[str, Any]) -> 'BaseBackbone':
        """
        Factory method to create backbone from config dict.
        
        Args:
            config: Configuration dictionary containing:
                - input_dim: Number of input features
                - output_dim: Output dimension for actor-critic heads
                - Architecture-specific parameters
                
        Returns:
            Configured backbone instance
        """
        pass
    
    @abstractmethod
    def get_output_dim(self) -> int:
        """
        Get the output feature dimension.
        
        Returns:
            Output dimension (typically hidden_dim)
        """
        pass
    
    @abstractmethod
    def get_config(self) -> Dict[str, Any]:
        """
        Get backbone configuration for serialization.
        
        Returns:
            Dictionary with all configuration parameters
        """
        pass
