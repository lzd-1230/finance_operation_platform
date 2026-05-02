"""
Model Registry - Factory pattern for backbone architectures.

This module provides a registry for model architectures using the decorator pattern.
New architectures can be added by simply decorating the class with @ModelRegistry.register("name").
"""

from typing import Dict, Type, List, Optional, Any


class ModelRegistry:
    """
    Registry for backbone architectures using the decorator pattern.
    
    Usage:
        # Register a new architecture
        @ModelRegistry.register("my_architecture")
        class MyBackbone(BaseBackbone):
            ...
        
        # Get an architecture class
        backbone_cls = ModelRegistry.get("my_architecture")
        
        # Create instance from config
        backbone = ModelRegistry.create("my_architecture", config)
    """
    
    _registry: Dict[str, Type] = {}
    
    @classmethod
    def register(cls, name: str):
        """
        Decorator to register a backbone architecture.
        
        Args:
            name: Unique identifier for the architecture
            
        Returns:
            Decorator function
            
        Example:
            @ModelRegistry.register("lstm_base")
            class LSTMResNet(BaseBackbone):
                ...
        """
        def decorator(model_cls: Type) -> Type:
            if name in cls._registry:
                print(f"[ModelRegistry] Warning: Overwriting existing architecture '{name}'")
            cls._registry[name] = model_cls
            print(f"[ModelRegistry] Registered architecture: {name}")
            return model_cls
        return decorator
    
    @classmethod
    def get(cls, name: str) -> Optional[Type]:
        """
        Get a backbone class by name.
        
        Args:
            name: Architecture name
            
        Returns:
            Backbone class or None if not found
        """
        return cls._registry.get(name)
    
    @classmethod
    def create(cls, name: str, config: Dict[str, Any]) -> Any:
        """
        Create a backbone instance from config.
        
        Args:
            name: Architecture name
            config: Configuration dictionary
            
        Returns:
            Configured backbone instance
            
        Raises:
            ValueError: If architecture not found
        """
        backbone_cls = cls.get(name)
        if backbone_cls is None:
            available = cls.list()
            raise ValueError(
                f"Unknown architecture '{name}'. Available: {available}"
            )
        return backbone_cls.from_config(config)
    
    @classmethod
    def list(cls) -> List[str]:
        """
        List all registered architecture names.
        
        Returns:
            List of registered architecture names
        """
        return list(cls._registry.keys())
    
    @classmethod
    def is_registered(cls, name: str) -> bool:
        """
        Check if an architecture is registered.
        
        Args:
            name: Architecture name
            
        Returns:
            True if registered, False otherwise
        """
        return name in cls._registry


# Note: Architectures self-register when their modules are imported
# See: models/lstm_resnet.py, models/itransformer.py
