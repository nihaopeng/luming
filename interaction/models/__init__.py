"""
Model integration layer for Digital Companion.

This package provides integration with various LLM providers including
DeepSeek, Minimax, Ollama, and others.
"""

from interaction.models.base import (
    BaseModelClient,
    Message,
    MessageRole,
    ModelConfig,
    ModelProvider,
    ModelResponse,
)
from interaction.models.deepseek_client import DeepSeekClient, DeepSeekConfig
from interaction.models.factory import ModelFactory, get_model_client
from interaction.models.minimax_client import MinimaxClient, MinimaxConfig
from interaction.models.ollama_client import OllamaClient, OllamaConfig

__version__ = "1.0.0"
__all__ = [
    # Base classes and types
    "BaseModelClient",
    "Message",
    "MessageRole",
    "ModelConfig",
    "ModelProvider",
    "ModelResponse",
    
    # Provider-specific clients
    "DeepSeekClient",
    "DeepSeekConfig",
    "MinimaxClient",
    "MinimaxConfig",
    "OllamaClient",
    "OllamaConfig",
    
    # Factory and utilities
    "ModelFactory",
    "get_model_client",
]