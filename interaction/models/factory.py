"""
Model factory for creating model clients based on configuration.
"""

import logging
from typing import Dict, Optional, Union

from config.companion_config import CompanionConfigSchema as DigitalCompanionConfig, ModelConfig as CompanionModelConfig
from interaction.models.base import BaseModelClient, ModelConfig, ModelProvider
from interaction.models.deepseek_client import DeepSeekClient, DeepSeekConfig
from interaction.models.minimax_client import MinimaxClient, MinimaxConfig
from interaction.models.ollama_client import OllamaClient, OllamaConfig

logger = logging.getLogger(__name__)


class ModelFactory:
    """Factory for creating model clients."""
    
    @staticmethod
    def create_model_client(
        config: Union[ModelConfig, CompanionModelConfig],
    ) -> BaseModelClient:
        """Create a model client from configuration.
        
        Args:
            config: Model configuration
            
        Returns:
            Model client instance
            
        Raises:
            ValueError: If the provider is not supported
        """
        if isinstance(config, CompanionModelConfig):
            # Convert from companion config to model config
            model_config = ModelFactory._convert_from_companion_config(config)
        else:
            model_config = config
        
        # Create client based on provider
        provider = model_config.provider
        
        if provider == ModelProvider.DEEPSEEK:
            deepseek_config = DeepSeekConfig(**model_config.dict())
            return DeepSeekClient(deepseek_config)
        
        elif provider == ModelProvider.MINIMAX:
            minimax_config = MinimaxConfig(**model_config.dict())
            return MinimaxClient(minimax_config)
        
        elif provider == ModelProvider.OLLAMA:
            ollama_config = OllamaConfig(**model_config.dict())
            return OllamaClient(ollama_config)
        
        else:
            raise ValueError(f"Unsupported model provider: {provider}")
    
    @staticmethod
    def _convert_from_companion_config(
        config: CompanionModelConfig,
    ) -> ModelConfig:
        """Convert from companion config to model config.
        
        Args:
            config: Companion model configuration
            
        Returns:
            Model configuration
        """
        # Extract provider-specific configuration
        provider_config = {}
        
        # Use default_provider from companion config
        provider = config.default_provider
        
        if provider == ModelProvider.DEEPSEEK:
            if config.deepseek:
                provider_config = config.deepseek.dict()
        elif provider == ModelProvider.MINIMAX:
            if config.minimax:
                provider_config = config.minimax.dict()
        elif provider == ModelProvider.OLLAMA:
            if config.ollama:
                provider_config = config.ollama.dict()
                # Ollama uses base_url instead of api_base
                if "base_url" in provider_config:
                    provider_config["api_base"] = provider_config.pop("base_url")
        
        # Create model config - get all values from provider config
        model_config = ModelConfig(
            provider=provider,  # Use the provider variable we set above
            model=provider_config.get("model", "deepseek-chat"),  # Get model from provider config
            api_key=provider_config.get("api_key"),
            api_base=provider_config.get("api_base"),
            temperature=provider_config.get("temperature", 0.7),
            max_tokens=provider_config.get("max_tokens", 2000),
            timeout=provider_config.get("timeout", 30),
            stream=provider_config.get("stream", False),
        )
        
        return model_config
    
    @staticmethod
    def create_from_companion_config(
        companion_config: DigitalCompanionConfig,
    ) -> BaseModelClient:
        """Create a model client from digital companion configuration.
        
        Args:
            companion_config: Digital companion configuration
            
        Returns:
            Model client instance
        """
        model_config = companion_config.model
        return ModelFactory.create_model_client(model_config)
    
    @staticmethod
    async def test_all_connections(
        companion_config: DigitalCompanionConfig,
    ) -> Dict[str, bool]:
        """Test connections to all configured model providers.
        
        Args:
            companion_config: Digital companion configuration
            
        Returns:
            Dictionary mapping provider names to connection status
        """
        results = {}
        
        # Test DeepSeek if configured
        if companion_config.model.provider == ModelProvider.DEEPSEEK:
            try:
                client = ModelFactory.create_from_companion_config(companion_config)
                results["deepseek"] = await client.test_connection()
            except Exception as e:
                logger.error(f"DeepSeek connection test failed: {e}")
                results["deepseek"] = False
        
        # Test Minimax if configured
        if companion_config.model.minimax and companion_config.model.minimax.api_key:
            try:
                # Create a Minimax-specific config
                minimax_config = MinimaxConfig(
                    provider=ModelProvider.MINIMAX,
                    model=companion_config.model.default_model,
                    api_key=companion_config.model.minimax.api_key,
                    api_base=companion_config.model.minimax.api_base,
                    temperature=companion_config.model.temperature,
                    max_tokens=companion_config.model.max_tokens,
                    timeout=companion_config.model.timeout,
                    stream=companion_config.model.stream,
                )
                client = MinimaxClient(minimax_config)
                results["minimax"] = await client.test_connection()
            except Exception as e:
                logger.error(f"Minimax connection test failed: {e}")
                results["minimax"] = False
        
        # Test Ollama if configured
        if companion_config.model.ollama:
            try:
                # Create an Ollama-specific config
                ollama_config = OllamaConfig(
                    provider=ModelProvider.OLLAMA,
                    model=companion_config.model.default_model,
                    api_base=companion_config.model.ollama.api_base,
                    temperature=companion_config.model.temperature,
                    max_tokens=companion_config.model.max_tokens,
                    timeout=companion_config.model.timeout,
                    stream=companion_config.model.stream,
                )
                client = OllamaClient(ollama_config)
                results["ollama"] = await client.test_connection()
            except Exception as e:
                logger.error(f"Ollama connection test failed: {e}")
                results["ollama"] = False
        
        return results


def get_model_client(
    config: Optional[Union[ModelConfig, CompanionModelConfig, DigitalCompanionConfig]] = None,
) -> BaseModelClient:
    """Get a model client.
    
    Args:
        config: Model configuration. If None, loads from default config.
        
    Returns:
        Model client instance
    """
    if config is None:
        # Load default configuration
        from config.config_manager import ConfigManager
        config_manager = ConfigManager()
        companion_config = config_manager.load_config()
        config = companion_config.model
    
    return ModelFactory.create_model_client(config)