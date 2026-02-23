"""
Ollama model client for Digital Companion.
"""

import json
import logging
from typing import Any, Dict, List, Optional

import httpx

from interaction.models.base import (
    BaseModelClient,
    Message,
    MessageRole,
    ModelConfig,
    ModelProvider,
    ModelResponse,
)

logger = logging.getLogger(__name__)


class OllamaConfig(ModelConfig):
    """Ollama model configuration."""
    provider: ModelProvider = ModelProvider.OLLAMA
    api_base: str = "http://localhost:11434"
    model: str = "llama2"


class OllamaClient(BaseModelClient):
    """Ollama model client."""
    
    def __init__(self, config: OllamaConfig):
        """Initialize the Ollama client.
        
        Args:
            config: Ollama configuration
        """
        super().__init__(config)
        self.config = config
        
        # Set default API base if not provided
        if not self.config.api_base:
            self.config.api_base = "http://localhost:11434"
    
    async def chat_completion(
        self,
        messages: List[Message],
        **kwargs
    ) -> ModelResponse:
        """Generate a chat completion using Ollama API.
        
        Args:
            messages: List of messages in the conversation
            **kwargs: Additional parameters for the model
            
        Returns:
            ModelResponse containing the generated content
            
        Raises:
            httpx.HTTPError: If the API request fails
            ValueError: If the API response is invalid
        """
        # Merge configuration with kwargs
        temperature = kwargs.get("temperature", self.config.temperature)
        max_tokens = kwargs.get("max_tokens", self.config.max_tokens)
        
        # Convert messages to Ollama format
        ollama_messages = []
        for msg in messages:
            ollama_msg = {
                "role": msg.role.value,
                "content": msg.content,
            }
            ollama_messages.append(ollama_msg)
        
        # Prepare request payload
        payload = {
            "model": self.config.model,
            "messages": ollama_messages,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
            "stream": False,
        }
        
        # Add optional parameters to options
        options = payload["options"]
        if "top_p" in kwargs:
            options["top_p"] = kwargs["top_p"]
        
        if "top_k" in kwargs:
            options["top_k"] = kwargs["top_k"]
        
        if "repeat_penalty" in kwargs:
            options["repeat_penalty"] = kwargs["repeat_penalty"]
        
        # Prepare headers
        headers = {
            "Content-Type": "application/json",
        }
        
        # Make API request
        async with httpx.AsyncClient(timeout=self.config.timeout) as client:
            try:
                logger.debug(f"Sending request to Ollama API: {self.config.api_base}/api/chat")
                logger.debug(f"Request payload: {json.dumps(payload, indent=2)}")
                
                response = await client.post(
                    f"{self.config.api_base}/api/chat",
                    json=payload,
                    headers=headers,
                )
                
                response.raise_for_status()
                result = response.json()
                
                logger.debug(f"Ollama API response: {json.dumps(result, indent=2)}")
                
                # Extract response content
                message = result.get("message", {})
                content = message.get("content", "")
                
                if not content:
                    raise ValueError("No content in API response")
                
                # Extract usage information
                usage = {
                    "prompt_tokens": result.get("prompt_eval_count", 0),
                    "completion_tokens": result.get("eval_count", 0),
                    "total_tokens": result.get("prompt_eval_count", 0) + result.get("eval_count", 0),
                }
                
                # Extract finish reason (Ollama doesn't provide this)
                finish_reason = "stop"
                
                return ModelResponse(
                    content=content,
                    model=self.config.model,
                    provider=ModelProvider.OLLAMA,
                    usage=usage,
                    finish_reason=finish_reason,
                )
                
            except httpx.HTTPError as e:
                logger.error(f"Ollama API HTTP error: {e}")
                raise
            except json.JSONDecodeError as e:
                logger.error(f"Ollama API JSON decode error: {e}")
                raise ValueError(f"Invalid JSON response from Ollama API: {e}")
            except Exception as e:
                logger.error(f"Ollama API unexpected error: {e}")
                raise
    
    async def chat_completion_stream(
        self,
        messages: List[Message],
        **kwargs
    ):
        """Generate a streaming chat completion using Ollama API.
        
        Args:
            messages: List of messages in the conversation
            **kwargs: Additional parameters for the model
            
        Yields:
            Chunks of the generated response
            
        Raises:
            httpx.HTTPError: If the API request fails
            ValueError: If the API response is invalid
        """
        # Merge configuration with kwargs
        temperature = kwargs.get("temperature", self.config.temperature)
        max_tokens = kwargs.get("max_tokens", self.config.max_tokens)
        
        # Convert messages to Ollama format
        ollama_messages = []
        for msg in messages:
            ollama_msg = {
                "role": msg.role.value,
                "content": msg.content,
            }
            ollama_messages.append(ollama_msg)
        
        # Prepare request payload for streaming
        payload = {
            "model": self.config.model,
            "messages": ollama_messages,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
            "stream": True,
        }
        
        # Add optional parameters to options
        options = payload["options"]
        if "top_p" in kwargs:
            options["top_p"] = kwargs["top_p"]
        
        if "top_k" in kwargs:
            options["top_k"] = kwargs["top_k"]
        
        if "repeat_penalty" in kwargs:
            options["repeat_penalty"] = kwargs["repeat_penalty"]
        
        # Prepare headers
        headers = {
            "Content-Type": "application/json",
        }
        
        # Make streaming API request
        async with httpx.AsyncClient(timeout=self.config.timeout) as client:
            try:
                logger.debug(f"Sending streaming request to Ollama API: {self.config.api_base}/api/chat")
                
                async with client.stream(
                    "POST",
                    f"{self.config.api_base}/api/chat",
                    json=payload,
                    headers=headers,
                ) as response:
                    response.raise_for_status()
                    
                    async for line in response.aiter_lines():
                        line = line.strip()
                        
                        # Skip empty lines
                        if not line:
                            continue
                        
                        try:
                            chunk = json.loads(line)
                            
                            # Extract content from chunk
                            message = chunk.get("message", {})
                            content = message.get("content", "")
                            
                            if content:
                                yield content
                            
                            # Check if done
                            if chunk.get("done", False):
                                break
                                
                        except json.JSONDecodeError:
                            logger.warning(f"Failed to parse Ollama stream data: {line}")
                            continue
                
            except httpx.HTTPError as e:
                logger.error(f"Ollama API streaming HTTP error: {e}")
                raise
            except Exception as e:
                logger.error(f"Ollama API streaming unexpected error: {e}")
                raise
    
    async def list_models(self) -> List[Dict[str, Any]]:
        """List available models from Ollama.
        
        Returns:
            List of available models
            
        Raises:
            httpx.HTTPError: If the API request fails
        """
        async with httpx.AsyncClient(timeout=self.config.timeout) as client:
            try:
                response = await client.get(f"{self.config.api_base}/api/tags")
                response.raise_for_status()
                result = response.json()
                
                return result.get("models", [])
                
            except httpx.HTTPError as e:
                logger.error(f"Failed to list Ollama models: {e}")
                raise
    
    async def pull_model(self, model_name: str) -> bool:
        """Pull a model from Ollama.
        
        Args:
            model_name: Name of the model to pull
            
        Returns:
            True if successful, False otherwise
        """
        async with httpx.AsyncClient(timeout=300) as client:  # Longer timeout for model pulling
            try:
                payload = {"name": model_name}
                response = await client.post(
                    f"{self.config.api_base}/api/pull",
                    json=payload,
                )
                response.raise_for_status()
                return True
                
            except httpx.HTTPError as e:
                logger.error(f"Failed to pull Ollama model {model_name}: {e}")
                return False
    
    async def test_connection(self) -> bool:
        """Test connection to Ollama API.
        
        Returns:
            True if connection is successful, False otherwise
        """
        try:
            # Try to list models as a connection test
            models = await self.list_models()
            return len(models) > 0
            
        except Exception as e:
            logger.error(f"Ollama connection test failed: {e}")
            return False