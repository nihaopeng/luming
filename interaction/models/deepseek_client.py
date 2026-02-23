"""
DeepSeek model client for Digital Companion.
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


class DeepSeekConfig(ModelConfig):
    """DeepSeek model configuration."""
    provider: ModelProvider = ModelProvider.DEEPSEEK
    api_base: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"


class DeepSeekClient(BaseModelClient):
    """DeepSeek model client."""
    
    def __init__(self, config: DeepSeekConfig):
        """Initialize the DeepSeek client.
        
        Args:
            config: DeepSeek configuration
        """
        super().__init__(config)
        self.config = config
        
        # Set default API base if not provided
        if not self.config.api_base:
            self.config.api_base = "https://api.deepseek.com"
        
        # Validate API key
        if not self.config.api_key:
            logger.warning("DeepSeek API key not provided. Some features may not work.")
    
    async def chat_completion(
        self,
        messages: List[Message],
        **kwargs
    ) -> ModelResponse:
        """Generate a chat completion using DeepSeek API.
        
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
        stream = kwargs.get("stream", self.config.stream)
        
        # Prepare request payload
        payload = {
            "model": self.config.model,
            "messages": [msg.to_dict() for msg in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        
        # Add optional parameters
        if "top_p" in kwargs:
            payload["top_p"] = kwargs["top_p"]
        
        if "frequency_penalty" in kwargs:
            payload["frequency_penalty"] = kwargs["frequency_penalty"]
        
        if "presence_penalty" in kwargs:
            payload["presence_penalty"] = kwargs["presence_penalty"]
        
        # Prepare headers
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        
        # Make API request
        async with httpx.AsyncClient(timeout=self.config.timeout) as client:
            try:
                logger.debug(f"Sending request to DeepSeek API: {self.config.api_base}/chat/completions")
                # Convert payload to JSON-serializable format for logging
                try:
                    log_payload = json.dumps(payload, indent=2, default=str)
                    logger.debug(f"Request payload: {log_payload}")
                except Exception as e:
                    logger.debug(f"Request payload (could not serialize): {payload}")
                
                response = await client.post(
                    f"{self.config.api_base}/chat/completions",
                    json=payload,
                    headers=headers,
                )
                
                response.raise_for_status()
                result = response.json()
                
                logger.debug(f"DeepSeek API response: {json.dumps(result, indent=2)}")
                
                # Extract response content
                if "choices" not in result or not result["choices"]:
                    raise ValueError("No choices in API response")
                
                choice = result["choices"][0]
                message = choice.get("message", {})
                
                content = message.get("content", "")
                if not content and "delta" in message:
                    content = message["delta"].get("content", "")
                
                # Extract usage information
                usage = result.get("usage", {})
                
                # Extract finish reason
                finish_reason = choice.get("finish_reason")
                
                # Extract tool calls if present
                tool_calls = message.get("tool_calls")
                
                return ModelResponse(
                    content=content,
                    model=self.config.model,
                    provider=ModelProvider.DEEPSEEK,
                    usage=usage,
                    finish_reason=finish_reason,
                    tool_calls=tool_calls,
                )
                
            except httpx.HTTPError as e:
                logger.error(f"DeepSeek API HTTP error: {e}")
                raise
            except json.JSONDecodeError as e:
                logger.error(f"DeepSeek API JSON decode error: {e}")
                raise ValueError(f"Invalid JSON response from DeepSeek API: {e}")
            except Exception as e:
                logger.error(f"DeepSeek API unexpected error: {e}")
                raise
    
    async def chat_completion_stream(
        self,
        messages: List[Message],
        **kwargs
    ):
        """Generate a streaming chat completion using DeepSeek API.
        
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
        
        # Prepare request payload for streaming
        payload = {
            "model": self.config.model,
            "messages": [msg.to_dict() for msg in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        
        # Add optional parameters
        if "top_p" in kwargs:
            payload["top_p"] = kwargs["top_p"]
        
        if "frequency_penalty" in kwargs:
            payload["frequency_penalty"] = kwargs["frequency_penalty"]
        
        if "presence_penalty" in kwargs:
            payload["presence_penalty"] = kwargs["presence_penalty"]
        
        # Prepare headers
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        
        # Make streaming API request
        async with httpx.AsyncClient(timeout=self.config.timeout) as client:
            try:
                logger.debug(f"Sending streaming request to DeepSeek API: {self.config.api_base}/chat/completions")
                
                async with client.stream(
                    "POST",
                    f"{self.config.api_base}/chat/completions",
                    json=payload,
                    headers=headers,
                ) as response:
                    response.raise_for_status()
                    
                    async for line in response.aiter_lines():
                        line = line.strip()
                        
                        # Skip empty lines and SSE comments
                        if not line or line.startswith(":"):
                            continue
                        
                        # Parse SSE data
                        if line.startswith("data: "):
                            data = line[6:]  # Remove "data: " prefix
                            
                            # Check for [DONE] marker
                            if data == "[DONE]":
                                break
                            
                            try:
                                chunk = json.loads(data)
                                
                                # Extract content from chunk
                                if "choices" in chunk and chunk["choices"]:
                                    choice = chunk["choices"][0]
                                    delta = choice.get("delta", {})
                                    
                                    content = delta.get("content", "")
                                    if content:
                                        yield content
                                    
                                    # Check for finish reason
                                    if choice.get("finish_reason"):
                                        break
                                        
                            except json.JSONDecodeError:
                                logger.warning(f"Failed to parse SSE data: {data}")
                                continue
                
            except httpx.HTTPError as e:
                logger.error(f"DeepSeek API streaming HTTP error: {e}")
                raise
            except Exception as e:
                logger.error(f"DeepSeek API streaming unexpected error: {e}")
                raise
    
    async def test_connection(self) -> bool:
        """Test connection to DeepSeek API.
        
        Returns:
            True if connection is successful, False otherwise
        """
        if not self.config.api_key:
            logger.warning("Cannot test connection without API key")
            return False
        
        try:
            # Send a simple test request
            messages = [
                Message(role=MessageRole.SYSTEM, content="You are a helpful assistant."),
                Message(role=MessageRole.USER, content="Hello, please respond with 'OK'."),
            ]
            
            response = await self.chat_completion(
                messages,
                max_tokens=10,
                temperature=0.1,
            )
            
            return "OK" in response.content.upper()
            
        except Exception as e:
            logger.error(f"DeepSeek connection test failed: {e}")
            return False