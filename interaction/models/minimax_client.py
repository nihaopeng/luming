"""
Minimax model client for Digital Companion.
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


class MinimaxConfig(ModelConfig):
    """Minimax model configuration."""
    provider: ModelProvider = ModelProvider.MINIMAX
    api_base: str = "https://api.minimax.chat/v1"
    model: str = "abab5.5-chat"


class MinimaxClient(BaseModelClient):
    """Minimax model client."""
    
    def __init__(self, config: MinimaxConfig):
        """Initialize the Minimax client.
        
        Args:
            config: Minimax configuration
        """
        super().__init__(config)
        self.config = config
        
        # Set default API base if not provided
        if not self.config.api_base:
            self.config.api_base = "https://api.minimax.chat/v1"
        
        # Validate API key
        if not self.config.api_key:
            logger.warning("Minimax API key not provided. Some features may not work.")
    
    async def chat_completion(
        self,
        messages: List[Message],
        **kwargs
    ) -> ModelResponse:
        """Generate a chat completion using Minimax API.
        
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
        
        # Convert messages to Minimax format
        minimax_messages = []
        for msg in messages:
            minimax_msg = {
                "sender_type": msg.role.value.upper(),
                "text": msg.content,
            }
            
            # Minimax uses different role names
            if msg.role == MessageRole.SYSTEM:
                minimax_msg["sender_type"] = "BOT"
            elif msg.role == MessageRole.USER:
                minimax_msg["sender_type"] = "USER"
            elif msg.role == MessageRole.ASSISTANT:
                minimax_msg["sender_type"] = "BOT"
            
            minimax_messages.append(minimax_msg)
        
        # Prepare request payload
        payload = {
            "model": self.config.model,
            "messages": minimax_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
            "bot_setting": [
                {
                    "bot_name": "Digital Companion",
                    "content": "You are a helpful digital companion assistant.",
                }
            ],
            "reply_constraints": {
                "sender_type": "BOT",
                "sender_name": "Digital Companion",
            },
        }
        
        # Add optional parameters
        if "top_p" in kwargs:
            payload["top_p"] = kwargs["top_p"]
        
        # Prepare headers
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }
        
        # Make API request
        async with httpx.AsyncClient(timeout=self.config.timeout) as client:
            try:
                logger.debug(f"Sending request to Minimax API: {self.config.api_base}/chat/completion")
                logger.debug(f"Request payload: {json.dumps(payload, indent=2)}")
                
                response = await client.post(
                    f"{self.config.api_base}/chat/completion",
                    json=payload,
                    headers=headers,
                )
                
                response.raise_for_status()
                result = response.json()
                
                logger.debug(f"Minimax API response: {json.dumps(result, indent=2)}")
                
                # Extract response content
                if "choices" not in result or not result["choices"]:
                    raise ValueError("No choices in API response")
                
                choice = result["choices"][0]
                message = choice.get("message", {})
                
                content = message.get("text", "")
                if not content:
                    raise ValueError("No content in API response")
                
                # Extract usage information
                usage = result.get("usage", {})
                
                # Extract finish reason
                finish_reason = choice.get("finish_reason")
                
                return ModelResponse(
                    content=content,
                    model=self.config.model,
                    provider=ModelProvider.MINIMAX,
                    usage=usage,
                    finish_reason=finish_reason,
                )
                
            except httpx.HTTPError as e:
                logger.error(f"Minimax API HTTP error: {e}")
                raise
            except json.JSONDecodeError as e:
                logger.error(f"Minimax API JSON decode error: {e}")
                raise ValueError(f"Invalid JSON response from Minimax API: {e}")
            except Exception as e:
                logger.error(f"Minimax API unexpected error: {e}")
                raise
    
    async def chat_completion_stream(
        self,
        messages: List[Message],
        **kwargs
    ):
        """Generate a streaming chat completion using Minimax API.
        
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
        
        # Convert messages to Minimax format
        minimax_messages = []
        for msg in messages:
            minimax_msg = {
                "sender_type": msg.role.value.upper(),
                "text": msg.content,
            }
            
            # Minimax uses different role names
            if msg.role == MessageRole.SYSTEM:
                minimax_msg["sender_type"] = "BOT"
            elif msg.role == MessageRole.USER:
                minimax_msg["sender_type"] = "USER"
            elif msg.role == MessageRole.ASSISTANT:
                minimax_msg["sender_type"] = "BOT"
            
            minimax_messages.append(minimax_msg)
        
        # Prepare request payload for streaming
        payload = {
            "model": self.config.model,
            "messages": minimax_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "bot_setting": [
                {
                    "bot_name": "Digital Companion",
                    "content": "You are a helpful digital companion assistant.",
                }
            ],
            "reply_constraints": {
                "sender_type": "BOT",
                "sender_name": "Digital Companion",
            },
        }
        
        # Add optional parameters
        if "top_p" in kwargs:
            payload["top_p"] = kwargs["top_p"]
        
        # Prepare headers
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }
        
        # Make streaming API request
        async with httpx.AsyncClient(timeout=self.config.timeout) as client:
            try:
                logger.debug(f"Sending streaming request to Minimax API: {self.config.api_base}/chat/completion")
                
                async with client.stream(
                    "POST",
                    f"{self.config.api_base}/chat/completion",
                    json=payload,
                    headers=headers,
                ) as response:
                    response.raise_for_status()
                    
                    buffer = ""
                    async for chunk in response.aiter_bytes():
                        buffer += chunk.decode("utf-8")
                        
                        # Process complete lines
                        while "\n" in buffer:
                            line, buffer = buffer.split("\n", 1)
                            line = line.strip()
                            
                            # Skip empty lines
                            if not line:
                                continue
                            
                            # Parse SSE data
                            if line.startswith("data: "):
                                data = line[6:]  # Remove "data: " prefix
                                
                                # Check for [DONE] marker
                                if data == "[DONE]":
                                    break
                                
                                try:
                                    chunk_data = json.loads(data)
                                    
                                    # Extract content from chunk
                                    if "choices" in chunk_data and chunk_data["choices"]:
                                        choice = chunk_data["choices"][0]
                                        delta = choice.get("delta", {})
                                        
                                        content = delta.get("text", "")
                                        if content:
                                            yield content
                                        
                                        # Check for finish reason
                                        if choice.get("finish_reason"):
                                            break
                                            
                                except json.JSONDecodeError:
                                    logger.warning(f"Failed to parse SSE data: {data}")
                                    continue
                
            except httpx.HTTPError as e:
                logger.error(f"Minimax API streaming HTTP error: {e}")
                raise
            except Exception as e:
                logger.error(f"Minimax API streaming unexpected error: {e}")
                raise
    
    async def test_connection(self) -> bool:
        """Test connection to Minimax API.
        
        Returns:
            True if connection is successful, False otherwise
        """
        if not self.config.api_key:
            logger.warning("Cannot test connection without API key")
            return False
        
        try:
            # Send a simple test request
            messages = [
                Message(role=MessageRole.USER, content="Hello, please respond with 'OK'."),
            ]
            
            response = await self.chat_completion(
                messages,
                max_tokens=10,
                temperature=0.1,
            )
            
            return "OK" in response.content.upper()
            
        except Exception as e:
            logger.error(f"Minimax connection test failed: {e}")
            return False