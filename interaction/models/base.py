"""
Base model abstractions and types for Digital Companion model integration.
"""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field


class ModelProvider(str, Enum):
    """Model provider enumeration."""
    DEEPSEEK = "deepseek"
    MINIMAX = "minimax"
    OLLAMA = "ollama"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


class MessageRole(str, Enum):
    """Message role enumeration."""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class Message:
    """A message in a conversation."""
    
    def __init__(
        self,
        role: MessageRole,
        content: str,
        name: Optional[str] = None,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        tool_call_id: Optional[str] = None,
    ):
        """Initialize a message.
        
        Args:
            role: Role of the message sender
            content: Content of the message
            name: Optional name of the sender
            tool_calls: Optional tool calls
            tool_call_id: Optional tool call ID
        """
        self.role = role
        self.content = content
        self.name = name
        self.tool_calls = tool_calls
        self.tool_call_id = tool_call_id
    
    def __repr__(self) -> str:
        """String representation of the message."""
        return f"Message(role={self.role}, content={self.content!r}, name={self.name!r})"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert message to dictionary."""
        result = {
            "role": self.role.value,
            "content": self.content,
        }
        
        if self.name:
            result["name"] = self.name
        
        if self.tool_calls:
            result["tool_calls"] = self.tool_calls
        
        if self.tool_call_id:
            result["tool_call_id"] = self.tool_call_id
        
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Message":
        """Create message from dictionary."""
        return cls(
            role=MessageRole(data["role"]),
            content=data["content"],
            name=data.get("name"),
            tool_calls=data.get("tool_calls"),
            tool_call_id=data.get("tool_call_id"),
        )


@dataclass
class ModelResponse:
    """Response from a model."""
    content: str
    model: str
    provider: ModelProvider
    usage: Optional[Dict[str, int]] = None
    finish_reason: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert response to dictionary."""
        result = {
            "content": self.content,
            "model": self.model,
            "provider": self.provider.value,
        }
        
        if self.usage:
            result["usage"] = self.usage
        
        if self.finish_reason:
            result["finish_reason"] = self.finish_reason
        
        if self.tool_calls:
            result["tool_calls"] = self.tool_calls
        
        return result


class ModelConfig(BaseModel):
    """Base configuration for model clients."""
    provider: ModelProvider
    model: str = Field(..., description="Model name")
    api_key: Optional[str] = Field(None, description="API key for the provider")
    api_base: Optional[str] = Field(None, description="API base URL")
    temperature: float = Field(0.7, ge=0.0, le=2.0, description="Temperature for generation")
    max_tokens: int = Field(2000, ge=1, le=32000, description="Maximum tokens to generate")
    timeout: int = Field(30, ge=1, description="Request timeout in seconds")
    stream: bool = Field(False, description="Whether to stream the response")
    
    class Config:
        """Pydantic configuration."""
        use_enum_values = True


class BaseModelClient(ABC):
    """Abstract base class for model clients."""
    
    def __init__(self, config: ModelConfig):
        """Initialize the model client.
        
        Args:
            config: Model configuration
        """
        self.config = config
        self._validate_config()
    
    def _validate_config(self):
        """Validate the configuration."""
        if not self.config.model:
            raise ValueError("Model name is required")
        
        if self.config.temperature < 0.0 or self.config.temperature > 2.0:
            raise ValueError("Temperature must be between 0.0 and 2.0")
        
        if self.config.max_tokens < 1 or self.config.max_tokens > 32000:
            raise ValueError("Max tokens must be between 1 and 32000")
    
    @abstractmethod
    async def chat_completion(
        self,
        messages: List[Message],
        **kwargs
    ) -> ModelResponse:
        """Generate a chat completion.
        
        Args:
            messages: List of messages in the conversation
            **kwargs: Additional parameters for the model
            
        Returns:
            ModelResponse containing the generated content
        """
        pass
    
    @abstractmethod
    async def chat_completion_stream(
        self,
        messages: List[Message],
        **kwargs
    ):
        """Generate a streaming chat completion.
        
        Args:
            messages: List of messages in the conversation
            **kwargs: Additional parameters for the model
            
        Yields:
            Chunks of the generated response
        """
        pass
    
    def format_messages(
        self,
        system_prompt: Optional[str] = None,
        conversation_history: Optional[List[Message]] = None,
        user_message: Optional[str] = None,
    ) -> List[Message]:
        """Format messages for the model.
        
        Args:
            system_prompt: Optional system prompt
            conversation_history: Optional conversation history
            user_message: Optional user message
            
        Returns:
            List of formatted messages
        """
        messages = []
        
        # Add system prompt if provided
        if system_prompt:
            messages.append(Message(role=MessageRole.SYSTEM, content=system_prompt))
        
        # Add conversation history if provided
        if conversation_history:
            messages.extend(conversation_history)
        
        # Add user message if provided
        if user_message:
            messages.append(Message(role=MessageRole.USER, content=user_message))
        
        return messages
    
    async def generate_response(
        self,
        messages: Optional[List[Message]] = None,
        system_prompt: Optional[str] = None,
        conversation_history: Optional[List[Message]] = None,
        user_message: Optional[str] = None,
        **kwargs
    ) -> ModelResponse:
        """Generate a response with formatted messages.
        
        Args:
            messages: Optional list of messages (alternative to system_prompt/conversation_history/user_message)
            system_prompt: Optional system prompt
            conversation_history: Optional conversation history
            user_message: Optional user message
            **kwargs: Additional parameters for the model
            
        Returns:
            ModelResponse containing the generated content
        """
        if messages is not None:
            # Use provided messages directly
            formatted_messages = messages
        else:
            # Format messages from components
            formatted_messages = self.format_messages(
                system_prompt=system_prompt,
                conversation_history=conversation_history,
                user_message=user_message,
            )
        
        return await self.chat_completion(formatted_messages, **kwargs)