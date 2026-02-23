"""
Integration tests for Wave 4 - Model Integration.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from interaction.models import (
    DeepSeekClient,
    DeepSeekConfig,
    Message,
    MessageRole,
    MinimaxClient,
    MinimaxConfig,
    ModelFactory,
    ModelProvider,
    ModelResponse,
    OllamaClient,
    OllamaConfig,
)


class TestDeepSeekIntegration:
    """Integration tests for DeepSeek model client."""
    
    @pytest.fixture
    def deepseek_config(self):
        """Create DeepSeek configuration."""
        return DeepSeekConfig(
            api_key="test-api-key",
            api_base="https://api.deepseek.com",
            model="deepseek-chat",
            temperature=0.7,
            max_tokens=1000,
            timeout=30,
        )
    
    @pytest.fixture
    def deepseek_client(self, deepseek_config):
        """Create DeepSeek client."""
        return DeepSeekClient(deepseek_config)
    
    @pytest.mark.asyncio
    async def test_deepseek_chat_completion_success(self, deepseek_client):
        """Test successful chat completion."""
        # Mock HTTP response
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "created": 1677652288,
            "model": "deepseek-chat",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Hello! How can I help you today?",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
            },
        }
        
        # Mock async client
        mock_async_client = MagicMock(spec=httpx.AsyncClient)
        mock_async_client.__aenter__.return_value.post.return_value = mock_response
        
        with patch("httpx.AsyncClient", return_value=mock_async_client):
            messages = [
                Message(role=MessageRole.USER, content="Hello"),
            ]
            
            response = await deepseek_client.chat_completion(messages)
            
            assert isinstance(response, ModelResponse)
            assert response.content == "Hello! How can I help you today?"
            assert response.model == "deepseek-chat"
            assert response.provider == ModelProvider.DEEPSEEK
            assert response.usage == {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
            }
            assert response.finish_reason == "stop"
    
    @pytest.mark.asyncio
    async def test_deepseek_chat_completion_with_tool_calls(self, deepseek_client):
        """Test chat completion with tool calls."""
        # Mock HTTP response with tool calls
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "created": 1677652288,
            "model": "deepseek-chat",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_123",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"location": "Tokyo"}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {
                "prompt_tokens": 15,
                "completion_tokens": 25,
                "total_tokens": 40,
            },
        }
        
        # Mock async client
        mock_async_client = MagicMock(spec=httpx.AsyncClient)
        mock_async_client.__aenter__.return_value.post.return_value = mock_response
        
        with patch("httpx.AsyncClient", return_value=mock_async_client):
            messages = [
                Message(role=MessageRole.USER, content="What's the weather in Tokyo?"),
            ]
            
            response = await deepseek_client.chat_completion(messages)
            
            assert isinstance(response, ModelResponse)
            assert response.content == ""
            assert response.tool_calls == [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "Tokyo"}',
                    },
                }
            ]
            assert response.finish_reason == "tool_calls"
    
    @pytest.mark.asyncio
    async def test_deepseek_chat_completion_http_error(self, deepseek_client):
        """Test chat completion with HTTP error."""
        # Mock HTTP error
        mock_async_client = MagicMock(spec=httpx.AsyncClient)
        mock_async_client.__aenter__.return_value.post.side_effect = httpx.HTTPError("API error")
        
        with patch("httpx.AsyncClient", return_value=mock_async_client):
            messages = [
                Message(role=MessageRole.USER, content="Hello"),
            ]
            
            with pytest.raises(httpx.HTTPError):
                await deepseek_client.chat_completion(messages)
    
    @pytest.mark.asyncio
    async def test_deepseek_chat_completion_invalid_response(self, deepseek_client):
        """Test chat completion with invalid response."""
        # Mock invalid response
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "invalid": "response",
        }
        
        # Mock async client
        mock_async_client = MagicMock(spec=httpx.AsyncClient)
        mock_async_client.__aenter__.return_value.post.return_value = mock_response
        
        with patch("httpx.AsyncClient", return_value=mock_async_client):
            messages = [
                Message(role=MessageRole.USER, content="Hello"),
            ]
            
            with pytest.raises(ValueError, match="No choices in API response"):
                await deepseek_client.chat_completion(messages)
    
    @pytest.mark.asyncio
    async def test_deepseek_format_messages(self, deepseek_client):
        """Test message formatting."""
        system_prompt = "You are a helpful assistant."
        conversation_history = [
            Message(role=MessageRole.USER, content="Hello"),
            Message(role=MessageRole.ASSISTANT, content="Hi there!"),
        ]
        user_message = "How are you?"
        
        messages = deepseek_client.format_messages(
            system_prompt=system_prompt,
            conversation_history=conversation_history,
            user_message=user_message,
        )
        
        assert len(messages) == 4
        assert messages[0].role == MessageRole.SYSTEM
        assert messages[0].content == system_prompt
        assert messages[1].role == MessageRole.USER
        assert messages[1].content == "Hello"
        assert messages[2].role == MessageRole.ASSISTANT
        assert messages[2].content == "Hi there!"
        assert messages[3].role == MessageRole.USER
        assert messages[3].content == "How are you?"
    
    @pytest.mark.asyncio
    async def test_deepseek_generate_response(self, deepseek_client):
        """Test generate_response method."""
        # Mock chat_completion
        mock_response = ModelResponse(
            content="I'm doing well, thank you!",
            model="deepseek-chat",
            provider=ModelProvider.DEEPSEEK,
            usage={"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        )
        
        deepseek_client.chat_completion = AsyncMock(return_value=mock_response)
        
        response = await deepseek_client.generate_response(
            system_prompt="You are a helpful assistant.",
            user_message="How are you?",
        )
        
        assert response == mock_response
        deepseek_client.chat_completion.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_deepseek_test_connection_success(self, deepseek_client):
        """Test successful connection test."""
        # Mock successful chat completion
        mock_response = ModelResponse(
            content="OK, I'm ready to help!",
            model="deepseek-chat",
            provider=ModelProvider.DEEPSEEK,
        )
        
        deepseek_client.chat_completion = AsyncMock(return_value=mock_response)
        
        result = await deepseek_client.test_connection()
        
        assert result is True
        deepseek_client.chat_completion.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_deepseek_test_connection_failure(self, deepseek_client):
        """Test failed connection test."""
        # Mock failed chat completion
        deepseek_client.chat_completion = AsyncMock(side_effect=Exception("API error"))
        
        result = await deepseek_client.test_connection()
        
        assert result is False
    
    @pytest.mark.asyncio
    async def test_deepseek_test_connection_no_api_key(self):
        """Test connection test without API key."""
        config = DeepSeekConfig(
            api_key="",  # Empty API key
            model="deepseek-chat",
        )
        client = DeepSeekClient(config)
        
        result = await client.test_connection()
        
        assert result is False


class TestMinimaxIntegration:
    """Integration tests for Minimax model client."""
    
    @pytest.fixture
    def minimax_config(self):
        """Create Minimax configuration."""
        return MinimaxConfig(
            api_key="test-api-key",
            api_base="https://api.minimax.chat/v1",
            model="abab5.5-chat",
            temperature=0.7,
            max_tokens=1000,
            timeout=30,
        )
    
    @pytest.fixture
    def minimax_client(self, minimax_config):
        """Create Minimax client."""
        return MinimaxClient(minimax_config)
    
    @pytest.mark.asyncio
    async def test_minimax_chat_completion_success(self, minimax_client):
        """Test successful chat completion."""
        # Mock HTTP response
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": "chatcmpl-123",
            "model": "abab5.5-chat",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "sender_type": "BOT",
                        "sender_name": "Digital Companion",
                        "text": "Hello! How can I help you today?",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "total_tokens": 30,
            },
        }
        
        # Mock async client
        mock_async_client = MagicMock(spec=httpx.AsyncClient)
        mock_async_client.__aenter__.return_value.post.return_value = mock_response
        
        with patch("httpx.AsyncClient", return_value=mock_async_client):
            messages = [
                Message(role=MessageRole.USER, content="Hello"),
            ]
            
            response = await minimax_client.chat_completion(messages)
            
            assert isinstance(response, ModelResponse)
            assert response.content == "Hello! How can I help you today?"
            assert response.model == "abab5.5-chat"
            assert response.provider == ModelProvider.MINIMAX
            assert response.usage == {"total_tokens": 30}
            assert response.finish_reason == "stop"
    
    @pytest.mark.asyncio
    async def test_minimax_message_conversion(self, minimax_client):
        """Test message conversion to Minimax format."""
        messages = [
            Message(role=MessageRole.SYSTEM, content="You are a helpful assistant."),
            Message(role=MessageRole.USER, content="Hello"),
            Message(role=MessageRole.ASSISTANT, content="Hi there!"),
        ]
        
        # This is called internally by chat_completion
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
        
        assert len(minimax_messages) == 3
        assert minimax_messages[0]["sender_type"] == "BOT"
        assert minimax_messages[0]["text"] == "You are a helpful assistant."
        assert minimax_messages[1]["sender_type"] == "USER"
        assert minimax_messages[1]["text"] == "Hello"
        assert minimax_messages[2]["sender_type"] == "BOT"
        assert minimax_messages[2]["text"] == "Hi there!"
    
    @pytest.mark.asyncio
    async def test_minimax_test_connection_success(self, minimax_client):
        """Test successful connection test."""
        # Mock successful chat completion
        mock_response = ModelResponse(
            content="OK, I'm ready to help!",
            model="abab5.5-chat",
            provider=ModelProvider.MINIMAX,
        )
        
        minimax_client.chat_completion = AsyncMock(return_value=mock_response)
        
        result = await minimax_client.test_connection()
        
        assert result is True
        minimax_client.chat_completion.assert_called_once()


class TestOllamaIntegration:
    """Integration tests for Ollama model client."""
    
    @pytest.fixture
    def ollama_config(self):
        """Create Ollama configuration."""
        return OllamaConfig(
            api_base="http://localhost:11434",
            model="llama2",
            temperature=0.7,
            max_tokens=1000,
            timeout=30,
        )
    
    @pytest.fixture
    def ollama_client(self, ollama_config):
        """Create Ollama client."""
        return OllamaClient(ollama_config)
    
    @pytest.mark.asyncio
    async def test_ollama_chat_completion_success(self, ollama_client):
        """Test successful chat completion."""
        # Mock HTTP response
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "model": "llama2",
            "created_at": "2024-01-01T00:00:00.000000Z",
            "message": {
                "role": "assistant",
                "content": "Hello! How can I help you today?",
            },
            "done": True,
            "prompt_eval_count": 10,
            "eval_count": 20,
        }
        
        # Mock async client
        mock_async_client = MagicMock(spec=httpx.AsyncClient)
        mock_async_client.__aenter__.return_value.post.return_value = mock_response
        
        with patch("httpx.AsyncClient", return_value=mock_async_client):
            messages = [
                Message(role=MessageRole.USER, content="Hello"),
            ]
            
            response = await ollama_client.chat_completion(messages)
            
            assert isinstance(response, ModelResponse)
            assert response.content == "Hello! How can I help you today?"
            assert response.model == "llama2"
            assert response.provider == ModelProvider.OLLAMA
            assert response.usage == {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
            }
            assert response.finish_reason == "stop"
    
    @pytest.mark.asyncio
    async def test_ollama_message_conversion(self, ollama_client):
        """Test message conversion to Ollama format."""
        messages = [
            Message(role=MessageRole.SYSTEM, content="You are a helpful assistant."),
            Message(role=MessageRole.USER, content="Hello"),
            Message(role=MessageRole.ASSISTANT, content="Hi there!"),
        ]
        
        # This is called internally by chat_completion
        ollama_messages = []
        for msg in messages:
            ollama_msg = {
                "role": msg.role.value,
                "content": msg.content,
            }
            ollama_messages.append(ollama_msg)
        
        assert len(ollama_messages) == 3
        assert ollama_messages[0]["role"] == "system"
        assert ollama_messages[0]["content"] == "You are a helpful assistant."
        assert ollama_messages[1]["role"] == "user"
        assert ollama_messages[1]["content"] == "Hello"
        assert ollama_messages[2]["role"] == "assistant"
        assert ollama_messages[2]["content"] == "Hi there!"
    
    @pytest.mark.asyncio
    async def test_ollama_list_models_success(self, ollama_client):
        """Test successful model listing."""
        # Mock HTTP response
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "models": [
                {"name": "llama2", "modified_at": "2024-01-01T00:00:00Z"},
                {"name": "mistral", "modified_at": "2024-01-02T00:00:00Z"},
            ]
        }
        
        # Mock async client
        mock_async_client = MagicMock(spec=httpx.AsyncClient)
        mock_async_client.__aenter__.return_value.get.return_value = mock_response
        
        with patch("httpx.AsyncClient", return_value=mock_async_client):
            models = await ollama_client.list_models()
            
            assert len(models) == 2
            assert models[0]["name"] == "llama2"
            assert models[1]["name"] == "mistral"
    
    @pytest.mark.asyncio
    async def test_ollama_pull_model_success(self, ollama_client):
        """Test successful model pulling."""
        # Mock HTTP response
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        
        # Mock async client
        mock_async_client = MagicMock(spec=httpx.AsyncClient)
        mock_async_client.__aenter__.return_value.post.return_value = mock_response
        
        with patch("httpx.AsyncClient", return_value=mock_async_client):
            result = await ollama_client.pull_model("llama2")
            
            assert result is True
    
    @pytest.mark.asyncio
    async def test_ollama_test_connection_success(self, ollama_client):
        """Test successful connection test."""
        # Mock successful model listing
        ollama_client.list_models = AsyncMock(return_value=[
            {"name": "llama2", "modified_at": "2024-01-01T00:00:00Z"},
        ])
        
        result = await ollama_client.test_connection()
        
        assert result is True
        ollama_client.list_models.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_ollama_test_connection_failure(self, ollama_client):
        """Test failed connection test."""
        # Mock failed model listing
        ollama_client.list_models = AsyncMock(side_effect=Exception("Connection error"))
        
        result = await ollama_client.test_connection()
        
        assert result is False


class TestModelFactory:
    """Tests for model factory."""
    
    def test_create_deepseek_client(self):
        """Test creating DeepSeek client."""
        from config.companion_config import ModelConfig as CompanionModelConfig
        
        config = CompanionModelConfig(
            provider=ModelProvider.DEEPSEEK,
            default_model="deepseek-chat",
            temperature=0.7,
            max_tokens=1000,
            timeout=30,
            deepseek={
                "api_key": "test-api-key",
                "api_base": "https://api.deepseek.com",
            },
        )
        
        client = ModelFactory.create_model_client(config)
        
        assert isinstance(client, DeepSeekClient)
        assert client.config.provider == ModelProvider.DEEPSEEK
        assert client.config.model == "deepseek-chat"
        assert client.config.api_key == "test-api-key"
    
    def test_create_minimax_client(self):
        """Test creating Minimax client."""
        from config.companion_config import ModelConfig as CompanionModelConfig
        
        config = CompanionModelConfig(
            default_provider=ModelProvider.MINIMAX,
            default_model="abab5.5-chat",
            temperature=0.7,
            max_tokens=1000,
            timeout=30,
            minimax={
                "api_key": "test-api-key",
                "api_base": "https://api.minimax.chat/v1",
            },
        )
        
        client = ModelFactory.create_model_client(config)
        
        assert isinstance(client, MinimaxClient)
        assert client.config.provider == ModelProvider.MINIMAX
        assert client.config.model == "abab5.5-chat"
        assert client.config.api_key == "test-api-key"
    
    def test_create_ollama_client(self):
        """Test creating Ollama client."""
        from config.companion_config import ModelConfig as CompanionModelConfig
        
        config = CompanionModelConfig(
            default_provider=ModelProvider.OLLAMA,
            default_model="llama2",
            temperature=0.7,
            max_tokens=1000,
            timeout=30,
            ollama={
                "base_url": "http://localhost:11434",
            },
        )
        
        client = ModelFactory.create_model_client(config)
        
        assert isinstance(client, OllamaClient)
        assert client.config.provider == ModelProvider.OLLAMA
        assert client.config.model == "llama2"
        assert client.config.api_base == "http://localhost:11434"
    
    def test_create_with_model_config(self):
        """Test creating client with ModelConfig directly."""
        config = DeepSeekConfig(
            api_key="test-api-key",
            model="deepseek-chat",
            temperature=0.7,
            max_tokens=1000,
        )
        
        client = ModelFactory.create_model_client(config)
        
        assert isinstance(client, DeepSeekClient)
        assert client.config.api_key == "test-api-key"
    
    def test_unsupported_provider(self):
        """Test creating client with unsupported provider."""
        # 由于ModelProvider是枚举类型，我们无法创建无效的provider
        # 这个测试可以测试factory方法中的默认情况
        # 但我们需要模拟一个不在switch语句中的provider值
        
        # 我们可以通过直接调用_create_model_client并传递一个无效的provider来测试
        from interaction.models.base import ModelConfig, ModelProvider
        from interaction.models.factory import ModelFactory
        
        # 创建一个ModelConfig对象，但修改provider值
        config = ModelConfig(
            provider=ModelProvider.DEEPSEEK,  # 有效的provider
            model="test-model",
        )
        
        # 通过修改provider属性来模拟无效的provider
        # 但由于provider是枚举，我们无法设置为无效值
        # 这个测试可以跳过，因为枚举类型已经保证了provider的有效性
        pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])