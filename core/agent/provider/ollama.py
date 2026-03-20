"""
Ollama 大模型提供商实现
"""

import json
from typing import AsyncGenerator, Dict, List, Any, Optional
import httpx
from . import LLMProvider, ProviderType


class OllamaProvider(LLMProvider):
    """Ollama 提供商实现"""
    
    DEFAULT_BASE_URL = "http://localhost:11434"
    DEFAULT_MODEL = "llama3.2"
    
    def __init__(self, **kwargs):
        # 移除可能存在的provider_type参数
        kwargs.pop('provider_type', None)
        super().__init__(provider_type=ProviderType.OLLAMA, **kwargs)
        
        # 从配置中获取参数
        self.base_url = self.config.get("base_url", self.DEFAULT_BASE_URL)
        self.default_model = self.config.get("default_model", self.DEFAULT_MODEL)
        
        # 客户端配置
        self.timeout = self.config.get("timeout", 300)  # Ollama可能需要更长时间
        self.max_retries = self.config.get("max_retries", 3)
        
        # Ollama不需要API密钥，但可以有自定义头部
        self.custom_headers = self.config.get("headers", {})
    
    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Ollama 聊天补全接口
        
        Args:
            messages: 消息列表
            model: 模型名称，如果为None则使用默认模型
            temperature: 温度参数
            **kwargs: 其他参数
            
        Returns:
            API响应数据
            
        Raises:
            httpx.HTTPStatusError: HTTP请求失败
        """
        model_name = model or self.default_model
        
        headers = {
            "Content-Type": "application/json",
            **self.custom_headers,
        }
        
        payload = {
            "model": model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
            }
        }
        
        # 添加可选参数到options
        options = payload["options"]
        if "top_p" in kwargs:
            options["top_p"] = kwargs["top_p"]
        if "top_k" in kwargs:
            options["top_k"] = kwargs["top_k"]
        if "num_predict" in kwargs:
            options["num_predict"] = kwargs["num_predict"]
        if "repeat_penalty" in kwargs:
            options["repeat_penalty"] = kwargs["repeat_penalty"]
        
        # Ollama特定的参数
        if "format" in kwargs:
            payload["format"] = kwargs["format"]
        if "template" in kwargs:
            payload["template"] = kwargs["template"]
        
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for attempt in range(self.max_retries):
                try:
                    response = await client.post(
                        f"{self.base_url}/api/chat",
                        headers=headers,
                        json=payload,
                    )
                    response.raise_for_status()
                    return response.json()
                except (httpx.TimeoutException, httpx.NetworkError) as e:
                    if attempt == self.max_retries - 1:
                        raise
                    continue
                except httpx.HTTPStatusError as e:
                    # 对于HTTP错误，直接抛出
                    raise
    
    async def stream_chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        **kwargs
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Ollama 流式聊天补全接口
        
        Args:
            messages: 消息列表
            model: 模型名称，如果为None则使用默认模型
            temperature: 温度参数
            **kwargs: 其他参数
            
        Yields:
            流式响应数据块
        """
        model_name = model or self.default_model
        
        headers = {
            "Content-Type": "application/json",
            **self.custom_headers,
        }
        
        payload = {
            "model": model_name,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temperature,
            }
        }
        
        # 添加可选参数到options
        options = payload["options"]
        if "top_p" in kwargs:
            options["top_p"] = kwargs["top_p"]
        if "top_k" in kwargs:
            options["top_k"] = kwargs["top_k"]
        if "num_predict" in kwargs:
            options["num_predict"] = kwargs["num_predict"]
        if "repeat_penalty" in kwargs:
            options["repeat_penalty"] = kwargs["repeat_penalty"]
        
        # Ollama特定的参数
        if "format" in kwargs:
            payload["format"] = kwargs["format"]
        if "template" in kwargs:
            payload["template"] = kwargs["template"]
        
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                headers=headers,
                json=payload,
            ) as response:
                response.raise_for_status()
                
                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line:
                        continue
                    
                    try:
                        chunk = json.loads(line)
                        yield chunk
                    except json.JSONDecodeError:
                        continue
    
    async def list_models(self) -> List[Dict[str, Any]]:
        """
        列出Ollama中可用的所有模型
        
        Returns:
            模型信息列表
        """
        headers = {
            "Content-Type": "application/json",
            **self.custom_headers,
        }
        
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(
                f"{self.base_url}/api/tags",
                headers=headers,
            )
            response.raise_for_status()
            data = response.json()
            return data.get("models", [])
    
    def get_available_models(self) -> List[str]:
        """
        获取Ollama可用的模型列表
        
        注意：这个方法返回一个预定义的模型列表。
        要获取实际的模型列表，请使用异步的list_models方法。
        
        Returns:
            模型名称列表
        """
        # 返回一些常见的Ollama模型
        return [
            "llama3.2",
            "llama3.1",
            "llama3",
            "mistral",
            "mixtral",
            "codellama",
            "phi",
            "gemma",
            "qwen",
        ]
    
    def validate_config(self) -> bool:
        """
        验证Ollama配置是否有效
        
        Ollama只需要验证base_url是否有效
        
        Returns:
            配置是否有效
        """
        return bool(self.base_url and self.base_url.strip())


# 注册Ollama提供商
from . import ProviderFactory
ProviderFactory.register_provider("ollama", OllamaProvider)