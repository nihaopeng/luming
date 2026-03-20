"""
DeepSeek 大模型提供商实现
"""

import json
from typing import AsyncGenerator, Dict, List, Any, Optional
import httpx
from . import LLMProvider, ProviderType


class DeepSeekProvider(LLMProvider):
    """DeepSeek 提供商实现"""
    
    DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
    DEFAULT_MODEL = "deepseek-chat"
    
    def __init__(self, **kwargs):
        # 移除可能存在的provider_type参数
        kwargs.pop('provider_type', None)
        super().__init__(provider_type=ProviderType.DEEPSEEK, **kwargs)
        
        # 从配置中获取参数
        self.api_key = self.config.get("api_key", "")
        self.base_url = self.config.get("base_url", self.DEFAULT_BASE_URL)
        self.default_model = self.config.get("default_model", self.DEFAULT_MODEL)
        
        # 客户端配置
        self.timeout = self.config.get("timeout", 60)
        self.max_retries = self.config.get("max_retries", 3)
    
    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        **kwargs
    ) -> Dict[str, Any]:
        """
        DeepSeek 聊天补全接口
        
        Args:
            messages: 消息列表
            model: 模型名称，如果为None则使用默认模型
            temperature: 温度参数
            **kwargs: 其他参数
            
        Returns:
            API响应数据
            
        Raises:
            httpx.HTTPStatusError: HTTP请求失败
            ValueError: 配置无效
        """
        if not self.validate_config():
            raise ValueError("DeepSeek配置无效：缺少API密钥")
        
        model_name = model or self.default_model
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        
        payload = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
        }
        
        # 添加可选参数
        if "max_tokens" in kwargs:
            payload["max_tokens"] = kwargs["max_tokens"]
        if "top_p" in kwargs:
            payload["top_p"] = kwargs["top_p"]
        if "stream" in kwargs:
            payload["stream"] = kwargs["stream"]
        
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for attempt in range(self.max_retries):
                try:
                    response = await client.post(
                        f"{self.base_url}/chat/completions",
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
        DeepSeek 流式聊天补全接口
        
        Args:
            messages: 消息列表
            model: 模型名称，如果为None则使用默认模型
            temperature: 温度参数
            **kwargs: 其他参数
            
        Yields:
            流式响应数据块
        """
        if not self.validate_config():
            raise ValueError("DeepSeek配置无效：缺少API密钥")
        
        model_name = model or self.default_model
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        
        payload = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
        }
        
        # 添加可选参数
        if "max_tokens" in kwargs:
            payload["max_tokens"] = kwargs["max_tokens"]
        if "top_p" in kwargs:
            payload["top_p"] = kwargs["top_p"]
        
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            ) as response:
                response.raise_for_status()
                
                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line or line == "data: [DONE]":
                        continue
                    
                    if line.startswith("data: "):
                        data = line[6:]  # 移除 "data: " 前缀
                        try:
                            chunk = json.loads(data)
                            yield chunk
                        except json.JSONDecodeError:
                            continue
    
    def get_available_models(self) -> List[str]:
        """
        获取DeepSeek可用的模型列表
        
        Returns:
            模型名称列表
        """
        return [
            "deepseek-chat",
            "deepseek-coder",
            "deepseek-reasoner",
        ]
    
    def validate_config(self) -> bool:
        """
        验证DeepSeek配置是否有效
        
        Returns:
            配置是否有效
        """
        return bool(self.api_key and self.api_key.strip())


# 注册DeepSeek提供商
from . import ProviderFactory
ProviderFactory.register_provider("deepseek", DeepSeekProvider)