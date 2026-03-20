"""
大模型提供商接口模块

提供统一的LLM提供商接口，支持多种大模型服务。
"""

from abc import ABC, abstractmethod
from typing import AsyncGenerator, Dict, List, Optional, Any
from enum import Enum
import httpx


class ProviderType(Enum):
    """提供商类型枚举"""
    DEEPSEEK = "deepseek"
    OLLAMA = "ollama"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    CUSTOM = "custom"


class LLMProvider(ABC):
    """LLM提供商基类"""
    
    def __init__(self, provider_type: ProviderType, **kwargs):
        self.provider_type = provider_type
        self.config = kwargs
    
    @abstractmethod
    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: float = 0.7,
        **kwargs
    ) -> Dict[str, Any]:
        """
        聊天补全接口
        
        Args:
            messages: 消息列表
            model: 模型名称
            temperature: 温度参数
            **kwargs: 其他参数
            
        Returns:
            API响应数据
        """
        pass
    
    @abstractmethod
    async def stream_chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: float = 0.7,
        **kwargs
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        流式聊天补全接口
        
        Args:
            messages: 消息列表
            model: 模型名称
            temperature: 温度参数
            **kwargs: 其他参数
            
        Yields:
            流式响应数据块
        """
        pass
    
    @abstractmethod
    def get_available_models(self) -> List[str]:
        """
        获取可用的模型列表
        
        注意：这个方法应该返回一个预定义的模型列表。
        对于需要网络请求的提供商，应该提供异步方法来获取实际列表。
        
        Returns:
            模型名称列表
        """
        pass
    
    @abstractmethod
    def validate_config(self) -> bool:
        """
        验证配置是否有效
        
        Returns:
            配置是否有效
        """
        pass


class ProviderFactory:
    """提供商工厂类"""
    
    _providers: Dict[str, LLMProvider] = {}
    
    @classmethod
    def register_provider(cls, provider_type: str, provider_class):
        """注册提供商类"""
        cls._providers[provider_type] = provider_class
    
    @classmethod
    def create_provider(
        cls,
        provider_type: str,
        **kwargs
    ) -> LLMProvider:
        """
        创建提供商实例
        
        Args:
            provider_type: 提供商类型
            **kwargs: 提供商配置
            
        Returns:
            提供商实例
            
        Raises:
            ValueError: 提供商类型不支持
        """
        if provider_type not in cls._providers:
            raise ValueError(f"不支持的提供商类型: {provider_type}")
        
        provider_class = cls._providers[provider_type]
        return provider_class(**kwargs)
    
    @classmethod
    def get_available_providers(cls) -> List[str]:
        """获取可用的提供商类型列表"""
        return list(cls._providers.keys())


# 导出列表
__all__ = [
    'LLMProvider',
    'ProviderType',
    'ProviderFactory',
]

# 导入具体的提供商实现
try:
    from .deepseek import DeepSeekProvider
    __all__.append('DeepSeekProvider')
except ImportError:
    pass

try:
    from .ollama import OllamaProvider
    __all__.append('OllamaProvider')
except ImportError:
    pass

# 确保提供商被注册
try:
    from . import deepseek
    from . import ollama
except ImportError:
    pass