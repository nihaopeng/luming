# app/config.py
from pydantic import ConfigDict, field_validator
from pydantic_settings import BaseSettings
import os
from typing import Literal, List, Optional, Dict, Any


class Settings(BaseSettings):
    # 服务器配置
    HOST: str = ""
    PORT: str = ""
    
    # LLM提供商配置
    LLM_PROVIDER: str = "deepseek"  # 默认提供商
    LLM_MODEL: str = "deepseek-chat"  # 默认模型
    
    # DeepSeek配置
    DEEPSEEK_API_KEY: str = ""
    DEEPSEEK_BASE_URL: str = "https://api.deepseek.com/v1"
    
    # Ollama配置
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.2"
    
    # 技能目录
    SKILL_DIRS: list = []
    
    # 提供商特定配置
    PROVIDER_CONFIGS: Dict[str, Dict[str, Any]] = {}
    
    # profile
    PROFILE_PATH:str="./core/data/profile.json"

    model_config = ConfigDict(
        env_file="./core/.env",
        env_file_encoding="utf-8",
        # 其他配置...
    )
    
    @field_validator('PROVIDER_CONFIGS', mode='before')
    @classmethod
    def parse_provider_configs(cls, v):
        """解析提供商配置"""
        if isinstance(v, str):
            import json
            try:
                return json.loads(v)
            except json.JSONDecodeError:
                return {}
        return v or {}
    
    def get_provider_config(self, provider_type: str) -> Dict[str, Any]:
        """获取指定提供商的配置"""
        base_configs = {
            "deepseek": {
                "api_key": self.DEEPSEEK_API_KEY,
                "base_url": self.DEEPSEEK_BASE_URL,
                "default_model": self.LLM_MODEL if self.LLM_PROVIDER == "deepseek" else "deepseek-chat",
            },
            "ollama": {
                "base_url": self.OLLAMA_BASE_URL,
                "default_model": self.OLLAMA_MODEL if self.LLM_PROVIDER == "ollama" else "llama3.2",
            }
        }
        
        # 合并基础配置和自定义配置
        config = base_configs.get(provider_type, {}).copy()
        custom_config = self.PROVIDER_CONFIGS.get(provider_type, {})
        config.update(custom_config)
        
        return config


# 单例实例
settings = Settings()