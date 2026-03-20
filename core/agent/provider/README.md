# LLM 提供商系统

## 概述

LLM提供商系统提供了一个统一的接口来支持多种大模型服务。目前实现了DeepSeek和Ollama提供商，系统设计为可扩展，可以轻松添加新的提供商。

## 架构

### 核心组件

1. **LLMProvider (抽象基类)**
   - 定义所有提供商必须实现的接口
   - 提供统一的配置验证和错误处理

2. **ProviderFactory (工厂类)**
   - 管理提供商注册和创建
   - 提供提供商发现功能

3. **具体提供商实现**
   - `DeepSeekProvider`: DeepSeek API 实现
   - `OllamaProvider`: Ollama 本地服务实现

### 接口设计

所有提供商必须实现以下方法：

- `chat_completion()`: 同步聊天补全
- `stream_chat_completion()`: 流式聊天补全  
- `get_available_models()`: 获取可用模型列表
- `validate_config()`: 验证配置有效性

## 快速开始

### 1. 配置环境变量

编辑 `core/.env` 文件：

```env
# 选择提供商 (deepseek 或 ollama)
LLM_PROVIDER="deepseek"
LLM_MODEL="deepseek-chat"

# DeepSeek 配置
DEEPSEEK_API_KEY="your-api-key-here"
DEEPSEEK_BASE_URL="https://api.deepseek.com/v1"

# Ollama 配置
OLLAMA_BASE_URL="http://localhost:11434"
OLLAMA_MODEL="llama3.2"
```

### 2. 基本使用

```python
from core.config import settings
from core.agent.provider import ProviderFactory

# 创建提供商实例
provider_config = settings.get_provider_config(settings.LLM_PROVIDER)
provider = ProviderFactory.create_provider(settings.LLM_PROVIDER, **provider_config)

# 验证配置
if provider.validate_config():
    # 发送消息
    messages = [
        {"role": "system", "content": "你是一个有用的助手。"},
        {"role": "user", "content": "你好！"}
    ]
    
    response = await provider.chat_completion(
        messages=messages,
        model=settings.LLM_MODEL,
        temperature=0.7
    )
    
    # 处理响应
    if settings.LLM_PROVIDER == "deepseek":
        content = response["choices"][0]["message"]["content"]
    elif settings.LLM_PROVIDER == "ollama":
        content = response["message"]["content"]
```

### 3. 在Luming中使用

系统已经集成到Luming中，只需配置环境变量即可切换提供商：

```python
from core.agent.luming import Luming

# Luming会自动使用配置的提供商
luming = Luming()
print(f"当前提供商: {luming.provider_type}")
print(f"当前模型: {luming.model}")
```

## 提供商详情

### DeepSeekProvider

**特性：**
- 支持官方DeepSeek API
- 自动重试机制
- 流式响应支持
- 完整的错误处理

**配置：**
```python
{
    "api_key": "your-api-key",      # 必需
    "base_url": "https://api.deepseek.com/v1",
    "default_model": "deepseek-chat",
    "timeout": 60,                  # 请求超时(秒)
    "max_retries": 3                # 最大重试次数
}
```

**可用模型：**
- `deepseek-chat`
- `deepseek-coder`
- `deepseek-reasoner`

### OllamaProvider

**特性：**
- 支持本地Ollama服务
- 长超时设置（适合本地模型）
- 模型发现功能
- 自定义请求头支持

**配置：**
```python
{
    "base_url": "http://localhost:11434",  # Ollama服务地址
    "default_model": "llama3.2",
    "timeout": 300,                        # 长超时，适合本地模型
    "max_retries": 3,
    "headers": {}                          # 自定义请求头
}
```

**常见模型：**
- `llama3.2`, `llama3.1`, `llama3`
- `mistral`, `mixtral`
- `codellama`, `phi`, `gemma`, `qwen`

## 高级用法

### 流式响应

```python
async for chunk in provider.stream_chat_completion(
    messages=messages,
    model=model,
    temperature=0.7
):
    if provider.provider_type == ProviderType.DEEPSEEK:
        content = chunk["choices"][0]["delta"].get("content", "")
    elif provider.provider_type == ProviderType.OLLAMA:
        content = chunk.get("message", {}).get("content", "")
    
    print(content, end="", flush=True)
```

### 提供商切换

```python
# 运行时切换提供商
def switch_provider(luming_instance, new_provider_type):
    luming_instance.provider_type = new_provider_type
    provider_config = settings.get_provider_config(new_provider_type)
    luming_instance.llm_provider = ProviderFactory.create_provider(
        new_provider_type, 
        **provider_config
    )
    luming_instance.model = provider_config.get("default_model", "")
```

### 错误恢复

系统内置错误恢复机制：

1. 提供商初始化失败时自动回退到DeepSeek
2. API请求失败时自动重试
3. 配置无效时提供明确的错误信息

## 扩展系统

### 添加新提供商

1. 创建新的提供商类：

```python
from . import LLMProvider, ProviderType

class NewProvider(LLMProvider):
    def __init__(self, **kwargs):
        kwargs.pop('provider_type', None)
        super().__init__(provider_type=ProviderType.NEW, **kwargs)
        # 初始化配置
    
    async def chat_completion(self, messages, model=None, temperature=0.7, **kwargs):
        # 实现聊天补全
        pass
    
    # 实现其他抽象方法
```

2. 在 `__init__.py` 中注册：

```python
from .new_provider import NewProvider
ProviderFactory.register_provider("new", NewProvider)
```

3. 更新配置：

```env
NEW_API_KEY="your-key"
NEW_BASE_URL="https://api.new.com/v1"
```

### 自定义配置验证

```python
def validate_config(self) -> bool:
    # 自定义验证逻辑
    required_fields = ["api_key", "base_url"]
    for field in required_fields:
        if not getattr(self, field, None):
            return False
    return True
```

## 测试

### 运行测试

```bash
# 运行提供商测试
python core/agent/provider/test_providers.py

# 运行示例
python core/agent/provider/example.py

# 运行系统测试
python test_provider_system.py
```

### 测试覆盖率

- ✅ 提供商工厂注册和创建
- ✅ 配置验证
- ✅ 基本聊天功能
- ✅ 错误处理
- ✅ 提供商切换
- ✅ 与Luming集成

## 故障排除

### 常见问题

1. **DeepSeek API密钥无效**
   ```
   错误: DeepSeek配置无效：缺少API密钥
   解决: 设置正确的 DEEPSEEK_API_KEY 环境变量
   ```

2. **Ollama服务未运行**
   ```
   错误: 无法连接到 Ollama 服务
   解决: 启动 Ollama 服务或检查 OLLAMA_BASE_URL
   ```

3. **提供商切换失败**
   ```
   错误: 不支持的提供商类型
   解决: 确保提供商已注册，检查 LLM_PROVIDER 环境变量
   ```

### 日志查看

```python
from core.utils.log import log

# 启用详细日志
log("提供商初始化", level="DEBUG")
```

## 性能考虑

1. **连接池**: 提供商使用httpx的异步客户端，支持连接复用
2. **超时设置**: 根据提供商类型设置合适的超时
3. **重试机制**: 内置网络错误重试
4. **缓存**: 考虑为模型列表添加缓存

## 安全注意事项

1. **API密钥**: 永远不要将API密钥提交到版本控制
2. **环境变量**: 使用环境变量管理敏感配置
3. **输入验证**: 所有用户输入都应经过验证
4. **速率限制**: 遵守各提供商的速率限制

## 版本兼容性

- Python 3.8+
- httpx 0.24+
- pydantic 2.0+

## 贡献指南

1. 遵循现有的代码风格和架构
2. 为新提供商添加完整的测试
3. 更新文档和示例
4. 确保向后兼容性

## 许可证

MIT License