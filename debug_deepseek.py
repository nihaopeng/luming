#!/usr/bin/env python3
"""深度调试DeepSeek API序列化问题。"""

import asyncio
import os
import json
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

api_key = os.getenv("DEEPSEEK_API_KEY")
print(f"API Key: {api_key[:10]}...")

# 导入相关模块
from interaction.models.deepseek_client import DeepSeekConfig, DeepSeekClient
from interaction.models.base import Message, MessageRole

async def debug_chat_completion():
    """调试chat_completion方法。"""
    # 创建配置
    config = DeepSeekConfig(
        api_key=api_key,
        api_base="https://api.deepseek.com",
        model="deepseek-chat",
        temperature=0.7,
        max_tokens=50,
    )
    
    # 创建客户端
    client = DeepSeekClient(config)
    
    # 创建消息
    messages = [
        Message(role=MessageRole.USER, content="Hello!")
    ]
    
    print("\n=== 调试信息 ===")
    print(f"1. 配置类型: {type(config)}")
    print(f"2. 配置属性:")
    print(f"   - model: {config.model} (类型: {type(config.model)})")
    print(f"   - api_key: {config.api_key[:10]}... (类型: {type(config.api_key)})")
    print(f"   - temperature: {config.temperature} (类型: {type(config.temperature)})")
    print(f"   - max_tokens: {config.max_tokens} (类型: {type(config.max_tokens)})")
    print(f"   - stream: {config.stream} (类型: {type(config.stream)})")
    
    print(f"\n3. 消息列表:")
    for i, msg in enumerate(messages):
        print(f"   消息{i}: {msg}")
        print(f"   to_dict(): {msg.to_dict()}")
        print(f"   to_dict()类型: {type(msg.to_dict())}")
    
    # 手动创建payload进行测试
    print(f"\n4. 手动创建payload:")
    payload = {
        "model": config.model,
        "messages": [msg.to_dict() for msg in messages],
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "stream": config.stream,
    }
    
    print(f"   payload: {payload}")
    
    # 测试JSON序列化
    try:
        json_str = json.dumps(payload)
        print(f"   JSON序列化成功: {json_str[:100]}...")
    except Exception as e:
        print(f"   JSON序列化失败: {e}")
        # 检查payload中的每个元素
        print(f"   详细检查:")
        for key, value in payload.items():
            print(f"     {key}: 类型={type(value)}, 值={value}")
            if key == "messages":
                for j, msg_dict in enumerate(value):
                    print(f"       消息{j}:")
                    for k, v in msg_dict.items():
                        print(f"         {k}: 类型={type(v)}, 值={v!r}")
    
    # 尝试调用API
    print(f"\n5. 尝试调用API...")
    try:
        response = await client.generate_response(messages)
        print(f"   成功! 响应: {response.content}")
    except Exception as e:
        print(f"   失败: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(debug_chat_completion())