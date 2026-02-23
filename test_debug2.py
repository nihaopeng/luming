#!/usr/bin/env python3
"""测试带调试的DeepSeek API。"""

import asyncio
import os
import logging
from dotenv import load_dotenv

# 设置日志级别为DEBUG
logging.basicConfig(level=logging.DEBUG)

# 加载环境变量
load_dotenv()

api_key = os.getenv("DEEPSEEK_API_KEY")

# 导入相关模块
from interaction.models.deepseek_client import DeepSeekConfig, DeepSeekClient
from interaction.models.base import Message, MessageRole

async def test():
    # 创建配置
    config = DeepSeekConfig(
        api_key=api_key,
        api_base="https://api.deepseek.com",
        model="deepseek-chat",
        temperature=0.7,
        max_tokens=10,  # 小一点以快速响应
    )
    
    # 创建客户端
    client = DeepSeekClient(config)
    
    # 创建消息
    messages = [
        Message(role=MessageRole.USER, content="Hello! Say 'OK'.")
    ]
    
    print("测试API调用...")
    try:
        response = await client.generate_response(messages)
        print(f"成功! 响应: {response.content}")
    except Exception as e:
        print(f"失败: {type(e).__name__}: {e}")

if __name__ == "__main__":
    asyncio.run(test())