"""
LLM提供商使用示例
"""

import asyncio
import sys
import os

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core.config import settings
from core.agent.provider import ProviderFactory


async def example_chat(provider_type: str, model: str, message: str):
    """
    使用指定提供商进行聊天的示例
    
    Args:
        provider_type: 提供商类型 (deepseek, ollama等)
        model: 模型名称
        message: 用户消息
    """
    print(f"\n=== 使用 {provider_type} ({model}) 进行聊天 ===")
    
    try:
        # 1. 获取提供商配置
        provider_config = settings.get_provider_config(provider_type)
        print(f"提供商配置: {provider_config}")
        
        # 2. 创建提供商实例
        provider = ProviderFactory.create_provider(provider_type, **provider_config)
        
        # 3. 验证配置
        if not provider.validate_config():
            print(f"警告: {provider_type} 配置无效")
            if provider_type == "deepseek":
                print("请设置 DEEPSEEK_API_KEY 环境变量")
            elif provider_type == "ollama":
                print("请确保 Ollama 服务正在运行")
            return
        
        # 4. 准备消息
        messages = [
            {"role": "system", "content": "你是一个有用的AI助手。"},
            {"role": "user", "content": message}
        ]
        
        # 5. 调用聊天补全
        print(f"发送消息: {message}")
        response = await provider.chat_completion(
            messages=messages,
            model=model,
            temperature=0.7,
        )
        
        # 6. 处理响应
        if provider_type == "deepseek":
            content = response["choices"][0]["message"]["content"]
        elif provider_type == "ollama":
            content = response["message"]["content"]
        else:
            content = str(response)
        
        print(f"AI回复: {content}")
        
        return content
        
    except Exception as e:
        print(f"聊天失败: {e}")
        import traceback
        traceback.print_exc()
        return None


async def example_stream_chat(provider_type: str, model: str, message: str):
    """
    使用指定提供商进行流式聊天的示例
    
    Args:
        provider_type: 提供商类型
        model: 模型名称
        message: 用户消息
    """
    print(f"\n=== 使用 {provider_type} ({model}) 进行流式聊天 ===")
    
    try:
        # 1. 获取提供商配置
        provider_config = settings.get_provider_config(provider_type)
        
        # 2. 创建提供商实例
        provider = ProviderFactory.create_provider(provider_type, **provider_config)
        
        # 3. 验证配置
        if not provider.validate_config():
            print(f"警告: {provider_type} 配置无效，跳过流式测试")
            return
        
        # 4. 准备消息
        messages = [
            {"role": "system", "content": "你是一个有用的AI助手。"},
            {"role": "user", "content": message}
        ]
        
        # 5. 调用流式聊天补全
        print(f"发送消息: {message}")
        print("流式响应: ", end="", flush=True)
        
        full_response = ""
        async for chunk in provider.stream_chat_completion(
            messages=messages,
            model=model,
            temperature=0.7,
        ):
            if provider_type == "deepseek":
                if chunk["choices"][0]["delta"].get("content"):
                    content = chunk["choices"][0]["delta"]["content"]
                    print(content, end="", flush=True)
                    full_response += content
            elif provider_type == "ollama":
                if chunk.get("message"):
                    content = chunk["message"]["content"]
                    print(content, end="", flush=True)
                    full_response += content
        
        print()  # 换行
        return full_response
        
    except Exception as e:
        print(f"\n流式聊天失败: {e}")
        return None


async def example_switch_providers():
    """切换不同提供商的示例"""
    print("\n=== 切换不同提供商的示例 ===")
    
    # 测试消息
    test_message = "请用一句话介绍人工智能。"
    
    # 尝试不同的提供商
    providers_to_test = [
        ("deepseek", "deepseek-chat"),
        ("ollama", "llama3.2"),
    ]
    
    for provider_type, model in providers_to_test:
        print(f"\n尝试使用 {provider_type}...")
        
        try:
            # 获取配置
            provider_config = settings.get_provider_config(provider_type)
            
            # 创建提供商
            provider = ProviderFactory.create_provider(provider_type, **provider_config)
            
            # 检查是否可用
            if provider.validate_config():
                print(f"  ✓ {provider_type} 可用")
                
                # 获取可用模型
                models = provider.get_available_models()
                print(f"  可用模型: {models[:3]}...")  # 只显示前3个
                
                # 进行简单聊天
                messages = [
                    {"role": "system", "content": "请用一句话回答。"},
                    {"role": "user", "content": test_message}
                ]
                
                try:
                    response = await provider.chat_completion(
                        messages=messages,
                        model=model,
                        temperature=0.7,
                        max_tokens=50 if provider_type == "deepseek" else None,
                        num_predict=50 if provider_type == "ollama" else None,
                    )
                    
                    if provider_type == "deepseek":
                        content = response["choices"][0]["message"]["content"]
                    elif provider_type == "ollama":
                        content = response["message"]["content"]
                    
                    print(f"  响应: {content}")
                    
                except Exception as e:
                    print(f"  ✗ 聊天失败: {e}")
            else:
                print(f"  ✗ {provider_type} 配置无效")
                
        except Exception as e:
            print(f"  ✗ 创建 {provider_type} 失败: {e}")


async def main():
    """主示例函数"""
    print("LLM提供商系统使用示例")
    print("=" * 50)
    
    # 示例1: 使用DeepSeek聊天
    await example_chat(
        provider_type="deepseek",
        model="deepseek-chat",
        message="什么是机器学习？"
    )
    
    # 示例2: 使用Ollama聊天
    await example_chat(
        provider_type="ollama",
        model="llama3.2",
        message="什么是深度学习？"
    )
    
    # 示例3: 切换不同提供商
    await example_switch_providers()
    
    print("\n" + "=" * 50)
    print("示例完成！")
    
    # 提示用户如何配置
    print("\n配置提示:")
    print("1. 编辑 core/.env 文件设置提供商配置")
    print("2. DeepSeek需要设置 DEEPSEEK_API_KEY")
    print("3. Ollama需要确保服务在 http://localhost:11434 运行")
    print("4. 修改 LLM_PROVIDER 环境变量切换默认提供商")


if __name__ == "__main__":
    asyncio.run(main())