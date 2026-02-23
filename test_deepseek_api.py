#!/usr/bin/env python3
"""Test DeepSeek API integration with real API key."""

import asyncio
import os
from dotenv import load_dotenv
from interaction.models.deepseek_client import DeepSeekClient
from interaction.models import Message, MessageRole

async def test_deepseek_api():
    """Test DeepSeek API with real connection."""
    # Load environment variables
    load_dotenv()
    
    api_key = os.getenv("DEEPSEEK_API_KEY")
    api_base = os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com")
    
    if not api_key:
        print("ERROR: DEEPSEEK_API_KEY not found in .env file")
        return
    
    print(f"Testing DeepSeek API with key: {api_key[:10]}...")
    print(f"API Base: {api_base}")
    
    # Create config
    from interaction.models.deepseek_client import DeepSeekConfig
    config = DeepSeekConfig(
        api_key=api_key,
        api_base=api_base,
        model="deepseek-chat",
        temperature=0.7,
        max_tokens=100,
        timeout=30,
        stream=False
    )
    
    # Create client
    client = DeepSeekClient(config)
    
    # Test connection
    print("\n1. Testing connection...")
    try:
        connected = await client.test_connection()
        if connected:
            print("✓ Connection successful!")
        else:
            print("✗ Connection failed")
            return
    except Exception as e:
        print(f"✗ Connection error: {e}")
        return
    
    # Test simple chat completion
    print("\n2. Testing chat completion...")
    messages = [
        Message(role=MessageRole.SYSTEM, content="You are a helpful assistant."),
        Message(role=MessageRole.USER, content="Hello! Say 'Hello from DeepSeek!' in your response.")
    ]
    
    try:
        response = await client.generate_response(messages)
        print(f"✓ Response received: {response.content[:50]}...")
        print(f"  Model: {response.model}")
        print(f"  Tokens: {response.usage.total_tokens if response.usage else 'N/A'}")
    except Exception as e:
        print(f"✗ Chat completion error: {e}")
    
    # Test with longer conversation
    print("\n3. Testing longer conversation...")
    messages = [
        Message(role=MessageRole.SYSTEM, content="You are a helpful assistant that provides concise answers."),
        Message(role=MessageRole.USER, content="What is the capital of France?")
    ]
    
    try:
        response = await client.generate_response(messages)
        print(f"✓ Response: {response.content}")
    except Exception as e:
        print(f"✗ Error: {e}")

if __name__ == "__main__":
    asyncio.run(test_deepseek_api())