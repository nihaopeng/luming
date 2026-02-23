#!/usr/bin/env python3
"""Simple DeepSeek API test."""

import asyncio
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

api_key = os.getenv("DEEPSEEK_API_KEY")
print(f"API Key: {api_key[:10]}...")

# Import after loading env vars
from interaction.models.deepseek_client import DeepSeekConfig, DeepSeekClient
from interaction.models.base import Message, MessageRole

async def main():
    # Create config
    config = DeepSeekConfig(
        api_key=api_key,
        api_base="https://api.deepseek.com",
        model="deepseek-chat",
        temperature=0.7,
        max_tokens=50,
    )
    
    # Create client
    client = DeepSeekClient(config)
    
    # Test with simple message
    print("\nTesting with simple message...")
    messages = [
        Message(role=MessageRole.USER, content="Hello!")
    ]
    
    print(f"Messages: {messages}")
    print(f"First message type: {type(messages[0])}")
    print(f"First message dict: {messages[0].to_dict()}")
    
    try:
        response = await client.generate_response(messages)
        print(f"Success! Response: {response.content}")
    except Exception as e:
        print(f"Error: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main())