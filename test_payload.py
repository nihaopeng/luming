#!/usr/bin/env python3
"""Test payload creation."""

from interaction.models.deepseek_client import DeepSeekConfig, DeepSeekClient
from interaction.models.base import Message, MessageRole
import json

# Create config
config = DeepSeekConfig(
    api_key="test-key",
    api_base="https://api.deepseek.com",
    model="deepseek-chat",
    temperature=0.7,
    max_tokens=50,
)

# Create client
client = DeepSeekClient(config)

# Create messages
messages = [
    Message(role=MessageRole.USER, content="Hello!")
]

# Manually create payload like in chat_completion method
payload = {
    "model": client.config.model,
    "messages": [msg.to_dict() for msg in messages],
    "temperature": client.config.temperature,
    "max_tokens": client.config.max_tokens,
    "stream": client.config.stream,
}

print("Payload:")
print(json.dumps(payload, indent=2, default=str))

print("\nChecking each field:")
print(f"model type: {type(client.config.model)}, value: {client.config.model}")
print(f"messages type: {type(payload['messages'])}, value: {payload['messages']}")
print(f"temperature type: {type(client.config.temperature)}, value: {client.config.temperature}")
print(f"max_tokens type: {type(client.config.max_tokens)}, value: {client.config.max_tokens}")
print(f"stream type: {type(client.config.stream)}, value: {client.config.stream}")

# Check each message in messages
for i, msg_dict in enumerate(payload['messages']):
    print(f"\nMessage {i} dict: {msg_dict}")
    print(f"Message {i} dict type: {type(msg_dict)}")
    for key, value in msg_dict.items():
        print(f"  {key}: type={type(value)}, value={value!r}")