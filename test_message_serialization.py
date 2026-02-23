#!/usr/bin/env python3
"""Test Message serialization."""

from interaction.models import Message, MessageRole
import json

# Create a Message object
msg = Message(role=MessageRole.USER, content="Hello, world!")
print(f"Message object: {msg}")
print(f"Message type: {type(msg)}")

# Test to_dict() method
msg_dict = msg.to_dict()
print(f"\nto_dict() result: {msg_dict}")
print(f"to_dict() type: {type(msg_dict)}")

# Test JSON serialization
try:
    json_str = json.dumps(msg_dict)
    print(f"\nJSON serialization successful: {json_str}")
except Exception as e:
    print(f"\nJSON serialization failed: {e}")

# Test direct JSON serialization of Message object
try:
    json_str = json.dumps(msg)
    print(f"\nDirect JSON serialization successful: {json_str}")
except Exception as e:
    print(f"\nDirect JSON serialization failed: {e}")

# Test with more complex message
msg2 = Message(
    role=MessageRole.SYSTEM,
    content="You are a helpful assistant.",
    name="system"
)
print(f"\nComplex message dict: {msg2.to_dict()}")