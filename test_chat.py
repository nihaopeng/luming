#!/usr/bin/env python3
"""
Test chat command with DeepSeek API.
"""

import asyncio
from interaction.cli.main import DigitalCompanionCLI

async def test_chat():
    """Test chat functionality."""
    print("Testing chat command with DeepSeek API...")
    
    try:
        # Create CLI instance
        cli = DigitalCompanionCLI()
        
        # Test a simple chat message
        print("\nSending test message: 'Hello, how are you?'")
        response = cli._process_chat_message("Hello, how are you?")
        
        print(f"\nResponse: {response}")
        
        # Check if response is not empty
        if response and len(response) > 0:
            print("\n✓ Chat command works!")
            return True
        else:
            print("\n✗ Chat command returned empty response")
            return False
            
    except Exception as e:
        print(f"\n✗ Error testing chat command: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    # Run async test
    success = asyncio.run(test_chat())
    exit(0 if success else 1)