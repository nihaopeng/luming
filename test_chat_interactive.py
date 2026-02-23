#!/usr/bin/env python3
"""
Test chat command interactively.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from interaction.cli.main import DigitalCompanionCLI
import time

def test_chat():
    """Test chat command."""
    print("Starting Digital Companion CLI...")
    cli = DigitalCompanionCLI()
    
    print("\n=== Testing chat command ===")
    
    # Test simple chat
    print("Sending chat: 'Hello, how are you?'")
    try:
        # We need to simulate the chat command
        # The CLI expects input from stdin, but we can call the method directly
        response = cli._handle_chat("Hello, how are you?")
        print(f"Response: {response}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n=== Testing skills command ===")
    
    # Test skills list
    print("Listing skills...")
    try:
        skills_response = cli._handle_skills("")
        print(f"Skills response: {skills_response}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_chat()