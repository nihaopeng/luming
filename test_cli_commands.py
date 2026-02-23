#!/usr/bin/env python3
"""
Test CLI commands directly.
"""

import sys
import os
import io
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from interaction.cli.main import DigitalCompanionCLI

def test_commands():
    """Test CLI commands."""
    print("Testing CLI commands...")
    
    # Create CLI instance
    cli = DigitalCompanionCLI()
    
    print("\n=== Testing skills command ===")
    
    # Test skills command
    with patch('sys.stdout', new=io.StringIO()) as fake_out:
        cli.onecmd("skills")
        output = fake_out.getvalue()
        print("Skills command output:")
        print(output)
    
    print("\n=== Testing memory command ===")
    
    # Test memory command
    with patch('sys.stdout', new=io.StringIO()) as fake_out:
        cli.onecmd("memory")
        output = fake_out.getvalue()
        print("Memory command output:")
        print(output)
    
    print("\n=== Testing persona command ===")
    
    # Test persona command
    with patch('sys.stdout', new=io.StringIO()) as fake_out:
        cli.onecmd("persona")
        output = fake_out.getvalue()
        print("Persona command output:")
        print(output)
    
    print("\n=== Testing config command ===")
    
    # Test config command
    with patch('sys.stdout', new=io.StringIO()) as fake_out:
        cli.onecmd("config")
        output = fake_out.getvalue()
        print("Config command output:")
        print(output)
    
    print("\n=== Testing help command ===")
    
    # Test help command
    with patch('sys.stdout', new=io.StringIO()) as fake_out:
        cli.onecmd("help")
        output = fake_out.getvalue()
        print("Help command output (first 500 chars):")
        print(output[:500])

if __name__ == "__main__":
    test_commands()