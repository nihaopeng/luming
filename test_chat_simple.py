#!/usr/bin/env python3
"""
Simple test to verify chat command structure works.
"""

from interaction.cli.main import DigitalCompanionCLI

def test_chat_structure():
    """Test chat functionality structure without actually calling API."""
    print("Testing chat command structure...")
    
    try:
        # Create CLI instance
        cli = DigitalCompanionCLI()
        
        print(f"\nCLI initialized successfully")
        print(f"Model client: {cli.model_client}")
        print(f"Model config provider: {cli.config.model.default_provider}")
        print(f"DeepSeek API key configured: {bool(cli.config.model.deepseek.api_key)}")
        print(f"Skills discovered: {len(cli.skill_registry._skills)}")
        
        # Check if basic components are working
        issues = []
        
        if not cli.model_client:
            issues.append("Model client not initialized")
        
        if not cli.config.model.deepseek.api_key:
            issues.append("DeepSeek API key not configured")
        
        if len(cli.skill_registry._skills) < 3:  # Should have at least 3 built-in skills
            issues.append(f"Not enough skills registered: {len(cli.skill_registry._skills)}")
        
        if issues:
            print(f"\nIssues found:")
            for issue in issues:
                print(f"  - {issue}")
            return False
        else:
            print("\n✓ Chat command structure looks good!")
            print("  Note: Actual API call not tested to avoid network dependency")
            return True
            
    except Exception as e:
        print(f"\n✗ Error testing chat command structure: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_chat_structure()
    exit(0 if success else 1)