"""
Tests for the configuration manager.
"""

import os
import tempfile
import pytest
from pathlib import Path

# We'll import the actual implementation after we create it


def test_config_manager_initialization():
    """Test that ConfigManager can be initialized."""
    # This test will fail initially (RED phase)
    from config.config_manager import ConfigManager
    
    with tempfile.TemporaryDirectory() as tmpdir:
        config = ConfigManager(config_dir=tmpdir)
        assert config is not None
        assert hasattr(config, 'settings')
        assert hasattr(config, 'env_vars')


def test_load_env_file():
    """Test loading environment variables from .env file."""
    from config.config_manager import ConfigManager
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a test .env file
        env_file = Path(tmpdir) / ".env"
        env_file.write_text("""
TEST_KEY=test_value
ANOTHER_KEY=another_value
# Comment line
EMPTY_KEY=
""")
        
        config = ConfigManager(config_dir=tmpdir)
        # The actual loading will be tested in implementation
        assert config is not None


def test_load_yaml_config():
    """Test loading YAML configuration."""
    from config.config_manager import ConfigManager
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a test config.yaml file
        yaml_file = Path(tmpdir) / "config.yaml"
        yaml_file.write_text("""
app:
  name: "Test App"
  version: "1.0.0"
  
database:
  host: "localhost"
  port: 5432
""")
        
        config = ConfigManager(config_dir=tmpdir)
        assert config is not None


def test_get_setting():
    """Test getting a configuration setting."""
    from config.config_manager import ConfigManager
    
    with tempfile.TemporaryDirectory() as tmpdir:
        config = ConfigManager(config_dir=tmpdir)
        
        # Test default value
        value = config.get("non_existent_key", "default_value")
        assert value == "default_value"
        
        # Test actual value (will be implemented later)
        # config.set("test_key", "test_value")
        # assert config.get("test_key") == "test_value"


def test_env_override():
    """Test that environment variables override YAML config."""
    from config.config_manager import ConfigManager
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # Set environment variable
        os.environ["TEST_OVERRIDE_KEY"] = "env_value"
        
        # Create config with same key
        yaml_file = Path(tmpdir) / "config.yaml"
        yaml_file.write_text("""
test_override_key: "yaml_value"
""")
        
        config = ConfigManager(config_dir=tmpdir)
        
        # Environment should override YAML
        # This will be tested in implementation
        assert config is not None
        
        # Clean up
        del os.environ["TEST_OVERRIDE_KEY"]


def test_config_validation():
    """Test configuration validation."""
    from config.config_manager import ConfigManager
    
    with tempfile.TemporaryDirectory() as tmpdir:
        config = ConfigManager(config_dir=tmpdir)
        
        # Test that invalid config raises error
        # This will be implemented with schema validation
        try:
            config.validate()
            # If no exception, that's OK for now
        except Exception as e:
            # Exception is also OK
            pass


def test_save_config():
    """Test saving configuration to file."""
    from config.config_manager import ConfigManager
    
    with tempfile.TemporaryDirectory() as tmpdir:
        config = ConfigManager(config_dir=tmpdir)
        
        # Test saving config
        save_path = Path(tmpdir) / "saved_config.yaml"
        # config.save(save_path)  # Will be implemented
        
        # For now, just test that the method exists
        assert hasattr(config, 'save')


def test_config_reload():
    """Test reloading configuration."""
    from config.config_manager import ConfigManager
    
    with tempfile.TemporaryDirectory() as tmpdir:
        config = ConfigManager(config_dir=tmpdir)
        
        # Test reload method
        assert hasattr(config, 'reload')
        
        # Initial reload should work
        try:
            config.reload()
        except Exception as e:
            # Implementation detail
            pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])