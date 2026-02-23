"""
Tests for the test framework configuration.
"""

import os
import sys
import pytest
from pathlib import Path


def test_pytest_configuration():
    """Test that pytest is properly configured."""
    # Test that pytest can import our modules
    try:
        from config.config_manager import ConfigManager
        assert ConfigManager is not None
    except ImportError as e:
        pytest.fail(f"Failed to import ConfigManager: {e}")
    
    # Test that we're in test mode
    assert os.environ.get("DIGITAL_COMPANION_TEST_MODE") == "true"
    
    # Test that project root is in path
    project_root = Path(__file__).parent.parent
    assert str(project_root) in sys.path


def test_fixtures(temp_dir, temp_config_dir, clean_environment):
    """Test that pytest fixtures work correctly."""
    # Test temp_dir fixture
    assert temp_dir.exists()
    assert temp_dir.is_dir()
    
    # Test temp_config_dir fixture
    assert temp_config_dir.exists()
    assert temp_config_dir.is_dir()
    assert temp_config_dir.name == "config"
    assert temp_config_dir.parent == temp_dir
    
    # Test clean_environment fixture
    # Should have cleaned test environment variables
    for key in os.environ.keys():
        assert not key.startswith("TEST_"), f"Test environment variable {key} not cleaned"
        assert not key.startswith("DIGITAL_COMPANION_") or key == "DIGITAL_COMPANION_TEST_MODE", \
            f"Digital Companion environment variable {key} not cleaned"


def test_sample_env_file(sample_env_file):
    """Test the sample_env_file fixture."""
    assert sample_env_file.exists()
    
    content = sample_env_file.read_text()
    assert "TEST_KEY=test_value" in content
    assert "NUMBER_KEY=42" in content
    assert "BOOL_KEY=true" in content
    assert "STRING_KEY=hello world" in content


def test_sample_yaml_config(sample_yaml_config):
    """Test the sample_yaml_config fixture."""
    assert sample_yaml_config.exists()
    
    import yaml
    content = yaml.safe_load(sample_yaml_config.read_text())
    
    assert "app" in content
    assert content["app"]["name"] == "Test Digital Companion"
    assert content["app"]["version"] == "1.0.0-test"
    
    assert "memory" in content
    assert content["memory"]["short_term_max_turns"] == 25
    
    assert "persona" in content
    assert content["persona"]["talkativeness"] == 0.5


def test_mock_config_manager(mock_config_manager):
    """Test the mock_config_manager fixture."""
    from config.config_manager import ConfigManager
    assert isinstance(mock_config_manager, ConfigManager)
    
    # Test that it can get configuration values
    app_name = mock_config_manager.get("app.name", "Default Name")
    assert app_name == "Test Digital Companion"
    
    talkativeness = mock_config_manager.get("persona.talkativeness", 0.3)
    assert talkativeness == 0.5


def test_sample_data_fixtures(sample_memory_item, sample_persona_state, sample_skill_metadata):
    """Test sample data fixtures."""
    # Test sample_memory_item
    assert isinstance(sample_memory_item, dict)
    assert sample_memory_item["id"] == "test_memory_001"
    assert sample_memory_item["type"] == "conversation"
    assert "tags" in sample_memory_item
    assert isinstance(sample_memory_item["tags"], list)
    
    # Test sample_persona_state
    assert isinstance(sample_persona_state, dict)
    assert "talkativeness" in sample_persona_state
    assert "warmth" in sample_persona_state
    assert all(0.0 <= value <= 1.0 for value in sample_persona_state.values())
    
    # Test sample_skill_metadata
    assert isinstance(sample_skill_metadata, dict)
    assert sample_skill_metadata["name"] == "test_skill"
    assert sample_skill_metadata["description"] == "A test skill for unit testing"
    assert "tags" in sample_skill_metadata


def test_pytest_markers():
    """Test that pytest markers work."""
    # This test should pass with default markers
    pass


@pytest.mark.slow
def test_slow_marker():
    """Test that slow marker works."""
    # This test is marked as slow
    pass


@pytest.mark.unit
def test_unit_marker():
    """Test that unit marker works."""
    # This test is marked as unit test
    pass


@pytest.mark.skip(reason="Test is skipped for demonstration")
def test_skip_marker():
    """Test that skip marker works."""
    pytest.fail("This test should be skipped")


def test_test_data_dir(test_data_dir):
    """Test the test_data_dir fixture."""
    assert test_data_dir.exists()
    assert test_data_dir.is_dir()
    assert test_data_dir.name == "data"
    assert test_data_dir.parent.name == "tests"


def test_test_utils_module():
    """Test that test utilities can be imported."""
    try:
        from tests.test_utils import create_temp_file, create_temp_dir, assert_dict_contains
        assert create_temp_file is not None
        assert create_temp_dir is not None
        assert assert_dict_contains is not None
    except ImportError as e:
        pytest.fail(f"Failed to import test utilities: {e}")


if __name__ == "__main__":
    # Run tests directly
    pytest.main([__file__, "-v"])