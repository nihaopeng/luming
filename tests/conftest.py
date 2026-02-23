"""
Pytest configuration and fixtures for Digital Companion tests.
"""

import os
import sys
import tempfile
import pytest
from pathlib import Path
from typing import Generator, Dict, Any

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


@pytest.fixture(scope="session")
def project_root_path() -> Path:
    """Return the project root directory."""
    return project_root


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def temp_config_dir(temp_dir: Path) -> Path:
    """Create a temporary directory for configuration tests."""
    config_dir = temp_dir / "config"
    config_dir.mkdir(exist_ok=True)
    return config_dir


@pytest.fixture
def sample_env_file(temp_config_dir: Path) -> Path:
    """Create a sample .env file for testing."""
    env_file = temp_config_dir / ".env"
    env_file.write_text("""
# Test environment variables
TEST_KEY=test_value
NUMBER_KEY=42
BOOL_KEY=true
STRING_KEY=hello world
""")
    return env_file


@pytest.fixture
def sample_yaml_config(temp_config_dir: Path) -> Path:
    """Create a sample YAML configuration file for testing."""
    yaml_file = temp_config_dir / "config.yaml"
    yaml_file.write_text("""
app:
  name: "Test Digital Companion"
  version: "1.0.0-test"
  description: "Test configuration for unit tests"
  
memory:
  short_term_max_turns: 25
  short_term_compress_threshold: 20
  
persona:
  talkativeness: 0.5
  warmth: 0.6
  humor: 0.3
""")
    return yaml_file


@pytest.fixture
def mock_config_manager(temp_config_dir: Path, sample_env_file: Path, sample_yaml_config: Path):
    """Create a mock ConfigManager for testing."""
    from config.config_manager import ConfigManager
    
    # Ensure files exist
    sample_env_file.touch(exist_ok=True)
    sample_yaml_config.touch(exist_ok=True)
    
    return ConfigManager(config_dir=temp_config_dir)


@pytest.fixture
def clean_environment():
    """Clean environment variables before and after test."""
    original_env = os.environ.copy()
    
    # Remove test environment variables
    for key in list(os.environ.keys()):
        if key.startswith("TEST_") or key.startswith("DIGITAL_COMPANION_"):
            del os.environ[key]
    
    yield
    
    # Restore original environment
    os.environ.clear()
    os.environ.update(original_env)


@pytest.fixture(scope="session")
def test_data_dir() -> Path:
    """Return the test data directory."""
    data_dir = project_root / "tests" / "data"
    data_dir.mkdir(exist_ok=True, parents=True)
    return data_dir


@pytest.fixture
def sample_memory_item() -> Dict[str, Any]:
    """Return a sample memory item for testing."""
    return {
        "id": "test_memory_001",
        "type": "conversation",
        "summary": "Test conversation about the weather",
        "content": "User asked about weather, assistant provided forecast",
        "tags": ["weather", "conversation", "test"],
        "importance": 0.7,
        "timestamp": "2024-01-15T10:30:00Z"
    }


@pytest.fixture
def sample_persona_state() -> Dict[str, float]:
    """Return a sample persona state for testing."""
    return {
        "talkativeness": 0.3,
        "warmth": 0.4,
        "humor": 0.2,
        "strictness": 0.3,
        "proactivity": 0.4,
        "formality": 0.5,
        "emotionality": 0.3
    }


@pytest.fixture
def sample_skill_metadata() -> Dict[str, Any]:
    """Return sample skill metadata for testing."""
    return {
        "name": "test_skill",
        "description": "A test skill for unit testing",
        "version": "1.0.0",
        "author": "Test Author",
        "tags": ["test", "utility"],
        "entry_point": "test_skill.main"
    }


# Hook for test collection
def pytest_collection_modifyitems(config, items):
    """Modify test items during collection."""
    # Add custom markers or modify test items here
    pass


# Hook for test reporting
def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Add custom summary to terminal output."""
    if exitstatus == 0:
        terminalreporter.write_sep("=", "All tests passed!", green=True)
    else:
        terminalreporter.write_sep("=", "Some tests failed", red=True)


# Configure logging for tests
def pytest_configure(config):
    """Configure pytest."""
    # Set environment variable for test mode
    os.environ["DIGITAL_COMPANION_TEST_MODE"] = "true"
    
    # Configure logging
    import logging
    logging.basicConfig(
        level=logging.WARNING,  # Reduce noise during tests
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )


def pytest_unconfigure(config):
    """Clean up after pytest."""
    # Clean up environment variable
    if "DIGITAL_COMPANION_TEST_MODE" in os.environ:
        del os.environ["DIGITAL_COMPANION_TEST_MODE"]