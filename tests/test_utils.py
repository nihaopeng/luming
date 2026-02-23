"""
Test utilities for Digital Companion tests.
"""

import json
import yaml
from pathlib import Path
from typing import Any, Dict, List, Optional
import tempfile
import contextlib


def create_temp_file(content: str, suffix: str = ".txt") -> Path:
    """Create a temporary file with content."""
    with tempfile.NamedTemporaryFile(mode='w', suffix=suffix, delete=False) as f:
        f.write(content)
        return Path(f.name)


def create_temp_dir() -> Path:
    """Create a temporary directory."""
    return Path(tempfile.mkdtemp())


def assert_dict_contains(subset: Dict[str, Any], fullset: Dict[str, Any]) -> None:
    """Assert that subset is contained in fullset."""
    for key, value in subset.items():
        assert key in fullset, f"Key '{key}' not found in fullset"
        if isinstance(value, dict):
            assert_dict_contains(value, fullset[key])
        else:
            assert fullset[key] == value, f"Value mismatch for key '{key}': {fullset[key]} != {value}"


def load_test_data(filename: str) -> Any:
    """Load test data from JSON or YAML file."""
    data_dir = Path(__file__).parent / "data"
    filepath = data_dir / filename
    
    if not filepath.exists():
        raise FileNotFoundError(f"Test data file not found: {filepath}")
    
    if filename.endswith('.json'):
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    elif filename.endswith(('.yaml', '.yml')):
        with open(filepath, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    else:
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()


@contextlib.contextmanager
def temporary_environment(**env_vars):
    """Temporarily set environment variables."""
    original_env = {}
    
    try:
        # Set new environment variables
        for key, value in env_vars.items():
            original_env[key] = os.environ.get(key)
            os.environ[key] = str(value)
        
        yield
        
    finally:
        # Restore original environment variables
        for key, value in original_env.items():
            if value is None:
                if key in os.environ:
                    del os.environ[key]
            else:
                os.environ[key] = value


def create_mock_skill_directory(skill_name: str, skill_content: Dict[str, Any]) -> Path:
    """Create a mock skill directory for testing."""
    temp_dir = create_temp_dir()
    skill_dir = temp_dir / skill_name
    skill_dir.mkdir(exist_ok=True)
    
    # Create SKILL.md
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(f"""---
name: {skill_content.get('name', skill_name)}
description: {skill_content.get('description', 'Test skill')}
version: {skill_content.get('version', '1.0.0')}
---

# {skill_content.get('name', skill_name)}

{skill_content.get('description', 'Test skill')}

## Usage
Test usage instructions.

## Examples
Test examples.
""")
    
    # Create additional files if specified
    for filename, content in skill_content.get('files', {}).items():
        filepath = skill_dir / filename
        filepath.parent.mkdir(parents=True, exist_ok=True)
        filepath.write_text(content)
    
    return skill_dir


import os


class TestLogger:
    """Simple logger for tests."""
    
    def __init__(self, name: str = "test"):
        self.name = name
        self.messages: List[Dict[str, Any]] = []
    
    def debug(self, message: str, **kwargs):
        self._log("DEBUG", message, kwargs)
    
    def info(self, message: str, **kwargs):
        self._log("INFO", message, kwargs)
    
    def warning(self, message: str, **kwargs):
        self._log("WARNING", message, kwargs)
    
    def error(self, message: str, **kwargs):
        self._log("ERROR", message, kwargs)
    
    def _log(self, level: str, message: str, extra: Dict[str, Any]):
        log_entry = {
            "level": level,
            "message": message,
            "extra": extra,
            "timestamp": datetime.now().isoformat()
        }
        self.messages.append(log_entry)
    
    def get_messages(self, level: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get log messages, optionally filtered by level."""
        if level:
            return [msg for msg in self.messages if msg["level"] == level]
        return self.messages
    
    def clear(self):
        """Clear all log messages."""
        self.messages.clear()


from datetime import datetime


def mock_time(monkeypatch, timestamp: str):
    """Mock datetime.now() for testing."""
    from unittest.mock import Mock
    mock_dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
    mock_now = Mock(return_value=mock_dt)
    monkeypatch.setattr('datetime.datetime', Mock(now=mock_now, fromisoformat=datetime.fromisoformat))
    return mock_dt