"""
Tests for Digital Companion configuration.
"""

import tempfile
import pytest
from pathlib import Path
import yaml

from config.companion_config import (
    CompanionConfigSchema,
    ModelProvider,
    StorageType,
    LogLevel,
    DeepSeekConfig,
    MinimaxConfig,
    OllamaConfig,
    ModelConfig,
    MemoryConfig,
    PersonaConfig,
    EventConfig,
    SkillConfig,
    LoggingConfig,
    PathsConfig,
)
from config.companion_config_manager import CompanionConfigManager


class TestCompanionConfigSchema:
    """Test CompanionConfigSchema."""
    
    def test_default_configuration(self):
        """Test creating default configuration."""
        config = CompanionConfigSchema()
        
        assert config.app_name == "Digital Companion"
        assert config.app_version == "0.1.0"
        assert config.language == "en"
        assert config.timezone == "Asia/Shanghai"
        
        # Check subsystem configurations exist
        assert isinstance(config.model, ModelConfig)
        assert isinstance(config.memory, MemoryConfig)
        assert isinstance(config.persona, PersonaConfig)
        assert isinstance(config.event, EventConfig)
        assert isinstance(config.skill, SkillConfig)
        assert isinstance(config.logging, LoggingConfig)
        assert isinstance(config.paths, PathsConfig)
        
        # Check feature flags
        assert config.enable_cli is True
        assert config.enable_notifications is True
        assert config.enable_auto_update is False
        assert config.enable_telemetry is False
    
    def test_custom_configuration(self):
        """Test creating custom configuration."""
        config = CompanionConfigSchema(
            app_name="My Digital Assistant",
            app_version="1.0.0",
            language="zh",
            timezone="America/New_York",
            enable_cli=False,
            enable_notifications=False,
        )
        
        assert config.app_name == "My Digital Assistant"
        assert config.app_version == "1.0.0"
        assert config.language == "zh"
        assert config.timezone == "America/New_York"
        assert config.enable_cli is False
        assert config.enable_notifications is False
    
    def test_model_configuration(self):
        """Test model configuration."""
        config = CompanionConfigSchema()
        
        # Check default provider
        assert config.model.default_provider == ModelProvider.DEEPSEEK
        
        # Check provider configurations
        assert config.model.deepseek.enabled is True
        assert config.model.deepseek.api_base == "https://api.deepseek.com"
        assert config.model.deepseek.model == "deepseek-chat"
        assert config.model.deepseek.temperature == 0.7
        
        assert config.model.minimax.enabled is False
        assert config.model.ollama.enabled is False
    
    def test_memory_configuration(self):
        """Test memory configuration."""
        config = CompanionConfigSchema()
        
        assert config.memory.storage_type == StorageType.CHROMADB
        assert config.memory.short_term_capacity == 100
        assert config.memory.long_term_collection == "digital_companion_memories"
        assert config.memory.embedding_model == "all-MiniLM-L6-v2"
        assert config.memory.similarity_threshold == 0.7
        assert config.memory.max_retrieve == 10
        assert config.memory.autosave_interval == 300
    
    def test_persona_configuration(self):
        """Test persona configuration."""
        config = CompanionConfigSchema()
        
        assert len(config.persona.default_traits) == 2
        assert "friendly" in [t.value for t in config.persona.default_traits]
        assert "supportive" in [t.value for t in config.persona.default_traits]
        assert "You are a helpful digital companion" in config.persona.default_system_prompt
        assert config.persona.allow_dynamic_persona is True
        assert config.persona.max_personas == 10
    
    def test_event_configuration(self):
        """Test event configuration."""
        config = CompanionConfigSchema()
        
        assert config.event.max_event_history == 1000
        assert config.event.enable_event_persistence is True
        assert config.event.event_retention_days == 30
    
    def test_skill_configuration(self):
        """Test skill configuration."""
        config = CompanionConfigSchema()
        
        # Check path contains expected directory (handle both forward and backslashes)
        skills_path = str(config.skill.skills_directory)
        assert any(part in skills_path for part in [".digital-companion", "digital-companion"])
        assert "skills" in skills_path.lower()
        
        assert config.skill.auto_discovery is True
        assert config.skill.discovery_interval == 60
        assert config.skill.max_skill_execution_time == 30
        assert config.skill.enable_skill_caching is True
        assert config.skill.cache_ttl == 300
    
    def test_logging_configuration(self):
        """Test logging configuration."""
        config = CompanionConfigSchema()
        
        assert config.logging.level == LogLevel.INFO
        assert "asctime" in config.logging.format
        assert "levelname" in config.logging.format
        
        # Check path contains expected directory (handle both forward and backslashes)
        log_path = str(config.logging.file_path)
        assert any(part in log_path for part in [".digital-companion", "digital-companion"])
        assert "logs" in log_path.lower()
        
        assert config.logging.max_file_size == 10 * 1024 * 1024
        assert config.logging.backup_count == 5
        assert config.logging.enable_console is True
    
    def test_paths_configuration(self):
        """Test paths configuration."""
        config = CompanionConfigSchema()
        
        # Check paths contain expected directories (handle both forward and backslashes)
        base_dir = str(config.paths.base_data_dir)
        config_dir = str(config.paths.config_dir)
        cache_dir = str(config.paths.cache_dir)
        temp_dir = str(config.paths.temp_dir)
        
        assert any(part in base_dir for part in [".digital-companion", "digital-companion"])
        assert any(part in config_dir for part in [".digital-companion", "digital-companion"])
        assert "config" in config_dir.lower()
        assert any(part in cache_dir for part in [".digital-companion", "digital-companion"])
        assert "cache" in cache_dir.lower()
        assert any(part in temp_dir for part in [".digital-companion", "digital-companion"])
        assert "temp" in temp_dir.lower()
    
    def test_config_serialization(self):
        """Test configuration serialization to dict and JSON."""
        config = CompanionConfigSchema()
        
        # Test dict conversion
        config_dict = config.dict()
        assert isinstance(config_dict, dict)
        assert config_dict["app_name"] == "Digital Companion"
        assert "model" in config_dict
        assert "memory" in config_dict
        
        # Test JSON conversion
        config_json = config.model_dump_json()
        assert isinstance(config_json, str)
        assert "Digital Companion" in config_json
        
        # Test that we can recreate from dict
        config_from_dict = CompanionConfigSchema(**config_dict)
        assert config_from_dict.app_name == config.app_name
        assert config_from_dict.app_version == config.app_version


class TestCompanionConfigManager:
    """Test CompanionConfigManager."""
    
    def test_create_manager_with_temp_dir(self):
        """Test creating manager with temporary directory."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_dir = Path(temp_dir) / "config"
            config_dir.mkdir()
            
            manager = CompanionConfigManager(config_dir=config_dir)
            
            # Check that manager was created
            assert isinstance(manager, CompanionConfigManager)
            assert manager.config_dir == config_dir
            
            # Check that companion config was loaded
            companion_config = manager.get_companion_config()
            assert isinstance(companion_config, CompanionConfigSchema)
            assert companion_config.app_name == "Digital Companion"
    
    def test_get_subsystem_configs(self):
        """Test getting subsystem configurations."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_dir = Path(temp_dir) / "config"
            config_dir.mkdir()
            
            manager = CompanionConfigManager(config_dir=config_dir)
            
            # Test getting subsystem configs
            model_config = manager.get_model_config()
            assert isinstance(model_config, dict)
            assert "default_provider" in model_config
            
            memory_config = manager.get_memory_config()
            assert isinstance(memory_config, dict)
            assert "storage_type" in memory_config
            
            persona_config = manager.get_persona_config()
            assert isinstance(persona_config, dict)
            assert "default_traits" in persona_config
            
            event_config = manager.get_event_config()
            assert isinstance(event_config, dict)
            assert "max_event_history" in event_config
            
            skill_config = manager.get_skill_config()
            assert isinstance(skill_config, dict)
            assert "skills_directory" in skill_config
            
            logging_config = manager.get_logging_config()
            assert isinstance(logging_config, dict)
            assert "level" in logging_config
            
            paths_config = manager.get_paths_config()
            assert isinstance(paths_config, dict)
            assert "base_data_dir" in paths_config
    
    def test_update_configuration(self):
        """Test updating configuration."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_dir = Path(temp_dir) / "config"
            config_dir.mkdir()
            
            manager = CompanionConfigManager(config_dir=config_dir)
            
            # Update configuration
            updates = {
                "app_name": "Updated Assistant",
                "app_version": "2.0.0",
                "enable_cli": False,
                "model": {
                    "default_provider": "ollama",
                    "ollama": {
                        "enabled": True,
                        "model": "llama3"
                    }
                }
            }
            
            success = manager.update_companion_config(updates)
            assert success is True
            
            # Verify updates
            updated_config = manager.get_companion_config()
            assert updated_config.app_name == "Updated Assistant"
            assert updated_config.app_version == "2.0.0"
            assert updated_config.enable_cli is False
            assert updated_config.model.default_provider == ModelProvider.OLLAMA
            assert updated_config.model.ollama.enabled is True
            assert updated_config.model.ollama.model == "llama3"
    
    def test_save_and_load_configuration(self):
        """Test saving and loading configuration from file."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_dir = Path(temp_dir) / "config"
            config_dir.mkdir()
            
            # Create initial manager
            manager1 = CompanionConfigManager(config_dir=config_dir)
            
            # Update configuration
            updates = {
                "app_name": "Test Assistant",
                "app_version": "1.5.0",
                "language": "ja",
            }
            manager1.update_companion_config(updates)
            
            # Save configuration
            config_file = config_dir / "test_config.yaml"
            manager1.save_companion_config(config_file)
            
            # Verify file was created
            assert config_file.exists()
            
            # Load configuration from file
            with open(config_file, 'r', encoding='utf-8') as f:
                saved_config = yaml.safe_load(f)
            
            assert saved_config["app_name"] == "Test Assistant"
            assert saved_config["app_version"] == "1.5.0"
            assert saved_config["language"] == "ja"
    
    def test_create_default_config_files(self):
        """Test creating default configuration files."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_dir = Path(temp_dir) / "config"
            config_dir.mkdir()
            
            manager = CompanionConfigManager(config_dir=config_dir)
            
            # Create default files
            manager.create_default_config_files()
            
            # Check that files were created
            env_example = config_dir / ".env.example"
            config_example = config_dir / "config.yaml.example"
            
            assert env_example.exists()
            assert config_example.exists()
            
            # Check .env.example content
            with open(env_example, 'r', encoding='utf-8') as f:
                env_content = f.read()
            
            assert "Digital Companion Environment Variables" in env_content
            assert "DC_DEEPSEEK_API_KEY" in env_content
            
            # Check config.yaml.example content
            with open(config_example, 'r', encoding='utf-8') as f:
                config_content = yaml.safe_load(f)
            
            assert config_content["app_name"] == "Digital Companion"
            assert "model" in config_content
    
    def test_validate_configuration(self):
        """Test configuration validation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_dir = Path(temp_dir) / "config"
            config_dir.mkdir()
            
            manager = CompanionConfigManager(config_dir=config_dir)
            
            # Default configuration should be valid
            assert manager.validate_companion_config() is True
            
            # Create invalid configuration
            invalid_config = {
                "model": {
                    "default_provider": "invalid_provider"  # Invalid provider
                }
            }
            
            # Update settings directly (bypassing validation)
            manager.settings.update(invalid_config)
            
            # Validation should fail
            assert manager.validate_companion_config() is False
    
    def test_singleton_instance(self):
        """Test singleton instance functionality."""
        from config.companion_config_manager import get_companion_config
        
        with tempfile.TemporaryDirectory() as temp_dir:
            config_dir = Path(temp_dir) / "config"
            config_dir.mkdir()
            
            # Get first instance
            manager1 = get_companion_config(config_dir=config_dir)
            assert isinstance(manager1, CompanionConfigManager)
            
            # Get second instance (should be the same)
            manager2 = get_companion_config(config_dir=config_dir)
            assert manager2 is manager1  # Same instance
            
            # Get with different parameters (should still return same instance)
            manager3 = get_companion_config(
                config_dir=config_dir,
                env_file=config_dir / ".env",
                config_file=config_dir / "config.yaml"
            )
            assert manager3 is manager1  # Still same instance