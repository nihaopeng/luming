"""
Enhanced configuration manager for Digital Companion.

This manager extends the base ConfigManager with Digital Companion
specific configuration and utilities.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

from .companion_config import CompanionConfigSchema
from .config_manager import ConfigManager as BaseConfigManager


logger = logging.getLogger(__name__)


class CompanionConfigManager(BaseConfigManager):
    """
    Digital Companion specific configuration manager.
    
    Extends the base ConfigManager with:
    - Digital Companion specific configuration schema
    - Convenience methods for subsystem configurations
    - Environment variable mapping for companion settings
    """
    
    def __init__(
        self,
        config_dir: Union[str, Path],
        env_file: Optional[Union[str, Path]] = None,
        config_file: Optional[Union[str, Path]] = None,
    ):
        """
        Initialize Digital Companion configuration manager.
        
        Args:
            config_dir: Configuration directory path
            env_file: Environment file path (default: config_dir/.env)
            config_file: Configuration file path (default: config_dir/config.yaml)
        """
        super().__init__(config_dir, env_file, config_file)
        
        # Load Digital Companion specific configuration
        self.companion_schema: Optional[CompanionConfigSchema] = None
        self._load_companion_config()
    
    def _load_companion_config(self) -> None:
        """Load Digital Companion specific configuration."""
        try:
            # Convert settings to companion schema
            self.companion_schema = CompanionConfigSchema(**self.settings)
            logger.debug("Digital Companion configuration loaded successfully")
        except Exception as e:
            logger.warning(f"Failed to load Digital Companion configuration: {e}")
            # Use default configuration
            self.companion_schema = CompanionConfigSchema()
            logger.info("Using default Digital Companion configuration")
    
    def _apply_env_overrides(self) -> None:
        """
        Apply environment variable overrides to configuration.
        
        Overrides the base method to handle Digital Companion specific
        environment variables.
        """
        # First call parent method to handle base environment variables
        super()._apply_env_overrides()
        
        # Apply Digital Companion specific environment variables
        companion_env_config = {}
        
        for key, value in self.env_vars.items():
            if key.startswith("DC_"):
                # Remove DC_ prefix and convert to nested keys
                config_key = key[len("DC_"):].lower()
                self._set_nested_value(companion_env_config, config_key, value)
        
        # Merge companion environment config into settings
        self._deep_merge(self.settings, companion_env_config)
    
    def get_companion_config(self) -> CompanionConfigSchema:
        """
        Get Digital Companion configuration.
        
        Returns:
            CompanionConfigSchema instance
        """
        if self.companion_schema is None:
            self._load_companion_config()
        return self.companion_schema
    
    def get_model_config(self) -> Dict[str, Any]:
        """
        Get model configuration.
        
        Returns:
            Model configuration dictionary
        """
        companion_config = self.get_companion_config()
        return companion_config.model.dict()
    
    def get_memory_config(self) -> Dict[str, Any]:
        """
        Get memory configuration.
        
        Returns:
            Memory configuration dictionary
        """
        companion_config = self.get_companion_config()
        return companion_config.memory.dict()
    
    def get_persona_config(self) -> Dict[str, Any]:
        """
        Get persona configuration.
        
        Returns:
            Persona configuration dictionary
        """
        companion_config = self.get_companion_config()
        return companion_config.persona.dict()
    
    def get_event_config(self) -> Dict[str, Any]:
        """
        Get event configuration.
        
        Returns:
            Event configuration dictionary
        """
        companion_config = self.get_companion_config()
        return companion_config.event.dict()
    
    def get_skill_config(self) -> Dict[str, Any]:
        """
        Get skill configuration.
        
        Returns:
            Skill configuration dictionary
        """
        companion_config = self.get_companion_config()
        return companion_config.skill.dict()
    
    def get_logging_config(self) -> Dict[str, Any]:
        """
        Get logging configuration.
        
        Returns:
            Logging configuration dictionary
        """
        companion_config = self.get_companion_config()
        return companion_config.logging.dict()
    
    def get_paths_config(self) -> Dict[str, Any]:
        """
        Get paths configuration.
        
        Returns:
            Paths configuration dictionary
        """
        companion_config = self.get_companion_config()
        return companion_config.paths.dict()
    
    def update_companion_config(self, updates: Dict[str, Any]) -> bool:
        """
        Update Digital Companion configuration.
        
        Args:
            updates: Dictionary of configuration updates
            
        Returns:
            True if update successful
        """
        try:
            # Get current configuration as dict
            current_config = self.get_companion_config().dict()
            
            # Apply updates
            self._deep_merge(current_config, updates)
            
            # Validate and update schema
            self.companion_schema = CompanionConfigSchema(**current_config)
            
            # Update settings for persistence
            self._deep_merge(self.settings, updates)
            
            logger.info("Digital Companion configuration updated successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to update Digital Companion configuration: {e}")
            return False
    
    def save_companion_config(self, file_path: Optional[Union[str, Path]] = None) -> None:
        """
        Save Digital Companion configuration to file.
        
        Args:
            file_path: Path to save configuration (defaults to config_file)
        """
        if file_path is None:
            file_path = self.config_file
        
        # Ensure we have the latest configuration
        companion_config = self.get_companion_config()
        
        # Convert to dictionary
        config_dict = companion_config.dict()
        
        # Save to file
        self._save_config_to_file(config_dict, file_path)
    
    def _save_config_to_file(self, config_dict: Dict[str, Any], file_path: Union[str, Path]) -> None:
        """
        Save configuration dictionary to file.
        
        Args:
            config_dict: Configuration dictionary
            file_path: Path to save configuration
        """
        file_path = Path(file_path)
        
        # Create directory if it doesn't exist
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Determine file format based on extension
        if file_path.suffix.lower() in ['.yaml', '.yml']:
            import yaml
            with open(file_path, 'w', encoding='utf-8') as f:
                yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)
        elif file_path.suffix.lower() == '.json':
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, indent=2, ensure_ascii=False)
        else:
            # Default to YAML
            import yaml
            with open(file_path.with_suffix('.yaml'), 'w', encoding='utf-8') as f:
                yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)
        
        logger.info(f"Digital Companion configuration saved to {file_path}")
    
    def validate_companion_config(self) -> bool:
        """
        Validate Digital Companion configuration.
        
        Returns:
            True if configuration is valid
        """
        try:
            CompanionConfigSchema(**self.settings)
            return True
        except Exception:
            return False
    
    def create_default_config_files(self) -> None:
        """
        Create default configuration files if they don't exist.
        """
        # Create .env.example if it doesn't exist
        env_example = self.config_dir / ".env.example"
        if not env_example.exists():
            self._create_env_example(env_example)
        
        # Create config.yaml.example if it doesn't exist
        config_example = self.config_dir / "config.yaml.example"
        if not config_example.exists():
            self._create_config_example(config_example)
    
    def _create_env_example(self, file_path: Path) -> None:
        """Create .env.example file with default environment variables."""
        env_content = """# Digital Companion Environment Variables
# Copy this file to .env and fill in your API keys

# DeepSeek API (provided for testing)
DC_DEEPSEEK_API_KEY=sk-1f85de5d4cca4d66a0f6d659864bac81
DC_DEEPSEEK_API_BASE=https://api.deepseek.com

# Minimax API (optional)
# DC_MINIMAX_API_KEY=your_minimax_api_key_here

# Ollama configuration (optional)
# DC_OLLAMA_BASE_URL=http://localhost:11434
# DC_OLLAMA_MODEL=llama2

# Application settings
DC_APP_NAME="Digital Companion"
DC_APP_VERSION="0.1.0"
DC_LANGUAGE="en"
DC_TIMEZONE="Asia/Shanghai"

# Logging
DC_LOGGING_LEVEL="INFO"
DC_LOGGING_FILE_PATH="~/.digital-companion/logs/digital-companion.log"

# Feature flags
DC_ENABLE_CLI="true"
DC_ENABLE_NOTIFICATIONS="true"
DC_ENABLE_AUTO_UPDATE="false"
DC_ENABLE_TELEMETRY="false"
"""
        
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(env_content)
        
        logger.info(f"Created environment example file: {file_path}")
    
    def _create_config_example(self, file_path: Path) -> None:
        """Create config.yaml.example file with default configuration."""
        # Get default configuration
        default_config = CompanionConfigSchema()
        
        # Convert to dictionary
        config_dict = default_config.dict()
        
        # Save to YAML
        import yaml
        with open(file_path, 'w', encoding='utf-8') as f:
            yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)
        
        logger.info(f"Created configuration example file: {file_path}")


# Singleton instance for easy access
_companion_config_instance: Optional[CompanionConfigManager] = None


def get_companion_config(
    config_dir: Optional[Union[str, Path]] = None,
    env_file: Optional[Union[str, Path]] = None,
    config_file: Optional[Union[str, Path]] = None,
) -> CompanionConfigManager:
    """
    Get or create Digital Companion configuration manager instance.
    
    Args:
        config_dir: Configuration directory path
        env_file: Environment file path
        config_file: Configuration file path
        
    Returns:
        CompanionConfigManager instance
    """
    global _companion_config_instance
    
    if _companion_config_instance is None:
        if config_dir is None:
            # Default to current directory
            config_dir = Path.cwd() / "config"
        
        _companion_config_instance = CompanionConfigManager(
            config_dir=config_dir,
            env_file=env_file,
            config_file=config_file,
        )
    
    return _companion_config_instance


def get_default_config() -> CompanionConfigSchema:
    """
    Get default Digital Companion configuration.
    
    Returns:
        Default CompanionConfigSchema instance
    """
    return CompanionConfigSchema()