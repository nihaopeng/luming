"""
Configuration manager for Digital Companion.
Handles loading and merging of environment variables and YAML configuration.
"""

import os
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union
from dataclasses import dataclass, field
from functools import lru_cache

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)


class AppConfig(BaseModel):
    """Application configuration schema."""
    name: str = "Digital Companion"
    version: str = "0.1.0"
    description: str = "A digital companion and assistant system"
    language: str = "en"
    timezone: str = "Asia/Shanghai"
    autosave_interval: int = 300


class ModelConfig(BaseModel):
    """LLM model configuration schema."""
    enabled: bool = True
    model: str = ""
    temperature: float = 0.7
    max_tokens: int = 2000


class MemoryConfig(BaseModel):
    """Memory system configuration schema."""
    short_term_max_turns: int = 20
    short_term_compress_threshold: int = 15
    short_term_compress_ratio: float = 0.7
    long_term_collection_name: str = "digital_companion_memory"
    long_term_embedding_model: str = "all-MiniLM-L6-v2"
    long_term_similarity_threshold: float = 0.7
    long_term_max_retrieve: int = 10


class PersonaConfig(BaseModel):
    """Persona system configuration schema."""
    talkativeness: float = 0.3
    warmth: float = 0.4
    humor: float = 0.2
    strictness: float = 0.3
    proactivity: float = 0.4
    formality: float = 0.5
    emotionality: float = 0.3
    adjustment_rate: float = 0.1
    max_adjustment: float = 0.05


class ConfigSchema(BaseModel):
    """Main configuration schema."""
    app: AppConfig = field(default_factory=AppConfig)
    models: Dict[str, ModelConfig] = field(default_factory=dict)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    persona: PersonaConfig = field(default_factory=PersonaConfig)
    
    # Additional configuration sections can be added here


@dataclass
class ConfigManager:
    """
    Manages configuration loading, validation, and access.
    
    Configuration sources (in order of precedence):
    1. Environment variables (highest)
    2. YAML configuration file
    3. Default values (lowest)
    """
    
    config_dir: Path
    env_file: Optional[Path] = None
    config_file: Optional[Path] = None
    
    def __post_init__(self):
        """Initialize configuration manager."""
        self.config_dir = Path(self.config_dir)
        
        # Set default file paths if not provided
        if self.env_file is None:
            self.env_file = self.config_dir / ".env"
        
        if self.config_file is None:
            self.config_file = self.config_dir / "config.yaml"
        
        # Load configuration
        self.env_vars: Dict[str, str] = {}
        self.settings: Dict[str, Any] = {}
        self.schema: Optional[ConfigSchema] = None
        
        self._load_configuration()
    
    def _load_configuration(self) -> None:
        """Load configuration from all sources."""
        try:
            # 1. Load environment variables from .env file
            self._load_env_file()
            
            # 2. Load YAML configuration
            self._load_yaml_config()
            
            # 3. Merge with environment variable overrides
            self._apply_env_overrides()
            
            # 4. Validate configuration
            self._validate_config()
            
            logger.info(f"Configuration loaded from {self.config_dir}")
            
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")
            # Use default configuration
            self._use_defaults()
    
    def _load_env_file(self) -> None:
        """Load environment variables from .env file."""
        if self.env_file.exists():
            load_dotenv(self.env_file, override=True)
            logger.debug(f"Loaded environment variables from {self.env_file}")
        
        # Store environment variables
        self.env_vars = dict(os.environ)
    
    def _load_yaml_config(self) -> None:
        """Load YAML configuration file."""
        if self.config_file.exists():
            with open(self.config_file, 'r', encoding='utf-8') as f:
                self.settings = yaml.safe_load(f) or {}
            logger.debug(f"Loaded YAML configuration from {self.config_file}")
        else:
            logger.warning(f"Configuration file not found: {self.config_file}")
            self.settings = {}
    
    def _apply_env_overrides(self) -> None:
        """Apply environment variable overrides to configuration."""
        # Convert environment variables to nested dict structure
        env_config = {}
        
        for key, value in self.env_vars.items():
            if key.startswith("DIGITAL_COMPANION_"):
                # Remove prefix and convert to nested keys
                config_key = key[len("DIGITAL_COMPANION_"):].lower()
                self._set_nested_value(env_config, config_key, value)
        
        # Merge environment config into settings (environment overrides YAML)
        self._deep_merge(self.settings, env_config)
    
    def _set_nested_value(self, config_dict: Dict, key_path: str, value: Any) -> None:
        """Set a value in a nested dictionary using dot notation."""
        keys = key_path.split('_')
        current = config_dict
        
        for i, key in enumerate(keys[:-1]):
            if key not in current:
                current[key] = {}
            current = current[key]
        
        current[keys[-1]] = value
    
    def _deep_merge(self, target: Dict, source: Dict) -> None:
        """Deep merge source dictionary into target dictionary."""
        for key, value in source.items():
            if key in target and isinstance(target[key], dict) and isinstance(value, dict):
                self._deep_merge(target[key], value)
            else:
                target[key] = value
    
    def _validate_config(self) -> None:
        """Validate configuration against schema."""
        try:
            self.schema = ConfigSchema(**self.settings)
            logger.debug("Configuration validated successfully")
        except ValidationError as e:
            logger.warning(f"Configuration validation failed: {e}")
            # Use defaults for invalid configuration
            self._use_defaults()
    
    def _use_defaults(self) -> None:
        """Use default configuration."""
        self.schema = ConfigSchema()
        logger.info("Using default configuration")
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get a configuration value.
        
        Args:
            key: Configuration key in dot notation (e.g., "app.name")
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        if self.schema is None:
            return default
        
        try:
            # Navigate through nested attributes
            value = self.schema
            for part in key.split('.'):
                value = getattr(value, part)
            return value
        except (AttributeError, KeyError):
            return default
    
    def get_cached(self, key: str, default: Any = None) -> Any:
        """
        Get a configuration value with caching.
        
        Args:
            key: Configuration key in dot notation
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        # Simple caching implementation
        cache_key = f"{key}:{default}"
        if not hasattr(self, '_cache'):
            self._cache = {}
        
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        value = self.get(key, default)
        self._cache[cache_key] = value
        return value
    
    def set(self, key: str, value: Any) -> None:
        """
        Set a configuration value (in memory only).
        
        Args:
            key: Configuration key in dot notation
            value: Value to set
        """
        # This is a simplified implementation
        # In a real implementation, we would update the schema
        logger.warning(f"Setting configuration values at runtime is not fully implemented: {key}={value}")
    
    def save(self, file_path: Optional[Path] = None) -> None:
        """
        Save current configuration to YAML file.
        
        Args:
            file_path: Path to save configuration (defaults to config_file)
        """
        if file_path is None:
            file_path = self.config_file
        
        # Create directory if it doesn't exist
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert schema to dictionary
        config_dict = self.schema.dict() if self.schema else {}
        
        # Save to YAML
        with open(file_path, 'w', encoding='utf-8') as f:
            yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)
        
        logger.info(f"Configuration saved to {file_path}")
    
    def reload(self) -> None:
        """Reload configuration from files."""
        logger.info("Reloading configuration...")
        self._load_configuration()
    
    def validate(self) -> bool:
        """
        Validate current configuration.
        
        Returns:
            True if configuration is valid
        """
        try:
            # Try to create schema from current settings
            ConfigSchema(**self.settings)
            return True
        except ValidationError:
            return False
    
    def get_all(self) -> Dict[str, Any]:
        """
        Get all configuration as dictionary.
        
        Returns:
            Complete configuration dictionary
        """
        if self.schema:
            return self.schema.dict()
        return {}


# Singleton instance for easy access
_config_instance: Optional[ConfigManager] = None


def get_config(config_dir: Optional[Union[str, Path]] = None) -> ConfigManager:
    """
    Get or create configuration manager instance.
    
    Args:
        config_dir: Configuration directory path
        
    Returns:
        ConfigManager instance
    """
    global _config_instance
    
    if _config_instance is None:
        if config_dir is None:
            # Default to current directory
            config_dir = Path.cwd() / "config"
        
        _config_instance = ConfigManager(config_dir=config_dir)
    
    return _config_instance