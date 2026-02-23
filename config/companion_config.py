"""
Digital Companion specific configuration.

This module extends the base configuration with specific settings
for Memory, Persona, Event, and Skills subsystems.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from enum import Enum

from pydantic import BaseModel, Field, validator

from core.base_types import PersonaTrait


class LogLevel(str, Enum):
    """Log level enumeration."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class StorageType(str, Enum):
    """Storage type enumeration."""
    MEMORY = "memory"
    JSON = "json"
    SQLITE = "sqlite"
    CHROMADB = "chromadb"


class ModelProvider(str, Enum):
    """Model provider enumeration."""
    DEEPSEEK = "deepseek"
    MINIMAX = "minimax"
    OLLAMA = "ollama"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


class DeepSeekConfig(BaseModel):
    """DeepSeek model configuration."""
    api_key: str = Field("", description="DeepSeek API key")
    api_base: str = Field("https://api.deepseek.com", description="DeepSeek API base URL")
    model: str = Field("deepseek-chat", description="Model name")
    temperature: float = Field(0.7, ge=0.0, le=2.0, description="Temperature for generation")
    max_tokens: int = Field(2000, ge=1, le=32000, description="Maximum tokens to generate")
    timeout: int = Field(30, ge=1, description="Request timeout in seconds")
    enabled: bool = Field(True, description="Whether this provider is enabled")


class MinimaxConfig(BaseModel):
    """Minimax model configuration."""
    api_key: str = Field("", description="Minimax API key")
    api_base: str = Field("https://api.minimax.chat/v1", description="Minimax API base URL")
    model: str = Field("abab5.5-chat", description="Model name")
    temperature: float = Field(0.7, ge=0.0, le=2.0, description="Temperature for generation")
    max_tokens: int = Field(2000, ge=1, le=32000, description="Maximum tokens to generate")
    timeout: int = Field(30, ge=1, description="Request timeout in seconds")
    enabled: bool = Field(False, description="Whether this provider is enabled")


class OllamaConfig(BaseModel):
    """Ollama model configuration."""
    base_url: str = Field("http://localhost:11434", description="Ollama base URL")
    model: str = Field("llama2", description="Model name")
    temperature: float = Field(0.7, ge=0.0, le=2.0, description="Temperature for generation")
    max_tokens: int = Field(2000, ge=1, le=32000, description="Maximum tokens to generate")
    timeout: int = Field(60, ge=1, description="Request timeout in seconds")
    enabled: bool = Field(False, description="Whether this provider is enabled")


class ModelConfig(BaseModel):
    """Model configuration for all providers."""
    default_provider: ModelProvider = Field(ModelProvider.DEEPSEEK, description="Default model provider")
    deepseek: DeepSeekConfig = Field(default_factory=DeepSeekConfig, description="DeepSeek configuration")
    minimax: MinimaxConfig = Field(default_factory=MinimaxConfig, description="Minimax configuration")
    ollama: OllamaConfig = Field(default_factory=OllamaConfig, description="Ollama configuration")
    
    @validator("default_provider")
    def validate_default_provider(cls, v: ModelProvider, values: Dict) -> ModelProvider:
        """Ensure default provider is enabled."""
        provider_configs = {
            ModelProvider.DEEPSEEK: values.get("deepseek"),
            ModelProvider.MINIMAX: values.get("minimax"),
            ModelProvider.OLLAMA: values.get("ollama"),
        }
        
        if v in provider_configs and provider_configs[v]:
            config = provider_configs[v]
            if not config.enabled:
                raise ValueError(f"Default provider {v} is not enabled")
        
        return v


class ShortTermMemoryConfig(BaseModel):
    """Short-term memory configuration."""
    capacity: int = Field(100, ge=1, description="Short-term memory capacity")
    max_turns: int = Field(25, ge=1, description="Maximum conversation turns to keep")
    compress_threshold: int = Field(20, ge=1, description="Threshold for memory compression")
    compress_ratio: float = Field(0.7, ge=0.1, le=1.0, description="Compression ratio")
    storage_type: StorageType = Field(StorageType.MEMORY, description="Storage type for short-term memory")


class LongTermMemoryConfig(BaseModel):
    """Long-term memory configuration."""
    storage_type: StorageType = Field(StorageType.CHROMADB, description="Storage type for long-term memory")
    collection: str = Field("digital_companion_memories", description="ChromaDB collection name")
    embedding_model: str = Field("all-MiniLM-L6-v2", description="Embedding model for semantic search")
    similarity_threshold: float = Field(0.7, ge=0.0, le=1.0, description="Similarity threshold for retrieval")
    max_retrieve: int = Field(10, ge=1, description="Maximum memories to retrieve")
    autosave_interval: int = Field(300, ge=0, description="Auto-save interval in seconds (0 = disabled)")
    storage_path: Path = Field(Path("~/.digital-companion/data/memory"), description="Storage path")
    
    @validator("storage_path")
    def expand_storage_path(cls, v: Path) -> Path:
        """Expand user home directory in storage path."""
        if isinstance(v, str):
            v = Path(v)
        return v.expanduser()


class MemoryConfig(BaseModel):
    """Memory subsystem configuration."""
    short_term: ShortTermMemoryConfig = Field(default_factory=ShortTermMemoryConfig, description="Short-term memory configuration")
    long_term: LongTermMemoryConfig = Field(default_factory=LongTermMemoryConfig, description="Long-term memory configuration")
    importance_threshold: float = Field(0.7, ge=0.0, le=1.0, description="Threshold for storing in long-term memory")
    cache_recent_long_term: bool = Field(True, description="Cache recently accessed long-term memories")
    cache_size: int = Field(50, ge=1, description="Maximum number of long-term memories to cache")
    auto_consolidate: bool = Field(True, description="Automatically consolidate important memories")
    consolidation_interval_hours: int = Field(24, ge=1, description="Consolidation interval in hours")


class PersonaConfig(BaseModel):
    """Persona subsystem configuration."""
    default_traits: List[PersonaTrait] = Field(
        default_factory=lambda: [PersonaTrait.FRIENDLY, PersonaTrait.SUPPORTIVE],
        description="Default personality traits"
    )
    default_system_prompt: str = Field(
        "You are a helpful digital companion. Be friendly, supportive, and concise in your responses.",
        description="Default system prompt"
    )
    persona_storage_path: Path = Field(
        Path("~/.digital-companion/data/personas"),
        description="Persona storage path"
    )
    allow_dynamic_persona: bool = Field(True, description="Allow dynamic persona creation")
    max_personas: int = Field(10, ge=1, description="Maximum number of stored personas")
    
    @validator("persona_storage_path")
    def expand_persona_storage_path(cls, v: Path) -> Path:
        """Expand user home directory in storage path."""
        if isinstance(v, str):
            v = Path(v)
        return v.expanduser()


class EventConfig(BaseModel):
    """Event subsystem configuration."""
    max_event_history: int = Field(1000, ge=1, description="Maximum events to keep in history")
    event_storage_path: Path = Field(
        Path("~/.digital-companion/data/events"),
        description="Event storage path"
    )
    enable_event_persistence: bool = Field(True, description="Enable event persistence to storage")
    event_retention_days: int = Field(30, ge=1, description="Days to retain events (0 = forever)")
    
    @validator("event_storage_path")
    def expand_event_storage_path(cls, v: Path) -> Path:
        """Expand user home directory in storage path."""
        if isinstance(v, str):
            v = Path(v)
        return v.expanduser()


class SkillConfig(BaseModel):
    """Skill subsystem configuration."""
    skills_directory: Path = Field(
        Path("~/.digital-companion/skills"),
        description="Skills directory path"
    )
    builtin_skills_directory: Path = Field(
        Path("skills"),
        description="Built-in skills directory path (relative to project root)"
    )
    auto_discovery: bool = Field(True, description="Enable automatic skill discovery")
    discovery_interval: int = Field(60, ge=1, description="Skill discovery interval in seconds")
    max_skill_execution_time: int = Field(30, ge=1, description="Maximum skill execution time in seconds")
    enable_skill_caching: bool = Field(True, description="Enable skill result caching")
    cache_ttl: int = Field(300, ge=0, description="Cache TTL in seconds (0 = no expiration)")
    
    @validator("skills_directory", "builtin_skills_directory")
    def expand_skills_paths(cls, v: Path) -> Path:
        """Expand user home directory in skills paths."""
        if isinstance(v, str):
            v = Path(v)
        return v.expanduser()


class LoggingConfig(BaseModel):
    """Logging configuration."""
    level: LogLevel = Field(LogLevel.INFO, description="Log level")
    format: str = Field(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        description="Log format"
    )
    file_path: Optional[Path] = Field(
        Path("~/.digital-companion/logs/digital-companion.log"),
        description="Log file path (None for console only)"
    )
    max_file_size: int = Field(10 * 1024 * 1024, ge=0, description="Maximum log file size in bytes")
    backup_count: int = Field(5, ge=0, description="Number of backup files to keep")
    enable_console: bool = Field(True, description="Enable console logging")
    
    @validator("file_path")
    def expand_log_file_path(cls, v: Optional[Path]) -> Optional[Path]:
        """Expand user home directory in log file path."""
        if v is None:
            return None
        if isinstance(v, str):
            v = Path(v)
        return v.expanduser()


class PathsConfig(BaseModel):
    """Paths configuration."""
    base_data_dir: Path = Field(
        Path("~/.digital-companion"),
        description="Base data directory"
    )
    config_dir: Path = Field(
        Path("~/.digital-companion/config"),
        description="Configuration directory"
    )
    cache_dir: Path = Field(
        Path("~/.digital-companion/cache"),
        description="Cache directory"
    )
    temp_dir: Path = Field(
        Path("~/.digital-companion/temp"),
        description="Temporary directory"
    )
    
    @validator("base_data_dir", "config_dir", "cache_dir", "temp_dir")
    def expand_all_paths(cls, v: Path) -> Path:
        """Expand user home directory in all paths."""
        if isinstance(v, str):
            v = Path(v)
        return v.expanduser()


class CompanionConfigSchema(BaseModel):
    """Complete Digital Companion configuration schema."""
    
    # Core application settings
    app_name: str = Field("Digital Companion", description="Application name")
    app_version: str = Field("0.1.0", description="Application version")
    language: str = Field("en", description="Interface language")
    timezone: str = Field("Asia/Shanghai", description="Timezone for timestamps")
    
    # Subsystem configurations
    model: ModelConfig = Field(default_factory=ModelConfig, description="Model configuration")
    memory: MemoryConfig = Field(default_factory=MemoryConfig, description="Memory configuration")
    persona: PersonaConfig = Field(default_factory=PersonaConfig, description="Persona configuration")
    event: EventConfig = Field(default_factory=EventConfig, description="Event configuration")
    skill: SkillConfig = Field(default_factory=SkillConfig, description="Skill configuration")
    
    # Infrastructure configurations
    logging: LoggingConfig = Field(default_factory=LoggingConfig, description="Logging configuration")
    paths: PathsConfig = Field(default_factory=PathsConfig, description="Paths configuration")
    
    # Feature flags
    enable_cli: bool = Field(True, description="Enable command-line interface")
    enable_notifications: bool = Field(True, description="Enable system notifications")
    enable_auto_update: bool = Field(False, description="Enable automatic updates")
    enable_telemetry: bool = Field(False, description="Enable anonymous telemetry")
    
    class Config:
        """Pydantic configuration."""
        arbitrary_types_allowed = True
        use_enum_values = True
        validate_assignment = True
    
    def dict(self, *args, **kwargs) -> Dict[str, Any]:
        """Override dict method to convert Path objects and enums to strings."""
        data = super().dict(*args, **kwargs)
        
        # Convert Path objects and enums to strings in the dictionary
        def convert_objects(obj: Any) -> Any:
            if isinstance(obj, Path):
                return str(obj)
            elif isinstance(obj, Enum):
                return obj.value
            elif isinstance(obj, dict):
                return {k: convert_objects(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_objects(item) for item in obj]
            else:
                return obj
        
        return convert_objects(data)