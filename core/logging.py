"""
Logging system for Digital Companion.

This module provides a structured logging system with:
- Multiple log levels (DEBUG, INFO, WARNING, ERROR, CRITICAL)
- Console and file output
- Structured logging with context
- Integration with configuration system
"""

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union

from structlog import get_logger, configure
from structlog.processors import JSONRenderer, TimeStamper, add_log_level, KeyValueRenderer
from structlog.stdlib import BoundLogger, ProcessorFormatter, LoggerFactory
from structlog.threadlocal import wrap_dict

from config.companion_config import LoggingConfig, LogLevel


class DigitalCompanionLogger:
    """
    Main logging class for Digital Companion.
    
    Provides structured logging with context and configuration integration.
    """
    
    _instance: Optional['DigitalCompanionLogger'] = None
    _initialized: bool = False
    
    def __new__(cls) -> 'DigitalCompanionLogger':
        """Singleton pattern implementation."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self) -> None:
        """Initialize logger (only once)."""
        if self._initialized:
            return
        
        self._logger: Optional[BoundLogger] = None
        self._config: Optional[LoggingConfig] = None
        self._handlers: Dict[str, logging.Handler] = {}
        
        self._initialized = True
    
    def configure(self, config: LoggingConfig) -> None:
        """
        Configure the logger with given configuration.
        
        Args:
            config: Logging configuration
        """
        self._config = config
        
        # Clear existing handlers
        for handler in self._handlers.values():
            handler.close()
        self._handlers.clear()
        
        # Configure structlog
        processors = [
            add_log_level,
            TimeStamper(fmt="iso", utc=False),
        ]
        
        # Add JSON renderer for structured logging
        if config.file_path is not None:
            processors.append(JSONRenderer())
        else:
            # Use key-value format for console
            from structlog.processors import KeyValueRenderer
            processors.append(KeyValueRenderer())
        
        configure(
            processors=processors,
            context_class=wrap_dict(dict),
            logger_factory=LoggerFactory(),
            wrapper_class=BoundLogger,
            cache_logger_on_first_use=True,
        )
        
        # Create handlers
        if config.enable_console:
            self._setup_console_handler()
        
        if config.file_path is not None:
            self._setup_file_handler()
        
        # Get the logger
        self._logger = get_logger("digital_companion")
        
        # Set log level on root logger and handlers
        log_level = getattr(logging, config.level.value)
        root_logger = logging.getLogger()
        root_logger.setLevel(log_level)
        
        for handler in self._handlers.values():
            handler.setLevel(log_level)
        
        # Log initialization
        self.info("Logger configured", config=config.dict())
    
    def _setup_console_handler(self) -> None:
        """Setup console handler."""
        if self._config is None:
            return
        
        console_handler = logging.StreamHandler(sys.stdout)
        
        # Use structlog ProcessorFormatter for consistent formatting
        console_formatter = ProcessorFormatter(
            processor=KeyValueRenderer(),
            foreign_pre_chain=[
                add_log_level,
                TimeStamper(fmt="iso", utc=False),
            ],
        )
        console_handler.setFormatter(console_formatter)
        
        self._handlers["console"] = console_handler
        
        # Add handler to root logger
        logging.getLogger().addHandler(console_handler)
    
    def _setup_file_handler(self) -> None:
        """Setup file handler with rotation."""
        if self._config is None or self._config.file_path is None:
            return
        
        # Ensure directory exists
        log_file = Path(self._config.file_path)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Create rotating file handler
        file_handler = logging.handlers.RotatingFileHandler(
            filename=str(log_file),
            maxBytes=self._config.max_file_size,
            backupCount=self._config.backup_count,
            encoding='utf-8',
        )
        
        # Use JSON formatter for structured logging
        file_formatter = ProcessorFormatter(
            processor=JSONRenderer(),
            foreign_pre_chain=[
                add_log_level,
                TimeStamper(fmt="iso", utc=False),
            ],
        )
        file_handler.setFormatter(file_formatter)
        
        self._handlers["file"] = file_handler
        
        # Add handler to root logger
        logging.getLogger().addHandler(file_handler)
    
    def _ensure_configured(self) -> None:
        """Ensure logger is configured."""
        if self._logger is None:
            # Use default configuration
            default_config = LoggingConfig()
            self.configure(default_config)
    
    def debug(self, message: str, **kwargs: Any) -> None:
        """
        Log debug message.
        
        Args:
            message: Log message
            **kwargs: Additional context
        """
        self._ensure_configured()
        if self._logger:
            self._logger.debug(message, **kwargs)
    
    def info(self, message: str, **kwargs: Any) -> None:
        """
        Log info message.
        
        Args:
            message: Log message
            **kwargs: Additional context
        """
        self._ensure_configured()
        if self._logger:
            self._logger.info(message, **kwargs)
    
    def warning(self, message: str, **kwargs: Any) -> None:
        """
        Log warning message.
        
        Args:
            message: Log message
            **kwargs: Additional context
        """
        self._ensure_configured()
        if self._logger:
            self._logger.warning(message, **kwargs)
    
    def error(self, message: str, **kwargs: Any) -> None:
        """
        Log error message.
        
        Args:
            message: Log message
            **kwargs: Additional context
        """
        self._ensure_configured()
        if self._logger:
            self._logger.error(message, **kwargs)
    
    def critical(self, message: str, **kwargs: Any) -> None:
        """
        Log critical message.
        
        Args:
            message: Log message
            **kwargs: Additional context
        """
        self._ensure_configured()
        if self._logger:
            self._logger.critical(message, **kwargs)
    
    def exception(self, message: str, exc_info: Optional[Exception] = None, **kwargs: Any) -> None:
        """
        Log exception with traceback.
        
        Args:
            message: Log message
            exc_info: Exception to log (defaults to current exception)
            **kwargs: Additional context
        """
        self._ensure_configured()
        if self._logger:
            self._logger.exception(message, exc_info=exc_info, **kwargs)
    
    def log(self, level: LogLevel, message: str, **kwargs: Any) -> None:
        """
        Log message at specified level.
        
        Args:
            level: Log level
            message: Log message
            **kwargs: Additional context
        """
        self._ensure_configured()
        if self._logger:
            log_method = getattr(self._logger, level.value.lower())
            log_method(message, **kwargs)
    
    def bind(self, **kwargs: Any) -> BoundLogger:
        """
        Bind context to logger.
        
        Args:
            **kwargs: Context to bind
            
        Returns:
            Bound logger with context
        """
        self._ensure_configured()
        if self._logger:
            return self._logger.bind(**kwargs)
        return get_logger().bind(**kwargs)
    
    def unbind(self, *keys: str) -> None:
        """
        Unbind context from logger.
        
        Args:
            *keys: Keys to unbind
        """
        self._ensure_configured()
        if self._logger:
            self._logger.unbind(*keys)
    
    def get_logger(self, name: str) -> BoundLogger:
        """
        Get a named logger.
        
        Args:
            name: Logger name
            
        Returns:
            Named logger
        """
        return get_logger(name)
    
    def update_config(self, config: LoggingConfig) -> None:
        """
        Update logging configuration.
        
        Args:
            config: New logging configuration
        """
        self.configure(config)
    
    def get_config(self) -> Optional[LoggingConfig]:
        """
        Get current logging configuration.
        
        Returns:
            Current logging configuration or None
        """
        return self._config
    
    def shutdown(self) -> None:
        """Shutdown logging system."""
        # Remove handlers from root logger
        root_logger = logging.getLogger()
        for handler in self._handlers.values():
            root_logger.removeHandler(handler)
            handler.close()
        
        self._handlers.clear()
        self._logger = None


# Global logger instance
_logger_instance: Optional[DigitalCompanionLogger] = None


def get_logger_instance() -> DigitalCompanionLogger:
    """
    Get global logger instance.
    
    Returns:
        DigitalCompanionLogger instance
    """
    global _logger_instance
    if _logger_instance is None:
        _logger_instance = DigitalCompanionLogger()
    return _logger_instance


def setup_logging(config: LoggingConfig) -> DigitalCompanionLogger:
    """
    Setup logging with given configuration.
    
    Args:
        config: Logging configuration
        
    Returns:
        Configured logger instance
    """
    logger = get_logger_instance()
    logger.configure(config)
    return logger


# Convenience functions for module-level logging
def debug(message: str, **kwargs: Any) -> None:
    """Log debug message."""
    get_logger_instance().debug(message, **kwargs)


def info(message: str, **kwargs: Any) -> None:
    """Log info message."""
    get_logger_instance().info(message, **kwargs)


def warning(message: str, **kwargs: Any) -> None:
    """Log warning message."""
    get_logger_instance().warning(message, **kwargs)


def error(message: str, **kwargs: Any) -> None:
    """Log error message."""
    get_logger_instance().error(message, **kwargs)


def critical(message: str, **kwargs: Any) -> None:
    """Log critical message."""
    get_logger_instance().critical(message, **kwargs)


def exception(message: str, exc_info: Optional[Exception] = None, **kwargs: Any) -> None:
    """Log exception with traceback."""
    get_logger_instance().exception(message, exc_info=exc_info, **kwargs)


def log(level: LogLevel, message: str, **kwargs: Any) -> None:
    """Log message at specified level."""
    get_logger_instance().log(level, message, **kwargs)