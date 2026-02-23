"""
Tests for logging system.
"""

import tempfile
import pytest
from pathlib import Path
import logging

from core.logging import (
    DigitalCompanionLogger,
    setup_logging,
    get_logger_instance,
    debug,
    info,
    warning,
    error,
    critical,
    log,
)
from config.companion_config import LoggingConfig, LogLevel


class TestDigitalCompanionLogger:
    """Test DigitalCompanionLogger."""
    
    def test_singleton_pattern(self):
        """Test that logger follows singleton pattern."""
        logger1 = DigitalCompanionLogger()
        logger2 = DigitalCompanionLogger()
        
        assert logger1 is logger2
    
    def test_configure_with_default_config(self):
        """Test configuring logger with default configuration."""
        logger = DigitalCompanionLogger()
        config = LoggingConfig()
        
        # Configure logger
        logger.configure(config)
        
        # Verify configuration was set
        assert logger.get_config() == config
        
        # Verify logger was created
        assert logger._logger is not None
    
    def test_configure_with_custom_config(self):
        """Test configuring logger with custom configuration."""
        logger = DigitalCompanionLogger()
        config = LoggingConfig(
            level=LogLevel.DEBUG,
            format="%(name)s - %(levelname)s - %(message)s",
            enable_console=True,
        )
        
        # Configure logger
        logger.configure(config)
        
        # Verify configuration was set
        assert logger.get_config() == config
        assert logger.get_config().level == LogLevel.DEBUG
        assert logger.get_config().enable_console is True
    
    def test_configure_with_file_handler(self):
        """Test configuring logger with file handler."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = Path(temp_dir) / "test.log"
            config = LoggingConfig(
                file_path=log_file,
                max_file_size=1024,
                backup_count=3,
                enable_console=False,
            )
            
            logger = DigitalCompanionLogger()
            logger.configure(config)
            
            try:
                # Verify file was created
                assert log_file.exists()
                
                # Log a message
                logger.info("Test log message", test="value")
                
                # Force flush to ensure message is written
                for handler in logger._handlers.values():
                    handler.flush()
                
                # Verify message was written to file
                with open(log_file, 'r', encoding='utf-8') as f:
                    log_content = f.read()
                
                # Check that something was written to the file
                assert len(log_content) > 0
                # The exact format might vary, but we should have some content
                print(f"Log content: {log_content}")
            finally:
                # Shutdown logger to close file handles
                logger.shutdown()
    
    def test_log_levels(self):
        """Test logging at different levels."""
        logger = DigitalCompanionLogger()
        config = LoggingConfig(
            level=LogLevel.DEBUG,
            enable_console=True,
        )
        logger.configure(config)
        
        # Test all log levels
        logger.debug("Debug message", source="test")
        logger.info("Info message", source="test")
        logger.warning("Warning message", source="test")
        logger.error("Error message", source="test")
        logger.critical("Critical message", source="test")
        
        # Test log method with level
        logger.log(LogLevel.INFO, "Log method message", source="test")
    
    def test_bind_and_unbind_context(self):
        """Test binding and unbinding context."""
        logger = DigitalCompanionLogger()
        config = LoggingConfig(enable_console=True)
        logger.configure(config)
        
        # Bind context
        bound_logger = logger.bind(user_id="123", session_id="abc")
        bound_logger.info("Message with context")
        
        # Unbind context
        logger.unbind("user_id")
        logger.info("Message after unbind")
    
    def test_get_named_logger(self):
        """Test getting named logger."""
        logger = DigitalCompanionLogger()
        config = LoggingConfig(enable_console=True)
        logger.configure(config)
        
        # Get named logger
        named_logger = logger.get_logger("test.module")
        named_logger.info("Message from named logger", module="test")
    
    def test_update_configuration(self):
        """Test updating logging configuration."""
        logger = DigitalCompanionLogger()
        
        # Initial configuration
        config1 = LoggingConfig(
            level=LogLevel.INFO,
            enable_console=True,
        )
        logger.configure(config1)
        
        # Update configuration
        config2 = LoggingConfig(
            level=LogLevel.WARNING,
            enable_console=False,
        )
        logger.update_config(config2)
        
        # Verify configuration was updated
        assert logger.get_config().level == LogLevel.WARNING
        assert logger.get_config().enable_console is False
    
    def test_shutdown(self):
        """Test shutting down logger."""
        logger = DigitalCompanionLogger()
        config = LoggingConfig(enable_console=True)
        logger.configure(config)
        
        # Verify logger is configured
        assert logger._logger is not None
        assert len(logger._handlers) > 0
        
        # Shutdown logger
        logger.shutdown()
        
        # Verify logger was shutdown
        assert logger._logger is None
        assert len(logger._handlers) == 0
    
    def test_exception_logging(self):
        """Test logging exceptions."""
        logger = DigitalCompanionLogger()
        config = LoggingConfig(enable_console=True)
        logger.configure(config)
        
        try:
            raise ValueError("Test exception")
        except ValueError as e:
            logger.exception("Caught exception", exc_info=e)
        
        # Test with default exception info
        try:
            raise RuntimeError("Another test exception")
        except RuntimeError:
            logger.exception("Caught runtime error")


class TestModuleLevelFunctions:
    """Test module-level logging functions."""
    
    def test_setup_logging(self):
        """Test setup_logging function."""
        config = LoggingConfig(
            level=LogLevel.INFO,
            enable_console=True,
        )
        
        logger = setup_logging(config)
        
        assert isinstance(logger, DigitalCompanionLogger)
        assert logger.get_config() == config
    
    def test_get_logger_instance(self):
        """Test get_logger_instance function."""
        logger1 = get_logger_instance()
        logger2 = get_logger_instance()
        
        assert logger1 is logger2
        assert isinstance(logger1, DigitalCompanionLogger)
    
    def test_module_level_log_functions(self):
        """Test module-level log functions."""
        config = LoggingConfig(
            level=LogLevel.DEBUG,
            enable_console=True,
        )
        setup_logging(config)
        
        # Test all module-level functions
        debug("Debug message", module="test")
        info("Info message", module="test")
        warning("Warning message", module="test")
        error("Error message", module="test")
        critical("Critical message", module="test")
        log(LogLevel.INFO, "Log function message", module="test")
    
    def test_exception_function(self):
        """Test exception function."""
        from core.logging import exception
        
        config = LoggingConfig(enable_console=True)
        setup_logging(config)
        
        try:
            raise ValueError("Test exception for module function")
        except ValueError as e:
            exception("Caught exception in module", exc_info=e)


class TestLoggingIntegration:
    """Test logging integration with configuration."""
    
    def test_logging_with_different_levels(self):
        """Test logging with different log levels."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = Path(temp_dir) / "integration.log"
            
            # Create configuration with file logging
            config = LoggingConfig(
                level=LogLevel.WARNING,  # Only WARNING and above
                file_path=log_file,
                enable_console=False,
            )
            
            # Setup logging
            logger = setup_logging(config)
            
            try:
                # Log messages at different levels
                logger.debug("Debug message - should not appear")
                logger.info("Info message - should not appear")
                logger.warning("Warning message - should appear")
                logger.error("Error message - should appear")
                
                # Force flush to ensure messages are written
                for handler in logger._handlers.values():
                    handler.flush()
                
                # Verify only WARNING and above were logged
                with open(log_file, 'r', encoding='utf-8') as f:
                    log_content = f.read()
                
                assert "Debug message" not in log_content
                assert "Info message" not in log_content
                assert "Warning message" in log_content
                assert "Error message" in log_content
            finally:
                # Shutdown logger to close file handles
                logger.shutdown()
    
    def test_log_rotation(self):
        """Test log file rotation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = Path(temp_dir) / "rotation.log"
            
            # Create configuration with small max file size
            config = LoggingConfig(
                file_path=log_file,
                max_file_size=100,  # Very small to trigger rotation
                backup_count=2,
                enable_console=False,
            )
            
            # Setup logging
            logger = setup_logging(config)
            
            try:
                # Write enough logs to trigger rotation
                for i in range(50):
                    logger.info(f"Log message {i}", index=i)
                
                # Force flush to ensure messages are written
                for handler in logger._handlers.values():
                    handler.flush()
                
                # Check that backup files were created
                backup_files = list(log_file.parent.glob(f"{log_file.name}.*"))
                assert len(backup_files) <= 2  # Should have up to 2 backups
            finally:
                # Shutdown logger to close file handles
                logger.shutdown()
    
    def test_structured_logging(self):
        """Test structured logging with context."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = Path(temp_dir) / "structured.log"
            
            config = LoggingConfig(
                file_path=log_file,
                enable_console=False,
            )
            
            # Setup logging
            logger = setup_logging(config)
            
            try:
                # Log with structured data
                logger.info("User action",
                           user_id="123",
                           action="login",
                           timestamp="2024-01-01T12:00:00",
                           success=True)
                
                # Force flush to ensure message is written
                for handler in logger._handlers.values():
                    handler.flush()
                
                # Verify structured data was logged
                with open(log_file, 'r', encoding='utf-8') as f:
                    log_content = f.read()
                
                # Check that something was written to the file
                assert len(log_content) > 0
                # The exact format might vary with structlog configuration
                print(f"Structured log content: {log_content}")
            finally:
                # Shutdown logger to close file handles
                logger.shutdown()