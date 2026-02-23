"""
Integration tests for Wave 4 - CLI Interface.
"""

import asyncio
import json
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from config.companion_config import CompanionConfigSchema as DigitalCompanionConfig
from config.config_manager import ConfigManager
from core.event.event_bus import InMemoryEventBus
from core.memory.memory_manager import MemoryManager
from core.persona.persona_manager import InMemoryPersonaManager
from core.skills.skill_registry import InMemorySkillRegistry
from interaction.cli.main import DigitalCompanionCLI


class TestCLIIntegration:
    """Integration tests for CLI interface."""
    
    @pytest.fixture
    def temp_config_file(self):
        """Create a temporary configuration file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            config_data = {
                "data_dir": str(Path.home() / ".digital-companion-test" / "data"),
                "skills_dir": str(Path.home() / ".digital-companion-test" / "skills"),
                "log_level": "INFO",
                "model": {
                    "provider": "deepseek",
                    "default_model": "deepseek-chat",
                    "temperature": 0.7,
                    "max_tokens": 2000,
                    "timeout": 30,
                    "stream": False,
                    "deepseek": {
                        "api_key": "test-api-key",
                        "api_base": "https://api.deepseek.com",
                    },
                },
                "memory": {
                    "short_term": {
                        "storage_type": "memory",
                        "max_items": 100,
                    },
                    "long_term": {
                        "storage_type": "memory",
                        "collection_name": "test_memory",
                    },
                },
                "persona": {
                    "storage": {
                        "storage_type": "memory",
                    },
                },
                "event": {
                    "storage": {
                        "storage_type": "memory",
                        "max_events": 1000,
                    },
                },
                "skills": {
                    "storage": {
                        "storage_type": "memory",
                    },
                },
            }
            import yaml
            yaml.dump(config_data, f)
            yield f.name
        # Cleanup
        Path(f.name).unlink(missing_ok=True)
    
    @pytest.fixture
    def mock_config_manager(self, temp_config_file):
        """Create a mock config manager."""
        with patch.object(ConfigManager, "__init__", return_value=None):
            manager = ConfigManager()
            manager.config_path = temp_config_file
            manager.config_dir = Path(temp_config_file).parent
            
            # Load actual config
            import yaml
            with open(temp_config_file, "r") as f:
                config_data = yaml.safe_load(f)
            
            # Create config object
            config = DigitalCompanionConfig(**config_data)
            manager.load_config = MagicMock(return_value=config)
            manager.schema = config
            manager.get_all = MagicMock(return_value=config.dict())
            
            yield manager
    
    @pytest.fixture
    def cli_instance(self, mock_config_manager):
        """Create a CLI instance for testing."""
        with patch("interaction.cli.main.ConfigManager", return_value=mock_config_manager):
            # Create CLI instance but patch _init_subsystems to skip real initialization
            with patch.object(DigitalCompanionCLI, "_init_subsystems"):
                cli = DigitalCompanionCLI(config_path=mock_config_manager.config_dir)
                    
                # Mock subsystems to avoid actual initialization
                cli.memory_manager = MagicMock(spec=MemoryManager)
                cli.memory_manager.short_term_memory = MagicMock()
                cli.persona_manager = MagicMock(spec=InMemoryPersonaManager)
                cli.event_bus = MagicMock(spec=InMemoryEventBus)
                cli.skill_registry = MagicMock(spec=InMemorySkillRegistry)
                cli.model_client = MagicMock()
                cli.prompt_manager = MagicMock()
                
                # Mock specific methods
                cli.memory_manager.get_stats.return_value = {
                    "short_term_count": 5,
                    "long_term_count": 10,
                    "total_size": 1500,
                }
                
                cli.memory_manager.get_recent.return_value = [
                    {"content": "Test memory 1", "metadata": {"timestamp": "2024-01-01T00:00:00"}},
                    {"content": "Test memory 2", "metadata": {"timestamp": "2024-01-01T00:01:00"}},
                ]
                
                cli.memory_manager.search.return_value = [
                    {"content": "Found memory 1", "metadata": {"score": 0.8}},
                    {"content": "Found memory 2", "metadata": {"score": 0.6}},
                    {"content": "Long-term memory 1", "metadata": {"score": 0.9}},
                ]
                
            cli.persona_manager.list_all.return_value = []
            cli.persona_manager.get_active.return_value = None
            cli.persona_manager.get.return_value = None
            
            cli.event_bus.get_recent_events.return_value = []
            cli.event_bus.get_stats.return_value = {
                "total_events": 0,
                "event_types": 0,
            }
            
            cli.skill_registry.list_all.return_value = []
            cli.skill_registry.discover_skills.return_value = ["test_skill"]
            
            yield cli
    
    def test_cli_initialization(self, cli_instance):
        """Test CLI initialization."""
        assert cli_instance is not None
        assert cli_instance.config is not None
        assert cli_instance.memory_manager is not None
        assert cli_instance.persona_manager is not None
        assert cli_instance.event_bus is not None
        assert cli_instance.skill_registry is not None
    
    def test_help_command(self, cli_instance, capsys):
        """Test help command."""
        cli_instance.do_help("")
        captured = capsys.readouterr()
        
        assert "Available commands:" in captured.out
        assert "help" in captured.out
        assert "chat" in captured.out
        assert "memory" in captured.out
        assert "persona" in captured.out
        assert "skills" in captured.out
        assert "events" in captured.out
        assert "config" in captured.out
        assert "exit" in captured.out
    
    def test_memory_stats_command(self, cli_instance, capsys):
        """Test memory stats command."""
        cli_instance.do_memory("stats")
        captured = capsys.readouterr()
        
        assert "Memory Statistics:" in captured.out
        assert "Short-term memory items:" in captured.out
        assert "Long-term memory items:" in captured.out
        assert "Total memory size:" in captured.out
    
    def test_memory_search_command(self, cli_instance, capsys):
        """Test memory search command."""
        cli_instance.do_memory("search test query")
        captured = capsys.readouterr()
        
        assert "Searching memory for:" in captured.out
        assert "'test query'" in captured.out
        assert "Short-term memory results" in captured.out
        assert "Long-term memory results" in captured.out
    
    def test_memory_list_command(self, cli_instance, capsys):
        """Test memory list command."""
        cli_instance.do_memory("list 5")
        captured = capsys.readouterr()
        
        assert "Recent memory items" in captured.out
        assert "(last 5)" in captured.out
        assert "Test memory 1" in captured.out
        assert "Test memory 2" in captured.out
    
    def test_persona_list_command(self, cli_instance, capsys):
        """Test persona list command."""
        # Mock personas
        from core.base_types import Persona, PersonaTrait
        from uuid import uuid4
        persona = Persona(
            id=uuid4(),
            name="Test Persona",
            description="A test persona",
            traits=[PersonaTrait.FRIENDLY, PersonaTrait.SUPPORTIVE],
            system_prompt="You are a helpful assistant",
        )
        cli_instance.persona_manager.list_all.return_value = [persona]
        
        cli_instance.do_persona("list")
        captured = capsys.readouterr()
        
        assert "Available Personas:" in captured.out
        assert "Test Persona" in captured.out
        assert "A test persona" in captured.out
    
    def test_persona_active_command(self, cli_instance, capsys):
        """Test persona active command."""
        # Mock active persona
        from core.base_types import Persona, PersonaTrait
        from uuid import uuid4
        persona = Persona(
            id=uuid4(),
            name="Test Persona",
            description="A test persona",
            traits=[PersonaTrait.FRIENDLY, PersonaTrait.SUPPORTIVE],
            system_prompt="You are a helpful assistant",
        )
        persona_id = persona.id
        cli_instance.persona_manager.get_active.return_value = persona_id
        cli_instance.persona_manager.get.return_value = persona
        
        cli_instance.do_persona("active")
        captured = capsys.readouterr()
        
        assert "Persona: Test Persona" in captured.out
        assert "ID:" in captured.out
        assert "Description: A test persona" in captured.out
        assert "Traits:" in captured.out
    
    def test_skills_list_command(self, cli_instance, capsys):
        """Test skills list command."""
        # Mock skills with MagicMock to match CLI expectations
        skill = MagicMock()
        skill.name = "test_skill"
        skill.description = "A test skill"
        skill.loaded = True
        cli_instance.skill_registry.list_all.return_value = [skill]
        
        cli_instance.do_skills("list")
        captured = capsys.readouterr()
        
        assert "Available Skills:" in captured.out
        assert "test_skill" in captured.out
        assert "A test skill" in captured.out
    
    def test_skills_info_command(self, cli_instance, capsys):
        """Test skills info command."""
        # Mock skill with MagicMock to match CLI expectations
        skill = MagicMock()
        skill.name = "test_skill"
        skill.description = "A test skill with parameters"
        skill.version = "1.0.0"
        skill.author = "Test Author"
        skill.loaded = True
        skill.parameters = {
            "param1": {
                "type": "string",
                "description": "First parameter",
                "required": True,
            },
            "param2": {
                "type": "integer",
                "description": "Second parameter",
                "required": False,
                "default": 10,
            },
        }
        skill.examples = ["Example 1", "Example 2"]
        cli_instance.skill_registry.get.return_value = skill
        
        cli_instance.do_skills("info test_skill")
        captured = capsys.readouterr()
        
        assert "Skill: test_skill" in captured.out
        assert "Description: A test skill with parameters" in captured.out
        assert "Version: 1.0.0" in captured.out
        assert "Author: Test Author" in captured.out
        assert "Loaded: True" in captured.out
        assert "Parameters:" in captured.out
        assert "Examples:" in captured.out
    
    def test_events_recent_command(self, cli_instance, capsys):
        """Test events recent command."""
        # Mock events
        from core.base_types import Event, EventType
        event = Event(
            type=EventType.INFO,
            data={"key": "value"},
            timestamp="2024-01-01T00:00:00",
        )
        cli_instance.event_bus.get_recent_events.return_value = [event]
        
        cli_instance.do_events("recent 5")
        captured = capsys.readouterr()
        
        assert "Recent Events" in captured.out
        assert "(last 5)" in captured.out
        assert "info" in captured.out
        assert "2024-01-01 00:00:00" in captured.out
    
    def test_events_stats_command(self, cli_instance, capsys):
        """Test events stats command."""
        cli_instance.event_bus.get_stats.return_value = {
            "total_events": 10,
            "event_types": 3,
            "recent_event_types": {
                "test.event1": 5,
                "test.event2": 3,
                "test.event3": 2,
            },
        }
        
        cli_instance.do_events("stats")
        captured = capsys.readouterr()
        
        assert "Event Statistics:" in captured.out
        assert "Total events: 10" in captured.out
        assert "Event types: 3" in captured.out
        assert "Recent event types:" in captured.out
    
    def test_config_show_command(self, cli_instance, capsys):
        """Test config show command."""
        cli_instance.do_config("show")
        captured = capsys.readouterr()
        
        assert "Current Configuration:" in captured.out
        assert "Data directory:" in captured.out
        assert "Skills directory:" in captured.out
        assert "Log level:" in captured.out
        assert "Model Configuration:" in captured.out
        assert "Memory Configuration:" in captured.out
    
    def test_config_path_command(self, cli_instance, capsys):
        """Test config path command."""
        cli_instance.config_manager.config_path = "/test/path/config.yaml"
        cli_instance.config_manager.config_dir = Path("/test/path")
        
        cli_instance.do_config("path")
        captured = capsys.readouterr()
        
        assert "Configuration file:" in captured.out
        assert "/test/path/config.yaml" in captured.out
        assert "Configuration directory:" in captured.out
        assert "/test/path" in captured.out
    
    def test_exit_command(self, cli_instance, capsys):
        """Test exit command."""
        result = cli_instance.do_exit("")
        captured = capsys.readouterr()
        
        assert result is True
        assert "Thank you for using Digital Companion" in captured.out
        assert "Goodbye!" in captured.out
    
    def test_unknown_command(self, cli_instance, capsys):
        """Test unknown command handling."""
        cli_instance.default("unknowncommand")
        captured = capsys.readouterr()
        
        assert "Unknown command: unknowncommand" in captured.out
        assert "Type 'help' for available commands" in captured.out
    
    def test_empty_line(self, cli_instance):
        """Test empty line handling."""
        # Should not raise any exception
        cli_instance.emptyline()
    
    @pytest.mark.asyncio
    async def test_chat_command_single_message(self, cli_instance, capsys):
        """Test chat command with single message."""
        # Mock the chat processing
        with patch.object(cli_instance, "_process_chat_message") as mock_process:
            mock_process.return_value = "Test response from companion"
            
            cli_instance.do_chat("Hello, companion!")
            captured = capsys.readouterr()
            
            assert "Companion: Test response from companion" in captured.out
            mock_process.assert_called_once_with("Hello, companion!")
    
    def test_chat_command_interactive_mode(self, cli_instance, capsys):
        """Test chat command entering interactive mode."""
        # Mock input to simulate user typing "exit" immediately
        with patch("builtins.input", return_value="exit"):
            cli_instance.do_chat("")
            captured = capsys.readouterr()
            
            assert "Entering chat mode" in captured.out
            assert "Type 'exit' to return to main prompt" in captured.out
            assert "Returning to main prompt" in captured.out
    
    def test_memory_clear_command(self, cli_instance, capsys):
        """Test memory clear command with confirmation."""
        # Mock input to simulate user confirming and print prompt
        def mock_input(prompt=""):
            print(prompt, end="")
            return "yes"
        
        with patch("builtins.input", side_effect=mock_input):
            cli_instance.do_memory("clear")
            captured = capsys.readouterr()
            
            assert "Are you sure" in captured.out
            assert "Short-term memory cleared" in captured.out
            cli_instance.memory_manager.short_term_memory.cleanup.assert_called_once()
    
    def test_memory_clear_command_cancelled(self, cli_instance, capsys):
        """Test memory clear command cancelled by user."""
        # Mock input to simulate user cancelling and print prompt
        def mock_input(prompt=""):
            print(prompt, end="")
            return "no"
        
        with patch("builtins.input", side_effect=mock_input):
            cli_instance.do_memory("clear")
            captured = capsys.readouterr()
            
            assert "Are you sure" in captured.out
            assert "Clear cancelled" in captured.out
            cli_instance.memory_manager.short_term_memory.cleanup.assert_not_called()
    
    def test_events_clear_command(self, cli_instance, capsys):
        """Test events clear command with confirmation."""
        # Mock input to simulate user confirming and print prompt
        def mock_input(prompt=""):
            print(prompt, end="")
            return "yes"
        
        with patch("builtins.input", side_effect=mock_input):
            cli_instance.do_events("clear")
            captured = capsys.readouterr()
            
            assert "Are you sure" in captured.out
            assert "Event history cleared" in captured.out
            cli_instance.event_bus.clear_all.assert_called_once()
    
    def test_events_clear_command_cancelled(self, cli_instance, capsys):
        """Test events clear command cancelled by user."""
        # Mock input to simulate user cancelling and print prompt
        def mock_input(prompt=""):
            print(prompt, end="")
            return "no"
        
        with patch("builtins.input", side_effect=mock_input):
            cli_instance.do_events("clear")
            captured = capsys.readouterr()
            
            assert "Are you sure" in captured.out
            assert "Clear cancelled" in captured.out
            cli_instance.event_bus.clear_all.assert_not_called()
    
    def test_config_reload_command(self, cli_instance, capsys):
        """Test config reload command."""
        cli_instance.do_config("reload")
        captured = capsys.readouterr()
        
        assert "Reloading configuration" in captured.out
        assert "Configuration reloaded successfully" in captured.out
        assert "Subsystems reinitialized" in captured.out
    
    def test_quit_command_alias(self, cli_instance, capsys):
        """Test quit command (alias for exit)."""
        result = cli_instance.do_quit("")
        captured = capsys.readouterr()
        
        assert result is True
        assert "Thank you for using Digital Companion" in captured.out
        assert "Goodbye!" in captured.out
    
    def test_eof_handling(self, cli_instance, capsys):
        """Test EOF (Ctrl+D) handling."""
        result = cli_instance.do_EOF("")
        captured = capsys.readouterr()
        
        assert result is True
        assert "Thank you for using Digital Companion" in captured.out
        assert "Goodbye!" in captured.out


class TestCLIErrorHandling:
    """Error handling tests for CLI."""
    
    @pytest.fixture
    def error_cli_instance(self, mock_config_manager):
        """Create a CLI instance with error-prone subsystems."""
        with patch("interaction.cli.main.ConfigManager", return_value=mock_config_manager):
            # Create CLI instance but patch _init_subsystems to skip real initialization
            with patch.object(DigitalCompanionCLI, "_init_subsystems"):
                cli = DigitalCompanionCLI(config_path=mock_config_manager.config_dir)
                
                # Mock subsystems that raise exceptions
                cli.memory_manager = MagicMock(spec=MemoryManager)
                cli.persona_manager = MagicMock(spec=InMemoryPersonaManager)
                cli.event_bus = MagicMock(spec=InMemoryEventBus)
                cli.skill_registry = MagicMock(spec=InMemorySkillRegistry)
                
                # Configure methods to raise exceptions
                cli.memory_manager.get_stats.side_effect = Exception("Memory error")
                cli.persona_manager.list_all.side_effect = Exception("Persona error")
                cli.event_bus.get_recent_events.side_effect = Exception("Event error")
                cli.skill_registry.list_all.side_effect = Exception("Skill error")
                
                yield cli
    
    def test_memory_stats_error(self, error_cli_instance, capsys):
        """Test memory stats command with error."""
        error_cli_instance.do_memory("stats")
        captured = capsys.readouterr()
        
        # Should not crash, just show error
        assert "Memory Statistics:" in captured.out
    
    def test_persona_list_error(self, error_cli_instance, capsys):
        """Test persona list command with error."""
        error_cli_instance.do_persona("list")
        captured = capsys.readouterr()
        
        # Should not crash
        assert "Available Personas:" in captured.out
    
    def test_events_recent_error(self, error_cli_instance, capsys):
        """Test events recent command with error."""
        error_cli_instance.do_events("recent")
        captured = capsys.readouterr()
        
        # Should not crash
        assert "Recent Events" in captured.out
    
    def test_skills_list_error(self, error_cli_instance, capsys):
        """Test skills list command with error."""
        error_cli_instance.do_skills("list")
        captured = capsys.readouterr()
        
        # Should not crash
        assert "Available Skills:" in captured.out


if __name__ == "__main__":
    pytest.main([__file__, "-v"])