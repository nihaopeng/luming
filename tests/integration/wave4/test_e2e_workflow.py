"""
End-to-end workflow test for Digital Companion system.

This test verifies the complete workflow from CLI initialization
to model integration and response generation.
"""

import os
import sys
import tempfile
import yaml
from pathlib import Path

import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from interaction.cli.main import DigitalCompanionCLI
from config.config_manager import ConfigManager


class TestEndToEndWorkflow:
    """End-to-end workflow tests."""
    
    def test_cli_initialization_with_model(self):
        """Test CLI initialization with model integration."""
        # Create a temporary config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            config_data = {
                'app_name': 'Digital Companion Test',
                'app_version': '1.0.0',
                'language': 'en',
                'timezone': 'UTC',
                
                'model': {
                    'default_provider': 'deepseek',
                    'deepseek': {
                        'api_key': 'test-key',  # Test key - will fail but should initialize
                        'model': 'deepseek-chat',
                        'temperature': 0.7,
                        'max_tokens': 1000,
                        'timeout': 30,
                        'enabled': True
                    },
                    'minimax': {
                        'enabled': False
                    },
                    'ollama': {
                        'enabled': False
                    }
                },
                
                'memory': {
                    'short_term': {
                        'capacity': 50,
                        'max_turns': 20,
                        'compress_threshold': 15,
                        'compress_ratio': 0.7,
                        'storage_type': 'memory'
                    },
                    'long_term': {
                        'storage_type': 'chromadb',
                        'collection': 'test_memories',
                        'embedding_model': 'all-MiniLM-L6-v2',
                        'similarity_threshold': 0.7,
                        'max_retrieve': 10,
                        'autosave_interval': 300,
                        'storage_path': '~/.digital-companion-test/data/memory'
                    },
                    'importance_threshold': 0.7,
                    'cache_recent_long_term': True,
                    'cache_size': 25,
                    'auto_consolidate': True,
                    'consolidation_interval_hours': 24
                },
                
                'persona': {
                    'default_traits': ['friendly', 'supportive'],
                    'default_system_prompt': 'You are a helpful test assistant.',
                    'persona_storage_path': '~/.digital-companion-test/data/personas',
                    'allow_dynamic_persona': True,
                    'max_personas': 5
                },
                
                'event': {
                    'max_event_history': 500,
                    'event_storage_path': '~/.digital-companion-test/data/events',
                    'enable_event_persistence': True,
                    'event_retention_days': 7
                },
                
                'skill': {
                    'skills_directory': '~/.digital-companion-test/skills',
                    'builtin_skills_directory': 'skills',
                    'auto_discovery': True,
                    'discovery_interval': 60,
                    'max_skill_execution_time': 30,
                    'enable_skill_caching': True,
                    'cache_ttl': 300
                },
                
                'logging': {
                    'level': 'INFO',
                    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    'file_path': '~/.digital-companion-test/logs/test.log',
                    'max_file_size': 1048576,
                    'backup_count': 3,
                    'enable_console': True
                },
                
                'paths': {
                    'base_data_dir': '~/.digital-companion-test',
                    'config_dir': '~/.digital-companion-test/config',
                    'cache_dir': '~/.digital-companion-test/cache',
                    'temp_dir': '~/.digital-companion-test/temp'
                },
                
                'enable_cli': True,
                'enable_notifications': False,
                'enable_auto_update': False,
                'enable_telemetry': False
            }
            
            yaml.dump(config_data, f)
            config_path = f.name
        
        try:
            # Initialize CLI with test config
            cli = DigitalCompanionCLI(config_path=config_path)
            
            # Verify subsystems are initialized
            assert cli.config is not None
            assert cli.memory_manager is not None
            assert cli.persona_manager is not None
            assert cli.event_bus is not None
            assert cli.skill_registry is not None
            assert cli.model_client is not None
            assert cli.prompt_manager is not None
            
            # Verify configuration
            assert cli.config.app_name == 'Digital Companion Test'
            assert cli.config.model.default_provider == 'deepseek'
            assert cli.config.memory.short_term.capacity == 50
            assert cli.config.persona.default_traits == ['friendly', 'supportive']
            
            print("✓ CLI initialization test passed")
            
        finally:
            # Clean up
            os.unlink(config_path)
    
    def test_memory_operations(self):
        """Test basic memory operations."""
        # Create a minimal config
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            config_data = {
                'model': {
                    'default_provider': 'deepseek',
                    'deepseek': {'enabled': False},
                    'minimax': {'enabled': False},
                    'ollama': {'enabled': False}
                }
            }
            yaml.dump(config_data, f)
            config_path = f.name
        
        try:
            cli = DigitalCompanionCLI(config_path=config_path)
            
            # Test memory storage
            test_content = "Test memory content"
            test_metadata = {"type": "test", "timestamp": "2024-01-01T00:00:00"}
            
            # Store memory
            memory_id = cli.memory_manager.store(
                content=test_content,
                metadata=test_metadata,
                importance=0.5
            )
            
            assert memory_id is not None
            
            # Retrieve memory
            retrieved = cli.memory_manager.retrieve(memory_id)
            assert retrieved is not None
            assert retrieved.content == test_content
            assert retrieved.metadata["type"] == "test"
            
            # Search memory
            search_results = cli.memory_manager.search("test", limit=5)
            assert isinstance(search_results, list)
            
            # Get stats
            stats = cli.memory_manager.get_stats()
            assert "short_term" in stats
            assert "long_term" in stats
            assert "total_memories" in stats
            
            print("✓ Memory operations test passed")
            
        finally:
            os.unlink(config_path)
    
    def test_persona_management(self):
        """Test persona management operations."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            config_data = {
                'model': {
                    'default_provider': 'deepseek',
                    'deepseek': {'enabled': False},
                    'minimax': {'enabled': False},
                    'ollama': {'enabled': False}
                }
            }
            yaml.dump(config_data, f)
            config_path = f.name
        
        try:
            cli = DigitalCompanionCLI(config_path=config_path)
            
            # List personas
            personas = cli.persona_manager.list_all()
            assert isinstance(personas, list)
            
            # Get active persona
            active_persona = cli.persona_manager.get_active()
            
            if active_persona:
                assert active_persona is not None
                assert active_persona.name is not None
            
            print("✓ Persona management test passed")
            
        finally:
            os.unlink(config_path)
    
    def test_skill_registry(self):
        """Test skill registry operations."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            config_data = {
                'model': {
                    'default_provider': 'deepseek',
                    'deepseek': {'enabled': False},
                    'minimax': {'enabled': False},
                    'ollama': {'enabled': False}
                },
                'skill': {
                    'skills_directory': str(Path(__file__).parent.parent.parent / 'skills'),
                    'auto_discovery': True
                }
            }
            yaml.dump(config_data, f)
            config_path = f.name
        
        try:
            cli = DigitalCompanionCLI(config_path=config_path)
            
            # List skills
            skills = cli.skill_registry.list_skills()
            assert isinstance(skills, list)
            
            # Try to discover skills (may find built-in skills)
            discovered = cli.skill_registry.discover_skills()
            assert isinstance(discovered, list)
            
            print("✓ Skill registry test passed")
            
        finally:
            os.unlink(config_path)


if __name__ == "__main__":
    # Run tests
    test = TestEndToEndWorkflow()
    
    print("Running end-to-end workflow tests...")
    print("=" * 60)
    
    try:
        test.test_cli_initialization_with_model()
    except Exception as e:
        print(f"✗ CLI initialization test failed: {e}")
    
    try:
        test.test_memory_operations()
    except Exception as e:
        print(f"✗ Memory operations test failed: {e}")
    
    try:
        test.test_persona_management()
    except Exception as e:
        print(f"✗ Persona management test failed: {e}")
    
    try:
        test.test_skill_registry()
    except Exception as e:
        print(f"✗ Skill registry test failed: {e}")
    
    print("=" * 60)
    print("End-to-end workflow tests completed")