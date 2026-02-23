"""
Tests for PersonaManager implementation.

This module tests the PersonaManager interface implementation for the
Digital Companion system.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from uuid import UUID, uuid4
from datetime import datetime

from core.base_types import Persona, PersonaTrait
from core.abstractions import PersonaManager


class TestPersonaManager:
    """Test suite for PersonaManager implementation."""
    
    @pytest.fixture
    def sample_persona(self):
        """Create a sample persona for testing."""
        return Persona(
            name="Test Persona",
            description="A test persona for unit testing",
            traits=[PersonaTrait.FRIENDLY, PersonaTrait.ANALYTICAL],
            system_prompt="You are a test persona. Be helpful and analytical.",
            metadata={"test": True, "version": "1.0"}
        )
    
    @pytest.fixture
    def another_persona(self):
        """Create another sample persona for testing."""
        return Persona(
            name="Another Persona",
            description="Another test persona",
            traits=[PersonaTrait.PROFESSIONAL, PersonaTrait.DIRECT],
            system_prompt="You are a professional assistant. Be direct and to the point.",
            metadata={"test": True, "version": "1.0"}
        )
    
    @pytest.fixture
    def persona_manager(self):
        """Create a PersonaManager instance for testing.
        
        This fixture should be overridden by concrete implementations.
        """
        raise NotImplementedError("Subclasses must implement this fixture")
    
    def test_create_persona(self, persona_manager, sample_persona):
        """Test creating a new persona."""
        # Create persona
        persona_id = persona_manager.create(sample_persona)
        
        # Verify ID is returned
        assert isinstance(persona_id, UUID)
        
        # Verify persona can be retrieved
        retrieved = persona_manager.get(persona_id)
        assert retrieved is not None
        assert retrieved.name == sample_persona.name
        assert retrieved.description == sample_persona.description
        assert retrieved.traits == sample_persona.traits
        assert retrieved.system_prompt == sample_persona.system_prompt
        assert retrieved.metadata == sample_persona.metadata
    
    def test_create_persona_with_existing_id(self, persona_manager, sample_persona):
        """Test creating a persona with a predefined ID."""
        # Create persona with predefined ID
        predefined_id = uuid4()
        sample_persona.id = predefined_id
        persona_id = persona_manager.create(sample_persona)
        
        # Verify the returned ID matches the predefined ID
        assert persona_id == predefined_id
        
        # Verify persona can be retrieved with the same ID
        retrieved = persona_manager.get(predefined_id)
        assert retrieved is not None
        assert retrieved.id == predefined_id
    
    def test_get_nonexistent_persona(self, persona_manager):
        """Test retrieving a persona that doesn't exist."""
        nonexistent_id = uuid4()
        result = persona_manager.get(nonexistent_id)
        assert result is None
    
    def test_update_persona(self, persona_manager, sample_persona):
        """Test updating an existing persona."""
        # Create persona
        persona_id = persona_manager.create(sample_persona)
        
        # Update persona
        updated_persona = Persona(
            id=persona_id,
            name="Updated Persona",
            description="Updated description",
            traits=[PersonaTrait.HUMOROUS],
            system_prompt="Updated system prompt",
            metadata={"test": True, "updated": True}
        )
        
        success = persona_manager.update(persona_id, updated_persona)
        assert success is True
        
        # Verify update
        retrieved = persona_manager.get(persona_id)
        assert retrieved is not None
        assert retrieved.name == "Updated Persona"
        assert retrieved.description == "Updated description"
        assert retrieved.traits == [PersonaTrait.HUMOROUS]
        assert retrieved.system_prompt == "Updated system prompt"
        assert retrieved.metadata == {"test": True, "updated": True}
    
    def test_update_nonexistent_persona(self, persona_manager, sample_persona):
        """Test updating a persona that doesn't exist."""
        nonexistent_id = uuid4()
        sample_persona.id = nonexistent_id
        success = persona_manager.update(nonexistent_id, sample_persona)
        assert success is False
    
    def test_delete_persona(self, persona_manager, sample_persona):
        """Test deleting a persona."""
        # Create persona
        persona_id = persona_manager.create(sample_persona)
        
        # Verify persona exists
        assert persona_manager.get(persona_id) is not None
        
        # Delete persona
        success = persona_manager.delete(persona_id)
        assert success is True
        
        # Verify persona no longer exists
        assert persona_manager.get(persona_id) is None
    
    def test_delete_nonexistent_persona(self, persona_manager):
        """Test deleting a persona that doesn't exist."""
        nonexistent_id = uuid4()
        success = persona_manager.delete(nonexistent_id)
        assert success is False
    
    def test_list_all_personas(self, persona_manager, sample_persona, another_persona):
        """Test listing all personas."""
        # Create multiple personas
        persona1_id = persona_manager.create(sample_persona)
        persona2_id = persona_manager.create(another_persona)
        
        # List all personas
        personas = persona_manager.list_all()
        
        # Verify both personas are in the list
        assert len(personas) >= 2
        
        # Find our personas in the list
        persona1 = next((p for p in personas if p.id == persona1_id), None)
        persona2 = next((p for p in personas if p.id == persona2_id), None)
        
        assert persona1 is not None
        assert persona2 is not None
        
        # Verify persona details
        assert persona1.name == sample_persona.name
        assert persona2.name == another_persona.name
    
    def test_get_active_persona_initially_none(self, persona_manager):
        """Test that active persona is initially None."""
        active = persona_manager.get_active()
        assert active is None
    
    def test_set_and_get_active_persona(self, persona_manager, sample_persona, another_persona):
        """Test setting and getting the active persona."""
        # Create personas
        persona1_id = persona_manager.create(sample_persona)
        persona2_id = persona_manager.create(another_persona)
        
        # Initially no active persona
        assert persona_manager.get_active() is None
        
        # Set first persona as active
        success = persona_manager.set_active(persona1_id)
        assert success is True
        
        # Verify first persona is active
        active = persona_manager.get_active()
        assert active is not None
        assert active.id == persona1_id
        assert active.name == sample_persona.name
        
        # Set second persona as active
        success = persona_manager.set_active(persona2_id)
        assert success is True
        
        # Verify second persona is active
        active = persona_manager.get_active()
        assert active is not None
        assert active.id == persona2_id
        assert active.name == another_persona.name
    
    def test_set_active_nonexistent_persona(self, persona_manager):
        """Test setting a non-existent persona as active."""
        nonexistent_id = uuid4()
        success = persona_manager.set_active(nonexistent_id)
        assert success is False
        
        # Verify no active persona
        assert persona_manager.get_active() is None
    
    def test_persona_persistence(self, persona_manager, sample_persona):
        """Test that personas persist across manager instances.
        
        This test should be implemented by concrete classes that support persistence.
        """
        # This is a placeholder test - concrete implementations should override
        # if they support persistence
        pass
    
    def test_persona_metadata(self, persona_manager):
        """Test persona with various metadata configurations."""
        # Test persona with empty metadata
        persona_empty_metadata = Persona(
            name="Empty Metadata",
            description="Persona with empty metadata",
            traits=[PersonaTrait.FRIENDLY],
            system_prompt="Test",
            metadata={}
        )
        
        persona_id = persona_manager.create(persona_empty_metadata)
        retrieved = persona_manager.get(persona_id)
        assert retrieved is not None
        assert retrieved.metadata == {}
        
        # Test persona with complex metadata
        complex_metadata = {
            "author": "Test Author",
            "version": "2.0",
            "tags": ["test", "development"],
            "config": {
                "temperature": 0.7,
                "max_tokens": 1000
            }
        }
        
        persona_complex_metadata = Persona(
            name="Complex Metadata",
            description="Persona with complex metadata",
            traits=[PersonaTrait.CREATIVE],
            system_prompt="Test",
            metadata=complex_metadata
        )
        
        persona_id2 = persona_manager.create(persona_complex_metadata)
        retrieved2 = persona_manager.get(persona_id2)
        assert retrieved2 is not None
        assert retrieved2.metadata == complex_metadata
    
    def test_persona_traits_validation(self, persona_manager):
        """Test persona with various trait combinations."""
        # Test persona with no traits
        persona_no_traits = Persona(
            name="No Traits",
            description="Persona with no traits",
            traits=[],
            system_prompt="Test"
        )
        
        persona_id = persona_manager.create(persona_no_traits)
        retrieved = persona_manager.get(persona_id)
        assert retrieved is not None
        assert retrieved.traits == []
        
        # Test persona with all traits
        all_traits = list(PersonaTrait)
        persona_all_traits = Persona(
            name="All Traits",
            description="Persona with all traits",
            traits=all_traits,
            system_prompt="Test"
        )
        
        persona_id2 = persona_manager.create(persona_all_traits)
        retrieved2 = persona_manager.get(persona_id2)
        assert retrieved2 is not None
        assert set(retrieved2.traits) == set(all_traits)
    
    def test_concurrent_operations(self, persona_manager, sample_persona):
        """Test concurrent operations on the same persona."""
        # Create persona
        persona_id = persona_manager.create(sample_persona)
        
        # Simulate concurrent updates (in reality would need threading)
        # This test verifies that the manager handles sequential operations correctly
        updated_persona = Persona(
            id=persona_id,
            name="Updated Name",
            description=sample_persona.description,
            traits=sample_persona.traits,
            system_prompt=sample_persona.system_prompt,
            metadata=sample_persona.metadata
        )
        
        # Update
        success = persona_manager.update(persona_id, updated_persona)
        assert success is True
        
        # Get and verify
        retrieved = persona_manager.get(persona_id)
        assert retrieved is not None
        assert retrieved.name == "Updated Name"
        
        # Delete
        success = persona_manager.delete(persona_id)
        assert success is True
        
        # Verify deletion
        assert persona_manager.get(persona_id) is None


class TestInMemoryPersonaManager(TestPersonaManager):
    """Concrete test class for InMemoryPersonaManager."""
    
    @pytest.fixture
    def persona_manager(self, tmp_path):
        """Create an InMemoryPersonaManager instance for testing."""
        from core.persona import InMemoryPersonaManager
        
        # Use temporary directory for persistence
        data_dir = str(tmp_path / "personas")
        
        # Create manager with persistence disabled for faster tests
        manager = InMemoryPersonaManager(
            persist_to_disk=False,
            data_dir=data_dir,
            auto_load=False
        )
        
        # Clear any default personas
        manager.clear_all()
        
        yield manager
        
        # Cleanup
        manager.clear_all()
    
    def test_additional_methods(self, persona_manager, sample_persona):
        """Test additional methods specific to InMemoryPersonaManager."""
        # Create persona
        persona_id = persona_manager.create(sample_persona)
        
        # Test get_by_name
        found_by_name = persona_manager.get_by_name(sample_persona.name)
        assert found_by_name is not None
        assert found_by_name.id == persona_id
        
        # Test get_by_name case insensitive
        found_by_name_lower = persona_manager.get_by_name(sample_persona.name.lower())
        assert found_by_name_lower is not None
        assert found_by_name_lower.id == persona_id
        
        # Test get_by_name not found
        not_found = persona_manager.get_by_name("Non-existent Persona")
        assert not_found is None
        
        # Test search_by_trait
        friendly_personas = persona_manager.search_by_trait(PersonaTrait.FRIENDLY)
        assert len(friendly_personas) >= 1
        assert any(p.id == persona_id for p in friendly_personas)
        
        # Test search_by_trait not found
        serious_personas = persona_manager.search_by_trait(PersonaTrait.SERIOUS)
        # May be empty if no personas have this trait
        
        # Test __len__
        assert len(persona_manager) >= 1
        
        # Test __contains__
        assert persona_id in persona_manager
        
        # Test __str__
        str_repr = str(persona_manager)
        assert "InMemoryPersonaManager" in str_repr
        assert "personas=" in str_repr
    
    def test_persistence(self, tmp_path):
        """Test persistence to disk."""
        from core.persona import InMemoryPersonaManager
        
        data_dir = str(tmp_path / "personas_persistence")
        
        # Create first manager with persistence
        manager1 = InMemoryPersonaManager(
            persist_to_disk=True,
            data_dir=data_dir,
            auto_load=False
        )
        manager1.clear_all()
        
        # Create a persona
        persona = Persona(
            name="Persistent Persona",
            description="A persona to test persistence",
            traits=[PersonaTrait.FRIENDLY],
            system_prompt="Test persistence",
            metadata={"test": "persistence"}
        )
        
        persona_id = manager1.create(persona)
        manager1.set_active(persona_id)
        
        # Create second manager with same data directory
        manager2 = InMemoryPersonaManager(
            persist_to_disk=True,
            data_dir=data_dir,
            auto_load=True
        )
        
        # Verify persona was loaded
        loaded_persona = manager2.get(persona_id)
        assert loaded_persona is not None
        assert loaded_persona.name == "Persistent Persona"
        
        # Verify active persona was loaded
        active_persona = manager2.get_active()
        assert active_persona is not None
        assert active_persona.id == persona_id
        
        # Cleanup
        manager1.clear_all()
        manager2.clear_all()
    
    def test_default_personas(self):
        """Test that default personas are created when none exist."""
        from core.persona import InMemoryPersonaManager
        
        # Create manager with auto_load=False to prevent loading from disk
        manager = InMemoryPersonaManager(
            persist_to_disk=False,
            auto_load=False
        )
        
        # Clear any existing personas
        manager.clear_all()
        
        # Re-initialize to trigger default persona creation
        manager._initialize()
        
        # Verify default personas were created
        personas = manager.list_all()
        assert len(personas) >= 3  # Should have at least 3 default personas
        
        # Verify default persona names
        persona_names = {p.name for p in personas}
        expected_names = {"Helpful Assistant", "Professional Consultant", "Creative Companion"}
        assert expected_names.issubset(persona_names)
        
        # Verify active persona is set
        active_persona = manager.get_active()
        assert active_persona is not None
        assert active_persona.name in persona_names
        
        # Cleanup
        manager.clear_all()
    
    def test_clear_all(self, persona_manager, sample_persona):
        """Test clearing all personas."""
        # Create multiple personas
        persona1_id = persona_manager.create(sample_persona)
        
        another_persona = Persona(
            name="Another Test Persona",
            description="Another test",
            traits=[PersonaTrait.PROFESSIONAL],
            system_prompt="Test"
        )
        persona2_id = persona_manager.create(another_persona)
        
        # Set one as active
        persona_manager.set_active(persona1_id)
        
        # Verify personas exist
        assert len(persona_manager) == 2
        assert persona_manager.get_active() is not None
        
        # Clear all
        persona_manager.clear_all()
        
        # Verify all personas are gone
        assert len(persona_manager) == 0
        assert persona_manager.get_active() is None
        assert persona_manager.get(persona1_id) is None
        assert persona_manager.get(persona2_id) is None