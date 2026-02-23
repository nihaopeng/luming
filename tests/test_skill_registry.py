"""
Tests for SkillRegistry implementation.

This module tests the SkillRegistry interface implementation for the
Digital Companion system.
"""

import pytest
import tempfile
import os
from unittest.mock import Mock, patch, MagicMock
from uuid import UUID, uuid4
from datetime import datetime

from core.base_types import Skill, SkillType
from core.abstractions import SkillRegistry
from core.skills import InMemorySkillRegistry


class TestSkillRegistry:
    """Test suite for SkillRegistry implementation."""
    
    @pytest.fixture
    def sample_skill(self):
        """Create a sample skill for testing."""
        return Skill(
            name="test_skill",
            description="A test skill for unit testing",
            type=SkillType.TOOL,
            parameters={
                "input": {
                    "type": "string",
                    "description": "Input parameter",
                    "required": True
                },
                "count": {
                    "type": "number",
                    "description": "Count parameter",
                    "required": False,
                    "default": 1
                }
            },
            implementation="test.module:test_function",
            metadata={"test": True, "version": "1.0"}
        )
    
    @pytest.fixture
    def another_skill(self):
        """Create another sample skill for testing."""
        return Skill(
            name="another_skill",
            description="Another test skill",
            type=SkillType.QUERY,
            parameters={
                "query": {
                    "type": "string",
                    "description": "Search query",
                    "required": True
                }
            },
            implementation="another.module:query_function",
            metadata={"test": True, "category": "search"}
        )
    
    @pytest.fixture
    def builtin_skill(self):
        """Create a built-in skill for testing."""
        return Skill(
            name="builtin_help",
            description="Built-in help skill",
            type=SkillType.QUERY,
            parameters={},
            implementation="builtin:help",
            metadata={"builtin": True, "version": "1.0"}
        )
    
    @pytest.fixture
    def skill_registry(self):
        """Create a SkillRegistry instance for testing.
        
        This fixture should be overridden by concrete implementations.
        """
        raise NotImplementedError("Subclasses must implement this fixture")
    
    def test_register_skill(self, skill_registry, sample_skill):
        """Test registering a skill."""
        # Register skill
        skill_id = skill_registry.register(sample_skill)
        
        # Verify ID is returned
        assert isinstance(skill_id, UUID)
        
        # Verify skill can be retrieved
        retrieved = skill_registry.get(skill_id)
        assert retrieved is not None
        assert retrieved.name == sample_skill.name
        assert retrieved.description == sample_skill.description
        assert retrieved.type == sample_skill.type
        assert retrieved.parameters == sample_skill.parameters
        assert retrieved.implementation == sample_skill.implementation
        assert retrieved.metadata == sample_skill.metadata
        assert retrieved.enabled is True  # Default
    
    def test_register_skill_with_existing_id(self, skill_registry, sample_skill):
        """Test registering a skill with a predefined ID."""
        # Create skill with predefined ID
        predefined_id = uuid4()
        sample_skill.id = predefined_id
        skill_id = skill_registry.register(sample_skill)
        
        # Verify the returned ID matches the predefined ID
        assert skill_id == predefined_id
        
        # Verify skill can be retrieved with the same ID
        retrieved = skill_registry.get(predefined_id)
        assert retrieved is not None
        assert retrieved.id == predefined_id
    
    def test_register_skill_duplicate_name(self, skill_registry, sample_skill):
        """Test registering a skill with duplicate name updates existing."""
        # Register skill first time
        skill_id1 = skill_registry.register(sample_skill)
        
        # Create skill with same name but different details
        updated_skill = Skill(
            id=skill_id1,  # Same ID for update
            name=sample_skill.name,  # Same name
            description="Updated description",
            type=SkillType.ACTION,
            parameters={"new_param": {"type": "string"}},
            implementation="updated.module:function",
            metadata={"updated": True}
        )
        
        # Register again (should update)
        skill_id2 = skill_registry.register(updated_skill)
        
        # Verify same ID is returned
        assert skill_id2 == skill_id1
        
        # Verify skill was updated
        retrieved = skill_registry.get(skill_id1)
        assert retrieved is not None
        assert retrieved.description == "Updated description"
        assert retrieved.type == SkillType.ACTION
        assert retrieved.parameters == {"new_param": {"type": "string"}}
    
    def test_get_nonexistent_skill(self, skill_registry):
        """Test retrieving a skill that doesn't exist."""
        nonexistent_id = uuid4()
        result = skill_registry.get(nonexistent_id)
        assert result is None
    
    def test_get_by_name(self, skill_registry, sample_skill):
        """Test getting a skill by name."""
        # Register skill
        skill_id = skill_registry.register(sample_skill)
        
        # Get by name
        retrieved = skill_registry.get_by_name(sample_skill.name)
        assert retrieved is not None
        assert retrieved.id == skill_id
        assert retrieved.name == sample_skill.name
    
    def test_get_by_name_nonexistent(self, skill_registry):
        """Test getting a skill by name that doesn't exist."""
        result = skill_registry.get_by_name("nonexistent_skill")
        assert result is None
    
    def test_update_skill(self, skill_registry, sample_skill):
        """Test updating an existing skill."""
        # Register skill
        skill_id = skill_registry.register(sample_skill)
        
        # Update skill
        updated_skill = Skill(
            id=skill_id,
            name="updated_skill",
            description="Updated description",
            type=SkillType.ACTION,
            parameters={"param": {"type": "string"}},
            implementation="updated.module:function",
            metadata={"updated": True}
        )
        
        success = skill_registry.update(skill_id, updated_skill)
        assert success is True
        
        # Verify update
        retrieved = skill_registry.get(skill_id)
        assert retrieved is not None
        assert retrieved.name == "updated_skill"
        assert retrieved.description == "Updated description"
        assert retrieved.type == SkillType.ACTION
        
        # Verify can get by new name
        by_name = skill_registry.get_by_name("updated_skill")
        assert by_name is not None
        assert by_name.id == skill_id
        
        # Verify cannot get by old name
        by_old_name = skill_registry.get_by_name(sample_skill.name)
        assert by_old_name is None
    
    def test_update_nonexistent_skill(self, skill_registry, sample_skill):
        """Test updating a skill that doesn't exist."""
        nonexistent_id = uuid4()
        sample_skill.id = nonexistent_id
        success = skill_registry.update(nonexistent_id, sample_skill)
        assert success is False
    
    def test_unregister_skill(self, skill_registry, sample_skill):
        """Test unregistering a skill."""
        # Register skill
        skill_id = skill_registry.register(sample_skill)
        
        # Verify skill exists
        assert skill_registry.get(skill_id) is not None
        assert skill_registry.get_by_name(sample_skill.name) is not None
        
        # Unregister skill
        success = skill_registry.unregister(skill_id)
        assert success is True
        
        # Verify skill no longer exists
        assert skill_registry.get(skill_id) is None
        assert skill_registry.get_by_name(sample_skill.name) is None
    
    def test_unregister_nonexistent_skill(self, skill_registry):
        """Test unregistering a skill that doesn't exist."""
        nonexistent_id = uuid4()
        success = skill_registry.unregister(nonexistent_id)
        assert success is False
    
    def test_list_all_skills(self, skill_registry, sample_skill, another_skill):
        """Test listing all skills."""
        # Register multiple skills
        skill1_id = skill_registry.register(sample_skill)
        skill2_id = skill_registry.register(another_skill)
        
        # List all skills
        skills = skill_registry.list_all()
        
        # Verify both skills are in the list
        assert len(skills) >= 2
        
        # Find our skills in the list
        skill1 = next((s for s in skills if s.id == skill1_id), None)
        skill2 = next((s for s in skills if s.id == skill2_id), None)
        
        assert skill1 is not None
        assert skill2 is not None
        
        # Verify skill details
        assert skill1.name == sample_skill.name
        assert skill2.name == another_skill.name
    
    def test_list_all_with_type_filter(self, skill_registry, sample_skill, another_skill):
        """Test listing skills with type filter."""
        # Register skills of different types
        skill_registry.register(sample_skill)  # TOOL
        skill_registry.register(another_skill)  # QUERY
        
        # List skills filtered by type
        tool_skills = skill_registry.list_all(skill_type=SkillType.TOOL.value)
        query_skills = skill_registry.list_all(skill_type=SkillType.QUERY.value)
        
        # Verify correct filtering
        assert len(tool_skills) >= 1
        for skill in tool_skills:
            skill_type = skill.type.value if hasattr(skill.type, 'value') else skill.type
            assert skill_type == SkillType.TOOL.value
        
        assert len(query_skills) >= 1
        for skill in query_skills:
            skill_type = skill.type.value if hasattr(skill.type, 'value') else skill.type
            assert skill_type == SkillType.QUERY.value
    
    def test_list_all_with_enabled_filter(self, skill_registry, sample_skill):
        """Test listing skills with enabled filter."""
        # Register skill
        skill_id = skill_registry.register(sample_skill)
        
        # Initially should be enabled
        enabled_skills = skill_registry.list_all(enabled_only=True)
        disabled_skills = skill_registry.list_all(enabled_only=False)
        
        # Skill should be in enabled list
        skill_in_enabled = any(s.id == skill_id for s in enabled_skills)
        assert skill_in_enabled
        
        # Skill should also be in disabled list (when disabled_only=False includes all)
        skill_in_all = any(s.id == skill_id for s in disabled_skills)
        assert skill_in_all
        
        # Disable skill
        skill_registry.disable_skill(skill_id)
        
        # Now skill should not be in enabled-only list
        enabled_skills_after = skill_registry.list_all(enabled_only=True)
        skill_in_enabled_after = any(s.id == skill_id for s in enabled_skills_after)
        assert not skill_in_enabled_after
        
        # But should still be in all skills list
        all_skills_after = skill_registry.list_all(enabled_only=False)
        skill_in_all_after = any(s.id == skill_id for s in all_skills_after)
        assert skill_in_all_after
    
    def test_execute_skill(self, skill_registry, sample_skill):
        """Test executing a skill."""
        # Register skill
        skill_id = skill_registry.register(sample_skill)
        
        # Execute skill with parameters
        result = skill_registry.execute(
            skill_id=skill_id,
            parameters={"input": "test input", "count": 3}
        )
        
        # Verify result (for generic skills, returns placeholder)
        assert result is not None
        assert "message" in result
        assert "parameters" in result
    
    def test_execute_skill_missing_required_param(self, skill_registry, sample_skill):
        """Test executing a skill with missing required parameter."""
        # Register skill
        skill_id = skill_registry.register(sample_skill)
        
        # Try to execute without required parameter
        with pytest.raises(ValueError, match="Required parameter"):
            skill_registry.execute(
                skill_id=skill_id,
                parameters={"count": 3}  # Missing "input"
            )
    
    def test_execute_skill_invalid_param_type(self, skill_registry, sample_skill):
        """Test executing a skill with invalid parameter type."""
        # Register skill
        skill_id = skill_registry.register(sample_skill)
        
        # Try to execute with wrong parameter type
        with pytest.raises(ValueError, match="must be"):
            skill_registry.execute(
                skill_id=skill_id,
                parameters={"input": 123, "count": 3}  # input should be string
            )
    
    def test_execute_disabled_skill(self, skill_registry, sample_skill):
        """Test executing a disabled skill."""
        # Register skill
        skill_id = skill_registry.register(sample_skill)
        
        # Disable skill
        skill_registry.disable_skill(skill_id)
        
        # Try to execute disabled skill
        with pytest.raises(ValueError, match="disabled"):
            skill_registry.execute(
                skill_id=skill_id,
                parameters={"input": "test"}
            )
    
    def test_execute_nonexistent_skill(self, skill_registry):
        """Test executing a skill that doesn't exist."""
        nonexistent_id = uuid4()
        with pytest.raises(ValueError, match="not found"):
            skill_registry.execute(
                skill_id=nonexistent_id,
                parameters={}
            )
    
    def test_execute_by_name(self, skill_registry, sample_skill):
        """Test executing a skill by name."""
        # Register skill
        skill_id = skill_registry.register(sample_skill)
        
        # Execute by name
        result = skill_registry.execute_by_name(
            skill_name=sample_skill.name,
            parameters={"input": "test"}
        )
        
        # Verify result
        assert result is not None
    
    def test_execute_by_name_nonexistent(self, skill_registry):
        """Test executing a skill by name that doesn't exist."""
        with pytest.raises(ValueError, match="not found"):
            skill_registry.execute_by_name(
                skill_name="nonexistent_skill",
                parameters={}
            )
    
    def test_enable_skill(self, skill_registry, sample_skill):
        """Test enabling a skill."""
        # Register skill
        skill_id = skill_registry.register(sample_skill)
        
        # Initially should be enabled
        skill = skill_registry.get(skill_id)
        assert skill.enabled is True
        
        # Disable skill
        skill_registry.disable_skill(skill_id)
        skill = skill_registry.get(skill_id)
        assert skill.enabled is False
        
        # Enable skill
        success = skill_registry.enable_skill(skill_id)
        assert success is True
        
        # Verify skill is enabled
        skill = skill_registry.get(skill_id)
        assert skill.enabled is True
    
    def test_enable_nonexistent_skill(self, skill_registry):
        """Test enabling a skill that doesn't exist."""
        nonexistent_id = uuid4()
        success = skill_registry.enable_skill(nonexistent_id)
        assert success is False
    
    def test_disable_skill(self, skill_registry, sample_skill):
        """Test disabling a skill."""
        # Register skill
        skill_id = skill_registry.register(sample_skill)
        
        # Initially should be enabled
        skill = skill_registry.get(skill_id)
        assert skill.enabled is True
        
        # Disable skill
        success = skill_registry.disable_skill(skill_id)
        assert success is True
        
        # Verify skill is disabled
        skill = skill_registry.get(skill_id)
        assert skill.enabled is False
    
    def test_disable_nonexistent_skill(self, skill_registry):
        """Test disabling a skill that doesn't exist."""
        nonexistent_id = uuid4()
        success = skill_registry.disable_skill(nonexistent_id)
        assert success is False
    
    def test_builtin_skills(self, skill_registry):
        """Test that built-in skills are registered."""
        # Built-in skills should be automatically registered
        help_skill = skill_registry.get_by_name("help")
        list_skills_skill = skill_registry.get_by_name("list_skills")
        skill_info_skill = skill_registry.get_by_name("skill_info")
        
        assert help_skill is not None
        assert list_skills_skill is not None
        assert skill_info_skill is not None
        
        # Verify they are marked as built-in
        assert help_skill.metadata.get("builtin") is True
        assert list_skills_skill.metadata.get("builtin") is True
        assert skill_info_skill.metadata.get("builtin") is True
    
    def test_execute_builtin_help_skill(self, skill_registry):
        """Test executing built-in help skill."""
        # Get help skill
        help_skill = skill_registry.get_by_name("help")
        assert help_skill is not None
        
        # Execute without parameters (general help)
        result = skill_registry.execute(
            skill_id=help_skill.id,
            parameters={}
        )
        
        # Verify result structure
        assert "message" in result
        assert "total_skills" in result
        assert "builtin_skills" in result
        
        # Execute with skill name parameter
        result = skill_registry.execute(
            skill_id=help_skill.id,
            parameters={"skill_name": "help"}
        )
        
        # Verify result contains skill info
        assert "skill" in result
        assert result["skill"] == "help"
        assert "description" in result
        assert "type" in result
    
    def test_execute_builtin_list_skills_skill(self, skill_registry):
        """Test executing built-in list_skills skill."""
        # Get list_skills skill
        list_skills_skill = skill_registry.get_by_name("list_skills")
        assert list_skills_skill is not None
        
        # Execute
        result = skill_registry.execute(
            skill_id=list_skills_skill.id,
            parameters={}
        )
        
        # Verify result structure
        assert "skills" in result
        assert "count" in result
        assert "total" in result
        assert isinstance(result["skills"], list)
    
    def test_execute_builtin_skill_info_skill(self, skill_registry):
        """Test executing built-in skill_info skill."""
        # Get skill_info skill
        skill_info_skill = skill_registry.get_by_name("skill_info")
        assert skill_info_skill is not None
        
        # Execute with skill name
        result = skill_registry.execute(
            skill_id=skill_info_skill.id,
            parameters={"skill_name": "help"}
        )
        
        # Verify result structure
        assert "skill" in result
        assert result["skill"] == "help"
        assert "description" in result
        assert "type" in result
        assert "parameters" in result
        assert "implementation" in result
    
    def test_skill_discovery(self, skill_registry):
        """Test skill discovery from filesystem.
        
        This test should be implemented by concrete classes that support discovery.
        """
        # This is a placeholder test - concrete implementations should override
        # if they support discovery
        pass
    
    def test_skill_persistence(self, skill_registry, sample_skill):
        """Test that skills persist (if persistence is enabled).
        
        This test should be implemented by concrete classes that support persistence.
        """
        # This is a placeholder test - concrete implementations should override
        # if they support persistence
        pass
    
    def test_get_stats(self, skill_registry, sample_skill):
        """Test getting skill registry statistics."""
        # Register a skill
        skill_id = skill_registry.register(sample_skill)
        
        # Get stats
        stats = skill_registry.get_stats()
        
        # Verify stats structure
        assert "total_skills" in stats
        assert "enabled_skills" in stats
        assert "disabled_skills" in stats
        assert "builtin_skills" in stats
        assert "discovered_skills" in stats
        assert "registered_skills" in stats
        assert "skills_by_type" in stats
        assert "persist_to_disk" in stats
        assert "skills_dir" in stats
        
        # Verify counts
        assert stats["total_skills"] >= 4  # 3 built-in + our registered skill
        assert stats["builtin_skills"] >= 3
        assert stats["registered_skills"] >= 1
        
        # Verify skills_by_type includes our skill type
        skill_type = sample_skill.type.value if hasattr(sample_skill.type, 'value') else sample_skill.type
        assert skill_type in stats["skills_by_type"]


class TestInMemorySkillRegistry(TestSkillRegistry):
    """Concrete test class for InMemorySkillRegistry."""
    
    @pytest.fixture
    def skill_registry(self, tmp_path):
        """Create an InMemorySkillRegistry instance for testing."""
        # Use temporary directories
        data_dir = str(tmp_path / "skills_data")
        skills_dir = str(tmp_path / "skills")
        
        # Create registry with persistence disabled for faster tests
        registry = InMemorySkillRegistry(
            persist_to_disk=False,
            data_dir=data_dir,
            skills_dir=skills_dir,
            auto_discover=False,
            auto_load=False
        )
        
        # Clear any existing skills (except built-in)
        registry.clear_all()
        
        yield registry
        
        # Cleanup
        registry.clear_all()
    
    def test_additional_methods(self, skill_registry, sample_skill):
        """Test additional methods specific to InMemorySkillRegistry."""
        # Register skill
        skill_id = skill_registry.register(sample_skill)
        
        # Test __len__
        assert len(skill_registry) >= 4  # 3 built-in + our skill
        
        # Test __contains__
        assert skill_id in skill_registry
        
        # Test __str__
        str_repr = str(skill_registry)
        assert "InMemorySkillRegistry" in str_repr
        assert "skills=" in str_repr
        assert "enabled=" in str_repr
        assert "builtin=" in str_repr
    
    def test_persistence(self, tmp_path):
        """Test persistence to disk."""
        data_dir = str(tmp_path / "skills_persistence_data")
        skills_dir = str(tmp_path / "skills_persistence")
        
        # Create first registry with persistence
        registry1 = InMemorySkillRegistry(
            persist_to_disk=True,
            data_dir=data_dir,
            skills_dir=skills_dir,
            auto_discover=False,
            auto_load=False
        )
        registry1.clear_all()
        
        # Create and register a skill
        skill = Skill(
            name="persistent_skill",
            description="A skill to test persistence",
            type=SkillType.TOOL,
            parameters={"param": {"type": "string"}},
            implementation="test.module:function",
            metadata={"test": "persistence"}
        )
        
        skill_id = registry1.register(skill)
        
        # Create second registry with same data directory
        registry2 = InMemorySkillRegistry(
            persist_to_disk=True,
            data_dir=data_dir,
            skills_dir=skills_dir,
            auto_discover=False,
            auto_load=True
        )
        
        # Verify skill was loaded
        loaded_skill = registry2.get(skill_id)
        assert loaded_skill is not None
        assert loaded_skill.name == "persistent_skill"
        
        # Cleanup
        registry1.clear_all()
        registry2.clear_all()
    
    def test_skill_discovery_filesystem(self, tmp_path):
        """Test skill discovery from filesystem."""
        data_dir = str(tmp_path / "discovery_data")
        skills_dir = str(tmp_path / "discovery_skills")
        
        # Create skills directory structure
        os.makedirs(skills_dir, exist_ok=True)
        
        # Create a skill directory with SKILL.md
        skill_dir = os.path.join(skills_dir, "test_skill")
        os.makedirs(skill_dir, exist_ok=True)
        
        # Create SKILL.md file
        skill_md_content = """---
name: Test Skill
description: A test skill discovered from filesystem
type: tool
---

# Test Skill

This is a test skill discovered from the filesystem.
"""
        
        skill_md_path = os.path.join(skill_dir, "SKILL.md")
        with open(skill_md_path, "w", encoding="utf-8") as f:
            f.write(skill_md_content)
        
        # Create registry with discovery enabled
        registry = InMemorySkillRegistry(
            persist_to_disk=False,
            data_dir=data_dir,
            skills_dir=skills_dir,
            auto_discover=True,
            auto_load=False
        )
        
        # Clear built-in skills to make testing easier
        registry.clear_all()
        
        # Manually trigger discovery
        discovered_skills = registry.discover_skills()
        
        # Verify skill was discovered
        assert len(discovered_skills) >= 1
        
        # Verify discovered skill properties
        discovered_skill = registry.get_by_name("test_skill")
        assert discovered_skill is not None
        assert discovered_skill.name == "test_skill"
        assert "discovered" in discovered_skill.metadata
        assert discovered_skill.metadata["discovered"] is True
        
        # Cleanup
        registry.clear_all()
    
    def test_clear_all(self, skill_registry, sample_skill, another_skill):
        """Test clearing all non-built-in skills."""
        # Register custom skills
        skill1_id = skill_registry.register(sample_skill)
        skill2_id = skill_registry.register(another_skill)
        
        # Verify skills exist
        assert skill_registry.get(skill1_id) is not None
        assert skill_registry.get(skill2_id) is not None
        
        # Get built-in skills
        help_skill = skill_registry.get_by_name("help")
        list_skills_skill = skill_registry.get_by_name("list_skills")
        
        # Clear all non-built-in skills
        skill_registry.clear_all()
        
        # Verify custom skills are gone
        assert skill_registry.get(skill1_id) is None
        assert skill_registry.get(skill2_id) is None
        
        # Verify built-in skills still exist
        assert skill_registry.get_by_name("help") is not None
        assert skill_registry.get_by_name("list_skills") is not None
        assert skill_registry.get(help_skill.id) is not None
        assert skill_registry.get(list_skills_skill.id) is not None
    
    def test_cannot_unregister_builtin_skill(self, skill_registry):
        """Test that built-in skills cannot be unregistered."""
        # Get a built-in skill
        help_skill = skill_registry.get_by_name("help")
        assert help_skill is not None
        
        # Try to unregister built-in skill
        success = skill_registry.unregister(help_skill.id)
        assert success is False
        
        # Verify skill still exists
        assert skill_registry.get_by_name("help") is not None
    
    def test_cannot_overwrite_builtin_skill(self, skill_registry):
        """Test that built-in skills cannot be overwritten."""
        # Get a built-in skill
        help_skill = skill_registry.get_by_name("help")
        assert help_skill is not None
        
        # Try to register a skill with same name
        custom_help_skill = Skill(
            name="help",
            description="Custom help skill",
            type=SkillType.TOOL,
            parameters={},
            implementation="custom.module:help",
            metadata={"custom": True}
        )
        
        # Register should return existing built-in skill ID
        skill_id = skill_registry.register(custom_help_skill)
        assert skill_id == help_skill.id
        
        # Verify skill was not overwritten
        skill = skill_registry.get(skill_id)
        assert skill.metadata.get("builtin") is True
        assert skill.description != "Custom help skill"  # Should still be original description
    
    def test_parameter_validation_comprehensive(self, skill_registry):
        """Test comprehensive parameter validation."""
        # Create skill with various parameter types
        skill = Skill(
            name="validation_skill",
            description="Skill for parameter validation testing",
            type=SkillType.TOOL,
            parameters={
                "string_param": {
                    "type": "string",
                    "description": "String parameter",
                    "required": True
                },
                "number_param": {
                    "type": "number",
                    "description": "Number parameter",
                    "required": False
                },
                "boolean_param": {
                    "type": "boolean",
                    "description": "Boolean parameter",
                    "required": False
                },
                "array_param": {
                    "type": "array",
                    "description": "Array parameter",
                    "required": False
                },
                "object_param": {
                    "type": "object",
                    "description": "Object parameter",
                    "required": False
                }
            },
            implementation="test.module:function"
        )
        
        skill_id = skill_registry.register(skill)
        
        # Test valid parameters
        valid_params = {
            "string_param": "test",
            "number_param": 123,
            "boolean_param": True,
            "array_param": [1, 2, 3],
            "object_param": {"key": "value"}
        }
        
        # Should not raise exception
        result = skill_registry.execute(skill_id, valid_params)
        assert result is not None
        
        # Test invalid string parameter
        invalid_params = {
            "string_param": 123,  # Should be string
            "number_param": 123
        }
        
        with pytest.raises(ValueError, match="must be a string"):
            skill_registry.execute(skill_id, invalid_params)
        
        # Test invalid number parameter
        invalid_params = {
            "string_param": "test",
            "number_param": "not a number"  # Should be number
        }
        
        with pytest.raises(ValueError, match="must be a number"):
            skill_registry.execute(skill_id, invalid_params)
        
        # Test invalid boolean parameter
        invalid_params = {
            "string_param": "test",
            "boolean_param": "not a boolean"  # Should be boolean
        }
        
        with pytest.raises(ValueError, match="must be a boolean"):
            skill_registry.execute(skill_id, invalid_params)
        
        # Test invalid array parameter
        invalid_params = {
            "string_param": "test",
            "array_param": "not an array"  # Should be array
        }
        
        with pytest.raises(ValueError, match="must be an array"):
            skill_registry.execute(skill_id, invalid_params)
        
        # Test invalid object parameter
        invalid_params = {
            "string_param": "test",
            "object_param": "not an object"  # Should be object
        }
        
        with pytest.raises(ValueError, match="must be an object"):
            skill_registry.execute(skill_id, invalid_params)
    
    def test_execute_with_context(self, skill_registry, sample_skill):
        """Test executing a skill with context."""
        # Register skill
        skill_id = skill_registry.register(sample_skill)
        
        # Execute with context
        context = {
            "user_id": "test_user",
            "session_id": "test_session",
            "timestamp": datetime.now().isoformat()
        }
        
        result = skill_registry.execute(
            skill_id=skill_id,
            parameters={"input": "test", "count": 1},
            context=context
        )
        
        # Verify context was passed (generic executor includes it in result)
        assert result is not None
        assert "context" in result
        assert result["context"] == context