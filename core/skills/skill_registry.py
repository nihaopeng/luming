"""
Skill Registry for managing agent skills.

This module provides an in-memory implementation of the SkillRegistry interface
for registering, discovering, and executing skills in the Digital Companion system.
"""

import importlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union
from uuid import UUID, uuid4

from ..abstractions import SkillRegistry
from ..base_types import Skill, SkillType
from ..logging import get_logger_instance
from ..utils import timeit, ensure_directory


logger = get_logger_instance()


# Type alias for skill execution functions
SkillExecutor = Callable[[Dict[str, Any], Optional[Dict[str, Any]]], Any]


class InMemorySkillRegistry(SkillRegistry):
    """
    In-memory implementation of SkillRegistry.
    
    This implementation provides skill registration, discovery, and execution
    capabilities with optional persistence to disk. It supports:
    - Skill registration with metadata
    - Skill discovery by ID, name, or type
    - Skill execution with parameter validation
    - Skill enable/disable management
    - File-system based skill discovery (Agent Skills standard)
    
    Features:
    - In-memory skill storage with persistence
    - Dynamic skill loading from filesystem
    - Skill execution with error handling
    - Skill dependency management
    - Skill metadata and versioning
    """
    
    def __init__(
        self,
        persist_to_disk: bool = True,
        data_dir: Optional[str] = None,
        skills_dir: Optional[str] = None,
        auto_discover: bool = True,
        auto_load: bool = True,
    ):
        """
        Initialize skill registry.
        
        Args:
            persist_to_disk: Whether to persist registered skills to disk
            data_dir: Directory for skill storage (default: ~/.digital-companion/data/skills)
            skills_dir: Directory for skill discovery (default: ~/.digital-companion/skills)
            auto_discover: Whether to automatically discover skills from filesystem
            auto_load: Whether to automatically load skills from disk on initialization
        """
        self.persist_to_disk = persist_to_disk
        self.data_dir = data_dir or self._get_default_data_dir()
        self.skills_dir = skills_dir or self._get_default_skills_dir()
        self.auto_discover = auto_discover
        self.auto_load = auto_load
        
        # Storage
        self._skills: Dict[UUID, Skill] = {}
        self._skill_executors: Dict[UUID, SkillExecutor] = {}
        self._skills_by_name: Dict[str, UUID] = {}
        
        # Lock for thread safety (simplified - in production use threading.Lock)
        self._lock = False
        
        # Initialize
        self._initialize()
    
    def _get_default_data_dir(self) -> str:
        """Get default data directory for skill storage."""
        home_dir = Path.home()
        return str(home_dir / ".digital-companion" / "data" / "skills")
    
    def _get_default_skills_dir(self) -> str:
        """Get default directory for skill discovery."""
        home_dir = Path.home()
        return str(home_dir / ".digital-companion" / "skills")
    
    def _initialize(self) -> None:
        """Initialize the skill registry."""
        # Ensure directories exist
        if self.persist_to_disk:
            ensure_directory(self.data_dir)
        
        ensure_directory(self.skills_dir)
        
        # Load existing skills if auto_load is enabled
        if self.auto_load and self.persist_to_disk:
            self._load_from_disk()
        
        # Discover skills from filesystem if auto_discover is enabled
        if self.auto_discover:
            self.discover_skills()
        
        # Register built-in skills
        self._register_builtin_skills()
        
        logger.info(
            "SkillRegistry initialized",
            skills_count=len(self._skills),
            persist_to_disk=self.persist_to_disk,
            data_dir=self.data_dir,
            skills_dir=self.skills_dir,
        )
    
    def _register_builtin_skills(self) -> None:
        """Register built-in skills."""
        builtin_skills = [
            Skill(
                name="help",
                description="Get help about available skills",
                type=SkillType.QUERY,
                parameters={
                    "skill_name": {
                        "type": "string",
                        "description": "Name of skill to get help for (optional)",
                        "required": False
                    }
                },
                implementation="builtin:help",
                metadata={
                    "builtin": True,
                    "version": "1.0",
                    "author": "Digital Companion System"
                }
            ),
            Skill(
                name="list_skills",
                description="List all available skills",
                type=SkillType.QUERY,
                parameters={},
                implementation="builtin:list_skills",
                metadata={
                    "builtin": True,
                    "version": "1.0",
                    "author": "Digital Companion System"
                }
            ),
            Skill(
                name="skill_info",
                description="Get detailed information about a skill",
                type=SkillType.QUERY,
                parameters={
                    "skill_name": {
                        "type": "string",
                        "description": "Name of skill to get info for",
                        "required": True
                    }
                },
                implementation="builtin:skill_info",
                metadata={
                    "builtin": True,
                    "version": "1.0",
                    "author": "Digital Companion System"
                }
            )
        ]
        
        for skill in builtin_skills:
            # Only register if not already registered
            if skill.name not in self._skills_by_name:
                self.register(skill)
    
    def _acquire_lock(self) -> None:
        """Acquire lock for thread safety."""
        # Simple lock mechanism - in production use threading.Lock
        while self._lock:
            pass  # Busy wait - simplified for this implementation
        self._lock = True
    
    def _release_lock(self) -> None:
        """Release lock."""
        self._lock = False
    
    @timeit
    def register(self, skill: Skill) -> UUID:
        """
        Register a skill and return its ID.
        
        Args:
            skill: Skill to register
            
        Returns:
            UUID of the registered skill
            
        Raises:
            ValueError: If skill with same name already exists
        """
        self._acquire_lock()
        try:
            # Check if skill with same name already exists
            if skill.name in self._skills_by_name:
                existing_id = self._skills_by_name[skill.name]
                existing_skill = self._skills[existing_id]
                
                # Check if it's a built-in skill - don't overwrite
                if existing_skill.metadata.get("builtin"):
                    logger.warning(
                        "Cannot overwrite built-in skill",
                        skill_name=skill.name,
                        existing_skill_id=str(existing_id),
                    )
                    return existing_id
                
                # For non-built-in skills, we can update
                logger.info(
                    "Updating existing skill",
                    skill_name=skill.name,
                    existing_skill_id=str(existing_id),
                )
            
            # Ensure skill has an ID
            if not skill.id:
                skill.id = uuid4()
            
            # Store skill
            self._skills[skill.id] = skill
            self._skills_by_name[skill.name] = skill.id
            
            # Register executor based on implementation
            self._register_executor(skill)
            
            # Persist to disk if enabled
            if self.persist_to_disk:
                self._save_to_disk(skill.id)
            
            logger.info(
                "Skill registered",
                skill_id=str(skill.id),
                skill_name=skill.name,
                skill_type=skill.type.value if hasattr(skill.type, 'value') else skill.type,
            )
            
            return skill.id
        finally:
            self._release_lock()
    
    def _register_executor(self, skill: Skill) -> None:
        """Register executor function for a skill."""
        # For built-in skills, register appropriate executors
        if skill.implementation == "builtin:help":
            self._skill_executors[skill.id] = self._execute_help
        elif skill.implementation == "builtin:list_skills":
            self._skill_executors[skill.id] = self._execute_list_skills
        elif skill.implementation == "builtin:skill_info":
            self._skill_executors[skill.id] = self._execute_skill_info
        else:
            # For other skills, we'll try to load from implementation path
            # This is a placeholder - in a real implementation, you'd load the module
            self._skill_executors[skill.id] = self._execute_generic_skill
    
    def _execute_help(
        self,
        parameters: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Execute help skill."""
        skill_name = parameters.get("skill_name")
        
        if skill_name:
            # Get help for specific skill
            skill_id = self._skills_by_name.get(skill_name)
            if skill_id:
                skill = self._skills[skill_id]
                return {
                    "skill": skill.name,
                    "description": skill.description,
                    "type": skill.type.value if hasattr(skill.type, 'value') else skill.type,
                    "parameters": skill.parameters,
                    "enabled": skill.enabled,
                    "metadata": skill.metadata,
                }
            else:
                return {"error": f"Skill '{skill_name}' not found"}
        else:
            # General help
            return {
                "message": "Available skills. Use help(skill_name) for specific skill help.",
                "total_skills": len(self._skills),
                "builtin_skills": [
                    name for name, skill_id in self._skills_by_name.items()
                    if self._skills[skill_id].metadata.get("builtin")
                ],
            }
    
    def _execute_list_skills(
        self,
        parameters: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Execute list_skills skill."""
        skill_type = parameters.get("type")
        enabled_only = parameters.get("enabled_only", True)
        
        skills_list = []
        for skill_id, skill in self._skills.items():
            # Apply filters
            if skill_type and skill.type != skill_type:
                continue
            if enabled_only and not skill.enabled:
                continue
            
            skills_list.append({
                "name": skill.name,
                "description": skill.description,
                "type": skill.type.value if hasattr(skill.type, 'value') else skill.type,
                "enabled": skill.enabled,
                "builtin": skill.metadata.get("builtin", False),
            })
        
        return {
            "skills": skills_list,
            "count": len(skills_list),
            "total": len(self._skills),
        }
    
    def _execute_skill_info(
        self,
        parameters: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Execute skill_info skill."""
        skill_name = parameters.get("skill_name")
        if not skill_name:
            return {"error": "skill_name parameter is required"}
        
        skill_id = self._skills_by_name.get(skill_name)
        if not skill_id:
            return {"error": f"Skill '{skill_name}' not found"}
        
        skill = self._skills[skill_id]
        return {
            "skill": skill.name,
            "description": skill.description,
            "type": skill.type.value if hasattr(skill.type, 'value') else skill.type,
            "parameters": skill.parameters,
            "implementation": skill.implementation,
            "enabled": skill.enabled,
            "created_at": skill.created_at.isoformat() if skill.created_at else None,
            "metadata": skill.metadata,
        }
    
    def _execute_generic_skill(
        self,
        parameters: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Execute generic skill (placeholder)."""
        # In a real implementation, this would load and execute the skill module
        # For now, return a placeholder response
        return {
            "message": "Skill execution not implemented",
            "parameters": parameters,
            "context": context,
        }
    
    @timeit
    def get(self, skill_id: UUID) -> Optional[Skill]:
        """
        Get a skill by ID.
        
        Args:
            skill_id: ID of the skill to retrieve
            
        Returns:
            Skill if found, None otherwise
        """
        self._acquire_lock()
        try:
            skill = self._skills.get(skill_id)
            
            if skill:
                logger.debug(
                    "Skill retrieved",
                    skill_id=str(skill_id),
                    skill_name=skill.name,
                )
            else:
                logger.debug(
                    "Skill not found",
                    skill_id=str(skill_id),
                )
            
            return skill
        finally:
            self._release_lock()
    
    @timeit
    def get_by_name(self, skill_name: str) -> Optional[Skill]:
        """
        Get a skill by name.
        
        Args:
            skill_name: Name of the skill to retrieve
            
        Returns:
            Skill if found, None otherwise
        """
        self._acquire_lock()
        try:
            skill_id = self._skills_by_name.get(skill_name)
            if skill_id:
                skill = self._skills[skill_id]
                logger.debug(
                    "Skill retrieved by name",
                    skill_name=skill_name,
                    skill_id=str(skill_id),
                )
                return skill
            
            logger.debug(
                "Skill not found by name",
                skill_name=skill_name,
            )
            return None
        finally:
            self._release_lock()
    
    @timeit
    def update(self, skill_id: UUID, skill: Skill) -> bool:
        """
        Update an existing skill.
        
        Args:
            skill_id: ID of the skill to update
            skill: Updated skill data
            
        Returns:
            True if successful, False if skill doesn't exist
        """
        self._acquire_lock()
        try:
            # Check if skill exists
            if skill_id not in self._skills:
                logger.warning(
                    "Cannot update non-existent skill",
                    skill_id=str(skill_id),
                )
                return False
            
            # Ensure IDs match
            if skill.id != skill_id:
                logger.warning(
                    "Skill ID mismatch in update",
                    expected_id=str(skill_id),
                    actual_id=str(skill.id),
                )
                skill.id = skill_id
            
            # Remove old name mapping if name changed
            old_skill = self._skills[skill_id]
            if old_skill.name != skill.name:
                del self._skills_by_name[old_skill.name]
            
            # Update skill
            self._skills[skill_id] = skill
            self._skills_by_name[skill.name] = skill_id
            
            # Update executor
            self._register_executor(skill)
            
            # Persist to disk if enabled
            if self.persist_to_disk:
                self._save_to_disk(skill_id)
            
            logger.info(
                "Skill updated",
                skill_id=str(skill_id),
                skill_name=skill.name,
            )
            
            return True
        finally:
            self._release_lock()
    
    @timeit
    def unregister(self, skill_id: UUID) -> bool:
        """
        Unregister a skill by ID.
        
        Args:
            skill_id: ID of the skill to unregister
            
        Returns:
            True if successful, False if skill doesn't exist
        """
        self._acquire_lock()
        try:
            # Check if skill exists
            if skill_id not in self._skills:
                logger.warning(
                    "Cannot unregister non-existent skill",
                    skill_id=str(skill_id),
                )
                return False
            
            # Check if it's a built-in skill
            skill = self._skills[skill_id]
            if skill.metadata.get("builtin"):
                logger.warning(
                    "Cannot unregister built-in skill",
                    skill_id=str(skill_id),
                    skill_name=skill.name,
                )
                return False
            
            # Remove from storage
            del self._skills_by_name[skill.name]
            del self._skills[skill_id]
            
            # Remove executor
            if skill_id in self._skill_executors:
                del self._skill_executors[skill_id]
            
            # Delete from disk if enabled
            if self.persist_to_disk:
                self._delete_from_disk(skill_id)
            
            logger.info(
                "Skill unregistered",
                skill_id=str(skill_id),
                skill_name=skill.name,
            )
            
            return True
        finally:
            self._release_lock()
    
    @timeit
    def list_all(
        self,
        skill_type: Optional[str] = None,
        enabled_only: bool = True,
    ) -> List[Skill]:
        """
        List all skills, optionally filtered by type and enabled status.
        
        Args:
            skill_type: Optional skill type filter
            enabled_only: Whether to include only enabled skills
            
        Returns:
            List of skills matching the criteria
        """
        self._acquire_lock()
        try:
            skills = []
            for skill in self._skills.values():
                # Apply type filter
                if skill_type:
                    skill_type_str = skill.type.value if hasattr(skill.type, 'value') else skill.type
                    if skill_type_str != skill_type:
                        continue
                
                # Apply enabled filter
                if enabled_only and not skill.enabled:
                    continue
                
                skills.append(skill)
            
            logger.debug(
                "Skills listed",
                skill_type=skill_type,
                enabled_only=enabled_only,
                count=len(skills),
                total=len(self._skills),
            )
            
            return skills
        finally:
            self._release_lock()
    
    @timeit
    def execute(
        self,
        skill_id: UUID,
        parameters: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """
        Execute a skill with given parameters and context.
        
        Args:
            skill_id: ID of the skill to execute
            parameters: Parameters for the skill
            context: Optional execution context
            
        Returns:
            Result of skill execution
            
        Raises:
            ValueError: If skill doesn't exist or is disabled
            RuntimeError: If skill execution fails
        """
        self._acquire_lock()
        try:
            # Check if skill exists
            if skill_id not in self._skills:
                raise ValueError(f"Skill with ID {skill_id} not found")
            
            skill = self._skills[skill_id]
            
            # Check if skill is enabled
            if not skill.enabled:
                raise ValueError(f"Skill '{skill.name}' is disabled")
            
            # Get executor
            executor = self._skill_executors.get(skill_id)
            if not executor:
                raise RuntimeError(f"No executor registered for skill '{skill.name}'")
            
            # Validate parameters against schema
            self._validate_parameters(skill, parameters)
            
            # Execute skill
            try:
                logger.info(
                    "Executing skill",
                    skill_id=str(skill_id),
                    skill_name=skill.name,
                    parameters=parameters,
                )
                
                result = executor(parameters, context)
                
                logger.info(
                    "Skill executed successfully",
                    skill_id=str(skill_id),
                    skill_name=skill.name,
                )
                
                return result
            except Exception as e:
                logger.error(
                    "Skill execution failed",
                    skill_id=str(skill_id),
                    skill_name=skill.name,
                    error=str(e),
                    exc_info=True,
                )
                raise RuntimeError(f"Skill execution failed: {str(e)}")
        finally:
            self._release_lock()
    
    def _validate_parameters(self, skill: Skill, parameters: Dict[str, Any]) -> None:
        """Validate parameters against skill schema."""
        # Simple validation - in a real implementation, use JSON Schema or similar
        skill_params = skill.parameters
        
        for param_name, param_schema in skill_params.items():
            # Check required parameters
            if param_schema.get("required", False) and param_name not in parameters:
                raise ValueError(f"Required parameter '{param_name}' not provided")
            
            # Type validation (simplified)
            if param_name in parameters:
                param_value = parameters[param_name]
                param_type = param_schema.get("type")
                
                if param_type == "string" and not isinstance(param_value, str):
                    raise ValueError(f"Parameter '{param_name}' must be a string")
                elif param_type == "number" and not isinstance(param_value, (int, float)):
                    raise ValueError(f"Parameter '{param_name}' must be a number")
                elif param_type == "boolean" and not isinstance(param_value, bool):
                    raise ValueError(f"Parameter '{param_name}' must be a boolean")
                elif param_type == "array" and not isinstance(param_value, list):
                    raise ValueError(f"Parameter '{param_name}' must be an array")
                elif param_type == "object" and not isinstance(param_value, dict):
                    raise ValueError(f"Parameter '{param_name}' must be an object")
    
    def discover_skills(self) -> List[Skill]:
        """
        Discover skills from the filesystem.
        
        Returns:
            List of discovered skills
        """
        discovered_skills = []
        
        # Don't acquire lock here - register() will handle locking
        if not os.path.exists(self.skills_dir):
            logger.warning(
                "Skills directory does not exist",
                skills_dir=self.skills_dir,
            )
            return discovered_skills
        
        # Discover skills from subdirectories
        items = os.listdir(self.skills_dir)
        
        for item in items:
            skill_dir = os.path.join(self.skills_dir, item)
            
            # Skip hidden directories (starting with .)
            if item.startswith('.'):
                continue
            
            # Only process directories
            if not os.path.isdir(skill_dir):
                continue
            
            # Look for SKILL.md file
            skill_md_path = os.path.join(skill_dir, "SKILL.md")
            if not os.path.exists(skill_md_path):
                logger.debug(
                    "No SKILL.md file found in skill directory",
                    skill_dir=skill_dir,
                )
                continue
            
            try:
                # Parse skill metadata from SKILL.md
                skill = self._parse_skill_md(skill_md_path, item)
                if skill:
                    # Register the skill
                    skill_id = self.register(skill)
                    discovered_skills.append(skill)
                    
                    logger.info(
                        "Skill discovered from filesystem",
                        skill_id=str(skill_id),
                        skill_name=skill.name,
                        skill_dir=skill_dir,
                    )
            except Exception as e:
                logger.error(
                    "Failed to parse skill from directory",
                    skill_dir=skill_dir,
                    error=str(e),
                    exc_info=True,
                )
        
        logger.info(
            "Skill discovery completed",
            discovered_count=len(discovered_skills),
            skills_dir=self.skills_dir,
        )
        
        return discovered_skills
    
    def _parse_skill_md(self, skill_md_path: str, skill_dir_name: str) -> Optional[Skill]:
        """Parse skill metadata from SKILL.md file."""
        try:
            with open(skill_md_path, "r", encoding="utf-8") as f:
                content = f.read()
            
            # Parse frontmatter (simplified)
            # In a real implementation, use a proper frontmatter parser
            lines = content.strip().split("\n")
            
            # Look for YAML frontmatter
            if lines and lines[0] == "---":
                end_idx = None
                for i in range(1, len(lines)):
                    if lines[i] == "---":
                        end_idx = i
                        break
                
                if end_idx:
                    frontmatter_lines = lines[1:end_idx]
                    # Parse frontmatter (simplified)
                    metadata = {}
                    for line in frontmatter_lines:
                        if ":" in line:
                            key, value = line.split(":", 1)
                            metadata[key.strip()] = value.strip().strip('"\'')
            
            # Extract name and description from content
            name = skill_dir_name
            description = ""
            
            # Look for title (first line after frontmatter or first line)
            content_start = end_idx + 1 if end_idx else 0
            if content_start < len(lines):
                # First non-empty line after frontmatter is often the title
                for i in range(content_start, len(lines)):
                    line = lines[i].strip()
                    if line and not line.startswith("#"):
                        # Use as description
                        description = line
                        break
            
            # Create skill
            skill = Skill(
                name=name,
                description=description or f"Skill from {skill_dir_name}",
                type=SkillType.TOOL,  # Default type
                parameters={},
                implementation=f"file:{skill_dir_name}",
                metadata={
                    "discovered": True,
                    "skill_dir": skill_dir_name,
                    "skill_md_path": skill_md_path,
                    **metadata,
                }
            )
            
            return skill
        except Exception as e:
            logger.error(
                "Failed to parse SKILL.md",
                skill_md_path=skill_md_path,
                error=str(e),
                exc_info=True,
            )
            return None
    
    def _get_skill_file_path(self, skill_id: UUID) -> str:
        """Get file path for a skill."""
        return os.path.join(self.data_dir, f"{skill_id}.json")
    
    def _save_to_disk(self, skill_id: UUID) -> None:
        """Save a skill to disk."""
        try:
            skill = self._skills.get(skill_id)
            if not skill:
                return
            
            file_path = self._get_skill_file_path(skill_id)
            
            # Convert skill to dict
            skill_dict = skill.dict()
            
            # Convert UUIDs to strings for JSON serialization
            skill_dict["id"] = str(skill_dict["id"])
            
            # Convert datetime to ISO format
            if "created_at" in skill_dict and skill_dict["created_at"]:
                if isinstance(skill_dict["created_at"], datetime):
                    skill_dict["created_at"] = skill_dict["created_at"].isoformat()
            
            # Convert SkillType to string
            if "type" in skill_dict and isinstance(skill_dict["type"], SkillType):
                skill_dict["type"] = skill_dict["type"].value
            
            # Write to file
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(skill_dict, f, indent=2, ensure_ascii=False)
            
            logger.debug(
                "Skill saved to disk",
                skill_id=str(skill_id),
                file_path=file_path,
            )
        except Exception as e:
            logger.error(
                "Failed to save skill to disk",
                skill_id=str(skill_id),
                error=str(e),
                exc_info=True,
            )
    
    def _load_from_disk(self) -> None:
        """Load skills from disk."""
        try:
            if not os.path.exists(self.data_dir):
                return
            
            # Load skills from disk
            for filename in os.listdir(self.data_dir):
                if filename.endswith(".json"):
                    file_path = os.path.join(self.data_dir, filename)
                    try:
                        with open(file_path, "r", encoding="utf-8") as f:
                            skill_dict = json.load(f)
                        
                        # Convert string ID back to UUID
                        if "id" in skill_dict:
                            skill_dict["id"] = UUID(skill_dict["id"])
                        
                        # Convert ISO string back to datetime
                        if "created_at" in skill_dict and skill_dict["created_at"]:
                            if isinstance(skill_dict["created_at"], str):
                                skill_dict["created_at"] = datetime.fromisoformat(skill_dict["created_at"])
                        
                        # Convert type string back to SkillType enum
                        if "type" in skill_dict and isinstance(skill_dict["type"], str):
                            try:
                                skill_dict["type"] = SkillType(skill_dict["type"])
                            except ValueError:
                                # If it's not a valid SkillType, keep as string
                                pass
                        
                        # Create skill
                        skill = Skill(**skill_dict)
                        
                        # Register skill (but don't trigger discovery)
                        self._skills[skill.id] = skill
                        self._skills_by_name[skill.name] = skill.id
                        self._register_executor(skill)
                        
                        logger.debug(
                            "Skill loaded from disk",
                            skill_id=str(skill.id),
                            skill_name=skill.name,
                        )
                    except Exception as e:
                        logger.error(
                            "Failed to load skill from file",
                            file_path=file_path,
                            error=str(e),
                            exc_info=True,
                        )
            
            logger.info(
                "Skills loaded from disk",
                count=len(self._skills),
                data_dir=self.data_dir,
            )
        except Exception as e:
            logger.error(
                "Failed to load skills from disk",
                error=str(e),
                exc_info=True,
            )
    
    def _delete_from_disk(self, skill_id: UUID) -> None:
        """Delete a skill from disk."""
        try:
            file_path = self._get_skill_file_path(skill_id)
            
            if os.path.exists(file_path):
                os.remove(file_path)
                logger.debug(
                    "Skill deleted from disk",
                    skill_id=str(skill_id),
                    file_path=file_path,
                )
        except Exception as e:
            logger.error(
                "Failed to delete skill from disk",
                skill_id=str(skill_id),
                error=str(e),
                exc_info=True,
            )
    
    def enable_skill(self, skill_id: UUID) -> bool:
        """
        Enable a skill.
        
        Args:
            skill_id: ID of the skill to enable
            
        Returns:
            True if successful, False if skill doesn't exist
        """
        self._acquire_lock()
        try:
            if skill_id not in self._skills:
                return False
            
            skill = self._skills[skill_id]
            skill.enabled = True
            
            # Persist change
            if self.persist_to_disk:
                self._save_to_disk(skill_id)
            
            logger.info(
                "Skill enabled",
                skill_id=str(skill_id),
                skill_name=skill.name,
            )
            
            return True
        finally:
            self._release_lock()
    
    def disable_skill(self, skill_id: UUID) -> bool:
        """
        Disable a skill.
        
        Args:
            skill_id: ID of the skill to disable
            
        Returns:
            True if successful, False if skill doesn't exist
        """
        self._acquire_lock()
        try:
            if skill_id not in self._skills:
                return False
            
            skill = self._skills[skill_id]
            skill.enabled = False
            
            # Persist change
            if self.persist_to_disk:
                self._save_to_disk(skill_id)
            
            logger.info(
                "Skill disabled",
                skill_id=str(skill_id),
                skill_name=skill.name,
            )
            
            return True
        finally:
            self._release_lock()
    
    def execute_by_name(
        self,
        skill_name: str,
        parameters: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """
        Execute a skill by name.
        
        Args:
            skill_name: Name of the skill to execute
            parameters: Parameters for the skill
            context: Optional execution context
            
        Returns:
            Result of skill execution
            
        Raises:
            ValueError: If skill doesn't exist
        """
        skill = self.get_by_name(skill_name)
        if not skill:
            raise ValueError(f"Skill '{skill_name}' not found")
        
        return self.execute(skill.id, parameters, context)
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get skill registry statistics.
        
        Returns:
            Dictionary with statistics
        """
        self._acquire_lock()
        try:
            # Count skills by type
            skills_by_type = {}
            for skill in self._skills.values():
                skill_type = skill.type.value if hasattr(skill.type, 'value') else skill.type
                skills_by_type[skill_type] = skills_by_type.get(skill_type, 0) + 1
            
            # Count enabled/disabled skills
            enabled_count = sum(1 for skill in self._skills.values() if skill.enabled)
            disabled_count = len(self._skills) - enabled_count
            
            # Count built-in vs discovered skills
            builtin_count = sum(1 for skill in self._skills.values() if skill.metadata.get("builtin"))
            discovered_count = sum(1 for skill in self._skills.values() if skill.metadata.get("discovered"))
            registered_count = len(self._skills) - builtin_count - discovered_count
            
            stats = {
                "total_skills": len(self._skills),
                "enabled_skills": enabled_count,
                "disabled_skills": disabled_count,
                "builtin_skills": builtin_count,
                "discovered_skills": discovered_count,
                "registered_skills": registered_count,
                "skills_by_type": skills_by_type,
                "persist_to_disk": self.persist_to_disk,
                "skills_dir": self.skills_dir,
            }
            
            return stats
        finally:
            self._release_lock()
    
    def clear_all(self) -> None:
        """
        Clear all skills (except built-in ones).
        
        Warning: This will delete all non-built-in skills including persisted ones.
        """
        self._acquire_lock()
        try:
            # Keep only built-in skills
            skills_to_keep = {}
            skills_by_name_to_keep = {}
            executors_to_keep = {}
            
            for skill_id, skill in self._skills.items():
                if skill.metadata.get("builtin"):
                    skills_to_keep[skill_id] = skill
                    skills_by_name_to_keep[skill.name] = skill_id
                    if skill_id in self._skill_executors:
                        executors_to_keep[skill_id] = self._skill_executors[skill_id]
            
            # Update storage
            self._skills = skills_to_keep
            self._skills_by_name = skills_by_name_to_keep
            self._skill_executors = executors_to_keep
            
            # Clear disk storage if enabled (except built-in skills)
            if self.persist_to_disk and os.path.exists(self.data_dir):
                for filename in os.listdir(self.data_dir):
                    if filename.endswith(".json"):
                        file_path = os.path.join(self.data_dir, filename)
                        try:
                            # Extract skill ID from filename
                            skill_id_str = filename[:-5]  # Remove .json
                            skill_id = UUID(skill_id_str)
                            
                            # Only delete if not a built-in skill
                            if skill_id not in self._skills:
                                os.remove(file_path)
                        except Exception as e:
                            logger.error(
                                "Failed to delete skill file",
                                file_path=file_path,
                                error=str(e),
                            )
            
            logger.info(
                "All non-built-in skills cleared",
                remaining_skills=len(self._skills),
            )
        finally:
            self._release_lock()
    
    def __len__(self) -> int:
        """Get number of skills."""
        return len(self._skills)
    
    def __contains__(self, skill_id: UUID) -> bool:
        """Check if skill exists."""
        return skill_id in self._skills
    
    def __str__(self) -> str:
        """String representation."""
        stats = self.get_stats()
        return (
            f"InMemorySkillRegistry(skills={stats['total_skills']}, "
            f"enabled={stats['enabled_skills']}, "
            f"builtin={stats['builtin_skills']}, "
            f"persist={self.persist_to_disk})"
        )