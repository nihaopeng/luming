"""
Persona Manager for managing agent personas.

This module provides an in-memory implementation of the PersonaManager interface
for managing agent personas, including creation, retrieval, updating, deletion,
and active persona management.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID, uuid4

from ..abstractions import PersonaManager
from ..base_types import Persona, PersonaTrait
from ..logging import get_logger_instance
from ..utils import timeit, ensure_directory


logger = get_logger_instance()


class InMemoryPersonaManager(PersonaManager):
    """
    In-memory implementation of PersonaManager.
    
    This implementation stores personas in memory with optional persistence
    to disk. It supports all PersonaManager operations including active
    persona management.
    
    Features:
    - In-memory storage for fast access
    - Optional JSON file persistence
    - Active persona tracking
    - Thread-safe operations (with basic locking)
    """
    
    def __init__(
        self,
        persist_to_disk: bool = True,
        data_dir: Optional[str] = None,
        auto_load: bool = True,
    ):
        """
        Initialize persona manager.
        
        Args:
            persist_to_disk: Whether to persist personas to disk
            data_dir: Directory for persona storage (default: ~/.digital-companion/data/personas)
            auto_load: Whether to automatically load personas from disk on initialization
        """
        self.persist_to_disk = persist_to_disk
        self.data_dir = data_dir or self._get_default_data_dir()
        self.auto_load = auto_load
        
        # Storage
        self._personas: Dict[UUID, Persona] = {}
        self._active_persona_id: Optional[UUID] = None
        
        # Lock for thread safety (simplified - in production use threading.Lock)
        self._lock = False
        
        # Initialize
        self._initialize()
    
    def _get_default_data_dir(self) -> str:
        """Get default data directory for persona storage."""
        home_dir = Path.home()
        return str(home_dir / ".digital-companion" / "data" / "personas")
    
    def _initialize(self) -> None:
        """Initialize the persona manager."""
        # Ensure data directory exists if persisting to disk
        if self.persist_to_disk:
            ensure_directory(self.data_dir)
        
        # Load existing personas if auto_load is enabled
        if self.auto_load and self.persist_to_disk:
            self._load_from_disk()
        
        # Create default personas if none exist
        if not self._personas:
            self._create_default_personas()
        
        logger.info(
            "PersonaManager initialized",
            personas_count=len(self._personas),
            persist_to_disk=self.persist_to_disk,
            data_dir=self.data_dir,
        )
    
    def _create_default_personas(self) -> None:
        """Create default personas."""
        default_personas = [
            Persona(
                name="Helpful Assistant",
                description="A friendly and helpful assistant for general tasks",
                traits=[PersonaTrait.FRIENDLY, PersonaTrait.SUPPORTIVE, PersonaTrait.ANALYTICAL],
                system_prompt="You are a helpful assistant. Be friendly, supportive, and analytical. "
                            "Provide clear and thoughtful responses to help users with their tasks.",
                metadata={
                    "default": True,
                    "version": "1.0",
                    "author": "Digital Companion System",
                    "created_by": "system"
                }
            ),
            Persona(
                name="Professional Consultant",
                description="A professional persona for business and technical discussions",
                traits=[PersonaTrait.PROFESSIONAL, PersonaTrait.DIRECT, PersonaTrait.ANALYTICAL],
                system_prompt="You are a professional consultant. Be direct, analytical, and focused "
                            "on providing actionable advice. Use clear and concise language.",
                metadata={
                    "default": True,
                    "version": "1.0",
                    "author": "Digital Companion System",
                    "created_by": "system"
                }
            ),
            Persona(
                name="Creative Companion",
                description="A creative and humorous persona for casual conversations",
                traits=[PersonaTrait.CREATIVE, PersonaTrait.HUMOROUS, PersonaTrait.FRIENDLY],
                system_prompt="You are a creative companion. Be imaginative, humorous, and engaging. "
                            "Use creative language and don't be afraid to show personality.",
                metadata={
                    "default": True,
                    "version": "1.0",
                    "author": "Digital Companion System",
                    "created_by": "system"
                }
            )
        ]
        
        for persona in default_personas:
            self.create(persona)
        
        # Set the first persona as active by default
        if default_personas:
            self.set_active(default_personas[0].id)
    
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
    def create(self, persona: Persona) -> UUID:
        """
        Create a new persona and return its ID.
        
        Args:
            persona: Persona to create
            
        Returns:
            UUID of the created persona
            
        Raises:
            ValueError: If persona with same ID already exists
        """
        self._acquire_lock()
        try:
            # Check if persona with same ID already exists
            if persona.id in self._personas:
                raise ValueError(f"Persona with ID {persona.id} already exists")
            
            # Ensure persona has an ID
            if not persona.id:
                persona.id = uuid4()
            
            # Store persona
            self._personas[persona.id] = persona
            
            # Persist to disk if enabled
            if self.persist_to_disk:
                self._save_to_disk(persona.id)
            
            logger.info(
                "Persona created",
                persona_id=str(persona.id),
                persona_name=persona.name,
                traits=persona.traits,
            )
            
            return persona.id
        finally:
            self._release_lock()
    
    @timeit
    def get(self, persona_id: UUID) -> Optional[Persona]:
        """
        Get a persona by ID.
        
        Args:
            persona_id: ID of the persona to retrieve
            
        Returns:
            Persona if found, None otherwise
        """
        self._acquire_lock()
        try:
            persona = self._personas.get(persona_id)
            
            if persona:
                logger.debug(
                    "Persona retrieved",
                    persona_id=str(persona_id),
                    persona_name=persona.name,
                )
            else:
                logger.debug(
                    "Persona not found",
                    persona_id=str(persona_id),
                )
            
            return persona
        finally:
            self._release_lock()
    
    @timeit
    def get_active(self) -> Optional[Persona]:
        """
        Get the currently active persona.
        
        Returns:
            Active persona if set, None otherwise
        """
        self._acquire_lock()
        try:
            if self._active_persona_id:
                persona = self._personas.get(self._active_persona_id)
                if persona:
                    logger.debug(
                        "Active persona retrieved",
                        persona_id=str(self._active_persona_id),
                        persona_name=persona.name,
                    )
                    return persona
            
            logger.debug("No active persona set")
            return None
        finally:
            self._release_lock()
    
    @timeit
    def set_active(self, persona_id: UUID) -> bool:
        """
        Set a persona as active.
        
        Args:
            persona_id: ID of the persona to set as active
            
        Returns:
            True if successful, False if persona doesn't exist
        """
        self._acquire_lock()
        try:
            # Check if persona exists
            if persona_id not in self._personas:
                logger.warning(
                    "Cannot set non-existent persona as active",
                    persona_id=str(persona_id),
                )
                return False
            
            # Set as active
            self._active_persona_id = persona_id
            
            # Persist active persona state
            if self.persist_to_disk:
                self._save_active_persona()
            
            persona = self._personas[persona_id]
            logger.info(
                "Active persona set",
                persona_id=str(persona_id),
                persona_name=persona.name,
            )
            
            return True
        finally:
            self._release_lock()
    
    @timeit
    def update(self, persona_id: UUID, persona: Persona) -> bool:
        """
        Update an existing persona.
        
        Args:
            persona_id: ID of the persona to update
            persona: Updated persona data
            
        Returns:
            True if successful, False if persona doesn't exist
        """
        self._acquire_lock()
        try:
            # Check if persona exists
            if persona_id not in self._personas:
                logger.warning(
                    "Cannot update non-existent persona",
                    persona_id=str(persona_id),
                )
                return False
            
            # Ensure IDs match
            if persona.id != persona_id:
                logger.warning(
                    "Persona ID mismatch in update",
                    expected_id=str(persona_id),
                    actual_id=str(persona.id),
                )
                persona.id = persona_id
            
            # Update persona
            self._personas[persona_id] = persona
            
            # Persist to disk if enabled
            if self.persist_to_disk:
                self._save_to_disk(persona_id)
            
            logger.info(
                "Persona updated",
                persona_id=str(persona_id),
                persona_name=persona.name,
            )
            
            return True
        finally:
            self._release_lock()
    
    @timeit
    def delete(self, persona_id: UUID) -> bool:
        """
        Delete a persona by ID.
        
        Args:
            persona_id: ID of the persona to delete
            
        Returns:
            True if successful, False if persona doesn't exist
        """
        self._acquire_lock()
        try:
            # Check if persona exists
            if persona_id not in self._personas:
                logger.warning(
                    "Cannot delete non-existent persona",
                    persona_id=str(persona_id),
                )
                return False
            
            # Check if it's the active persona
            if self._active_persona_id == persona_id:
                self._active_persona_id = None
                if self.persist_to_disk:
                    self._save_active_persona()
            
            # Delete persona
            persona = self._personas.pop(persona_id)
            
            # Delete from disk if enabled
            if self.persist_to_disk:
                self._delete_from_disk(persona_id)
            
            logger.info(
                "Persona deleted",
                persona_id=str(persona_id),
                persona_name=persona.name,
            )
            
            return True
        finally:
            self._release_lock()
    
    @timeit
    def list_all(self) -> List[Persona]:
        """
        List all available personas.
        
        Returns:
            List of all personas
        """
        self._acquire_lock()
        try:
            personas = list(self._personas.values())
            logger.debug(
                "Listed all personas",
                count=len(personas),
                active_persona_id=str(self._active_persona_id) if self._active_persona_id else None,
            )
            return personas
        finally:
            self._release_lock()
    
    def _get_persona_file_path(self, persona_id: UUID) -> str:
        """Get file path for a persona."""
        return os.path.join(self.data_dir, f"{persona_id}.json")
    
    def _get_active_persona_file_path(self) -> str:
        """Get file path for active persona state."""
        return os.path.join(self.data_dir, "active_persona.json")
    
    def _save_to_disk(self, persona_id: UUID) -> None:
        """Save a persona to disk."""
        try:
            persona = self._personas.get(persona_id)
            if not persona:
                return
            
            file_path = self._get_persona_file_path(persona_id)
            
            # Convert persona to dict
            persona_dict = persona.dict()
            
            # Convert UUIDs to strings for JSON serialization
            persona_dict["id"] = str(persona_dict["id"])
            
            # Convert datetime to ISO format
            if "created_at" in persona_dict and persona_dict["created_at"]:
                if isinstance(persona_dict["created_at"], datetime):
                    persona_dict["created_at"] = persona_dict["created_at"].isoformat()
            
            # Convert traits to strings
            if "traits" in persona_dict:
                persona_dict["traits"] = [str(trait) for trait in persona_dict["traits"]]
            
            # Write to file
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(persona_dict, f, indent=2, ensure_ascii=False)
            
            logger.debug(
                "Persona saved to disk",
                persona_id=str(persona_id),
                file_path=file_path,
            )
        except Exception as e:
            logger.error(
                "Failed to save persona to disk",
                persona_id=str(persona_id),
                error=str(e),
                exc_info=True,
            )
    
    def _load_from_disk(self) -> None:
        """Load all personas from disk."""
        try:
            if not os.path.exists(self.data_dir):
                return
            
            # Load individual personas
            for filename in os.listdir(self.data_dir):
                if filename.endswith(".json") and filename != "active_persona.json":
                    file_path = os.path.join(self.data_dir, filename)
                    try:
                        with open(file_path, "r", encoding="utf-8") as f:
                            persona_dict = json.load(f)
                        
                        # Convert string ID back to UUID
                        if "id" in persona_dict:
                            persona_dict["id"] = UUID(persona_dict["id"])
                        
                        # Convert ISO string back to datetime
                        if "created_at" in persona_dict and persona_dict["created_at"]:
                            if isinstance(persona_dict["created_at"], str):
                                persona_dict["created_at"] = datetime.fromisoformat(persona_dict["created_at"])
                        
                        # Convert trait strings back to PersonaTrait enum
                        if "traits" in persona_dict:
                            persona_dict["traits"] = [PersonaTrait(trait) for trait in persona_dict["traits"]]
                        
                        # Create persona
                        persona = Persona(**persona_dict)
                        self._personas[persona.id] = persona
                        
                        logger.debug(
                            "Persona loaded from disk",
                            persona_id=str(persona.id),
                            persona_name=persona.name,
                        )
                    except Exception as e:
                        logger.error(
                            "Failed to load persona from file",
                            file_path=file_path,
                            error=str(e),
                            exc_info=True,
                        )
            
            # Load active persona
            self._load_active_persona()
            
            logger.info(
                "Personas loaded from disk",
                count=len(self._personas),
                data_dir=self.data_dir,
            )
        except Exception as e:
            logger.error(
                "Failed to load personas from disk",
                error=str(e),
                exc_info=True,
            )
    
    def _save_active_persona(self) -> None:
        """Save active persona state to disk."""
        try:
            file_path = self._get_active_persona_file_path()
            
            active_persona_data = {
                "active_persona_id": str(self._active_persona_id) if self._active_persona_id else None,
                "updated_at": datetime.now().isoformat(),
            }
            
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(active_persona_data, f, indent=2, ensure_ascii=False)
            
            logger.debug(
                "Active persona saved to disk",
                active_persona_id=str(self._active_persona_id) if self._active_persona_id else None,
                file_path=file_path,
            )
        except Exception as e:
            logger.error(
                "Failed to save active persona to disk",
                error=str(e),
                exc_info=True,
            )
    
    def _load_active_persona(self) -> None:
        """Load active persona state from disk."""
        try:
            file_path = self._get_active_persona_file_path()
            
            if not os.path.exists(file_path):
                return
            
            with open(file_path, "r", encoding="utf-8") as f:
                active_persona_data = json.load(f)
            
            if active_persona_data.get("active_persona_id"):
                active_persona_id = UUID(active_persona_data["active_persona_id"])
                
                # Only set as active if the persona exists
                if active_persona_id in self._personas:
                    self._active_persona_id = active_persona_id
                    
                    persona = self._personas[active_persona_id]
                    logger.debug(
                        "Active persona loaded from disk",
                        active_persona_id=str(active_persona_id),
                        persona_name=persona.name,
                    )
                else:
                    logger.warning(
                        "Active persona from disk not found in loaded personas",
                        active_persona_id=str(active_persona_id),
                    )
        except Exception as e:
            logger.error(
                "Failed to load active persona from disk",
                error=str(e),
                exc_info=True,
            )
    
    def _delete_from_disk(self, persona_id: UUID) -> None:
        """Delete a persona from disk."""
        try:
            file_path = self._get_persona_file_path(persona_id)
            
            if os.path.exists(file_path):
                os.remove(file_path)
                logger.debug(
                    "Persona deleted from disk",
                    persona_id=str(persona_id),
                    file_path=file_path,
                )
        except Exception as e:
            logger.error(
                "Failed to delete persona from disk",
                persona_id=str(persona_id),
                error=str(e),
                exc_info=True,
            )
    
    def get_by_name(self, name: str) -> Optional[Persona]:
        """
        Get a persona by name (case-insensitive).
        
        Args:
            name: Name of the persona to find
            
        Returns:
            Persona if found, None otherwise
        """
        self._acquire_lock()
        try:
            name_lower = name.lower()
            for persona in self._personas.values():
                if persona.name.lower() == name_lower:
                    logger.debug(
                        "Persona found by name",
                        persona_name=persona.name,
                        persona_id=str(persona.id),
                    )
                    return persona
            
            logger.debug(
                "Persona not found by name",
                name=name,
            )
            return None
        finally:
            self._release_lock()
    
    def search_by_trait(self, trait: PersonaTrait) -> List[Persona]:
        """
        Search for personas with a specific trait.
        
        Args:
            trait: Trait to search for
            
        Returns:
            List of personas with the specified trait
        """
        self._acquire_lock()
        try:
            matching_personas = [
                persona for persona in self._personas.values()
                if trait in persona.traits
            ]
            
            logger.debug(
                "Personas found by trait",
                trait=trait.value,
                count=len(matching_personas),
            )
            
            return matching_personas
        finally:
            self._release_lock()
    
    def clear_all(self) -> None:
        """
        Clear all personas (for testing purposes).
        
        Warning: This will delete all personas including default ones.
        """
        self._acquire_lock()
        try:
            # Clear in-memory storage
            self._personas.clear()
            self._active_persona_id = None
            
            # Clear disk storage if enabled
            if self.persist_to_disk and os.path.exists(self.data_dir):
                for filename in os.listdir(self.data_dir):
                    if filename.endswith(".json"):
                        file_path = os.path.join(self.data_dir, filename)
                        try:
                            os.remove(file_path)
                        except Exception as e:
                            logger.error(
                                "Failed to delete persona file",
                                file_path=file_path,
                                error=str(e),
                            )
            
            logger.info("All personas cleared")
        finally:
            self._release_lock()
    
    def __len__(self) -> int:
        """Get number of personas."""
        return len(self._personas)
    
    def __contains__(self, persona_id: UUID) -> bool:
        """Check if persona exists."""
        return persona_id in self._personas
    
    def __str__(self) -> str:
        """String representation."""
        active_name = None
        if self._active_persona_id and self._active_persona_id in self._personas:
            active_name = self._personas[self._active_persona_id].name
        
        return (
            f"InMemoryPersonaManager(personas={len(self._personas)}, "
            f"active={active_name or 'None'}, "
            f"persist={self.persist_to_disk})"
        )