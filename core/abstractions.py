"""
Abstract base classes for Digital Companion subsystems.

This module defines the interfaces for Memory, Persona, Event, and Skills
subsystems following the Agent Skills standard.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union
from uuid import UUID

from .base_types import (
    AgentState,
    Conversation,
    Event,
    Memory,
    Message,
    Persona,
    Skill,
)


class MemoryStore(ABC):
    """Abstract interface for memory storage and retrieval."""
    
    @abstractmethod
    def store(self, memory: Memory) -> UUID:
        """Store a memory and return its ID."""
        pass
    
    @abstractmethod
    def retrieve(self, memory_id: UUID) -> Optional[Memory]:
        """Retrieve a memory by ID."""
        pass
    
    @abstractmethod
    def search(
        self,
        query: str,
        memory_type: Optional[str] = None,
        limit: int = 10,
        min_importance: float = 0.0,
    ) -> List[Memory]:
        """Search for memories matching the query."""
        pass
    
    @abstractmethod
    def update(self, memory_id: UUID, memory: Memory) -> bool:
        """Update an existing memory."""
        pass
    
    @abstractmethod
    def delete(self, memory_id: UUID) -> bool:
        """Delete a memory by ID."""
        pass
    
    @abstractmethod
    def list_all(
        self,
        memory_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Memory]:
        """List all memories, optionally filtered by type."""
        pass


class PersonaManager(ABC):
    """Abstract interface for persona management."""
    
    @abstractmethod
    def create(self, persona: Persona) -> UUID:
        """Create a new persona and return its ID."""
        pass
    
    @abstractmethod
    def get(self, persona_id: UUID) -> Optional[Persona]:
        """Get a persona by ID."""
        pass
    
    @abstractmethod
    def get_active(self) -> Optional[Persona]:
        """Get the currently active persona."""
        pass
    
    @abstractmethod
    def set_active(self, persona_id: UUID) -> bool:
        """Set a persona as active."""
        pass
    
    @abstractmethod
    def update(self, persona_id: UUID, persona: Persona) -> bool:
        """Update an existing persona."""
        pass
    
    @abstractmethod
    def delete(self, persona_id: UUID) -> bool:
        """Delete a persona by ID."""
        pass
    
    @abstractmethod
    def list_all(self) -> List[Persona]:
        """List all available personas."""
        pass


class EventBus(ABC):
    """Abstract interface for event publishing and subscription."""
    
    @abstractmethod
    def publish(self, event: Event) -> UUID:
        """Publish an event and return its ID."""
        pass
    
    @abstractmethod
    def subscribe(
        self,
        event_type: str,
        callback: callable,
        subscriber_id: Optional[str] = None,
    ) -> str:
        """Subscribe to events of a specific type."""
        pass
    
    @abstractmethod
    def unsubscribe(self, subscription_id: str) -> bool:
        """Unsubscribe from events."""
        pass
    
    @abstractmethod
    def get_recent_events(
        self,
        event_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Event]:
        """Get recent events, optionally filtered by type."""
        pass
    
    @abstractmethod
    def get_event(self, event_id: UUID) -> Optional[Event]:
        """Get an event by ID."""
        pass


class SkillRegistry(ABC):
    """Abstract interface for skill registration and discovery."""
    
    @abstractmethod
    def register(self, skill: Skill) -> UUID:
        """Register a skill and return its ID."""
        pass
    
    @abstractmethod
    def get(self, skill_id: UUID) -> Optional[Skill]:
        """Get a skill by ID."""
        pass
    
    @abstractmethod
    def get_by_name(self, skill_name: str) -> Optional[Skill]:
        """Get a skill by name."""
        pass
    
    @abstractmethod
    def update(self, skill_id: UUID, skill: Skill) -> bool:
        """Update an existing skill."""
        pass
    
    @abstractmethod
    def unregister(self, skill_id: UUID) -> bool:
        """Unregister a skill by ID."""
        pass
    
    @abstractmethod
    def list_all(
        self,
        skill_type: Optional[str] = None,
        enabled_only: bool = True,
    ) -> List[Skill]:
        """List all skills, optionally filtered by type and enabled status."""
        pass
    
    @abstractmethod
    def execute(
        self,
        skill_id: UUID,
        parameters: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Execute a skill with given parameters and context."""
        pass


class AgentCore(ABC):
    """Abstract interface for the core agent functionality."""
    
    @abstractmethod
    def initialize(self) -> bool:
        """Initialize the agent."""
        pass
    
    @abstractmethod
    def get_state(self) -> AgentState:
        """Get the current agent state."""
        pass
    
    @abstractmethod
    def process_message(self, message: Message) -> Message:
        """Process a user message and return a response."""
        pass
    
    @abstractmethod
    def start_conversation(self) -> Conversation:
        """Start a new conversation."""
        pass
    
    @abstractmethod
    def end_conversation(self) -> bool:
        """End the current conversation."""
        pass
    
    @abstractmethod
    def load_memories(self, query: str, limit: int = 5) -> List[Memory]:
        """Load relevant memories for a query."""
        pass
    
    @abstractmethod
    def save_memory(self, memory: Memory) -> UUID:
        """Save a memory."""
        pass
    
    @abstractmethod
    def invoke_skill(self, skill_name: str, parameters: Dict[str, Any]) -> Any:
        """Invoke a skill by name."""
        pass
    
    @abstractmethod
    def shutdown(self) -> bool:
        """Shutdown the agent gracefully."""
        pass