"""
Base types for Digital Companion system.

This module defines the fundamental data models using Pydantic.
These models represent the core entities in the Agent Skills standard.
"""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union
from uuid import UUID, uuid4

from pydantic import BaseModel as PydanticBaseModel
from pydantic import Field, validator


class BaseModel(PydanticBaseModel):
    """Base model with common configuration."""
    
    class Config:
        """Pydantic configuration."""
        arbitrary_types_allowed = True
        use_enum_values = True
        validate_assignment = True
        json_encoders = {
            datetime: lambda v: v.isoformat(),
            UUID: lambda v: str(v),
        }


class MessageRole(str, Enum):
    """Role of a message in a conversation."""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class Message(BaseModel):
    """A single message in a conversation."""
    
    id: UUID = Field(default_factory=uuid4, description="Unique message ID")
    role: MessageRole = Field(..., description="Role of the message sender")
    content: str = Field(..., description="Content of the message")
    timestamp: datetime = Field(default_factory=datetime.now, description="When the message was created")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    def __str__(self) -> str:
        return f"{self.role}: {self.content[:50]}..."


class Conversation(BaseModel):
    """A conversation between user and assistant."""
    
    id: UUID = Field(default_factory=uuid4, description="Unique conversation ID")
    messages: List[Message] = Field(default_factory=list, description="Messages in the conversation")
    created_at: datetime = Field(default_factory=datetime.now, description="When conversation was created")
    updated_at: datetime = Field(default_factory=datetime.now, description="Last update time")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Conversation metadata")
    
    def add_message(self, message: Message) -> None:
        """Add a message to the conversation."""
        self.messages.append(message)
        self.updated_at = datetime.now()
    
    def get_last_n_messages(self, n: int = 10) -> List[Message]:
        """Get the last N messages from the conversation."""
        return self.messages[-n:] if self.messages else []
    
    def __len__(self) -> int:
        return len(self.messages)


class MemoryType(str, Enum):
    """Type of memory."""
    CONVERSATION = "conversation"
    FACT = "fact"
    PREFERENCE = "preference"
    GOAL = "goal"
    TASK = "task"
    EVENT = "event"


class Memory(BaseModel):
    """A memory unit storing information about the agent's experiences."""
    
    id: UUID = Field(default_factory=uuid4, description="Unique memory ID")
    type: MemoryType = Field(..., description="Type of memory")
    content: str = Field(..., description="Content of the memory")
    timestamp: datetime = Field(default_factory=datetime.now, description="When memory was created")
    importance: float = Field(default=0.5, description="Importance score (0-1)")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    tags: List[str] = Field(default_factory=list, description="Tags for categorization")
    
    @validator("importance")
    def validate_importance(cls, v: float) -> float:
        """Ensure importance is within bounds."""
        return max(0.0, min(1.0, v))
    
    def __str__(self) -> str:
        return f"[{self.type}] {self.content[:50]}..."


class PersonaTrait(str, Enum):
    """Personality traits for the agent."""
    FRIENDLY = "friendly"
    PROFESSIONAL = "professional"
    HUMOROUS = "humorous"
    SERIOUS = "serious"
    CREATIVE = "creative"
    ANALYTICAL = "analytical"
    SUPPORTIVE = "supportive"
    DIRECT = "direct"


class Persona(BaseModel):
    """Persona configuration for the agent."""
    
    id: UUID = Field(default_factory=uuid4, description="Unique persona ID")
    name: str = Field(..., description="Name of the persona")
    description: str = Field(..., description="Description of the persona")
    traits: List[PersonaTrait] = Field(default_factory=list, description="Personality traits")
    system_prompt: str = Field(..., description="System prompt for this persona")
    created_at: datetime = Field(default_factory=datetime.now, description="When persona was created")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    def __str__(self) -> str:
        return f"{self.name}: {self.description[:50]}..."


class EventType(str, Enum):
    """Type of event."""
    CONVERSATION_START = "conversation_start"
    CONVERSATION_END = "conversation_end"
    TASK_START = "task_start"
    TASK_COMPLETE = "task_complete"
    TASK_FAIL = "task_fail"
    MEMORY_CREATED = "memory_created"
    MEMORY_RECALLED = "memory_recalled"
    SKILL_INVOKED = "skill_invoked"
    SKILL_COMPLETED = "skill_completed"
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class Event(BaseModel):
    """An event in the agent's lifecycle."""
    
    id: UUID = Field(default_factory=uuid4, description="Unique event ID")
    type: EventType = Field(..., description="Type of event")
    timestamp: datetime = Field(default_factory=datetime.now, description="When event occurred")
    data: Dict[str, Any] = Field(default_factory=dict, description="Event data")
    source: str = Field(default="system", description="Source of the event")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    def __str__(self) -> str:
        return f"[{self.type}] {self.source}: {str(self.data)[:50]}..."


class SkillType(str, Enum):
    """Type of skill."""
    TOOL = "tool"
    ACTION = "action"
    QUERY = "query"
    TRANSFORM = "transform"
    ANALYSIS = "analysis"


class Skill(BaseModel):
    """A skill that the agent can use."""
    
    id: UUID = Field(default_factory=uuid4, description="Unique skill ID")
    name: str = Field(..., description="Name of the skill")
    description: str = Field(..., description="Description of what the skill does")
    type: SkillType = Field(..., description="Type of skill")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Skill parameters schema")
    implementation: Optional[str] = Field(None, description="Implementation reference (e.g., module path)")
    enabled: bool = Field(default=True, description="Whether the skill is enabled")
    created_at: datetime = Field(default_factory=datetime.now, description="When skill was created")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    def __str__(self) -> str:
        return f"{self.name} ({self.type}): {self.description[:50]}..."


class AgentState(BaseModel):
    """Current state of the agent."""
    
    id: UUID = Field(default_factory=uuid4, description="Unique state ID")
    current_conversation: Optional[Conversation] = Field(None, description="Current conversation")
    active_persona: Optional[Persona] = Field(None, description="Active persona")
    recent_memories: List[Memory] = Field(default_factory=list, description="Recent memories")
    active_skills: List[Skill] = Field(default_factory=list, description="Active/enabled skills")
    last_event: Optional[Event] = Field(None, description="Last event that occurred")
    created_at: datetime = Field(default_factory=datetime.now, description="When state was created")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    def update_last_event(self, event: Event) -> None:
        """Update the last event."""
        self.last_event = event
    
    def add_memory(self, memory: Memory) -> None:
        """Add a memory to recent memories (keeps last 100)."""
        self.recent_memories.append(memory)
        if len(self.recent_memories) > 100:
            self.recent_memories = self.recent_memories[-100:]
    
    def __str__(self) -> str:
        persona_name = self.active_persona.name if self.active_persona else "None"
        return f"AgentState(persona={persona_name}, memories={len(self.recent_memories)}, skills={len(self.active_skills)})"