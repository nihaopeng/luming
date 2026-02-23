"""
Tests for core base types.
"""

import pytest
from datetime import datetime
from uuid import UUID

from core.base_types import (
    BaseModel,
    Message,
    MessageRole,
    Conversation,
    Memory,
    MemoryType,
    Persona,
    PersonaTrait,
    Event,
    EventType,
    Skill,
    SkillType,
    AgentState,
)


class TestBaseModel:
    """Test BaseModel functionality."""
    
    def test_base_model_creation(self):
        """Test creating a simple BaseModel."""
        
        class TestModel(BaseModel):
            name: str
            value: int = 42
        
        model = TestModel(name="test")
        assert model.name == "test"
        assert model.value == 42
        
        # Test JSON serialization
        json_data = model.model_dump_json()
        assert "test" in json_data
        assert "42" in json_data


class TestMessage:
    """Test Message model."""
    
    def test_message_creation(self):
        """Test creating a message."""
        message = Message(
            role=MessageRole.USER,
            content="Hello, world!"
        )
        
        assert message.role == MessageRole.USER
        assert message.content == "Hello, world!"
        assert isinstance(message.id, UUID)
        assert isinstance(message.timestamp, datetime)
        assert message.metadata == {}
    
    def test_message_str(self):
        """Test string representation."""
        message = Message(
            role=MessageRole.ASSISTANT,
            content="This is a test message that is quite long for testing purposes."
        )
        
        str_repr = str(message)
        assert "assistant:" in str_repr.lower()
        assert "..." in str_repr
    
    def test_message_validation(self):
        """Test message validation."""
        # Should work with valid role
        message = Message(role="user", content="test")
        assert message.role == MessageRole.USER
        
        # Should raise error with invalid role
        with pytest.raises(ValueError):
            Message(role="invalid_role", content="test")


class TestConversation:
    """Test Conversation model."""
    
    def test_conversation_creation(self):
        """Test creating a conversation."""
        conversation = Conversation()
        
        assert isinstance(conversation.id, UUID)
        assert conversation.messages == []
        assert isinstance(conversation.created_at, datetime)
        assert isinstance(conversation.updated_at, datetime)
        assert conversation.metadata == {}
    
    def test_add_message(self):
        """Test adding messages to conversation."""
        conversation = Conversation()
        
        message1 = Message(role=MessageRole.USER, content="Hello")
        message2 = Message(role=MessageRole.ASSISTANT, content="Hi there!")
        
        conversation.add_message(message1)
        conversation.add_message(message2)
        
        assert len(conversation) == 2
        assert conversation.messages[0] == message1
        assert conversation.messages[1] == message2
        assert conversation.updated_at > conversation.created_at
    
    def test_get_last_n_messages(self):
        """Test getting last N messages."""
        conversation = Conversation()
        
        for i in range(15):
            message = Message(
                role=MessageRole.USER if i % 2 == 0 else MessageRole.ASSISTANT,
                content=f"Message {i}"
            )
            conversation.add_message(message)
        
        last_5 = conversation.get_last_n_messages(5)
        assert len(last_5) == 5
        assert last_5[0].content == "Message 10"
        assert last_5[-1].content == "Message 14"
        
        # Test with fewer messages than requested
        short_conversation = Conversation()
        short_conversation.add_message(Message(role=MessageRole.USER, content="Test"))
        last_10 = short_conversation.get_last_n_messages(10)
        assert len(last_10) == 1


class TestMemory:
    """Test Memory model."""
    
    def test_memory_creation(self):
        """Test creating a memory."""
        memory = Memory(
            type=MemoryType.FACT,
            content="The sky is blue"
        )
        
        assert memory.type == MemoryType.FACT
        assert memory.content == "The sky is blue"
        assert isinstance(memory.id, UUID)
        assert isinstance(memory.timestamp, datetime)
        assert memory.importance == 0.5
        assert memory.metadata == {}
        assert memory.tags == []
    
    def test_memory_importance_validation(self):
        """Test memory importance validation."""
        # Should clamp to valid range
        memory_low = Memory(type=MemoryType.FACT, content="test", importance=-0.5)
        assert memory_low.importance == 0.0
        
        memory_high = Memory(type=MemoryType.FACT, content="test", importance=1.5)
        assert memory_high.importance == 1.0
        
        memory_normal = Memory(type=MemoryType.FACT, content="test", importance=0.7)
        assert memory_normal.importance == 0.7
    
    def test_memory_str(self):
        """Test string representation."""
        memory = Memory(
            type=MemoryType.CONVERSATION,
            content="We discussed the weather and decided to go for a walk in the park."
        )
        
        str_repr = str(memory)
        assert "[conversation]" in str_repr.lower()
        assert "..." in str_repr


class TestPersona:
    """Test Persona model."""
    
    def test_persona_creation(self):
        """Test creating a persona."""
        persona = Persona(
            name="Friendly Helper",
            description="A helpful and friendly assistant",
            traits=[PersonaTrait.FRIENDLY, PersonaTrait.SUPPORTIVE],
            system_prompt="You are a friendly and helpful assistant."
        )
        
        assert persona.name == "Friendly Helper"
        assert persona.description == "A helpful and friendly assistant"
        assert PersonaTrait.FRIENDLY in persona.traits
        assert PersonaTrait.SUPPORTIVE in persona.traits
        assert persona.system_prompt == "You are a friendly and helpful assistant."
        assert isinstance(persona.id, UUID)
        assert isinstance(persona.created_at, datetime)
        assert persona.metadata == {}
    
    def test_persona_str(self):
        """Test string representation."""
        persona = Persona(
            name="Test Persona",
            description="This is a test persona with a long description that should be truncated",
            system_prompt="Test"
        )
        
        str_repr = str(persona)
        assert "test persona:" in str_repr.lower()
        assert "..." in str_repr


class TestEvent:
    """Test Event model."""
    
    def test_event_creation(self):
        """Test creating an event."""
        event = Event(
            type=EventType.CONVERSATION_START,
            data={"user_id": "123", "topic": "weather"},
            source="conversation_manager"
        )
        
        assert event.type == EventType.CONVERSATION_START
        assert event.data == {"user_id": "123", "topic": "weather"}
        assert event.source == "conversation_manager"
        assert isinstance(event.id, UUID)
        assert isinstance(event.timestamp, datetime)
        assert event.metadata == {}
    
    def test_event_str(self):
        """Test string representation."""
        event = Event(
            type=EventType.SKILL_INVOKED,
            data={"skill_name": "weather_check", "parameters": {"location": "Tokyo"}},
            source="skill_registry"
        )
        
        str_repr = str(event)
        assert "[skill_invoked]" in str_repr.lower()
        assert "..." in str_repr


class TestSkill:
    """Test Skill model."""
    
    def test_skill_creation(self):
        """Test creating a skill."""
        skill = Skill(
            name="weather_check",
            description="Check the weather for a location",
            type=SkillType.QUERY,
            parameters={
                "location": {"type": "string", "required": True},
                "unit": {"type": "string", "required": False, "default": "celsius"}
            }
        )
        
        assert skill.name == "weather_check"
        assert skill.description == "Check the weather for a location"
        assert skill.type == SkillType.QUERY
        assert skill.parameters == {
            "location": {"type": "string", "required": True},
            "unit": {"type": "string", "required": False, "default": "celsius"}
        }
        assert skill.enabled is True
        assert isinstance(skill.id, UUID)
        assert isinstance(skill.created_at, datetime)
        assert skill.metadata == {}
    
    def test_skill_str(self):
        """Test string representation."""
        skill = Skill(
            name="document_analyzer",
            description="Analyze documents and extract key information from various formats",
            type=SkillType.ANALYSIS,
            parameters={}
        )
        
        str_repr = str(skill)
        assert "document_analyzer" in str_repr.lower()
        assert "(analysis)" in str_repr.lower()
        assert "..." in str_repr


class TestAgentState:
    """Test AgentState model."""
    
    def test_agent_state_creation(self):
        """Test creating an agent state."""
        state = AgentState()
        
        assert isinstance(state.id, UUID)
        assert state.current_conversation is None
        assert state.active_persona is None
        assert state.recent_memories == []
        assert state.active_skills == []
        assert state.last_event is None
        assert isinstance(state.created_at, datetime)
        assert state.metadata == {}
    
    def test_update_last_event(self):
        """Test updating last event."""
        state = AgentState()
        
        event = Event(
            type=EventType.INFO,
            data={"message": "Agent initialized"},
            source="system"
        )
        
        state.update_last_event(event)
        assert state.last_event == event
    
    def test_add_memory(self):
        """Test adding memories."""
        state = AgentState()
        
        # Add some memories
        for i in range(105):
            memory = Memory(
                type=MemoryType.FACT,
                content=f"Memory {i}",
                importance=i / 200.0  # Keep within 0-0.525 range
            )
            state.add_memory(memory)
        
        # Should keep only last 100 memories
        assert len(state.recent_memories) == 100
        assert state.recent_memories[0].content == "Memory 5"  # First of last 100
        assert state.recent_memories[-1].content == "Memory 104"  # Last memory
    
    def test_agent_state_str(self):
        """Test string representation."""
        state = AgentState()
        str_repr = str(state)
        assert "agentstate" in str_repr.lower()
        assert "persona=none" in str_repr.lower()
        
        # Test with persona
        persona = Persona(
            name="Test Persona",
            description="Test",
            system_prompt="Test"
        )
        state.active_persona = persona
        str_repr = str(state)
        assert "test persona" in str_repr.lower()