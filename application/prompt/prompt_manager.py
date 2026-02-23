"""
Prompt manager for Digital Companion.

This module handles prompt templates, assembly, and context management
for generating context-aware prompts for the Digital Companion.
"""

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from core.base_types import Persona
from core.memory.memory_manager import MemoryManager
from core.persona.persona_manager import PersonaManager
from interaction.models import Message, MessageRole

logger = logging.getLogger(__name__)


@dataclass
class PromptContext:
    """Context for prompt assembly."""
    
    # User information
    user_id: Optional[str] = None
    user_name: Optional[str] = None
    
    # Conversation context
    conversation_id: Optional[str] = None
    recent_messages: Optional[List[Dict[str, Any]]] = None
    
    # Memory context
    short_term_memory: Optional[List[Dict[str, Any]]] = None
    long_term_memory: Optional[List[Dict[str, Any]]] = None
    
    # Persona context
    active_persona: Optional[Persona] = None
    
    # System context
    current_time: Optional[datetime] = None
    system_status: Optional[Dict[str, Any]] = None
    
    # Skill context
    available_skills: Optional[List[Dict[str, Any]]] = None
    recent_skill_executions: Optional[List[Dict[str, Any]]] = None
    
    # Event context
    recent_events: Optional[List[Dict[str, Any]]] = None
    
    # Custom context
    custom_variables: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert context to dictionary."""
        result = {}
        
        if self.user_id:
            result["user_id"] = self.user_id
        if self.user_name:
            result["user_name"] = self.user_name
        if self.conversation_id:
            result["conversation_id"] = self.conversation_id
        if self.recent_messages:
            result["recent_messages"] = self.recent_messages
        if self.short_term_memory:
            # Convert Memory objects to dictionaries if needed
            short_term_list = []
            for item in self.short_term_memory:
                if hasattr(item, 'dict'):
                    # Pydantic BaseModel (Memory object)
                    item_dict = item.dict()
                    # Convert UUID to string for JSON serialization
                    if 'id' in item_dict and item_dict['id']:
                        item_dict['id'] = str(item_dict['id'])
                    short_term_list.append(item_dict)
                else:
                    # Already a dictionary or other type
                    short_term_list.append(item)
            result["short_term_memory"] = short_term_list
            
        if self.long_term_memory:
            # Convert Memory objects to dictionaries if needed
            long_term_list = []
            for item in self.long_term_memory:
                if hasattr(item, 'dict'):
                    # Pydantic BaseModel (Memory object)
                    item_dict = item.dict()
                    # Convert UUID to string for JSON serialization
                    if 'id' in item_dict and item_dict['id']:
                        item_dict['id'] = str(item_dict['id'])
                    long_term_list.append(item_dict)
                else:
                    # Already a dictionary or other type
                    long_term_list.append(item)
            result["long_term_memory"] = long_term_list
        if self.active_persona:
            result["active_persona"] = self.active_persona.dict()
        if self.current_time:
            result["current_time"] = self.current_time.isoformat()
        if self.system_status:
            result["system_status"] = self.system_status
        if self.available_skills:
            result["available_skills"] = self.available_skills
        if self.recent_skill_executions:
            result["recent_skill_executions"] = self.recent_skill_executions
        if self.recent_events:
            result["recent_events"] = self.recent_events
        if self.custom_variables:
            result["custom_variables"] = self.custom_variables
        
        return result


class PromptTemplate(ABC):
    """Abstract base class for prompt templates."""
    
    def __init__(self, name: str, description: str = ""):
        """Initialize the prompt template.
        
        Args:
            name: Template name
            description: Template description
        """
        self.name = name
        self.description = description
    
    @abstractmethod
    def assemble(
        self,
        context: PromptContext,
        user_message: Optional[str] = None,
        **kwargs
    ) -> List[Message]:
        """Assemble messages from template and context.
        
        Args:
            context: Prompt context
            user_message: Optional user message
            **kwargs: Additional parameters
            
        Returns:
            List of assembled messages
        """
        pass
    
    def get_variables(self) -> List[str]:
        """Get template variables.
        
        Returns:
            List of variable names used in the template
        """
        return []


class SystemPromptTemplate(PromptTemplate):
    """System prompt template."""
    
    def __init__(
        self,
        name: str,
        system_prompt: str,
        description: str = "",
        include_persona: bool = True,
        include_memory: bool = True,
        include_skills: bool = True,
    ):
        """Initialize the system prompt template.
        
        Args:
            name: Template name
            system_prompt: Base system prompt
            description: Template description
            include_persona: Whether to include persona information
            include_memory: Whether to include memory information
            include_skills: Whether to include skills information
        """
        super().__init__(name, description)
        self.system_prompt = system_prompt
        self.include_persona = include_persona
        self.include_memory = include_memory
        self.include_skills = include_skills
    
    def assemble(
        self,
        context: PromptContext,
        user_message: Optional[str] = None,
        **kwargs
    ) -> List[Message]:
        """Assemble system prompt with context.
        
        Args:
            context: Prompt context
            user_message: Optional user message
            **kwargs: Additional parameters
            
        Returns:
            List of assembled messages
        """
        # Start with base system prompt
        prompt_parts = [self.system_prompt]
        
        # Add persona information if enabled
        if self.include_persona and context.active_persona:
            persona_part = self._format_persona(context.active_persona)
            prompt_parts.append(persona_part)
        
        # Add memory information if enabled
        if self.include_memory:
            memory_part = self._format_memory(context)
            if memory_part:
                prompt_parts.append(memory_part)
        
        # Add skills information if enabled
        if self.include_skills and context.available_skills:
            skills_part = self._format_skills(context.available_skills)
            prompt_parts.append(skills_part)
        
        # Add current time if available
        if context.current_time:
            time_part = f"Current time: {context.current_time.strftime('%Y-%m-%d %H:%M:%S')}"
            prompt_parts.append(time_part)
        
        # Add system instructions
        instructions = self._get_instructions()
        prompt_parts.append(instructions)
        
        # Combine all parts
        full_prompt = "\n\n".join(prompt_parts)
        
        # Create messages
        messages = [Message(role=MessageRole.SYSTEM, content=full_prompt)]
        
        # Add conversation history if available
        if context.recent_messages:
            for msg in context.recent_messages[-10:]:  # Last 10 messages
                role = MessageRole(msg.get("role", "user"))
                content = msg.get("content", "")
                if content:
                    messages.append(Message(role=role, content=content))
        
        # Add user message if provided
        if user_message:
            messages.append(Message(role=MessageRole.USER, content=user_message))
        
        return messages
    
    def _format_persona(self, persona: Persona) -> str:
        """Format persona information.
        
        Args:
            persona: Persona object
            
        Returns:
            Formatted persona string
        """
        parts = [
            f"## Persona: {persona.name}",
            f"Description: {persona.description}",
            "Traits:",
        ]
        
        # Handle both list of trait names and dictionary of trait values
        if isinstance(persona.traits, dict):
            # traits is a dictionary mapping trait names to values (1-10)
            for trait_name, value in persona.traits.items():
                bar = "█" * (value // 2) + "░" * (5 - (value // 2))
                parts.append(f"  - {trait_name}: {bar} ({value}/10)")
        elif isinstance(persona.traits, list):
            # traits is a list of trait names (PersonaTrait enum values)
            for trait in persona.traits:
                trait_name = trait.value if hasattr(trait, 'value') else str(trait)
                parts.append(f"  - {trait_name}")
        else:
            parts.append("  - No traits defined")
        
        return "\n".join(parts)
    
    def _format_memory(self, context: PromptContext) -> str:
        """Format memory information.
        
        Args:
            context: Prompt context
            
        Returns:
            Formatted memory string
        """
        parts = ["## Memory Context:"]
        
        # Add short-term memory
        if context.short_term_memory:
            parts.append("Recent short-term memory:")
            for i, item in enumerate(context.short_term_memory[-5:], 1):  # Last 5 items
                # Handle both Memory objects and dictionaries
                if hasattr(item, 'content'):
                    # Memory object
                    content = item.content[:100] if item.content else ""
                elif isinstance(item, dict):
                    # Dictionary
                    content = item.get("content", "")[:100]
                else:
                    content = str(item)[:100]
                    
                if content:
                    parts.append(f"  {i}. {content}...")
        
        # Add long-term memory
        if context.long_term_memory:
            parts.append("\nRelevant long-term memory:")
            for i, item in enumerate(context.long_term_memory[:3], 1):  # Top 3 items
                # Handle both Memory objects and dictionaries
                if hasattr(item, 'content'):
                    # Memory object
                    content = item.content[:100] if item.content else ""
                elif isinstance(item, dict):
                    # Dictionary
                    content = item.get("content", "")[:100]
                else:
                    content = str(item)[:100]
                    
                if content:
                    parts.append(f"  {i}. {content}...")
        
        return "\n".join(parts) if len(parts) > 1 else ""
    
    def _format_skills(self, skills: List[Dict[str, Any]]) -> str:
        """Format skills information.
        
        Args:
            skills: List of skill information
            
        Returns:
            Formatted skills string
        """
        parts = ["## Available Skills:"]
        
        for skill in skills[:10]:  # Top 10 skills
            name = skill.get("name", "Unknown")
            description = skill.get("description", "")[:80]
            parts.append(f"  - {name}: {description}...")
        
        parts.append("\nYou can use these skills to help the user. When appropriate,")
        parts.append("suggest using a skill or ask if the user wants to use one.")
        
        return "\n".join(parts)
    
    def _get_instructions(self) -> str:
        """Get system instructions.
        
        Returns:
            System instructions string
        """
        return """## Instructions:
1. Be helpful, friendly, and engaging
2. Use the persona traits to guide your tone and style
3. Reference relevant memory when appropriate
4. Suggest skills when they could be useful
5. Keep responses concise but thorough
6. If you're not sure about something, say so
7. Always maintain a positive and supportive attitude"""


class ConversationPromptTemplate(PromptTemplate):
    """Conversation prompt template."""
    
    def __init__(
        self,
        name: str,
        max_history: int = 10,
        description: str = "",
    ):
        """Initialize the conversation prompt template.
        
        Args:
            name: Template name
            max_history: Maximum number of history messages to include
            description: Template description
        """
        super().__init__(name, description)
        self.max_history = max_history
    
    def assemble(
        self,
        context: PromptContext,
        user_message: Optional[str] = None,
        **kwargs
    ) -> List[Message]:
        """Assemble conversation messages.
        
        Args:
            context: Prompt context
            user_message: Optional user message
            **kwargs: Additional parameters
            
        Returns:
            List of assembled messages
        """
        messages = []
        
        # Add system prompt if persona is available
        if context.active_persona:
            system_prompt = self._create_system_prompt(context.active_persona)
            messages.append(Message(role=MessageRole.SYSTEM, content=system_prompt))
        
        # Add conversation history
        if context.recent_messages:
            for msg in context.recent_messages[-self.max_history:]:
                role = MessageRole(msg.get("role", "user"))
                content = msg.get("content", "")
                if content:
                    messages.append(Message(role=role, content=content))
        
        # Add user message if provided
        if user_message:
            messages.append(Message(role=MessageRole.USER, content=user_message))
        
        return messages
    
    def _create_system_prompt(self, persona: Persona) -> str:
        """Create system prompt from persona.
        
        Args:
            persona: Persona object
            
        Returns:
            System prompt string
        """
        return f"""You are {persona.name}, a digital companion.

{persona.description}

Your personality traits:
{self._format_traits(persona.traits)}

Guidelines:
1. Respond in a way that reflects your personality traits
2. Be helpful and engaging
3. Keep responses appropriate to the conversation context"""
    
    def _format_traits(self, traits) -> str:
        """Format traits for system prompt.
        
        Args:
            traits: Either a dictionary of trait names to values, or a list of trait names
            
        Returns:
            Formatted traits string
        """
        parts = []
        
        if isinstance(traits, dict):
            # traits is a dictionary mapping trait names to values (1-10)
            for trait_name, value in traits.items():
                description = self._get_trait_description(trait_name, value)
                parts.append(f"- {trait_name}: {description}")
        elif isinstance(traits, list):
            # traits is a list of trait names
            for trait in traits:
                trait_name = trait.value if hasattr(trait, 'value') else str(trait)
                parts.append(f"- {trait_name}")
        else:
            parts.append("- No traits defined")
            
        return "\n".join(parts)
    
    def _get_trait_description(self, trait_name: str, value: int) -> str:
        """Get description for a trait value.
        
        Args:
            trait_name: Name of the trait
            value: Trait value (1-10)
            
        Returns:
            Description of the trait value
        """
        descriptions = {
            "talkativeness": {
                1: "very brief and concise",
                5: "moderately talkative",
                10: "very talkative and detailed"
            },
            "warmth": {
                1: "professional and formal",
                5: "friendly and approachable",
                10: "very warm and affectionate"
            },
            "humor": {
                1: "serious and straightforward",
                5: "occasionally humorous",
                10: "very humorous and playful"
            },
            "creativity": {
                1: "practical and straightforward",
                5: "moderately creative",
                10: "very creative and imaginative"
            },
            "analytical": {
                1: "intuitive and big-picture",
                5: "balanced analysis",
                10: "very analytical and detail-oriented"
            },
            "empathy": {
                1: "logical and objective",
                5: "understanding and considerate",
                10: "very empathetic and compassionate"
            },
            "confidence": {
                1: "cautious and tentative",
                5: "confident but open",
                10: "very confident and assertive"
            },
            "curiosity": {
                1: "focused on the task",
                5: "moderately curious",
                10: "very curious and inquisitive"
            },
            "patience": {
                1: "efficient and direct",
                5: "patient and thorough",
                10: "very patient and detailed"
            },
            "directness": {
                1: "diplomatic and indirect",
                5: "balanced directness",
                10: "very direct and straightforward"
            },
        }
        
        if trait_name in descriptions:
            trait_desc = descriptions[trait_name]
            if value <= 3:
                return trait_desc[1]
            elif value <= 7:
                return trait_desc[5]
            else:
                return trait_desc[10]
        
        return f"level {value}/10"


class PromptManager:
    """Manager for prompt templates and assembly."""
    
    def __init__(self, templates_dir: Optional[Path] = None):
        """Initialize the prompt manager.
        
        Args:
            templates_dir: Directory containing prompt templates
        """
        self.templates: Dict[str, PromptTemplate] = {}
        self.templates_dir = templates_dir or Path.home() / ".digital-companion" / "prompts"
        
        # Create default templates
        self._create_default_templates()
        
        # Load custom templates if directory exists
        if self.templates_dir.exists():
            self._load_custom_templates()
    
    def _create_default_templates(self):
        """Create default prompt templates."""
        # Default system prompt template
        default_system_prompt = """You are Digital Companion, an AI assistant designed to help users with various tasks.

Your capabilities include:
- Remembering conversations and information
- Adapting to different personas
- Using skills to perform specific tasks
- Providing helpful and engaging responses

You have access to memory, skills, and other tools to assist the user."""
        
        system_template = SystemPromptTemplate(
            name="default_system",
            system_prompt=default_system_prompt,
            description="Default system prompt with persona, memory, and skills",
            include_persona=True,
            include_memory=True,
            include_skills=True,
        )
        self.register_template(system_template)
        
        # Conversation template
        conversation_template = ConversationPromptTemplate(
            name="default_conversation",
            max_history=10,
            description="Default conversation template with persona adaptation",
        )
        self.register_template(conversation_template)
        
        # Minimal template
        minimal_template = SystemPromptTemplate(
            name="minimal",
            system_prompt="You are a helpful AI assistant.",
            description="Minimal system prompt without extra context",
            include_persona=False,
            include_memory=False,
            include_skills=False,
        )
        self.register_template(minimal_template)
    
    def _load_custom_templates(self):
        """Load custom prompt templates from directory."""
        try:
            for template_file in self.templates_dir.glob("*.json"):
                try:
                    template = self._load_template_from_file(template_file)
                    if template:
                        self.register_template(template)
                        logger.info(f"Loaded prompt template: {template.name}")
                except Exception as e:
                    logger.error(f"Failed to load template from {template_file}: {e}")
        except Exception as e:
            logger.error(f"Failed to load custom templates: {e}")
    
    def _load_template_from_file(self, file_path: Path) -> Optional[PromptTemplate]:
        """Load prompt template from JSON file.
        
        Args:
            file_path: Path to template file
            
        Returns:
            PromptTemplate instance or None if loading fails
        """
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            template_type = data.get("type", "system")
            name = data.get("name", file_path.stem)
            description = data.get("description", "")
            
            if template_type == "system":
                system_prompt = data.get("system_prompt", "")
                include_persona = data.get("include_persona", True)
                include_memory = data.get("include_memory", True)
                include_skills = data.get("include_skills", True)
                
                return SystemPromptTemplate(
                    name=name,
                    system_prompt=system_prompt,
                    description=description,
                    include_persona=include_persona,
                    include_memory=include_memory,
                    include_skills=include_skills,
                )
            
            elif template_type == "conversation":
                max_history = data.get("max_history", 10)
                
                return ConversationPromptTemplate(
                    name=name,
                    max_history=max_history,
                    description=description,
                )
            
            else:
                logger.warning(f"Unknown template type: {template_type}")
                return None
                
        except Exception as e:
            logger.error(f"Failed to parse template file {file_path}: {e}")
            return None
    
    def register_template(self, template: PromptTemplate):
        """Register a prompt template.
        
        Args:
            template: PromptTemplate instance
        """
        self.templates[template.name] = template
        logger.debug(f"Registered prompt template: {template.name}")
    
    def get_template(self, name: str) -> Optional[PromptTemplate]:
        """Get a prompt template by name.
        
        Args:
            name: Template name
            
        Returns:
            PromptTemplate instance or None if not found
        """
        return self.templates.get(name)
    
    def list_templates(self) -> List[Dict[str, Any]]:
        """List all available templates.
        
        Returns:
            List of template information dictionaries
        """
        return [
            {
                "name": template.name,
                "description": template.description,
                "type": template.__class__.__name__,
            }
            for template in self.templates.values()
        ]
    
    def assemble_prompt(
        self,
        template_name: str,
        context: PromptContext,
        user_message: Optional[str] = None,
        **kwargs
    ) -> List[Message]:
        """Assemble prompt using a template.
        
        Args:
            template_name: Name of the template to use
            context: Prompt context
            user_message: Optional user message
            **kwargs: Additional parameters
            
        Returns:
            List of assembled messages
            
        Raises:
            ValueError: If template not found
        """
        template = self.get_template(template_name)
        if not template:
            raise ValueError(f"Template not found: {template_name}")
        
        return template.assemble(context, user_message, **kwargs)
    
    def create_context_from_subsystems(
        self,
        memory_manager: MemoryManager,
        persona_manager: PersonaManager,
        skill_registry: Any,
        event_bus: Any,
        user_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        max_memory_items: int = 5,
        max_skills: int = 10,
        max_events: int = 5,
    ) -> PromptContext:
        """Create prompt context from subsystems.
        
        Args:
            memory_manager: Memory manager instance
            persona_manager: Persona manager instance
            skill_registry: Skill registry instance
            event_bus: Event bus instance
            user_id: Optional user ID
            conversation_id: Optional conversation ID
            max_memory_items: Maximum memory items to include
            max_skills: Maximum skills to include
            max_events: Maximum events to include
            
        Returns:
            PromptContext instance
        """
        context = PromptContext(
            user_id=user_id,
            conversation_id=conversation_id,
            current_time=datetime.now(),
        )
        
        # Get active persona
        active_persona = persona_manager.get_active()
        if active_persona:
            context.active_persona = active_persona
        
        # Get memory
        try:
            # Get recent memories (list of Memory objects)
            recent_memories = memory_manager.get_recent(
                limit=max_memory_items,
                include_long_term=False
            )
            
            # Convert Memory objects to dictionaries for compatibility
            context.short_term_memory = []
            for memory in recent_memories:
                if hasattr(memory, 'dict'):
                    # Pydantic BaseModel
                    memory_dict = memory.dict()
                    # Convert UUID to string for JSON serialization
                    if 'id' in memory_dict and memory_dict['id']:
                        memory_dict['id'] = str(memory_dict['id'])
                    context.short_term_memory.append(memory_dict)
                else:
                    # Already a dictionary or other type
                    context.short_term_memory.append(memory)
            
            # Get some long-term memory (placeholder - would need actual search)
            context.long_term_memory = []
        except Exception as e:
            logger.warning(f"Failed to get memory for prompt context: {e}")
        
        # Get skills
        try:
            skills = skill_registry.list_all()
            context.available_skills = [
                {
                    "name": skill.name,
                    "description": skill.description,
                    "enabled": skill.enabled,
                }
                for skill in skills[:max_skills]
            ]
        except Exception as e:
            logger.warning(f"Failed to get skills for prompt context: {e}")
        
        # Get events
        try:
            events = event_bus.get_recent_events(limit=max_events)
            context.recent_events = [
                {
                    "event_type": event.event_type,
                    "timestamp": event.timestamp,
                    "data": event.data,
                }
                for event in events
            ]
        except Exception as e:
            logger.warning(f"Failed to get events for prompt context: {e}")
        
        return context


# Global prompt manager instance
_default_prompt_manager: Optional[PromptManager] = None


def get_prompt_manager() -> PromptManager:
    """Get the global prompt manager instance.
    
    Returns:
        PromptManager instance
    """
    global _default_prompt_manager
    if _default_prompt_manager is None:
        _default_prompt_manager = PromptManager()
    return _default_prompt_manager


def assemble_prompt(
    template_name: str,
    context: PromptContext,
    user_message: Optional[str] = None,
    **kwargs
) -> List[Message]:
    """Assemble prompt using the global prompt manager.
    
    Args:
        template_name: Name of the template to use
        context: Prompt context
        user_message: Optional user message
        **kwargs: Additional parameters
        
    Returns:
        List of assembled messages
    """
    manager = get_prompt_manager()
    return manager.assemble_prompt(template_name, context, user_message, **kwargs)