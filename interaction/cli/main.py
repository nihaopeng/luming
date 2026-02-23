#!/usr/bin/env python3
"""
Digital Companion CLI - Command Line Interface for the Digital Companion System.

This module provides an interactive command-line interface for users to interact
with the Digital Companion system, including memory management, persona control,
skill execution, and conversation handling.
"""

import argparse
import asyncio
import cmd
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from config.companion_config import CompanionConfigSchema as DigitalCompanionConfig
from config.companion_config_manager import CompanionConfigManager
from core.event.event_bus import InMemoryEventBus
from core.memory.memory_manager import MemoryManager
from core.memory.short_term_memory import ShortTermMemory
from core.memory.long_term_memory import LongTermMemory
from core.persona.persona_manager import InMemoryPersonaManager
from core.skills.skill_registry import InMemorySkillRegistry
from core.utils import generate_id, get_timestamp
from interaction.models.factory import ModelFactory
from application.prompt.prompt_manager import PromptManager


class DigitalCompanionCLI(cmd.Cmd):
    """Digital Companion Command Line Interface."""
    
    intro = """
╔══════════════════════════════════════════════════════════════╗
║                 Digital Companion System                     ║
║                 Version 1.0.0 - CLI Interface                ║
╚══════════════════════════════════════════════════════════════╝

Type 'help' for available commands, or 'exit' to quit.
"""
    prompt = "> "
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize the CLI with configuration."""
        super().__init__()
        
        # Initialize configuration
        if config_path is None:
            # Use default config directory
            from pathlib import Path
            config_path = Path.home() / ".digital-companion"
        
        self.config_manager = CompanionConfigManager(config_path)
        # CompanionConfigManager has companion_schema attribute
        self.config = self.config_manager.companion_schema
        
        # Initialize subsystems
        self._init_subsystems()
        
        # Current conversation state
        self.current_conversation = None
        self.conversation_history = []
        
        print(f"Configuration loaded from: {self.config_manager.config_dir}")
        print(f"Base data directory: {self.config.paths.base_data_dir}")
        print(f"Skills directory: {self.config.skill.skills_directory}")
        print()
    
    def _init_subsystems(self):
        """Initialize all subsystems."""
        try:
            # Initialize memory manager with memory instances
            short_term_memory = ShortTermMemory(
                capacity=self.config.memory.short_term.capacity
            )
            
            long_term_memory = LongTermMemory(
                persist_directory=str(self.config.memory.long_term.storage_path),
                collection_name=self.config.memory.long_term.collection,
                embedding_model=self.config.memory.long_term.embedding_model
            )
            
            self.memory_manager = MemoryManager(
                short_term_memory=short_term_memory,
                long_term_memory=long_term_memory,
                importance_threshold=self.config.memory.importance_threshold,
                cache_recent_long_term=self.config.memory.cache_recent_long_term,
                cache_size=self.config.memory.cache_size,
                auto_consolidate=self.config.memory.auto_consolidate,
                consolidation_interval_hours=self.config.memory.consolidation_interval_hours
            )
            
            # Initialize persona manager
            self.persona_manager = InMemoryPersonaManager(
                data_dir=str(self.config.persona.persona_storage_path),
                persist_to_disk=True,
                auto_load=True
            )
            
            # Initialize event bus
            self.event_bus = InMemoryEventBus(
                data_dir=str(self.config.event.event_storage_path),
                persist_to_disk=self.config.event.enable_event_persistence,
                max_events_in_memory=self.config.event.max_event_history,
                event_retention_days=self.config.event.event_retention_days,
                auto_load=True
            )
            
            # Initialize skill registry
            skills_dir_path = str(self.config.skill.skills_directory)
            # Data directory should be separate from skills directory
            # Use the default data directory instead
            data_dir_path = str(Path.home() / ".digital-companion" / "data" / "skills")
            
            self.skill_registry = InMemorySkillRegistry(
                skills_dir=skills_dir_path,
                data_dir=data_dir_path,  # Separate directory for skill data storage
                persist_to_disk=True,
                auto_discover=True,  # Re-enable auto_discover with debug
                auto_load=False  # Disable auto_load since we don't have saved skills
            )
            
            # Skills are automatically discovered during initialization (auto_discover=True)
            # Just print the count
            skill_count = len(self.skill_registry.list_all())
            print(f"Loaded {skill_count} skills")
            
            # Initialize model client
            self.model_client = ModelFactory.create_model_client(self.config.model)
            print(f"Model client initialized: {self.config.model.default_provider}")
            
            # Initialize prompt manager
            self.prompt_manager = PromptManager()
            print("Prompt manager initialized")
            
        except Exception as e:
            print(f"Error initializing subsystems: {e}")
            traceback.print_exc()
            sys.exit(1)
    
    def do_help(self, arg: str):
        """Show help information for commands.
        
        Usage: help [command]
        
        Without arguments, shows all available commands.
        With a command name, shows detailed help for that command.
        """
        if arg:
            # Show help for specific command
            cmd_func = getattr(self, f'do_{arg}', None)
            if cmd_func:
                print(f"\n{arg}:")
                print(f"  {cmd_func.__doc__}")
            else:
                print(f"\nUnknown command: {arg}")
        else:
            # Show all commands
            print("\nAvailable commands:")
            print("=" * 50)
            
            commands = [
                ("help", "Show this help message"),
                ("chat [message]", "Start or continue a conversation"),
                ("memory", "Memory management commands"),
                ("persona", "Persona management commands"),
                ("skills", "Skill management commands"),
                ("events", "Event management commands"),
                ("config", "Configuration management commands"),
                ("exit", "Exit the application"),
            ]
            
            for cmd_name, description in commands:
                print(f"  {cmd_name:<20} - {description}")
            
            print("\nType 'help <command>' for detailed help on a specific command.")
    
    def do_chat(self, arg: str):
        """Start or continue a conversation with the Digital Companion.
        
        Usage: chat [message]
        
        Without a message, enters interactive chat mode.
        With a message, sends the message and shows the response.
        """
        if not arg:
            print("\nEntering chat mode. Type 'exit' to return to main prompt.")
            print("Type 'help' for chat-specific commands.")
            print("-" * 50)
            
            # Start interactive chat loop
            chat_prompt = "chat> "
            while True:
                try:
                    user_input = input(chat_prompt).strip()
                    
                    if not user_input:
                        continue
                    
                    if user_input.lower() in ['exit', 'quit', 'back']:
                        print("Returning to main prompt...")
                        break
                    
                    if user_input.lower() == 'help':
                        self._show_chat_help()
                        continue
                    
                    # Process the message
                    response = self._process_chat_message(user_input)
                    print(f"\nCompanion: {response}\n")
                    
                except KeyboardInterrupt:
                    print("\n\nChat interrupted. Returning to main prompt...")
                    break
                except EOFError:
                    print("\n\nEnd of input. Returning to main prompt...")
                    break
        else:
            # Process single message
            response = self._process_chat_message(arg)
            print(f"\nCompanion: {response}\n")
    
    def _process_chat_message(self, message: str) -> str:
        """Process a chat message and return response."""
        try:
            # Store user message in memory
            from core.base_types import Memory, MemoryType
            from datetime import datetime
            
            user_memory = Memory(
                type=MemoryType.CONVERSATION,
                content=message,
                importance=0.3,
                metadata={"type": "user_message", "timestamp": get_timestamp()}
            )
            self.memory_manager.store(user_memory)
            
            # Build prompt context from subsystems
            context = self.prompt_manager.create_context_from_subsystems(
                memory_manager=self.memory_manager,
                persona_manager=self.persona_manager,
                skill_registry=self.skill_registry,
                event_bus=self.event_bus,
                max_memory_items=10,
                max_skills=10,
                max_events=5
            )
            
            # Generate system prompt using template
            system_messages = self.prompt_manager.assemble_prompt(
                template_name="default_system",
                context=context
            )
            
            # Generate conversation prompt using template
            conversation_messages = self.prompt_manager.assemble_prompt(
                template_name="conversation",
                context=context,
                user_message=message
            )
            
            # Extract system prompt from system messages
            system_prompt = ""
            for msg in system_messages:
                if msg.role.value == "system":
                    system_prompt = msg.content
                    break
            
            # Extract user message from conversation messages
            user_message = message  # Default to original message
            for msg in conversation_messages:
                if msg.role.value == "user":
                    user_message = msg.content
                    break
            
            # Get response from model (async)
            try:
                model_response = asyncio.run(
                    self.model_client.generate_response(
                        system_prompt=system_prompt,
                        user_message=user_message,
                        temperature=0.7,
                        max_tokens=1000
                    )
                )
                response = model_response.content
            except Exception as e:
                raise Exception(f"Model call failed: {str(e)}")
            
            # Store response in memory
            from core.base_types import Memory, MemoryType
            from datetime import datetime
            
            assistant_memory = Memory(
                type=MemoryType.CONVERSATION,
                content=response,
                importance=0.3,
                metadata={"type": "assistant_response", "timestamp": get_timestamp()}
            )
            self.memory_manager.store(assistant_memory)
            
            # Create conversation event
            self.event_bus.publish(
                event_type="conversation.message",
                data={
                    "user_message": message,
                    "assistant_response": response,
                    "timestamp": get_timestamp()
                }
            )
            
            return response
            
        except Exception as e:
            # Fallback to simple response if model fails
            error_msg = f"Error processing message: {str(e)}"
            print(f"Warning: {error_msg}")
            
            # Simple fallback response
            fallback_response = f"I understand you said: '{message}'. I'm here to help!"
            
            # Store fallback response
            from core.base_types import Memory, MemoryType
            from datetime import datetime
            
            response_memory = Memory(
                type=MemoryType.CONVERSATION,
                content=fallback_response,
                importance=0.3,
                metadata={"type": "assistant_response", "timestamp": get_timestamp(), "error": True}
            )
            self.memory_manager.store(response_memory)
            
            return fallback_response
    
    def _show_chat_help(self):
        """Show help for chat mode."""
        print("\nChat Mode Commands:")
        print("  <message>          - Send a message to the companion")
        print("  exit / quit / back - Return to main prompt")
        print("  help               - Show this help")
        print()
    
    def do_memory(self, arg: str):
        """Memory management commands.
        
        Usage: memory <subcommand>
        
        Subcommands:
          stats    - Show memory statistics
          search   - Search memory
          clear    - Clear short-term memory
          list     - List recent memory items
        """
        if not arg:
            self.do_help("memory")
            return
        
        subcommands = arg.split()
        subcommand = subcommands[0].lower()
        
        if subcommand == "stats":
            self._memory_stats()
        elif subcommand == "search":
            query = " ".join(subcommands[1:]) if len(subcommands) > 1 else ""
            self._memory_search(query)
        elif subcommand == "clear":
            self._memory_clear()
        elif subcommand == "list":
            limit = int(subcommands[1]) if len(subcommands) > 1 else 10
            self._memory_list(limit)
        else:
            print(f"Unknown memory subcommand: {subcommand}")
            self.do_help("memory")
    
    def _memory_stats(self):
        """Show memory statistics."""
        stats = self.memory_manager.get_stats()
        
        print("\nMemory Statistics:")
        print("=" * 50)
        print(f"Short-term memory items: {stats.get('short_term_count', 0)}")
        print(f"Long-term memory items: {stats.get('long_term_count', 0)}")
        print(f"Total memory size: {stats.get('total_size', 0)} bytes")
        
        if 'short_term_recent' in stats:
            print(f"\nRecent short-term items:")
            for i, item in enumerate(stats['short_term_recent'][:5], 1):
                print(f"  {i}. {item.get('content', '')[:50]}...")
    
    def _memory_search(self, query: str):
        """Search memory."""
        if not query:
            print("Please provide a search query")
            return
        
        print(f"\nSearching memory for: '{query}'")
        
        # Search memory
        search_results = self.memory_manager.search(query, limit=10)
        
        # Separate short-term and long-term results (simplified - in reality they'd have source metadata)
        short_term_results = search_results[:5]  # First 5 as short-term
        long_term_results = search_results[5:10] if len(search_results) > 5 else []  # Next 5 as long-term
        
        print(f"\nShort-term memory results ({len(short_term_results)}):")
        for i, result in enumerate(short_term_results, 1):
            content = result.get('content', '')
            metadata = result.get('metadata', {})
            print(f"  {i}. {content[:80]}...")
            if metadata:
                print(f"     Metadata: {metadata}")
        
        print(f"\nLong-term memory results ({len(long_term_results)}):")
        for i, result in enumerate(long_term_results, 1):
            content = result.get('content', '')
            metadata = result.get('metadata', {})
            print(f"  {i}. {content[:80]}...")
            if metadata:
                print(f"     Metadata: {metadata}")
    
    def _memory_clear(self):
        """Clear short-term memory."""
        confirm = input("Are you sure you want to clear short-term memory? (yes/no): ")
        if confirm.lower() == 'yes':
            # Clear short-term memory by calling cleanup on short-term memory instance
            self.memory_manager.short_term_memory.cleanup()
            print("Short-term memory cleared.")
        else:
            print("Clear cancelled.")
    
    def _memory_list(self, limit: int = 10):
        """List recent memory items."""
        print(f"\nRecent memory items (last {limit}):")
        print("=" * 50)
        
        # Get recent items from memory manager
        recent = self.memory_manager.get_recent(limit=limit, include_long_term=False)
        
        for i, item in enumerate(recent, 1):
            content = item.get('content', '')
            metadata = item.get('metadata', {})
            timestamp = metadata.get('timestamp', 'unknown')
            
            print(f"{i}. [{timestamp}] {content[:100]}...")
            if len(content) > 100:
                print(f"   ...{content[100:200]}..." if len(content) > 200 else f"   ...{content[100:]}")
    
    def do_persona(self, arg: str):
        """Persona management commands.
        
        Usage: persona <subcommand>
        
        Subcommands:
          list     - List all personas
          active   - Show active persona
          set      - Set active persona
          info     - Show persona details
          create   - Create new persona
        """
        if not arg:
            self.do_help("persona")
            return
        
        subcommands = arg.split()
        subcommand = subcommands[0].lower()
        
        if subcommand == "list":
            self._persona_list()
        elif subcommand == "active":
            self._persona_active()
        elif subcommand == "set":
            persona_id = subcommands[1] if len(subcommands) > 1 else ""
            self._persona_set(persona_id)
        elif subcommand == "info":
            persona_id = subcommands[1] if len(subcommands) > 1 else ""
            self._persona_info(persona_id)
        elif subcommand == "create":
            self._persona_create()
        else:
            print(f"Unknown persona subcommand: {subcommand}")
            self.do_help("persona")
    
    def _persona_list(self):
        """List all personas."""
        personas = self.persona_manager.list_all()
        
        print("\nAvailable Personas:")
        print("=" * 50)
        
        if not personas:
            print("No personas found.")
            return
        
        for i, persona in enumerate(personas, 1):
            is_active = persona.id == self.persona_manager.get_active()
            active_marker = " [ACTIVE]" if is_active else ""
            print(f"{i}. {persona.name} (ID: {persona.id}){active_marker}")
            print(f"   Description: {persona.description[:80]}...")
            print()
    
    def _persona_active(self):
        """Show active persona."""
        active_id = self.persona_manager.get_active()
        
        if not active_id:
            print("No active persona set.")
            return
        
        persona = self.persona_manager.get(active_id)
        if persona:
            self._print_persona_details(persona)
        else:
            print(f"Active persona not found: {active_id}")
    
    def _persona_set(self, persona_id: str):
        """Set active persona."""
        if not persona_id:
            print("Please provide a persona ID")
            return
        
        try:
            self.persona_manager.set_active_persona(persona_id)
            persona = self.persona_manager.get(persona_id)
            if persona:
                print(f"Active persona set to: {persona.name} (ID: {persona.id})")
            else:
                print(f"Persona not found: {persona_id}")
        except Exception as e:
            print(f"Error setting active persona: {e}")
    
    def _persona_info(self, persona_id: Optional[str] = None):
        """Show persona details."""
        if not persona_id:
            # Show active persona if no ID provided
            active_id = self.persona_manager.get_active()
            if active_id:
                persona_id = active_id
            else:
                print("No persona ID provided and no active persona set.")
                return
        
        persona = self.persona_manager.get(persona_id)
        if persona:
            self._print_persona_details(persona)
        else:
            print(f"Persona not found: {persona_id}")
    
    def _persona_create(self):
        """Create new persona interactively."""
        print("\nCreate New Persona")
        print("=" * 50)
        
        try:
            name = input("Persona name: ").strip()
            if not name:
                print("Persona name is required.")
                return
            
            description = input("Description: ").strip()
            
            # Get traits
            print("\nSet persona traits (1-10 scale, press Enter for default):")
            traits = {}
            
            trait_definitions = {
                "talkativeness": "How talkative the persona is",
                "warmth": "How warm and friendly the persona is",
                "humor": "How humorous the persona is",
                "creativity": "How creative the persona is",
                "analytical": "How analytical the persona is",
                "empathy": "How empathetic the persona is",
                "confidence": "How confident the persona is",
                "curiosity": "How curious the persona is",
                "patience": "How patient the persona is",
                "directness": "How direct the persona is"
            }
            
            for trait_name, description in trait_definitions.items():
                while True:
                    value_str = input(f"{trait_name} ({description}): ").strip()
                    if not value_str:
                        traits[trait_name] = 5  # Default
                        break
                    
                    try:
                        value = int(value_str)
                        if 1 <= value <= 10:
                            traits[trait_name] = value
                            break
                        else:
                            print("Value must be between 1 and 10")
                    except ValueError:
                        print("Please enter a number between 1 and 10")
            
            # Create persona
            persona = self.persona_manager.create_persona(
                name=name,
                description=description,
                traits=traits
            )
            
            print(f"\nPersona created successfully!")
            print(f"ID: {persona.id}")
            print(f"Name: {persona.name}")
            
            # Ask if should be set as active
            set_active = input("\nSet as active persona? (yes/no): ").strip().lower()
            if set_active == 'yes':
                self.persona_manager.set_active_persona(persona.id)
                print(f"Active persona set to: {persona.name}")
            
        except KeyboardInterrupt:
            print("\n\nPersona creation cancelled.")
        except Exception as e:
            print(f"Error creating persona: {e}")
    
    def _print_persona_details(self, persona):
        """Print detailed persona information."""
        print(f"\nPersona: {persona.name}")
        print(f"ID: {persona.id}")
        print(f"Description: {persona.description}")
        print(f"Created: {persona.created_at}")
        
        print("\nTraits:")
        if persona.traits:
            for trait in persona.traits:
                print(f"  - {trait}")
        else:
            print("  No traits defined")
        
        print(f"\nIs Active: {persona.id == self.persona_manager.get_active()}")
    
    def do_skills(self, arg: str):
        """Skill management commands.
        
        Usage: skills <subcommand>
        
        Subcommands:
          list     - List all available skills
          info     - Show skill details
          execute  - Execute a skill
          discover - Discover new skills
        """
        if not arg:
            self.do_help("skills")
            return
        
        subcommands = arg.split()
        subcommand = subcommands[0].lower()
        
        if subcommand == "list":
            self._skills_list()
        elif subcommand == "info":
            skill_name = subcommands[1] if len(subcommands) > 1 else ""
            self._skills_info(skill_name)
        elif subcommand == "execute":
            skill_name = subcommands[1] if len(subcommands) > 1 else ""
            skill_args = subcommands[2:] if len(subcommands) > 2 else []
            self._skills_execute(skill_name, skill_args)
        elif subcommand == "discover":
            self._skills_discover()
        else:
            print(f"Unknown skills subcommand: {subcommand}")
            self.do_help("skills")
    
    def _skills_list(self):
        """List all available skills."""
        skills = self.skill_registry.list_all()
        
        print("\nAvailable Skills:")
        print("=" * 50)
        
        if not skills:
            print("No skills found.")
            return
        
        for i, skill in enumerate(skills, 1):
            status = " [ENABLED]" if skill.enabled else " [DISABLED]"
            print(f"{i}. {skill.name}{status}")
            print(f"   Description: {skill.description[:80]}...")
            print()
    
    def _skills_info(self, skill_name: str):
        """Show skill details."""
        if not skill_name:
            print("Please provide a skill name")
            return
        
        skill = self.skill_registry.get(skill_name)
        if skill:
            print(f"\nSkill: {skill.name}")
            print(f"Description: {skill.description}")
            print(f"Version: {skill.version}")
            print(f"Author: {skill.author}")
            print(f"Loaded: {skill.loaded}")
            
            if skill.parameters:
                print("\nParameters:")
                for param_name, param_info in skill.parameters.items():
                    required = " (required)" if param_info.get('required', False) else ""
                    default = param_info.get('default', '')
                    default_str = f" [default: {default}]" if default else ""
                    print(f"  {param_name}{required}{default_str}")
                    print(f"    {param_info.get('description', 'No description')}")
            
            if skill.examples:
                print("\nExamples:")
                for example in skill.examples:
                    print(f"  - {example}")
        else:
            print(f"Skill not found: {skill_name}")
    
    def _skills_execute(self, skill_name: str, skill_args: List[str]):
        """Execute a skill."""
        if not skill_name:
            print("Please provide a skill name")
            return
        
        # Parse arguments
        args_dict = {}
        for arg in skill_args:
            if '=' in arg:
                key, value = arg.split('=', 1)
                args_dict[key] = value
            else:
                args_dict[arg] = True
        
        try:
            print(f"Executing skill: {skill_name}")
            print(f"Arguments: {args_dict}")
            
            result = self.skill_registry.execute_skill(skill_name, args_dict)
            
            print(f"\nSkill execution result:")
            print(f"Success: {result.success}")
            
            if result.output:
                print(f"Output: {result.output}")
            
            if result.error:
                print(f"Error: {result.error}")
            
            if result.metadata:
                print(f"Metadata: {result.metadata}")
                
        except Exception as e:
            print(f"Error executing skill: {e}")
            traceback.print_exc()
    
    def _skills_discover(self):
        """Discover new skills."""
        print("Discovering skills...")
        
        discovered = self.skill_registry.discover_skills()
        
        print(f"Discovered {len(discovered)} skills:")
        for skill_name in discovered:
            print(f"  - {skill_name}")
    
    def do_events(self, arg: str):
        """Event management commands.
        
        Usage: events <subcommand>
        
        Subcommands:
          recent   - Show recent events
          stats    - Show event statistics
          clear    - Clear event history
        """
        if not arg:
            self.do_help("events")
            return
        
        subcommands = arg.split()
        subcommand = subcommands[0].lower()
        
        if subcommand == "recent":
            limit = int(subcommands[1]) if len(subcommands) > 1 else 10
            self._events_recent(limit)
        elif subcommand == "stats":
            self._events_stats()
        elif subcommand == "clear":
            self._events_clear()
        else:
            print(f"Unknown events subcommand: {subcommand}")
            self.do_help("events")
    
    def _events_recent(self, limit: int = 10):
        """Show recent events."""
        events = self.event_bus.get_recent_events(limit=limit)
        
        print(f"\nRecent Events (last {limit}):")
        print("=" * 50)
        
        if not events:
            print("No events found.")
            return
        
        for i, event in enumerate(events, 1):
            print(f"{i}. [{event.timestamp}] {event.type}")
            if event.data:
                data_str = str(event.data)
                if len(data_str) > 100:
                    print(f"   Data: {data_str[:100]}...")
                else:
                    print(f"   Data: {data_str}")
            print()
    
    def _events_stats(self):
        """Show event statistics."""
        stats = self.event_bus.get_stats()
        
        print("\nEvent Statistics:")
        print("=" * 50)
        print(f"Total events: {stats.get('total_events', 0)}")
        print(f"Event types: {stats.get('event_types', 0)}")
        
        if 'recent_event_types' in stats:
            print("\nRecent event types:")
            for event_type, count in stats['recent_event_types'].items():
                print(f"  {event_type}: {count}")
    
    def _events_clear(self):
        """Clear event history."""
        confirm = input("Are you sure you want to clear event history? (yes/no): ")
        if confirm.lower() == 'yes':
            self.event_bus.clear_all()
            print("Event history cleared.")
        else:
            print("Clear cancelled.")
    
    def do_config(self, arg: str):
        """Configuration management commands.
        
        Usage: config <subcommand>
        
        Subcommands:
          show     - Show current configuration
          reload   - Reload configuration from file
          path     - Show configuration file path
        """
        if not arg:
            self.do_help("config")
            return
        
        subcommands = arg.split()
        subcommand = subcommands[0].lower()
        
        if subcommand == "show":
            self._config_show()
        elif subcommand == "reload":
            self._config_reload()
        elif subcommand == "path":
            self._config_path()
        else:
            print(f"Unknown config subcommand: {subcommand}")
            self.do_help("config")
    
    def _config_show(self):
        """Show current configuration."""
        print("\nCurrent Configuration:")
        print("=" * 50)
        
        # Convert config to dict and print
        config_dict = self.config.dict()
        
        # Print basic info
        print(f"Data directory: {config_dict.get('data_dir', '')}")
        print(f"Skills directory: {config_dict.get('skills_dir', '')}")
        print(f"Log level: {config_dict.get('log_level', '')}")
        
        # Print model configuration
        print("\nModel Configuration:")
        model_config = config_dict.get('model', {})
        print(f"  Provider: {model_config.get('provider', '')}")
        print(f"  Default model: {model_config.get('default_model', '')}")
        
        # Print memory configuration
        print("\nMemory Configuration:")
        memory_config = config_dict.get('memory', {})
        short_term = memory_config.get('short_term', {})
        long_term = memory_config.get('long_term', {})
        print(f"  Short-term storage: {short_term.get('storage_type', '')}")
        print(f"  Long-term storage: {long_term.get('storage_type', '')}")
    
    def _config_reload(self):
        """Reload configuration from file."""
        print("Reloading configuration...")
        
        try:
            self.config = self.config_manager.load_config()
            print("Configuration reloaded successfully.")
            
            # Reinitialize subsystems with new config
            self._init_subsystems()
            print("Subsystems reinitialized with new configuration.")
            
        except Exception as e:
            print(f"Error reloading configuration: {e}")
    
    def _config_path(self):
        """Show configuration file path."""
        print(f"Configuration file: {self.config_manager.config_path}")
        print(f"Configuration directory: {self.config_manager.config_dir}")
    
    def do_exit(self, arg: str):
        """Exit the application.
        
        Usage: exit
        """
        print("\nThank you for using Digital Companion. Goodbye!")
        return True
    
    def do_quit(self, arg: str):
        """Exit the application (alias for exit).
        
        Usage: quit
        """
        return self.do_exit(arg)
    
    def do_EOF(self, arg: str):
        """Handle EOF (Ctrl+D) to exit."""
        print()
        return self.do_exit(arg)
    
    def default(self, line: str):
        """Handle unknown commands."""
        print(f"Unknown command: {line}")
        print("Type 'help' for available commands.")
    
    def emptyline(self):
        """Do nothing on empty line."""
        pass


def main():
    """Main entry point for the CLI."""
    parser = argparse.ArgumentParser(
        description="Digital Companion CLI Interface",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                    # Start interactive CLI
  %(prog)s --config /path/to/config.yaml
  %(prog)s --help             # Show this help message
        """
    )
    
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        help="Path to configuration file (default: ~/.digital-companion/config.yaml)"
    )
    
    parser.add_argument(
        "--version",
        "-v",
        action="version",
        version="Digital Companion CLI v1.0.0"
    )
    
    args = parser.parse_args()
    
    try:
        # Start the CLI
        cli = DigitalCompanionCLI(config_path=args.config)
        cli.cmdloop()
        
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Exiting...")
        sys.exit(0)
    except Exception as e:
        print(f"Error starting CLI: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()