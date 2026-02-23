"""
Persona subsystem for Digital Companion.

This package provides persona management functionality including:
- Persona creation, retrieval, updating, and deletion
- Active persona management
- Persona trait management
- Persistence to disk
"""

from .persona_manager import InMemoryPersonaManager

__all__ = [
    "InMemoryPersonaManager",
]