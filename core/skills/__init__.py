"""
Skills subsystem for Digital Companion.

This package provides skill management functionality including:
- Skill registration and discovery
- Skill execution and parameter validation
- Filesystem-based skill discovery (Agent Skills standard)
- Built-in skill management
"""

from .skill_registry import InMemorySkillRegistry

__all__ = [
    "InMemorySkillRegistry",
]