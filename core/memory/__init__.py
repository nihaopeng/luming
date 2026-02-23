"""
Memory subsystem for Digital Companion.

This module provides memory storage and retrieval capabilities,
including short-term and long-term memory with ChromaDB integration.
"""

from .short_term_memory import ShortTermMemory
from .long_term_memory import LongTermMemory
from .memory_manager import MemoryManager

__version__ = "0.1.0"
__all__ = [
    "ShortTermMemory",
    "LongTermMemory", 
    "MemoryManager",
]