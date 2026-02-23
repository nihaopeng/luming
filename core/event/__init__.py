"""
Event subsystem for Digital Companion.

This package provides event bus functionality including:
- Event publishing and subscription
- Event filtering and retrieval
- Event persistence
- Event statistics
"""

from .event_bus import InMemoryEventBus

__all__ = [
    "InMemoryEventBus",
]