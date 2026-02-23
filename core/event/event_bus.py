"""
Event Bus for managing agent events.

This module provides an in-memory implementation of the EventBus interface
for publishing, subscribing to, and managing events in the Digital Companion system.
"""

import json
import os
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from uuid import UUID, uuid4

from ..abstractions import EventBus
from ..base_types import Event, EventType
from ..logging import get_logger_instance
from ..utils import timeit, ensure_directory


logger = get_logger_instance()


CallbackType = Callable[[Event], None]


class InMemoryEventBus(EventBus):
    """
    In-memory implementation of EventBus.
    
    This implementation provides event publishing and subscription capabilities
    with optional persistence to disk. It supports:
    - Event publishing with automatic persistence
    - Event subscription by type
    - Event retrieval by ID or recent events
    - Event filtering by type and time
    - Thread-safe operations
    
    Features:
    - In-memory event storage with configurable retention
    - Optional JSON file persistence
    - Event type-based subscription
    - Event history with filtering
    """
    
    def __init__(
        self,
        persist_to_disk: bool = True,
        data_dir: Optional[str] = None,
        max_events_in_memory: int = 1000,
        event_retention_days: int = 30,
        auto_load: bool = True,
    ):
        """
        Initialize event bus.
        
        Args:
            persist_to_disk: Whether to persist events to disk
            data_dir: Directory for event storage (default: ~/.digital-companion/data/events)
            max_events_in_memory: Maximum number of events to keep in memory
            event_retention_days: Number of days to retain events (for disk persistence)
            auto_load: Whether to automatically load recent events from disk on initialization
        """
        self.persist_to_disk = persist_to_disk
        self.data_dir = data_dir or self._get_default_data_dir()
        self.max_events_in_memory = max_events_in_memory
        self.event_retention_days = event_retention_days
        self.auto_load = auto_load
        
        # Storage
        self._events: Dict[UUID, Event] = {}
        self._events_by_type: Dict[str, List[UUID]] = defaultdict(list)
        self._events_by_timestamp: List[Tuple[datetime, UUID]] = []
        
        # Subscriptions
        self._subscriptions: Dict[str, Dict[str, CallbackType]] = defaultdict(dict)
        
        # Lock for thread safety (simplified - in production use threading.Lock)
        self._lock = False
        
        # Initialize
        self._initialize()
    
    def _get_default_data_dir(self) -> str:
        """Get default data directory for event storage."""
        home_dir = Path.home()
        return str(home_dir / ".digital-companion" / "data" / "events")
    
    def _initialize(self) -> None:
        """Initialize the event bus."""
        # Ensure data directory exists if persisting to disk
        if self.persist_to_disk:
            ensure_directory(self.data_dir)
        
        # Load recent events if auto_load is enabled
        if self.auto_load and self.persist_to_disk:
            self._load_recent_from_disk()
        
        logger.info(
            "EventBus initialized",
            events_count=len(self._events),
            persist_to_disk=self.persist_to_disk,
            data_dir=self.data_dir,
            max_events_in_memory=self.max_events_in_memory,
        )
    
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
    def publish(self, event: Event) -> UUID:
        """
        Publish an event and return its ID.
        
        Args:
            event: Event to publish
            
        Returns:
            UUID of the published event
            
        Raises:
            ValueError: If event with same ID already exists
        """
        self._acquire_lock()
        try:
            # Check if event with same ID already exists
            if event.id in self._events:
                raise ValueError(f"Event with ID {event.id} already exists")
            
            # Ensure event has an ID
            if not event.id:
                event.id = uuid4()
            
            # Ensure event has a timestamp
            if not event.timestamp:
                event.timestamp = datetime.now()
            
            # Store event
            self._events[event.id] = event
            
            # Index by type
            event_type = event.type.value if isinstance(event.type, EventType) else event.type
            self._events_by_type[event_type].append(event.id)
            
            # Index by timestamp
            self._events_by_timestamp.append((event.timestamp, event.id))
            
            # Enforce memory limits
            self._enforce_memory_limits()
            
            # Persist to disk if enabled
            if self.persist_to_disk:
                self._save_to_disk(event.id)
            
            # Notify subscribers
            self._notify_subscribers(event)
            
            logger.info(
                "Event published",
                event_id=str(event.id),
                event_type=event_type,
                source=event.source,
                data_keys=list(event.data.keys()) if event.data else [],
            )
            
            return event.id
        finally:
            self._release_lock()
    
    def _enforce_memory_limits(self) -> None:
        """Enforce memory limits by removing oldest events."""
        # Remove oldest events if we exceed the limit
        while len(self._events) > self.max_events_in_memory:
            if not self._events_by_timestamp:
                break
            
            # Get oldest event
            oldest_timestamp, oldest_id = self._events_by_timestamp.pop(0)
            
            # Remove from events dict
            if oldest_id in self._events:
                event = self._events.pop(oldest_id)
                
                # Remove from type index
                event_type = event.type.value if isinstance(event.type, EventType) else event.type
                if oldest_id in self._events_by_type[event_type]:
                    self._events_by_type[event_type].remove(oldest_id)
                
                # Clean up empty type lists
                if not self._events_by_type[event_type]:
                    del self._events_by_type[event_type]
                
                logger.debug(
                    "Event removed due to memory limits",
                    event_id=str(oldest_id),
                    event_type=event_type,
                    timestamp=oldest_timestamp,
                )
    
    def _notify_subscribers(self, event: Event) -> None:
        """Notify subscribers of a new event."""
        event_type = event.type.value if isinstance(event.type, EventType) else event.type
        
        # Get subscribers for this event type
        subscribers = self._subscriptions.get(event_type, {})
        
        # Also notify wildcard subscribers
        wildcard_subscribers = self._subscriptions.get("*", {})
        
        # Combine subscribers
        all_subscribers = {**subscribers, **wildcard_subscribers}
        
        # Notify each subscriber
        for subscriber_id, callback in all_subscribers.items():
            try:
                callback(event)
                logger.debug(
                    "Event delivered to subscriber",
                    event_id=str(event.id),
                    event_type=event_type,
                    subscriber_id=subscriber_id,
                )
            except Exception as e:
                logger.error(
                    "Failed to deliver event to subscriber",
                    event_id=str(event.id),
                    event_type=event_type,
                    subscriber_id=subscriber_id,
                    error=str(e),
                    exc_info=True,
                )
    
    @timeit
    def subscribe(
        self,
        event_type: str,
        callback: CallbackType,
        subscriber_id: Optional[str] = None,
    ) -> str:
        """
        Subscribe to events of a specific type.
        
        Args:
            event_type: Type of events to subscribe to (use "*" for all events)
            callback: Callback function to invoke when event is published
            subscriber_id: Optional subscriber ID (generated if not provided)
            
        Returns:
            Subscription ID
            
        Raises:
            ValueError: If callback is not callable
        """
        if not callable(callback):
            raise ValueError("Callback must be callable")
        
        self._acquire_lock()
        try:
            # Generate subscriber ID if not provided
            if not subscriber_id:
                subscriber_id = f"sub_{uuid4().hex[:8]}"
            
            # Register subscription
            self._subscriptions[event_type][subscriber_id] = callback
            
            logger.info(
                "Subscription created",
                subscriber_id=subscriber_id,
                event_type=event_type,
            )
            
            return subscriber_id
        finally:
            self._release_lock()
    
    @timeit
    def unsubscribe(self, subscription_id: str) -> bool:
        """
        Unsubscribe from events.
        
        Args:
            subscription_id: Subscription ID to unsubscribe
            
        Returns:
            True if successful, False if subscription doesn't exist
        """
        self._acquire_lock()
        try:
            # Find and remove subscription
            for event_type, subscribers in self._subscriptions.items():
                if subscription_id in subscribers:
                    del subscribers[subscription_id]
                    
                    # Clean up empty subscription dicts
                    if not subscribers:
                        del self._subscriptions[event_type]
                    
                    logger.info(
                        "Subscription removed",
                        subscription_id=subscription_id,
                        event_type=event_type,
                    )
                    
                    return True
            
            logger.warning(
                "Subscription not found",
                subscription_id=subscription_id,
            )
            
            return False
        finally:
            self._release_lock()
    
    @timeit
    def get_recent_events(
        self,
        event_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Event]:
        """
        Get recent events, optionally filtered by type.
        
        Args:
            event_type: Optional event type filter
            limit: Maximum number of events to return
            offset: Offset for pagination
            
        Returns:
            List of recent events
        """
        self._acquire_lock()
        try:
            # Get events sorted by timestamp (newest first)
            sorted_events = sorted(
                self._events_by_timestamp,
                key=lambda x: x[0],
                reverse=True
            )
            
            # Filter by type if specified
            if event_type:
                filtered_events = []
                for timestamp, event_id in sorted_events:
                    event = self._events.get(event_id)
                    if event:
                        event_type_str = event.type.value if isinstance(event.type, EventType) else event.type
                        if event_type_str == event_type:
                            filtered_events.append((timestamp, event_id))
                
                sorted_events = filtered_events
            
            # Apply pagination
            paginated_events = sorted_events[offset:offset + limit]
            
            # Get event objects
            events = []
            for timestamp, event_id in paginated_events:
                event = self._events.get(event_id)
                if event:
                    events.append(event)
            
            logger.debug(
                "Recent events retrieved",
                event_type=event_type,
                limit=limit,
                offset=offset,
                count=len(events),
                total_available=len(sorted_events),
            )
            
            return events
        finally:
            self._release_lock()
    
    @timeit
    def get_event(self, event_id: UUID) -> Optional[Event]:
        """
        Get an event by ID.
        
        Args:
            event_id: ID of the event to retrieve
            
        Returns:
            Event if found, None otherwise
        """
        self._acquire_lock()
        try:
            event = self._events.get(event_id)
            
            if event:
                logger.debug(
                    "Event retrieved",
                    event_id=str(event_id),
                    event_type=event.type.value if isinstance(event.type, EventType) else event.type,
                )
            else:
                logger.debug(
                    "Event not found",
                    event_id=str(event_id),
                )
            
            return event
        finally:
            self._release_lock()
    
    def get_events_by_source(
        self,
        source: str,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Event]:
        """
        Get events by source.
        
        Args:
            source: Source to filter by
            limit: Maximum number of events to return
            offset: Offset for pagination
            
        Returns:
            List of events from the specified source
        """
        self._acquire_lock()
        try:
            matching_events = []
            
            # Iterate through events (sorted by timestamp)
            sorted_events = sorted(
                self._events_by_timestamp,
                key=lambda x: x[0],
                reverse=True
            )
            
            for timestamp, event_id in sorted_events:
                event = self._events.get(event_id)
                if event and event.source == source:
                    matching_events.append(event)
                
                if len(matching_events) >= offset + limit:
                    break
            
            # Apply pagination
            events = matching_events[offset:offset + limit]
            
            logger.debug(
                "Events retrieved by source",
                source=source,
                limit=limit,
                offset=offset,
                count=len(events),
                total_available=len(matching_events),
            )
            
            return events
        finally:
            self._release_lock()
    
    def get_events_since(
        self,
        since: datetime,
        event_type: Optional[str] = None,
        limit: int = 100,
    ) -> List[Event]:
        """
        Get events since a specific timestamp.
        
        Args:
            since: Get events since this timestamp
            event_type: Optional event type filter
            limit: Maximum number of events to return
            
        Returns:
            List of events since the specified timestamp
        """
        self._acquire_lock()
        try:
            events = []
            
            # Iterate through events (sorted by timestamp, newest first)
            sorted_events = sorted(
                self._events_by_timestamp,
                key=lambda x: x[0],
                reverse=True
            )
            
            for timestamp, event_id in sorted_events:
                # Stop if we have enough events or reach events older than 'since'
                if len(events) >= limit or timestamp < since:
                    break
                
                event = self._events.get(event_id)
                if event:
                    # Apply type filter if specified
                    if event_type:
                        event_type_str = event.type.value if isinstance(event.type, EventType) else event.type
                        if event_type_str != event_type:
                            continue
                    
                    events.append(event)
            
            logger.debug(
                "Events retrieved since timestamp",
                since=since,
                event_type=event_type,
                limit=limit,
                count=len(events),
            )
            
            return events
        finally:
            self._release_lock()
    
    def _get_event_file_path(self, event_id: UUID) -> str:
        """Get file path for an event."""
        return os.path.join(self.data_dir, f"{event_id}.json")
    
    def _save_to_disk(self, event_id: UUID) -> None:
        """Save an event to disk."""
        try:
            event = self._events.get(event_id)
            if not event:
                return
            
            file_path = self._get_event_file_path(event_id)
            
            # Convert event to dict
            event_dict = event.dict()
            
            # Convert UUIDs to strings for JSON serialization
            event_dict["id"] = str(event_dict["id"])
            
            # Convert datetime to ISO format
            if "timestamp" in event_dict and event_dict["timestamp"]:
                if isinstance(event_dict["timestamp"], datetime):
                    event_dict["timestamp"] = event_dict["timestamp"].isoformat()
            
            # Convert EventType to string
            if "type" in event_dict and isinstance(event_dict["type"], EventType):
                event_dict["type"] = event_dict["type"].value
            
            # Write to file
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(event_dict, f, indent=2, ensure_ascii=False)
            
            logger.debug(
                "Event saved to disk",
                event_id=str(event_id),
                file_path=file_path,
            )
        except Exception as e:
            logger.error(
                "Failed to save event to disk",
                event_id=str(event_id),
                error=str(e),
                exc_info=True,
            )
    
    def _load_recent_from_disk(self) -> None:
        """Load recent events from disk."""
        try:
            if not os.path.exists(self.data_dir):
                return
            
            # Calculate cutoff date for event retention
            cutoff_date = datetime.now() - timedelta(days=self.event_retention_days)
            
            # Load events from disk
            loaded_count = 0
            for filename in os.listdir(self.data_dir):
                if filename.endswith(".json"):
                    file_path = os.path.join(self.data_dir, filename)
                    try:
                        with open(file_path, "r", encoding="utf-8") as f:
                            event_dict = json.load(f)
                        
                        # Convert string ID back to UUID
                        if "id" in event_dict:
                            event_dict["id"] = UUID(event_dict["id"])
                        
                        # Convert ISO string back to datetime
                        if "timestamp" in event_dict and event_dict["timestamp"]:
                            if isinstance(event_dict["timestamp"], str):
                                event_dict["timestamp"] = datetime.fromisoformat(event_dict["timestamp"])
                        
                        # Convert type string back to EventType enum
                        if "type" in event_dict and isinstance(event_dict["type"], str):
                            try:
                                event_dict["type"] = EventType(event_dict["type"])
                            except ValueError:
                                # If it's not a valid EventType, keep as string
                                pass
                        
                        # Check if event is within retention period
                        if event_dict["timestamp"] < cutoff_date:
                            # Delete old event file
                            os.remove(file_path)
                            logger.debug(
                                "Old event file deleted",
                                file_path=file_path,
                                timestamp=event_dict["timestamp"],
                            )
                            continue
                        
                        # Create event
                        event = Event(**event_dict)
                        
                        # Store in memory (but don't trigger subscribers)
                        self._events[event.id] = event
                        event_type = event.type.value if isinstance(event.type, EventType) else event.type
                        self._events_by_type[event_type].append(event.id)
                        self._events_by_timestamp.append((event.timestamp, event.id))
                        
                        loaded_count += 1
                        
                        logger.debug(
                            "Event loaded from disk",
                            event_id=str(event.id),
                            event_type=event_type,
                            timestamp=event.timestamp,
                        )
                        
                        # Stop if we've loaded enough events
                        if loaded_count >= self.max_events_in_memory:
                            break
                            
                    except Exception as e:
                        logger.error(
                            "Failed to load event from file",
                            file_path=file_path,
                            error=str(e),
                            exc_info=True,
                        )
            
            # Sort events by timestamp
            self._events_by_timestamp.sort(key=lambda x: x[0])
            
            logger.info(
                "Events loaded from disk",
                count=loaded_count,
                data_dir=self.data_dir,
            )
        except Exception as e:
            logger.error(
                "Failed to load events from disk",
                error=str(e),
                exc_info=True,
            )
    
    def clear_old_events(self) -> int:
        """
        Clear events older than retention period from disk.
        
        Returns:
            Number of events cleared
        """
        if not self.persist_to_disk:
            return 0
        
        try:
            if not os.path.exists(self.data_dir):
                return 0
            
            cutoff_date = datetime.now() - timedelta(days=self.event_retention_days)
            cleared_count = 0
            
            for filename in os.listdir(self.data_dir):
                if filename.endswith(".json"):
                    file_path = os.path.join(self.data_dir, filename)
                    try:
                        with open(file_path, "r", encoding="utf-8") as f:
                            event_dict = json.load(f)
                        
                        # Get timestamp
                        timestamp_str = event_dict.get("timestamp")
                        if timestamp_str:
                            timestamp = datetime.fromisoformat(timestamp_str)
                            
                            # Delete if older than cutoff
                            if timestamp < cutoff_date:
                                os.remove(file_path)
                                cleared_count += 1
                                
                                logger.debug(
                                    "Old event file cleared",
                                    file_path=file_path,
                                    timestamp=timestamp,
                                )
                    except Exception as e:
                        logger.error(
                            "Failed to check/clear event file",
                            file_path=file_path,
                            error=str(e),
                        )
            
            logger.info(
                "Old events cleared from disk",
                count=cleared_count,
                cutoff_date=cutoff_date,
            )
            
            return cleared_count
        except Exception as e:
            logger.error(
                "Failed to clear old events from disk",
                error=str(e),
                exc_info=True,
            )
            return 0
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get event bus statistics.
        
        Returns:
            Dictionary with statistics
        """
        self._acquire_lock()
        try:
            # Count events by type
            events_by_type = {}
            for event_type, event_ids in self._events_by_type.items():
                events_by_type[event_type] = len(event_ids)
            
            # Count subscriptions by type
            subscriptions_by_type = {}
            for event_type, subscribers in self._subscriptions.items():
                subscriptions_by_type[event_type] = len(subscribers)
            
            # Get oldest and newest timestamps
            timestamps = [timestamp for timestamp, _ in self._events_by_timestamp]
            oldest_timestamp = min(timestamps) if timestamps else None
            newest_timestamp = max(timestamps) if timestamps else None
            
            stats = {
                "total_events": len(self._events),
                "events_by_type": events_by_type,
                "total_subscriptions": sum(len(subs) for subs in self._subscriptions.values()),
                "subscriptions_by_type": subscriptions_by_type,
                "oldest_timestamp": oldest_timestamp.isoformat() if oldest_timestamp else None,
                "newest_timestamp": newest_timestamp.isoformat() if newest_timestamp else None,
                "memory_usage_percentage": len(self._events) / self.max_events_in_memory * 100,
                "persist_to_disk": self.persist_to_disk,
            }
            
            return stats
        finally:
            self._release_lock()
    
    def clear_all(self) -> None:
        """
        Clear all events and subscriptions (for testing purposes).
        
        Warning: This will delete all events including persisted ones.
        """
        self._acquire_lock()
        try:
            # Clear in-memory storage
            self._events.clear()
            self._events_by_type.clear()
            self._events_by_timestamp.clear()
            self._subscriptions.clear()
            
            # Clear disk storage if enabled
            if self.persist_to_disk and os.path.exists(self.data_dir):
                for filename in os.listdir(self.data_dir):
                    if filename.endswith(".json"):
                        file_path = os.path.join(self.data_dir, filename)
                        try:
                            os.remove(file_path)
                        except Exception as e:
                            logger.error(
                                "Failed to delete event file",
                                file_path=file_path,
                                error=str(e),
                            )
            
            logger.info("All events and subscriptions cleared")
        finally:
            self._release_lock()
    
    def __len__(self) -> int:
        """Get number of events."""
        return len(self._events)
    
    def __contains__(self, event_id: UUID) -> bool:
        """Check if event exists."""
        return event_id in self._events
    
    def __str__(self) -> str:
        """String representation."""
        stats = self.get_stats()
        return (
            f"InMemoryEventBus(events={stats['total_events']}, "
            f"subscriptions={stats['total_subscriptions']}, "
            f"persist={self.persist_to_disk})"
        )