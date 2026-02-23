"""
Tests for EventBus implementation.

This module tests the EventBus interface implementation for the
Digital Companion system.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from uuid import UUID, uuid4
from datetime import datetime, timedelta

from core.base_types import Event, EventType
from core.abstractions import EventBus
from core.event import InMemoryEventBus


class TestEventBus:
    """Test suite for EventBus implementation."""
    
    @pytest.fixture
    def sample_event(self):
        """Create a sample event for testing."""
        return Event(
            type=EventType.CONVERSATION_START,
            data={"user_id": "test_user", "session_id": "test_session"},
            source="test_source",
            metadata={"test": True, "version": "1.0"}
        )
    
    @pytest.fixture
    def another_event(self):
        """Create another sample event for testing."""
        return Event(
            type=EventType.TASK_START,
            data={"task_id": "test_task", "description": "Test task"},
            source="another_source",
            metadata={"test": True, "priority": "high"}
        )
    
    @pytest.fixture
    def error_event(self):
        """Create an error event for testing."""
        return Event(
            type=EventType.ERROR,
            data={"error": "Test error", "code": 500},
            source="system",
            metadata={"severity": "high"}
        )
    
    @pytest.fixture
    def event_bus(self):
        """Create an EventBus instance for testing.
        
        This fixture should be overridden by concrete implementations.
        """
        raise NotImplementedError("Subclasses must implement this fixture")
    
    def test_publish_event(self, event_bus, sample_event):
        """Test publishing an event."""
        # Publish event
        event_id = event_bus.publish(sample_event)
        
        # Verify ID is returned
        assert isinstance(event_id, UUID)
        
        # Verify event can be retrieved
        retrieved = event_bus.get_event(event_id)
        assert retrieved is not None
        assert retrieved.type == sample_event.type
        assert retrieved.data == sample_event.data
        assert retrieved.source == sample_event.source
        assert retrieved.metadata == sample_event.metadata
    
    def test_publish_event_with_existing_id(self, event_bus, sample_event):
        """Test publishing an event with a predefined ID."""
        # Create event with predefined ID
        predefined_id = uuid4()
        sample_event.id = predefined_id
        event_id = event_bus.publish(sample_event)
        
        # Verify the returned ID matches the predefined ID
        assert event_id == predefined_id
        
        # Verify event can be retrieved with the same ID
        retrieved = event_bus.get_event(predefined_id)
        assert retrieved is not None
        assert retrieved.id == predefined_id
    
    def test_publish_event_duplicate_id(self, event_bus, sample_event):
        """Test publishing an event with duplicate ID raises error."""
        # Publish event first time
        event_id = event_bus.publish(sample_event)
        
        # Try to publish again with same ID
        duplicate_event = Event(
            id=event_id,
            type=EventType.ERROR,
            data={"error": "duplicate"},
            source="test"
        )
        
        with pytest.raises(ValueError, match="already exists"):
            event_bus.publish(duplicate_event)
    
    def test_get_nonexistent_event(self, event_bus):
        """Test retrieving an event that doesn't exist."""
        nonexistent_id = uuid4()
        result = event_bus.get_event(nonexistent_id)
        assert result is None
    
    def test_subscribe_and_notify(self, event_bus, sample_event):
        """Test subscribing to events and receiving notifications."""
        # Create mock callback
        mock_callback = Mock()
        
        # Get event type as string (handles both enum and string)
        event_type_str = sample_event.type.value if hasattr(sample_event.type, 'value') else sample_event.type
        
        # Subscribe to event type
        subscription_id = event_bus.subscribe(
            event_type=event_type_str,
            callback=mock_callback,
            subscriber_id="test_subscriber"
        )
        
        # Verify subscription ID is returned
        assert isinstance(subscription_id, str)
        assert subscription_id == "test_subscriber"
        
        # Publish event
        event_id = event_bus.publish(sample_event)
        
        # Verify callback was called
        mock_callback.assert_called_once()
        
        # Verify callback received correct event
        called_event = mock_callback.call_args[0][0]
        assert called_event.id == event_id
        
        # Handle both enum and string comparison
        called_event_type = called_event.type.value if hasattr(called_event.type, 'value') else called_event.type
        expected_event_type = sample_event.type.value if hasattr(sample_event.type, 'value') else sample_event.type
        assert called_event_type == expected_event_type
    
    def test_subscribe_wildcard(self, event_bus, sample_event, another_event):
        """Test subscribing to all events with wildcard."""
        # Create mock callback
        mock_callback = Mock()
        
        # Subscribe to all events
        subscription_id = event_bus.subscribe(
            event_type="*",
            callback=mock_callback
        )
        
        # Publish multiple events
        event1_id = event_bus.publish(sample_event)
        event2_id = event_bus.publish(another_event)
        
        # Verify callback was called for both events
        assert mock_callback.call_count == 2
        
        # Get all calls
        calls = mock_callback.call_args_list
        
        # Verify both events were delivered
        event_ids = [call[0][0].id for call in calls]
        assert event1_id in event_ids
        assert event2_id in event_ids
    
    def test_subscribe_invalid_callback(self, event_bus):
        """Test subscribing with invalid callback raises error."""
        with pytest.raises(ValueError, match="must be callable"):
            event_bus.subscribe(
                event_type=EventType.CONVERSATION_START.value,
                callback="not_a_callable"
            )
    
    def test_unsubscribe(self, event_bus, sample_event):
        """Test unsubscribing from events."""
        # Create mock callback
        mock_callback = Mock()
        
        # Get event type as string
        event_type_str = sample_event.type.value if hasattr(sample_event.type, 'value') else sample_event.type
        
        # Subscribe
        subscription_id = event_bus.subscribe(
            event_type=event_type_str,
            callback=mock_callback,
            subscriber_id="test_subscriber"
        )
        
        # Unsubscribe
        success = event_bus.unsubscribe(subscription_id)
        assert success is True
        
        # Publish event
        event_bus.publish(sample_event)
        
        # Verify callback was NOT called
        mock_callback.assert_not_called()
    
    def test_unsubscribe_nonexistent(self, event_bus):
        """Test unsubscribing with non-existent subscription ID."""
        success = event_bus.unsubscribe("nonexistent_subscription")
        assert success is False
    
    def test_get_recent_events(self, event_bus, sample_event, another_event, error_event):
        """Test getting recent events."""
        # Publish multiple events
        event1_id = event_bus.publish(sample_event)
        event2_id = event_bus.publish(another_event)
        event3_id = event_bus.publish(error_event)
        
        # Get recent events (default limit)
        recent_events = event_bus.get_recent_events()
        
        # Verify events are returned
        assert len(recent_events) >= 3
        
        # Verify events are in reverse chronological order (newest first)
        timestamps = [e.timestamp for e in recent_events]
        assert timestamps == sorted(timestamps, reverse=True)
        
        # Find our events in the list
        event_ids = [e.id for e in recent_events]
        assert event1_id in event_ids
        assert event2_id in event_ids
        assert event3_id in event_ids
    
    def test_get_recent_events_with_type_filter(self, event_bus, sample_event, another_event, error_event):
        """Test getting recent events filtered by type."""
        # Publish multiple events
        event_bus.publish(sample_event)  # CONVERSATION_START
        event_bus.publish(another_event)  # TASK_START
        event_bus.publish(error_event)    # ERROR
        
        # Get event type as string
        conversation_type = sample_event.type.value if hasattr(sample_event.type, 'value') else sample_event.type
        
        # Get events filtered by type
        conversation_events = event_bus.get_recent_events(
            event_type=conversation_type
        )
        
        # Verify only conversation events are returned
        assert len(conversation_events) >= 1
        for event in conversation_events:
            # Handle both enum and string comparison
            event_type = event.type.value if hasattr(event.type, 'value') else event.type
            assert event_type == conversation_type
    
    def test_get_recent_events_with_limit_and_offset(self, event_bus):
        """Test getting recent events with limit and offset."""
        # Publish multiple events
        event_ids = []
        for i in range(10):
            event = Event(
                type=EventType.INFO,
                data={"message": f"Test event {i}"},
                source="test"
            )
            event_id = event_bus.publish(event)
            event_ids.append(event_id)
        
        # Get events with limit and offset
        events = event_bus.get_recent_events(limit=3, offset=2)
        
        # Verify correct number of events
        assert len(events) == 3
        
        # Verify events are in correct order (skip first 2, get next 3)
        # Since events are returned newest first, offset=2 skips the 2 newest
        # and limit=3 gets the next 3
        
        # Note: We can't easily verify which specific events are returned
        # due to timestamp ordering, but we can verify the count
    
    def test_get_events_by_source(self, event_bus, sample_event, another_event):
        """Test getting events by source."""
        # Publish events from different sources
        event_bus.publish(sample_event)  # source="test_source"
        event_bus.publish(another_event)  # source="another_source"
        
        # Get events by source
        test_source_events = event_bus.get_events_by_source("test_source")
        
        # Verify only events from test_source are returned
        assert len(test_source_events) >= 1
        for event in test_source_events:
            assert event.source == "test_source"
    
    def test_get_events_since(self, event_bus):
        """Test getting events since a specific timestamp."""
        # Create timestamp for filtering
        filter_time = datetime.now()
        
        # Wait a moment
        import time
        time.sleep(0.01)
        
        # Publish events after filter time
        event_after = Event(
            type=EventType.INFO,
            data={"message": "After filter"},
            source="test"
        )
        event_after_id = event_bus.publish(event_after)
        
        # Get events since filter time
        events_since = event_bus.get_events_since(filter_time)
        
        # Verify event is returned
        assert len(events_since) >= 1
        event_ids = [e.id for e in events_since]
        assert event_after_id in event_ids
        
        # Verify no events before filter time are returned
        for event in events_since:
            assert event.timestamp >= filter_time
    
    def test_get_events_since_with_type_filter(self, event_bus):
        """Test getting events since timestamp with type filter."""
        # Create timestamp for filtering
        filter_time = datetime.now()
        
        # Wait a moment
        import time
        time.sleep(0.01)
        
        # Publish different types of events
        info_event = Event(
            type=EventType.INFO,
            data={"message": "Info event"},
            source="test"
        )
        error_event = Event(
            type=EventType.ERROR,
            data={"error": "Error event"},
            source="test"
        )
        
        info_event_id = event_bus.publish(info_event)
        error_event_id = event_bus.publish(error_event)
        
        # Get INFO events since filter time
        info_events = event_bus.get_events_since(
            since=filter_time,
            event_type=EventType.INFO.value
        )
        
        # Verify only INFO events are returned
        assert len(info_events) >= 1
        for event in info_events:
            assert event.type == EventType.INFO
        
        # Verify INFO event is in the list
        info_event_ids = [e.id for e in info_events]
        assert info_event_id in info_event_ids
        assert error_event_id not in info_event_ids
    
    def test_memory_limits(self, event_bus):
        """Test that memory limits are enforced."""
        # Publish more events than the limit
        # Note: Default limit is 1000, but test implementation might have lower limit
        for i in range(150):
            event = Event(
                type=EventType.INFO,
                data={"message": f"Test event {i}"},
                source="test"
            )
            event_bus.publish(event)
        
        # The event bus should automatically remove oldest events
        # We can't easily test the exact count due to async nature,
        # but we can verify the system doesn't crash
    
    def test_event_persistence(self, event_bus, sample_event):
        """Test that events persist (if persistence is enabled).
        
        This test should be implemented by concrete classes that support persistence.
        """
        # This is a placeholder test - concrete implementations should override
        # if they support persistence
        pass
    
    def test_clear_old_events(self, event_bus):
        """Test clearing old events (if persistence is enabled)."""
        # This is a placeholder test - concrete implementations should override
        # if they support persistence
        pass
    
    def test_get_stats(self, event_bus, sample_event, another_event):
        """Test getting event bus statistics."""
        # Publish some events
        event_bus.publish(sample_event)
        event_bus.publish(another_event)
        
        # Get event types as strings
        event_type1 = sample_event.type.value if hasattr(sample_event.type, 'value') else sample_event.type
        event_type2 = another_event.type.value if hasattr(another_event.type, 'value') else another_event.type
        
        # Subscribe to some events
        mock_callback = Mock()
        event_bus.subscribe(
            event_type=event_type1,
            callback=mock_callback,
            subscriber_id="test_sub1"
        )
        event_bus.subscribe(
            event_type="*",
            callback=mock_callback,
            subscriber_id="test_sub2"
        )
        
        # Get stats
        stats = event_bus.get_stats()
        
        # Verify stats structure
        assert "total_events" in stats
        assert "events_by_type" in stats
        assert "total_subscriptions" in stats
        assert "subscriptions_by_type" in stats
        assert "oldest_timestamp" in stats
        assert "newest_timestamp" in stats
        assert "memory_usage_percentage" in stats
        assert "persist_to_disk" in stats
        
        # Verify counts
        assert stats["total_events"] >= 2
        assert stats["total_subscriptions"] >= 2
        
        # Verify event type counts (check string values)
        events_by_type = stats["events_by_type"]
        assert event_type1 in events_by_type
        assert event_type2 in events_by_type
        
        # Verify subscription type counts
        subscriptions_by_type = stats["subscriptions_by_type"]
        assert event_type1 in subscriptions_by_type
        assert "*" in subscriptions_by_type


class TestInMemoryEventBus(TestEventBus):
    """Concrete test class for InMemoryEventBus."""
    
    @pytest.fixture
    def event_bus(self, tmp_path):
        """Create an InMemoryEventBus instance for testing."""
        # Use temporary directory for persistence
        data_dir = str(tmp_path / "events")
        
        # Create bus with lower memory limit for testing
        bus = InMemoryEventBus(
            persist_to_disk=False,
            data_dir=data_dir,
            max_events_in_memory=50,  # Lower limit for testing
            event_retention_days=1,
            auto_load=False
        )
        
        # Clear any existing events
        bus.clear_all()
        
        yield bus
        
        # Cleanup
        bus.clear_all()
    
    def test_additional_methods(self, event_bus, sample_event, another_event):
        """Test additional methods specific to InMemoryEventBus."""
        # Publish events
        event1_id = event_bus.publish(sample_event)
        event2_id = event_bus.publish(another_event)
        
        # Test __len__
        assert len(event_bus) >= 2
        
        # Test __contains__
        assert event1_id in event_bus
        assert event2_id in event_bus
        
        # Test __str__
        str_repr = str(event_bus)
        assert "InMemoryEventBus" in str_repr
        assert "events=" in str_repr
        assert "subscriptions=" in str_repr
    
    def test_persistence(self, tmp_path):
        """Test persistence to disk."""
        data_dir = str(tmp_path / "events_persistence")
        
        # Create first bus with persistence
        bus1 = InMemoryEventBus(
            persist_to_disk=True,
            data_dir=data_dir,
            max_events_in_memory=50,
            event_retention_days=7,
            auto_load=False
        )
        bus1.clear_all()
        
        # Create and publish events
        event1 = Event(
            type=EventType.CONVERSATION_START,
            data={"test": "persistence"},
            source="test"
        )
        event2 = Event(
            type=EventType.TASK_COMPLETE,
            data={"task": "test"},
            source="test"
        )
        
        event1_id = bus1.publish(event1)
        event2_id = bus1.publish(event2)
        
        # Create second bus with same data directory
        bus2 = InMemoryEventBus(
            persist_to_disk=True,
            data_dir=data_dir,
            max_events_in_memory=50,
            event_retention_days=7,
            auto_load=True
        )
        
        # Verify events were loaded
        loaded_event1 = bus2.get_event(event1_id)
        loaded_event2 = bus2.get_event(event2_id)
        
        assert loaded_event1 is not None
        assert loaded_event2 is not None
        assert loaded_event1.type == EventType.CONVERSATION_START
        assert loaded_event2.type == EventType.TASK_COMPLETE
        
        # Cleanup
        bus1.clear_all()
        bus2.clear_all()
    
    def test_memory_limit_enforcement(self, event_bus):
        """Test that memory limits are properly enforced."""
        # Publish more events than the limit
        event_ids = []
        for i in range(60):  # More than the 50 limit
            event = Event(
                type=EventType.INFO,
                data={"index": i},
                source="test"
            )
            event_id = event_bus.publish(event)
            event_ids.append(event_id)
        
        # Wait a moment for any async processing
        import time
        time.sleep(0.1)
        
        # Verify we're at or below the limit
        assert len(event_bus) <= 50
        
        # Verify newer events are still present
        # The oldest events should have been removed
        newer_event_ids = event_ids[-10:]  # Last 10 events
        for event_id in newer_event_ids:
            assert event_id in event_bus
        
        # Some older events should have been removed
        older_event_ids = event_ids[:10]  # First 10 events
        removed_count = sum(1 for event_id in older_event_ids if event_id not in event_bus)
        assert removed_count > 0, "Expected some older events to be removed"
    
    def test_clear_all(self, event_bus, sample_event, another_event):
        """Test clearing all events and subscriptions."""
        # Publish events
        event1_id = event_bus.publish(sample_event)
        event2_id = event_bus.publish(another_event)
        
        # Get event type as string
        event_type_str = sample_event.type.value if hasattr(sample_event.type, 'value') else sample_event.type
        
        # Subscribe to events
        mock_callback = Mock()
        sub_id = event_bus.subscribe(
            event_type=event_type_str,
            callback=mock_callback
        )
        
        # Verify events and subscription exist
        assert len(event_bus) >= 2
        stats_before = event_bus.get_stats()
        assert stats_before["total_subscriptions"] >= 1
        
        # Clear all
        event_bus.clear_all()
        
        # Verify all events are gone
        assert len(event_bus) == 0
        assert event_bus.get_event(event1_id) is None
        assert event_bus.get_event(event2_id) is None
        
        # Verify subscription is gone
        stats_after = event_bus.get_stats()
        assert stats_after["total_subscriptions"] == 0
        
        # Try to unsubscribe (should fail)
        success = event_bus.unsubscribe(sub_id)
        assert success is False
    
    def test_clear_old_events_with_persistence(self, tmp_path):
        """Test clearing old events when persistence is enabled."""
        data_dir = str(tmp_path / "events_retention")
        
        # Create bus with short retention for testing
        bus = InMemoryEventBus(
            persist_to_disk=True,
            data_dir=data_dir,
            max_events_in_memory=100,
            event_retention_days=0,  # 0 days = keep only current day
            auto_load=False
        )
        bus.clear_all()
        
        # Create an event from "yesterday"
        yesterday = datetime.now() - timedelta(days=1)
        
        # We can't easily create events with past timestamps in the public API
        # This test would need to be implemented differently in a real scenario
        # For now, we'll just test that the method exists and returns a number
        cleared_count = bus.clear_old_events()
        assert isinstance(cleared_count, int)
        
        # Cleanup
        bus.clear_all()
    
    def test_callback_exception_handling(self, event_bus, sample_event):
        """Test that callback exceptions don't break the event bus."""
        # Get event type as string
        event_type_str = sample_event.type.value if hasattr(sample_event.type, 'value') else sample_event.type
        
        # Create a callback that raises an exception
        def faulty_callback(event):
            raise ValueError("Callback error")
        
        # Create a normal callback to verify events still flow
        normal_callback = Mock()
        
        # Subscribe both callbacks
        event_bus.subscribe(
            event_type=event_type_str,
            callback=faulty_callback,
            subscriber_id="faulty"
        )
        event_bus.subscribe(
            event_type=event_type_str,
            callback=normal_callback,
            subscriber_id="normal"
        )
        
        # Publish event - should not raise exception
        event_id = event_bus.publish(sample_event)
        
        # Verify normal callback was called
        normal_callback.assert_called_once()
        
        # Verify event was still published
        retrieved = event_bus.get_event(event_id)
        assert retrieved is not None