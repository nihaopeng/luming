"""
Tests for MemoryManager class.
"""

import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import List
from uuid import uuid4

import pytest

from core.base_types import Memory, MemoryType
from core.memory.memory_manager import MemoryManager
from core.memory.short_term_memory import ShortTermMemory
from core.memory.long_term_memory import LongTermMemory


class TestMemoryManager:
    """Test suite for MemoryManager class."""
    
    @pytest.fixture
    def temp_chroma_dir(self):
        """Create a temporary directory for ChromaDB storage."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)
    
    @pytest.fixture
    def short_term_memory(self):
        """Create a ShortTermMemory instance for testing."""
        return ShortTermMemory(capacity=50)
    
    @pytest.fixture
    def long_term_memory(self, temp_chroma_dir):
        """Create a LongTermMemory instance for testing."""
        return LongTermMemory(
            persist_directory=str(temp_chroma_dir),
            collection_name="test_memories",
            create_collection=True,
        )
    
    @pytest.fixture
    def memory_manager(self, short_term_memory, long_term_memory):
        """Create a MemoryManager instance for testing."""
        return MemoryManager(
            short_term_memory=short_term_memory,
            long_term_memory=long_term_memory,
            importance_threshold=0.7,
            cache_recent_long_term=True,
            cache_size=20,
            auto_consolidate=False,  # Disable auto for testing
        )
    
    @pytest.fixture
    def memory_manager_default(self):
        """Create a MemoryManager with default instances."""
        return MemoryManager(
            importance_threshold=0.7,
            auto_consolidate=False,
        )
    
    @pytest.fixture
    def sample_memories(self) -> List[Memory]:
        """Create sample memories with varying importance."""
        return [
            # High importance (>= 0.7) - should go to long-term
            Memory(
                id=uuid4(),
                content="Important fact: User's birthday is January 15",
                type=MemoryType.FACT,
                importance=0.9,
                tags=["birthday", "important"],
                timestamp=datetime.now(),
            ),
            # Medium importance (0.5-0.7) - should stay in short-term
            Memory(
                id=uuid4(),
                content="User mentioned they like coffee",
                type=MemoryType.PREFERENCE,
                importance=0.6,
                tags=["coffee", "preference"],
                timestamp=datetime.now(),
            ),
            # Low importance (< 0.5) - should stay in short-term
            Memory(
                id=uuid4(),
                content="Casual conversation about weather",
                type=MemoryType.CONVERSATION,
                importance=0.3,
                tags=["weather", "casual"],
                timestamp=datetime.now(),
            ),
            # Another high importance memory
            Memory(
                id=uuid4(),
                content="User's emergency contact is John Doe",
                type=MemoryType.FACT,
                importance=0.8,
                tags=["emergency", "contact"],
                timestamp=datetime.now(),
            ),
        ]
    
    def test_initialization(self, memory_manager: MemoryManager):
        """Test that MemoryManager initializes correctly."""
        assert memory_manager is not None
        assert memory_manager.importance_threshold == 0.7
        assert memory_manager.cache_recent_long_term is True
        assert memory_manager.cache_size == 20
        assert memory_manager.auto_consolidate is False
    
    def test_initialization_default(self, memory_manager_default: MemoryManager):
        """Test that MemoryManager initializes with default instances."""
        assert memory_manager_default is not None
        assert memory_manager_default.short_term_memory is not None
        assert memory_manager_default.long_term_memory is not None
        assert isinstance(memory_manager_default.short_term_memory, ShortTermMemory)
        assert isinstance(memory_manager_default.long_term_memory, LongTermMemory)
    
    def test_store_high_importance(self, memory_manager: MemoryManager, sample_memories: List[Memory]):
        """Test storing high importance memories (should go to both stores)."""
        high_importance_memory = sample_memories[0]  # importance 0.9
        
        # Store memory
        memory_id = memory_manager.store(high_importance_memory)
        assert memory_id == high_importance_memory.id
        
        # Should be in short-term memory
        stm_result = memory_manager.short_term_memory.retrieve(memory_id)
        assert stm_result is not None
        assert stm_result.content == high_importance_memory.content
        
        # Should be in long-term memory
        ltm_result = memory_manager.long_term_memory.retrieve(memory_id)
        assert ltm_result is not None
        assert ltm_result.content == high_importance_memory.content
    
    def test_store_low_importance(self, memory_manager: MemoryManager, sample_memories: List[Memory]):
        """Test storing low importance memories (should stay in short-term only)."""
        low_importance_memory = sample_memories[2]  # importance 0.3
        
        # Store memory
        memory_id = memory_manager.store(low_importance_memory)
        assert memory_id == low_importance_memory.id
        
        # Should be in short-term memory
        stm_result = memory_manager.short_term_memory.retrieve(memory_id)
        assert stm_result is not None
        assert stm_result.content == low_importance_memory.content
        
        # Should NOT be in long-term memory
        ltm_result = memory_manager.long_term_memory.retrieve(memory_id)
        assert ltm_result is None
    
    def test_retrieve_from_short_term(self, memory_manager: MemoryManager, sample_memories: List[Memory]):
        """Test retrieving a memory from short-term storage."""
        memory = sample_memories[1]  # importance 0.6 (short-term only)
        memory_id = memory_manager.store(memory)
        
        # Retrieve
        retrieved = memory_manager.retrieve(memory_id)
        assert retrieved is not None
        assert retrieved.id == memory_id
        assert retrieved.content == memory.content
        
        # Should be cached in long-term cache if enabled
        if memory_manager.cache_recent_long_term:
            assert memory_id in memory_manager.long_term_cache
    
    def test_retrieve_from_long_term(self, memory_manager: MemoryManager, sample_memories: List[Memory]):
        """Test retrieving a memory from long-term storage."""
        memory = sample_memories[0]  # importance 0.9 (both stores)
        memory_id = memory_manager.store(memory)
        
        # Remove from short-term to force retrieval from long-term
        memory_manager.short_term_memory.delete(memory_id)
        
        # Retrieve (should get from long-term)
        retrieved = memory_manager.retrieve(memory_id)
        assert retrieved is not None
        assert retrieved.id == memory_id
        assert retrieved.content == memory.content
        
        # Should be cached in short-term if cache_recent_long_term is True
        if memory_manager.cache_recent_long_term:
            stm_result = memory_manager.short_term_memory.retrieve(memory_id)
            assert stm_result is not None
    
    def test_retrieve_nonexistent(self, memory_manager: MemoryManager):
        """Test retrieving a non-existent memory."""
        non_existent_id = uuid4()
        result = memory_manager.retrieve(non_existent_id)
        assert result is None
    
    def test_search_across_stores(self, memory_manager: MemoryManager, sample_memories: List[Memory]):
        """Test searching across both memory stores."""
        # Store all memories
        for memory in sample_memories:
            memory_manager.store(memory)
        
        # Search for "coffee" - should find the medium importance memory
        results = memory_manager.search(
            query="coffee",
            limit=10,
        )
        
        assert len(results) == 1
        assert "coffee" in results[0].content.lower()
        
        # Search for "birthday" - should find the high importance memory
        results = memory_manager.search(
            query="birthday",
            limit=10,
        )
        
        assert len(results) == 1
        assert "birthday" in results[0].content.lower()
    
    def test_search_with_filters(self, memory_manager: MemoryManager, sample_memories: List[Memory]):
        """Test search with type and importance filters."""
        # Store all memories
        for memory in sample_memories:
            memory_manager.store(memory)
        
        # Search for facts only
        results = memory_manager.search(
            query="user",
            memory_type="fact",
            limit=10,
        )
        
        assert len(results) == 2  # Two facts in sample data
        assert all(memory.type == MemoryType.FACT for memory in results)
        
        # Search with minimum importance
        results = memory_manager.search(
            query="",
            min_importance=0.7,
            limit=10,
        )
        
        assert len(results) == 2  # Two high importance memories
        assert all(memory.importance >= 0.7 for memory in results)
    
    def test_update_memory(self, memory_manager: MemoryManager, sample_memories: List[Memory]):
        """Test updating a memory."""
        memory = sample_memories[0]  # importance 0.9 (both stores)
        memory_id = memory_manager.store(memory)
        
        # Update the memory
        updated_memory = Memory(
            id=memory_id,
            content="Updated: User's birthday is January 15, 1990",
            type=MemoryType.FACT,
            importance=0.95,
            tags=["birthday", "important", "updated"],
            timestamp=datetime.now(),
        )
        
        success = memory_manager.update(memory_id, updated_memory)
        assert success is True
        
        # Verify update in both stores
        retrieved = memory_manager.retrieve(memory_id)
        assert retrieved is not None
        assert retrieved.content == updated_memory.content
        assert retrieved.importance == 0.95
        assert "updated" in retrieved.tags
    
    def test_update_to_high_importance(self, memory_manager: MemoryManager, sample_memories: List[Memory]):
        """Test updating a memory to become high importance (should move to long-term)."""
        memory = sample_memories[1]  # importance 0.6 (short-term only initially)
        memory_id = memory_manager.store(memory)
        
        # Verify not in long-term initially
        ltm_result = memory_manager.long_term_memory.retrieve(memory_id)
        assert ltm_result is None
        
        # Update to high importance
        updated_memory = Memory(
            id=memory_id,
            content="Important: User is allergic to peanuts",
            type=MemoryType.FACT,
            importance=0.9,  # Now high importance
            tags=["allergy", "important", "health"],
            timestamp=datetime.now(),
        )
        
        success = memory_manager.update(memory_id, updated_memory)
        assert success is True
        
        # Should now be in long-term
        ltm_result = memory_manager.long_term_memory.retrieve(memory_id)
        assert ltm_result is not None
        assert ltm_result.importance == 0.9
    
    def test_delete_memory(self, memory_manager: MemoryManager, sample_memories: List[Memory]):
        """Test deleting a memory from both stores."""
        memory = sample_memories[0]  # importance 0.9 (both stores)
        memory_id = memory_manager.store(memory)
        
        # Verify exists in both stores
        assert memory_manager.short_term_memory.retrieve(memory_id) is not None
        assert memory_manager.long_term_memory.retrieve(memory_id) is not None
        
        # Delete
        success = memory_manager.delete(memory_id)
        assert success is True
        
        # Verify deleted from both stores
        assert memory_manager.short_term_memory.retrieve(memory_id) is None
        assert memory_manager.long_term_memory.retrieve(memory_id) is None
        
        # Should be removed from cache
        assert memory_id not in memory_manager.long_term_cache
    
    def test_list_all_memories(self, memory_manager: MemoryManager, sample_memories: List[Memory]):
        """Test listing all memories from both stores."""
        # Store all memories
        for memory in sample_memories:
            memory_manager.store(memory)
        
        # List all
        all_memories = memory_manager.list_all(limit=10)
        assert len(all_memories) == len(sample_memories)
        
        # List with pagination
        page1 = memory_manager.list_all(limit=2, offset=0)
        page2 = memory_manager.list_all(limit=2, offset=2)
        
        assert len(page1) == 2
        assert len(page2) == 2
        
        # All memories should be unique
        all_ids = [mem.id for mem in page1 + page2]
        assert len(set(all_ids)) == len(all_ids)
    
    def test_consolidation(self, memory_manager: MemoryManager, sample_memories: List[Memory]):
        """Test memory consolidation."""
        # Store memories (some low importance that shouldn't be in long-term)
        for memory in sample_memories:
            memory_manager.store(memory)
        
        # Manually run consolidation
        consolidated_count = memory_manager.consolidate()
        
        # Should consolidate memories with importance >= threshold
        expected_consolidated = sum(1 for m in sample_memories if m.importance >= 0.7)
        assert consolidated_count == expected_consolidated
        
        # Verify all high importance memories are in long-term
        for memory in sample_memories:
            if memory.importance >= 0.7:
                ltm_result = memory_manager.long_term_memory.retrieve(memory.id)
                assert ltm_result is not None
    
    def test_search_by_tags(self, memory_manager: MemoryManager, sample_memories: List[Memory]):
        """Test searching memories by tags."""
        # Store all memories
        for memory in sample_memories:
            memory_manager.store(memory)
        
        # Search by single tag
        results = memory_manager.search_by_tags(
            tags=["coffee"],
            limit=10,
        )
        
        assert len(results) == 1
        assert "coffee" in results[0].content.lower()
        
        # Search by multiple tags
        results = memory_manager.search_by_tags(
            tags=["important", "birthday"],
            limit=10,
        )
        
        assert len(results) == 1
        assert "birthday" in results[0].content.lower()
    
    def test_get_recent_memories(self, memory_manager: MemoryManager, sample_memories: List[Memory]):
        """Test getting recent memories."""
        # Store memories with delays
        for i, memory in enumerate(sample_memories):
            # Add small delay to ensure different timestamps
            memory.timestamp = datetime.now() + timedelta(seconds=i)
            memory_manager.store(memory)
        
        # Get recent memories
        recent = memory_manager.get_recent(limit=2)
        assert len(recent) == 2
        
        # Most recent should be the last one stored
        assert recent[0].id == sample_memories[-1].id
    
    def test_get_important_memories(self, memory_manager: MemoryManager, sample_memories: List[Memory]):
        """Test getting important memories."""
        # Store all memories
        for memory in sample_memories:
            memory_manager.store(memory)
        
        # Get important memories
        important = memory_manager.get_important(limit=2)
        assert len(important) == 2
        
        # Should be sorted by importance (descending)
        assert important[0].importance >= important[1].importance
        
        # All should have importance >= some threshold
        assert all(memory.importance >= 0.7 for memory in important)
    
    def test_get_stats(self, memory_manager: MemoryManager, sample_memories: List[Memory]):
        """Test getting memory statistics."""
        # Store some memories
        for memory in sample_memories[:2]:  # Store first two
            memory_manager.store(memory)
        
        stats = memory_manager.get_stats()
        
        assert "short_term" in stats
        assert "long_term" in stats
        assert "total_memories" in stats
        assert "cache_size" in stats
        assert "importance_threshold" in stats
        
        # Verify counts
        short_term_count = stats["short_term"]["total_memories"]
        long_term_count = stats["long_term"]["total_memories"]
        total_count = stats["total_memories"]
        
        assert total_count == short_term_count + long_term_count
        
        # First memory is high importance (0.9) - should be in both
        # Second memory is medium importance (0.6) - should be in short-term only
        assert short_term_count == 2
        assert long_term_count == 1
    
    def test_cleanup(self, memory_manager: MemoryManager, sample_memories: List[Memory]):
        """Test cleanup of memory stores."""
        # Store some memories
        for memory in sample_memories[:2]:
            memory_manager.store(memory)
        
        # Add to cache
        memory_id = sample_memories[0].id
        memory_manager.long_term_cache[memory_id] = datetime.now() - timedelta(hours=25)  # Old
        
        # Run cleanup
        memory_manager.cleanup()
        
        # Old cache entry should be removed
        assert memory_id not in memory_manager.long_term_cache
    
    def test_close(self, memory_manager: MemoryManager, sample_memories: List[Memory]):
        """Test closing the memory manager."""
        # Store a memory
        memory_manager.store(sample_memories[0])
        
        # Close
        memory_manager.close()
        
        # Verify stores are closed/cleaned up
        # (This is mostly to ensure no exceptions are raised)
        assert memory_manager.long_term_cache == {}
    
    def test_auto_consolidation(self, temp_chroma_dir):
        """Test auto-consolidation feature."""
        # Create memory manager with auto-consolidate enabled
        manager = MemoryManager(
            short_term_memory=ShortTermMemory(capacity=50),
            long_term_memory=LongTermMemory(
                persist_directory=str(temp_chroma_dir),
                collection_name="test_auto_consolidate",
                create_collection=True,
            ),
            importance_threshold=0.7,
            auto_consolidate=True,
            consolidation_interval_hours=0,  # Immediate consolidation for test
        )
        
        # Store a high importance memory
        memory = Memory(
            id=uuid4(),
            content="Test for auto-consolidation",
            type=MemoryType.FACT,
            importance=0.8,
            tags=["test"],
            timestamp=datetime.now(),
        )
        
        manager.store(memory)
        
        # Should be consolidated to long-term
        ltm_result = manager.long_term_memory.retrieve(memory.id)
        assert ltm_result is not None
        
        manager.close()
    
    def test_cache_management(self, memory_manager: MemoryManager, sample_memories: List[Memory]):
        """Test cache management for long-term memories."""
        # Store a high importance memory
        memory = sample_memories[0]  # importance 0.9
        memory_id = memory_manager.store(memory)
        
        # Remove from short-term
        memory_manager.short_term_memory.delete(memory_id)
        
        # Retrieve from long-term (should cache in short-term)
        retrieved = memory_manager.retrieve(memory_id)
        assert retrieved is not None
        
        # Should be in cache
        assert memory_id in memory_manager.long_term_cache
        
        # Should be back in short-term (cached)
        stm_result = memory_manager.short_term_memory.retrieve(memory_id)
        assert stm_result is not None
    
    def test_cache_size_limit(self, memory_manager: MemoryManager):
        """Test cache size limit enforcement."""
        # Store more memories than cache size
        cache_size = memory_manager.cache_size
        memories = []
        
        for i in range(cache_size + 5):
            memory = Memory(
                id=uuid4(),
                content=f"Test memory {i}",
                type=MemoryType.FACT,
                importance=0.9,
                tags=[f"test{i}"],
                timestamp=datetime.now(),
            )
            memories.append(memory)
            memory_manager.store(memory)
        
        # Access all memories to populate cache
        for memory in memories:
            memory_manager.retrieve(memory.id)
        
        # Cache should not exceed size limit
        assert len(memory_manager.long_term_cache) <= cache_size