"""
Tests for LongTermMemory class using ChromaDB.
"""

import json
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List
from uuid import UUID, uuid4

import pytest
from chromadb.errors import ChromaError

from core.base_types import Memory, MemoryType
from core.memory.long_term_memory import LongTermMemory


class TestLongTermMemory:
    """Test suite for LongTermMemory class."""
    
    @pytest.fixture
    def temp_chroma_dir(self):
        """Create a temporary directory for ChromaDB storage."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)
    
    @pytest.fixture
    def long_term_memory(self, temp_chroma_dir):
        """Create a LongTermMemory instance for testing."""
        return LongTermMemory(
            persist_directory=str(temp_chroma_dir),
            collection_name="test_memories",
            embedding_model="all-MiniLM-L6-v2",
            create_collection=True,
        )
    
    @pytest.fixture
    def sample_memory(self) -> Memory:
        """Create a sample memory for testing."""
        return Memory(
            id=uuid4(),
            content="User prefers dark mode for the UI and wants compact layout",
            type=MemoryType.PREFERENCE,
            importance=0.8,
            tags=["ui", "theme", "dark-mode", "layout"],
            timestamp=datetime.now(),
            source="conversation",
            context={"platform": "desktop", "user_id": "test_user"},
        )
    
    @pytest.fixture
    def multiple_memories(self) -> List[Memory]:
        """Create multiple sample memories for testing."""
        return [
            Memory(
                id=uuid4(),
                content="User's name is Alice and she works as a software engineer",
                type=MemoryType.FACT,
                importance=0.9,
                tags=["user-info", "name", "profession"],
                timestamp=datetime.now(),
            ),
            Memory(
                id=uuid4(),
                content="User mentioned they enjoy hiking on weekends",
                type=MemoryType.PREFERENCE,
                importance=0.7,
                tags=["hobbies", "outdoor", "weekend"],
                timestamp=datetime.now(),
            ),
            Memory(
                id=uuid4(),
                content="User asked about weather forecast for tomorrow",
                type=MemoryType.CONVERSATION,
                importance=0.5,
                tags=["weather", "forecast", "conversation"],
                timestamp=datetime.now(),
            ),
            Memory(
                id=uuid4(),
                content="User prefers coffee over tea in the morning",
                type=MemoryType.PREFERENCE,
                importance=0.6,
                tags=["food", "beverage", "morning"],
                timestamp=datetime.now(),
            ),
        ]
    
    def test_initialization(self, long_term_memory: LongTermMemory):
        """Test that LongTermMemory initializes correctly."""
        assert long_term_memory is not None
        assert long_term_memory.collection_name == "test_memories"
    
    def test_store_and_retrieve(self, long_term_memory: LongTermMemory, sample_memory: Memory):
        """Test storing and retrieving a memory."""
        # Store memory
        memory_id = long_term_memory.store(sample_memory)
        assert memory_id == sample_memory.id
        
        # Retrieve memory
        retrieved = long_term_memory.retrieve(memory_id)
        assert retrieved is not None
        assert retrieved.id == sample_memory.id
        assert retrieved.content == sample_memory.content
        assert retrieved.type == sample_memory.type
        assert retrieved.importance == sample_memory.importance
        assert retrieved.tags == sample_memory.tags
    
    def test_upsert_update(self, long_term_memory: LongTermMemory, sample_memory: Memory):
        """Test upsert operation for insert and update."""
        # First insert
        memory_id = long_term_memory.upsert(sample_memory)
        assert memory_id == sample_memory.id
        
        # Update with upsert
        updated_memory = Memory(
            id=sample_memory.id,  # Same ID
            content="Updated: User prefers dark mode with larger text",
            type=MemoryType.PREFERENCE,
            importance=0.9,  # Increased importance
            tags=["ui", "theme", "dark-mode", "accessibility"],
            timestamp=datetime.now(),
        )
        
        updated_id = long_term_memory.upsert(updated_memory)
        assert updated_id == sample_memory.id
        
        # Verify update
        retrieved = long_term_memory.retrieve(memory_id)
        assert retrieved is not None
        assert retrieved.content == updated_memory.content
        assert retrieved.importance == updated_memory.importance
        assert retrieved.tags == updated_memory.tags
    
    def test_update_method(self, long_term_memory: LongTermMemory, sample_memory: Memory):
        """Test update method."""
        # First store
        memory_id = long_term_memory.store(sample_memory)
        
        # Update
        updated_memory = Memory(
            id=sample_memory.id,
            content="Updated content",
            type=MemoryType.PREFERENCE,
            importance=0.95,
            tags=["updated"],
            timestamp=datetime.now(),
        )
        
        success = long_term_memory.update(memory_id, updated_memory)
        assert success is True
        
        # Verify
        retrieved = long_term_memory.retrieve(memory_id)
        assert retrieved.content == "Updated content"
        assert retrieved.importance == 0.95
    
    def test_delete(self, long_term_memory: LongTermMemory, sample_memory: Memory):
        """Test deleting a memory."""
        # Store first
        memory_id = long_term_memory.store(sample_memory)
        
        # Verify it exists
        retrieved = long_term_memory.retrieve(memory_id)
        assert retrieved is not None
        
        # Delete
        success = long_term_memory.delete(memory_id)
        assert success is True
        
        # Verify it's gone
        retrieved = long_term_memory.retrieve(memory_id)
        assert retrieved is None
    
    def test_search_semantic(self, long_term_memory: LongTermMemory, multiple_memories: List[Memory]):
        """Test semantic search."""
        # Store multiple memories
        for memory in multiple_memories:
            long_term_memory.store(memory)
        
        # Search for related content
        results = long_term_memory.search(
            query="software engineering career",
            limit=2,
        )
        
        assert len(results) > 0
        # Should find the fact about Alice being a software engineer
        assert any("software engineer" in memory.content for memory in results)
    
    def test_search_with_type_filter(self, long_term_memory: LongTermMemory, multiple_memories: List[Memory]):
        """Test search with type filter."""
        # Store multiple memories
        for memory in multiple_memories:
            long_term_memory.store(memory)
        
        # Search only for preferences
        results = long_term_memory.search(
            query="user likes",
            memory_type="preference",
            limit=10,
        )
        
        assert len(results) > 0
        # All results should be preferences
        assert all(memory.type == MemoryType.PREFERENCE for memory in results)
    
    def test_search_with_importance_filter(self, long_term_memory: LongTermMemory, multiple_memories: List[Memory]):
        """Test search with importance filter."""
        # Store multiple memories
        for memory in multiple_memories:
            long_term_memory.store(memory)
        
        # Search for important memories (importance >= 0.8)
        results = long_term_memory.search(
            query="user information",
            min_importance=0.8,
            limit=10,
        )
        
        # Should find the fact about Alice (importance 0.9)
        assert len(results) == 1
        assert results[0].importance >= 0.8
        assert "software engineer" in results[0].content
    
    def test_list_all(self, long_term_memory: LongTermMemory, multiple_memories: List[Memory]):
        """Test listing all memories."""
        # Store multiple memories
        for memory in multiple_memories:
            long_term_memory.store(memory)
        
        # List all
        all_memories = long_term_memory.list_all(limit=10)
        assert len(all_memories) == len(multiple_memories)
        
        # List with type filter
        preferences = long_term_memory.list_all(
            memory_type="preference",
            limit=10,
        )
        assert len(preferences) == 2  # Should have 2 preferences
    
    def test_search_by_tags(self, long_term_memory: LongTermMemory, multiple_memories: List[Memory]):
        """Test searching memories by tags."""
        # Store multiple memories
        for memory in multiple_memories:
            long_term_memory.store(memory)
        
        # Search by tags
        results = long_term_memory.search_by_tags(
            tags=["hobbies", "outdoor"],
            limit=10,
        )
        
        assert len(results) == 1
        assert "hiking" in results[0].content
        
        # Search by multiple tags
        results = long_term_memory.search_by_tags(
            tags=["ui", "theme"],
            limit=10,
        )
        # No memories with these tags in our test data
        assert len(results) == 0
    
    def test_get_stats(self, long_term_memory: LongTermMemory, multiple_memories: List[Memory]):
        """Test getting memory statistics."""
        # Store multiple memories
        for memory in multiple_memories:
            long_term_memory.store(memory)
        
        stats = long_term_memory.get_stats()
        
        assert stats["total_memories"] == len(multiple_memories)
        assert "memory_types" in stats
        assert "preference" in stats["memory_types"]
        assert stats["memory_types"]["preference"] == 2  # 2 preferences
        assert stats["memory_types"]["fact"] == 1  # 1 fact
        assert stats["memory_types"]["conversation"] == 1  # 1 conversation
    
    def test_reset(self, long_term_memory: LongTermMemory, sample_memory: Memory):
        """Test resetting the collection."""
        # Store a memory
        long_term_memory.store(sample_memory)
        
        # Verify it exists
        stats_before = long_term_memory.get_stats()
        assert stats_before["total_memories"] == 1
        
        # Reset
        success = long_term_memory.reset()
        assert success is True
        
        # Verify collection is empty
        stats_after = long_term_memory.get_stats()
        assert stats_after["total_memories"] == 0
    
    def test_close(self, long_term_memory: LongTermMemory, sample_memory: Memory):
        """Test closing the memory connection."""
        # Store a memory
        long_term_memory.store(sample_memory)
        
        # Close connection
        long_term_memory.close()
        
        # Should be able to re-initialize and retrieve
        # (This tests that close doesn't destroy data)
        # Note: In practice, we'd need to create a new instance to test persistence
    
    def test_memory_to_metadata_conversion(self, long_term_memory: LongTermMemory, sample_memory: Memory):
        """Test conversion between Memory and ChromaDB metadata."""
        # Convert to metadata
        metadata = long_term_memory._memory_to_metadata(sample_memory)
        
        assert metadata["type"] == sample_memory.type.value
        assert metadata["importance"] == sample_memory.importance
        assert metadata["timestamp"] == sample_memory.timestamp.isoformat()
        
        # Tags should be JSON string
        tags_json = metadata["tags"]
        tags = json.loads(tags_json)
        assert tags == sample_memory.tags
        
        # Context should be JSON string
        context_json = metadata.get("context", "{}")
        context = json.loads(context_json)
        assert context == sample_memory.context
    
    def test_metadata_to_memory_conversion(self, long_term_memory: LongTermMemory, sample_memory: Memory):
        """Test conversion from ChromaDB metadata back to Memory."""
        # Convert to metadata
        metadata = long_term_memory._memory_to_metadata(sample_memory)
        
        # Convert back to Memory
        reconstructed = long_term_memory._metadata_to_memory(
            document=sample_memory.content,
            metadata=metadata,
            memory_id=sample_memory.id,
        )
        
        assert reconstructed.id == sample_memory.id
        assert reconstructed.content == sample_memory.content
        assert reconstructed.type == sample_memory.type
        assert reconstructed.importance == sample_memory.importance
        assert reconstructed.tags == sample_memory.tags
        # Note: timestamp might have microsecond differences
    
    def test_empty_search(self, long_term_memory: LongTermMemory):
        """Test search when no memories exist."""
        results = long_term_memory.search(query="anything", limit=10)
        assert len(results) == 0
    
    def test_retrieve_nonexistent(self, long_term_memory: LongTermMemory):
        """Test retrieving a non-existent memory."""
        non_existent_id = uuid4()
        result = long_term_memory.retrieve(non_existent_id)
        assert result is None
    
    def test_delete_nonexistent(self, long_term_memory: LongTermMemory):
        """Test deleting a non-existent memory."""
        non_existent_id = uuid4()
        success = long_term_memory.delete(non_existent_id)
        assert success is False
    
    def test_update_nonexistent(self, long_term_memory: LongTermMemory, sample_memory: Memory):
        """Test updating a non-existent memory."""
        non_existent_id = uuid4()
        success = long_term_memory.update(non_existent_id, sample_memory)
        assert success is False
    
    def test_pagination(self, long_term_memory: LongTermMemory, multiple_memories: List[Memory]):
        """Test pagination in list_all."""
        # Store multiple memories
        for memory in multiple_memories:
            long_term_memory.store(memory)
        
        # Get first page
        page1 = long_term_memory.list_all(limit=2, offset=0)
        assert len(page1) == 2
        
        # Get second page
        page2 = long_term_memory.list_all(limit=2, offset=2)
        assert len(page2) == 2
        
        # Get third page (partial)
        page3 = long_term_memory.list_all(limit=2, offset=4)
        assert len(page3) == 0  # No more memories
        
        # All memories should be unique across pages
        all_ids = [mem.id for mem in page1 + page2 + page3]
        assert len(set(all_ids)) == len(all_ids)  # No duplicates