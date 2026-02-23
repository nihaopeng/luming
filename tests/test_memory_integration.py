"""
Integration tests for Memory subsystem.
"""

import tempfile
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from core.base_types import Memory, MemoryType
from core.memory.memory_manager import MemoryManager
from core.memory.short_term_memory import ShortTermMemory


class TestMemoryIntegration:
    """Integration tests for Memory subsystem."""
    
    def test_memory_subsystem_integration(self):
        """Test end-to-end memory subsystem integration."""
        # Create a temporary directory for testing
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            
            print("Testing Memory Subsystem Integration...")
            
            # Create memory manager with test configuration
            manager = MemoryManager(
                short_term_memory=ShortTermMemory(capacity=50),
                importance_threshold=0.7,
                cache_recent_long_term=False,  # Disable for simpler test
                auto_consolidate=False,
            )
            
            # Create test memories
            memories = [
                # High importance - should go to long-term
                Memory(
                    id=uuid4(),
                    content="User's name is Alice and she is a software engineer",
                    type=MemoryType.FACT,
                    importance=0.9,
                    tags=["user-info", "name", "profession"],
                    timestamp=datetime.now(),
                ),
                # Medium importance - should stay in short-term
                Memory(
                    id=uuid4(),
                    content="User mentioned they like coffee in the morning",
                    type=MemoryType.PREFERENCE,
                    importance=0.6,
                    tags=["food", "beverage", "morning"],
                    timestamp=datetime.now(),
                ),
                # Low importance - should stay in short-term
                Memory(
                    id=uuid4(),
                    content="Casual conversation about weekend plans",
                    type=MemoryType.CONVERSATION,
                    importance=0.3,
                    tags=["weekend", "casual"],
                    timestamp=datetime.now(),
                ),
            ]
            
            # Store all memories
            memory_ids = []
            for memory in memories:
                memory_id = manager.store(memory)
                memory_ids.append(memory_id)
                print(f"  Stored memory: {memory.type} (importance: {memory.importance})")
            
            # Verify storage
            print(f"\n  Total memories stored: {len(memory_ids)}")
            
            # Retrieve each memory
            for i, memory_id in enumerate(memory_ids):
                retrieved = manager.retrieve(memory_id)
                assert retrieved is not None, f"Memory {i} not found"
                assert retrieved.id == memory_id, f"Memory ID mismatch for memory {i}"
                assert retrieved.content == memories[i].content, f"Content mismatch for memory {i}"
                print(f"  Retrieved memory {i}: {retrieved.type}")
            
            # Test search
            search_results = manager.search("coffee", limit=5)
            assert len(search_results) == 1, "Should find coffee preference"
            assert "coffee" in search_results[0].content.lower()
            print(f"  Search for 'coffee' found: {len(search_results)} results")
            
            # Test list all
            all_memories = manager.list_all(limit=10)
            assert len(all_memories) == 3, "Should list all 3 memories"
            print(f"  List all found: {len(all_memories)} memories")
            
            # Test get stats
            stats = manager.get_stats()
            assert "total_memories" in stats
            assert stats["total_memories"] == 3
            print(f"  Stats: {stats['total_memories']} total memories")
            
            # Test update
            memory_to_update = memories[0]
            updated_memory = Memory(
                id=memory_to_update.id,
                content="Updated: User's name is Alice Smith, software engineer",
                type=MemoryType.FACT,
                importance=0.95,
                tags=["user-info", "name", "profession", "updated"],
                timestamp=datetime.now(),
            )
            
            success = manager.update(memory_to_update.id, updated_memory)
            assert success, "Update should succeed"
            
            # Verify update
            retrieved = manager.retrieve(memory_to_update.id)
            assert retrieved is not None
            assert "Alice Smith" in retrieved.content
            assert retrieved.importance == 0.95
            print(f"  Updated memory: {retrieved.content[:50]}...")
            
            # Test delete
            memory_to_delete = memories[1]
            success = manager.delete(memory_to_delete.id)
            assert success, "Delete should succeed"
            
            # Verify delete
            retrieved = manager.retrieve(memory_to_delete.id)
            assert retrieved is None, "Memory should be deleted"
            
            # Verify count after delete
            all_memories = manager.list_all(limit=10)
            assert len(all_memories) == 2, "Should have 2 memories after delete"
            print(f"  After delete: {len(all_memories)} memories remaining")
            
            # Clean up
            manager.close()
            
            print("\nMemory subsystem integration test PASSED!")
            return True
    
    def test_memory_consolidation(self):
        """Test memory consolidation feature."""
        print("\nTesting Memory Consolidation...")
        
        # Create memory manager with auto-consolidate disabled
        manager = MemoryManager(
            importance_threshold=0.7,
            auto_consolidate=False,
        )
        
        # Create memories with mixed importance
        memories = [
            Memory(
                id=uuid4(),
                content="High importance memory for consolidation",
                type=MemoryType.FACT,
                importance=0.8,  # Above threshold
                tags=["test", "consolidation"],
                timestamp=datetime.now(),
            ),
            Memory(
                id=uuid4(),
                content="Low importance memory (should not consolidate)",
                type=MemoryType.CONVERSATION,
                importance=0.4,  # Below threshold
                tags=["test", "conversation"],
                timestamp=datetime.now(),
            ),
        ]
        
        # Store memories
        for memory in memories:
            manager.store(memory)
        
        # Manually run consolidation
        consolidated_count = manager.consolidate()
        
        # Only high importance memory should be consolidated
        assert consolidated_count == 1, f"Should consolidate 1 memory, got {consolidated_count}"
        
        # Get stats to verify
        stats = manager.get_stats()
        print(f"  Consolidated {consolidated_count} memories")
        print(f"  Stats after consolidation: {stats['total_memories']} total memories")
        
        manager.close()
        print("  Memory consolidation test PASSED!")
        return True


if __name__ == "__main__":
    test = TestMemoryIntegration()
    
    try:
        # Run integration test
        test.test_memory_subsystem_integration()
        
        # Run consolidation test
        test.test_memory_consolidation()
        
        print("\n" + "="*60)
        print("ALL MEMORY SUBSYSTEM INTEGRATION TESTS PASSED!")
        print("="*60)
        
    except Exception as e:
        print(f"\nTest failed with error: {e}")
        import traceback
        traceback.print_exc()
        raise