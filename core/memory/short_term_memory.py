"""
Short-term memory implementation.

This module provides in-memory storage for recent memories with
automatic compression and eviction policies.
"""

import heapq
import json
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from ..abstractions import MemoryStore
from ..base_types import Memory, MemoryType
from ..logging import get_logger_instance
from ..utils import timeit, retry


logger = get_logger_instance()


class ShortTermMemory(MemoryStore):
    """
    Short-term memory implementation using in-memory storage.
    
    Features:
    - Fixed capacity with LRU-like eviction
    - Automatic compression of similar memories
    - Importance-based retention
    - Time-based expiration (optional)
    """
    
    def __init__(
        self,
        capacity: int = 100,
        compress_threshold: int = 15,
        compress_ratio: float = 0.7,
        enable_time_expiration: bool = False,
        expiration_hours: int = 24,
    ):
        """
        Initialize short-term memory.
        
        Args:
            capacity: Maximum number of memories to store
            compress_threshold: Number of memories before compression triggers
            compress_ratio: Ratio of memories to keep after compression (0-1)
            enable_time_expiration: Enable time-based expiration
            expiration_hours: Hours before memories expire (if enabled)
        """
        self.capacity = capacity
        self.compress_threshold = compress_threshold
        self.compress_ratio = compress_ratio
        self.enable_time_expiration = enable_time_expiration
        self.expiration_hours = expiration_hours
        
        # Storage structures
        self.memories: Dict[UUID, Memory] = {}  # ID -> Memory
        self.access_times: Dict[UUID, datetime] = {}  # ID -> Last access time
        self.type_index: Dict[str, List[UUID]] = {}  # Type -> List of memory IDs
        self.tag_index: Dict[str, List[UUID]] = {}  # Tag -> List of memory IDs
        
        # Importance heap for compression
        self.importance_heap: List[Tuple[float, UUID]] = []  # Min-heap by importance
        
        logger.info(
            "Short-term memory initialized",
            capacity=capacity,
            compress_threshold=compress_threshold,
            compress_ratio=compress_ratio,
            enable_time_expiration=enable_time_expiration,
            expiration_hours=expiration_hours,
        )
    
    @timeit
    def store(self, memory: Memory) -> UUID:
        """
        Store a memory and return its ID.
        
        Args:
            memory: Memory to store
            
        Returns:
            Memory ID
        """
        # Check if we need to make space
        if len(self.memories) >= self.capacity:
            self._evict_memories()
        
        # Store memory
        self.memories[memory.id] = memory
        self.access_times[memory.id] = datetime.now()
        
        # Update indices
        self._update_indices(memory)
        
        # Update importance heap
        heapq.heappush(self.importance_heap, (memory.importance, memory.id))
        
        # Check if compression is needed
        if len(self.memories) >= self.compress_threshold:
            self._compress_memories()
        
        # Log the storage
        memory_type = memory.type
        if hasattr(memory_type, 'value'):
            memory_type = memory_type.value
        
        logger.debug(
            "Memory stored in short-term memory",
            memory_id=str(memory.id),
            memory_type=memory_type,
            importance=memory.importance,
            total_memories=len(self.memories),
        )
        
        return memory.id
    
    @timeit
    def retrieve(self, memory_id: UUID) -> Optional[Memory]:
        """
        Retrieve a memory by ID.
        
        Args:
            memory_id: Memory ID
            
        Returns:
            Memory if found, None otherwise
        """
        memory = self.memories.get(memory_id)
        
        if memory:
            # Update access time
            self.access_times[memory_id] = datetime.now()
            
            memory_type = memory.type
            if hasattr(memory_type, 'value'):
                memory_type = memory_type.value
            
            logger.debug(
                "Memory retrieved from short-term memory",
                memory_id=str(memory_id),
                memory_type=memory_type,
            )
        
        return memory
    
    @timeit
    def search(
        self,
        query: str,
        memory_type: Optional[str] = None,
        limit: int = 10,
        min_importance: float = 0.0,
    ) -> List[Memory]:
        """
        Search for memories matching the query.
        
        Args:
            query: Search query (searches in content and tags)
            memory_type: Optional memory type filter
            limit: Maximum number of results
            min_importance: Minimum importance score
            
        Returns:
            List of matching memories
        """
        results = []
        query_lower = query.lower()
        
        # Filter by type if specified
        memory_ids = self._get_memory_ids_by_type(memory_type) if memory_type else list(self.memories.keys())
        
        for memory_id in memory_ids:
            memory = self.memories.get(memory_id)
            if not memory or memory.importance < min_importance:
                continue
            
            # Check if memory matches query
            if (query_lower in memory.content.lower() or
                any(query_lower in tag.lower() for tag in memory.tags)):
                results.append(memory)
        
        # Sort by relevance (importance + recency)
        results.sort(
            key=lambda m: (
                m.importance,
                self.access_times.get(m.id, datetime.min).timestamp()
            ),
            reverse=True,
        )
        
        # Apply limit
        results = results[:limit]
        
        logger.debug(
            "Memory search completed",
            query=query,
            memory_type=memory_type,
            min_importance=min_importance,
            results_found=len(results),
            limit=limit,
        )
        
        return results
    
    @timeit
    def update(self, memory_id: UUID, memory: Memory) -> bool:
        """
        Update an existing memory.
        
        Args:
            memory_id: Memory ID to update
            memory: New memory data
            
        Returns:
            True if updated successfully
        """
        if memory_id not in self.memories:
            logger.warning(
                "Memory not found for update",
                memory_id=str(memory_id),
            )
            return False
        
        if memory_id != memory.id:
            logger.error(
                "Memory ID mismatch during update",
                expected_id=str(memory_id),
                provided_id=str(memory.id),
            )
            return False
        
        # Remove old memory from indices
        old_memory = self.memories[memory_id]
        self._remove_from_indices(old_memory)
        
        # Update memory
        self.memories[memory_id] = memory
        self.access_times[memory_id] = datetime.now()
        
        # Update indices with new memory
        self._update_indices(memory)
        
        # Update importance heap (remove old, add new)
        self._update_importance_heap(memory_id, memory.importance)
        
        memory_type = memory.type
        if hasattr(memory_type, 'value'):
            memory_type = memory_type.value
        
        logger.debug(
            "Memory updated in short-term memory",
            memory_id=str(memory_id),
            memory_type=memory_type,
            new_importance=memory.importance,
        )
        
        return True
    
    @timeit
    def delete(self, memory_id: UUID) -> bool:
        """
        Delete a memory by ID.
        
        Args:
            memory_id: Memory ID to delete
            
        Returns:
            True if deleted successfully
        """
        if memory_id not in self.memories:
            logger.warning(
                "Memory not found for deletion",
                memory_id=str(memory_id),
            )
            return False
        
        # Remove from indices
        memory = self.memories[memory_id]
        self._remove_from_indices(memory)
        
        # Remove from storage
        del self.memories[memory_id]
        del self.access_times[memory_id]
        
        # Remove from importance heap (lazy removal)
        # The heap will be cleaned during compression
        
        memory_type = memory.type
        if hasattr(memory_type, 'value'):
            memory_type = memory_type.value
        
        logger.debug(
            "Memory deleted from short-term memory",
            memory_id=str(memory_id),
            memory_type=memory_type,
            total_memories=len(self.memories),
        )
        
        return True
    
    @timeit
    def list_all(
        self,
        memory_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Memory]:
        """
        List all memories, optionally filtered by type.
        
        Args:
            memory_type: Optional memory type filter
            limit: Maximum number of results
            offset: Offset for pagination
            
        Returns:
            List of memories
        """
        # Filter by type if specified
        if memory_type:
            memory_ids = self._get_memory_ids_by_type(memory_type)
        else:
            memory_ids = list(self.memories.keys())
        
        # Sort by recency (most recent first)
        memory_ids.sort(
            key=lambda id: self.access_times.get(id, datetime.min).timestamp(),
            reverse=True,
        )
        
        # Apply pagination
        memory_ids = memory_ids[offset:offset + limit]
        
        # Retrieve memories
        memories = [self.memories[memory_id] for memory_id in memory_ids]
        
        logger.debug(
            "Listed memories from short-term memory",
            memory_type=memory_type,
            limit=limit,
            offset=offset,
            memories_returned=len(memories),
        )
        
        return memories
    
    @timeit
    def get_recent(self, limit: int = 10) -> List[Memory]:
        """
        Get most recently accessed memories.
        
        Args:
            limit: Maximum number of memories
            
        Returns:
            List of recent memories
        """
        # Sort by access time
        sorted_ids = sorted(
            self.access_times.keys(),
            key=lambda id: self.access_times[id].timestamp(),
            reverse=True,
        )[:limit]
        
        memories = [self.memories[memory_id] for memory_id in sorted_ids]
        
        logger.debug(
            "Retrieved recent memories",
            limit=limit,
            memories_returned=len(memories),
        )
        
        return memories
    
    @timeit
    def get_important(self, limit: int = 10) -> List[Memory]:
        """
        Get most important memories.
        
        Args:
            limit: Maximum number of memories
            
        Returns:
            List of important memories
        """
        # Get top N from importance heap
        important_memories = []
        heap_copy = self.importance_heap.copy()
        
        for _ in range(min(limit, len(heap_copy))):
            if not heap_copy:
                break
            importance, memory_id = heapq.heappop(heap_copy)
            if memory_id in self.memories:
                important_memories.append(self.memories[memory_id])
        
        # Sort by importance (descending)
        important_memories.sort(key=lambda m: m.importance, reverse=True)
        
        logger.debug(
            "Retrieved important memories",
            limit=limit,
            memories_returned=len(important_memories),
        )
        
        return important_memories
    
    @timeit
    def clear_expired(self) -> int:
        """
        Clear expired memories (if time expiration is enabled).
        
        Returns:
            Number of memories cleared
        """
        if not self.enable_time_expiration:
            return 0
        
        expired_count = 0
        expiration_cutoff = datetime.now() - timedelta(hours=self.expiration_hours)
        
        memory_ids = list(self.memories.keys())
        for memory_id in memory_ids:
            memory = self.memories[memory_id]
            if memory.timestamp < expiration_cutoff:
                self.delete(memory_id)
                expired_count += 1
        
        if expired_count > 0:
            logger.info(
                "Cleared expired memories",
                expired_count=expired_count,
                expiration_hours=self.expiration_hours,
            )
        
        return expired_count
    
    @timeit
    def get_stats(self) -> Dict[str, Any]:
        """
        Get memory statistics.
        
        Returns:
            Dictionary with statistics
        """
        stats = {
            "total_memories": len(self.memories),
            "capacity": self.capacity,
            "usage_percentage": (len(self.memories) / self.capacity * 100) if self.capacity > 0 else 0,
            "memory_types": {},
            "avg_importance": 0.0,
            "oldest_memory": None,
            "newest_memory": None,
        }
        
        # Calculate type distribution
        type_counts = {}
        total_importance = 0.0
        
        for memory in self.memories.values():
            memory_type = memory.type
            if hasattr(memory_type, 'value'):
                memory_type = memory_type.value
            type_counts[memory_type] = type_counts.get(memory_type, 0) + 1
            total_importance += memory.importance
        
        stats["memory_types"] = type_counts
        stats["avg_importance"] = total_importance / len(self.memories) if self.memories else 0.0
        
        # Find oldest and newest memories
        if self.memories:
            memories_by_time = sorted(
                self.memories.values(),
                key=lambda m: m.timestamp
            )
            stats["oldest_memory"] = memories_by_time[0].timestamp.isoformat()
            stats["newest_memory"] = memories_by_time[-1].timestamp.isoformat()
        
        return stats
    
    def _evict_memories(self) -> None:
        """Evict memories when capacity is exceeded."""
        # Use combination of LRU and low importance for eviction
        memories_to_evict = []
        
        # Sort by access time and importance
        for memory_id, memory in self.memories.items():
            access_time = self.access_times.get(memory_id, datetime.min)
            score = (
                memory.importance * 0.3 +  # Importance weight
                (1 - (access_time.timestamp() / datetime.now().timestamp())) * 0.7  # Recency weight
            )
            memories_to_evict.append((score, memory_id, memory))
        
        # Sort by eviction score (lower = more likely to evict)
        memories_to_evict.sort(key=lambda x: x[0])
        
        # Evict enough memories to get below capacity
        target_size = int(self.capacity * 0.8)  # Target 80% capacity
        evict_count = max(0, len(self.memories) - target_size)
        
        for i in range(evict_count):
            if i >= len(memories_to_evict):
                break
            
            _, memory_id, memory = memories_to_evict[i]
            self.delete(memory_id)
        
        if evict_count > 0:
            logger.info(
                "Evicted memories due to capacity limit",
                evicted_count=evict_count,
                new_total=len(self.memories),
                capacity=self.capacity,
            )
    
    def _compress_memories(self) -> None:
        """Compress memories when threshold is exceeded."""
        target_size = int(len(self.memories) * self.compress_ratio)
        
        if len(self.memories) <= target_size:
            return
        
        # Sort by importance (ascending)
        memories_sorted = sorted(
            self.memories.values(),
            key=lambda m: m.importance
        )
        
        # Keep most important memories
        memories_to_keep = memories_sorted[-target_size:]
        memories_to_remove = memories_sorted[:-target_size]
        
        # Remove less important memories
        for memory in memories_to_remove:
            self.delete(memory.id)
        
        logger.info(
            "Compressed memories",
            original_count=len(self.memories) + len(memories_to_remove),
            compressed_count=len(self.memories),
            compress_ratio=self.compress_ratio,
        )
    
    def _update_indices(self, memory: Memory) -> None:
        """Update indices for a memory."""
        # Type index - handle both enum instance and string value
        memory_type = memory.type
        if hasattr(memory_type, 'value'):
            memory_type = memory_type.value
        
        if memory_type not in self.type_index:
            self.type_index[memory_type] = []
        if memory.id not in self.type_index[memory_type]:
            self.type_index[memory_type].append(memory.id)
        
        # Tag index
        for tag in memory.tags:
            if tag not in self.tag_index:
                self.tag_index[tag] = []
            if memory.id not in self.tag_index[tag]:
                self.tag_index[tag].append(memory.id)
    
    def _remove_from_indices(self, memory: Memory) -> None:
        """Remove memory from indices."""
        # Type index - handle both enum instance and string value
        memory_type = memory.type
        if hasattr(memory_type, 'value'):
            memory_type = memory_type.value
        
        if memory_type in self.type_index and memory.id in self.type_index[memory_type]:
            self.type_index[memory_type].remove(memory.id)
            if not self.type_index[memory_type]:
                del self.type_index[memory_type]
        
        # Tag index
        for tag in memory.tags:
            if tag in self.tag_index and memory.id in self.tag_index[tag]:
                self.tag_index[tag].remove(memory.id)
                if not self.tag_index[tag]:
                    del self.tag_index[tag]
    
    def _get_memory_ids_by_type(self, memory_type: str) -> List[UUID]:
        """Get memory IDs by type."""
        # Handle both enum instance and string value
        if hasattr(memory_type, 'value'):
            memory_type = memory_type.value
        return self.type_index.get(memory_type, [])
    
    def _update_importance_heap(self, memory_id: UUID, new_importance: float) -> None:
        """Update importance heap for a memory."""
        # Lazy update: we'll clean the heap during compression
        # For now, just add the new importance
        heapq.heappush(self.importance_heap, (new_importance, memory_id))
    
    def cleanup(self) -> None:
        """Clean up internal structures."""
        # Remove stale entries from importance heap
        valid_memory_ids = set(self.memories.keys())
        cleaned_heap = [
            (importance, memory_id)
            for importance, memory_id in self.importance_heap
            if memory_id in valid_memory_ids
        ]
        heapq.heapify(cleaned_heap)
        self.importance_heap = cleaned_heap
        
        logger.debug(
            "Cleaned up short-term memory structures",
            original_heap_size=len(self.importance_heap) - len(cleaned_heap),
            new_heap_size=len(cleaned_heap),
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert memory store to dictionary for serialization."""
        return {
            "capacity": self.capacity,
            "compress_threshold": self.compress_threshold,
            "compress_ratio": self.compress_ratio,
            "enable_time_expiration": self.enable_time_expiration,
            "expiration_hours": self.expiration_hours,
            "memories": {
                str(memory_id): memory.dict()
                for memory_id, memory in self.memories.items()
            },
            "access_times": {
                str(memory_id): access_time.isoformat()
                for memory_id, access_time in self.access_times.items()
            },
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ShortTermMemory":
        """Create memory store from dictionary."""
        instance = cls(
            capacity=data.get("capacity", 100),
            compress_threshold=data.get("compress_threshold", 15),
            compress_ratio=data.get("compress_ratio", 0.7),
            enable_time_expiration=data.get("enable_time_expiration", False),
            expiration_hours=data.get("expiration_hours", 24),
        )
        
        # Restore memories
        memories_data = data.get("memories", {})
        for memory_id_str, memory_data in memories_data.items():
            memory_id = UUID(memory_id_str)
            memory = Memory(**memory_data)
            instance.memories[memory_id] = memory
            
            # Restore access times
            access_time_str = data.get("access_times", {}).get(memory_id_str)
            if access_time_str:
                instance.access_times[memory_id] = datetime.fromisoformat(access_time_str)
            
            # Rebuild indices
            instance._update_indices(memory)
            
            # Rebuild importance heap
            heapq.heappush(instance.importance_heap, (memory.importance, memory_id))
        
        logger.info(
            "Short-term memory restored from dictionary",
            memories_restored=len(instance.memories),
        )
        
        return instance