"""
Memory Manager for coordinating short-term and long-term memory.

This module provides a unified interface for memory operations,
automatically routing between short-term and long-term storage
based on memory importance and recency.
"""

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from ..abstractions import MemoryStore
from ..base_types import Memory, MemoryType
from ..logging import get_logger_instance
from ..utils import timeit

from .short_term_memory import ShortTermMemory
from .long_term_memory import LongTermMemory


logger = get_logger_instance()


class MemoryManager(MemoryStore):
    """
    Memory manager that coordinates between short-term and long-term memory.
    
    Features:
    - Automatic routing based on memory importance
    - Unified interface for memory operations
    - Smart caching of frequently accessed long-term memories
    - Memory consolidation and transfer between stores
    """
    
    def __init__(
        self,
        short_term_memory: Optional[ShortTermMemory] = None,
        long_term_memory: Optional[LongTermMemory] = None,
        importance_threshold: float = 0.7,
        cache_recent_long_term: bool = True,
        cache_size: int = 50,
        auto_consolidate: bool = True,
        consolidation_interval_hours: int = 24,
    ):
        """
        Initialize memory manager.
        
        Args:
            short_term_memory: Short-term memory instance (optional, creates default)
            long_term_memory: Long-term memory instance (optional, creates default)
            importance_threshold: Threshold for storing in long-term memory (0-1)
            cache_recent_long_term: Cache recently accessed long-term memories in short-term
            cache_size: Maximum number of long-term memories to cache
            auto_consolidate: Automatically consolidate important memories to long-term
            consolidation_interval_hours: How often to run consolidation
        """
        # Initialize memory stores
        self.short_term_memory = short_term_memory or ShortTermMemory()
        self.long_term_memory = long_term_memory or LongTermMemory()
        
        # Configuration
        self.importance_threshold = importance_threshold
        self.cache_recent_long_term = cache_recent_long_term
        self.cache_size = cache_size
        self.auto_consolidate = auto_consolidate
        self.consolidation_interval_hours = consolidation_interval_hours
        
        # Cache for recently accessed long-term memories
        self.long_term_cache: Dict[UUID, datetime] = {}  # ID -> last access time
        
        # Last consolidation time
        self.last_consolidation: Optional[datetime] = None
        
        logger.info(
            "Memory manager initialized",
            importance_threshold=importance_threshold,
            cache_recent_long_term=cache_recent_long_term,
            cache_size=cache_size,
            auto_consolidate=auto_consolidate,
            consolidation_interval_hours=consolidation_interval_hours,
        )
    
    @timeit
    def store(self, memory: Memory) -> UUID:
        """
        Store a memory, automatically routing to appropriate store.
        
        Args:
            memory: Memory to store
            
        Returns:
            Memory ID
        """
        # Determine where to store based on importance
        if memory.importance >= self.importance_threshold:
            # Store in both short-term and long-term
            long_term_id = self.long_term_memory.store(memory)
            
            # Also store in short-term for quick access
            short_term_id = self.short_term_memory.store(memory)
            
            if long_term_id != short_term_id:
                logger.warning(
                    "Memory ID mismatch between stores",
                    long_term_id=str(long_term_id),
                    short_term_id=str(short_term_id),
                    memory_id=str(memory.id),
                )
            
            logger.debug(
                "Memory stored in both short-term and long-term memory",
                memory_id=str(memory.id),
                importance=memory.importance,
                threshold=self.importance_threshold,
            )
            
        else:
            # Store only in short-term memory
            memory_id = self.short_term_memory.store(memory)
            
            logger.debug(
                "Memory stored in short-term memory only",
                memory_id=str(memory.id),
                importance=memory.importance,
                threshold=self.importance_threshold,
            )
        
        # Check if we should run consolidation
        if self.auto_consolidate:
            self._check_and_run_consolidation()
        
        return memory.id
    
    @timeit
    def retrieve(self, memory_id: UUID) -> Optional[Memory]:
        """
        Retrieve a memory by ID, checking both stores.
        
        Args:
            memory_id: Memory ID
            
        Returns:
            Memory if found, None otherwise
        """
        # First check short-term memory (fast)
        memory = self.short_term_memory.retrieve(memory_id)
        
        if memory:
            logger.debug(
                "Memory retrieved from short-term memory",
                memory_id=str(memory_id),
            )
            return memory
        
        # Check long-term memory
        memory = self.long_term_memory.retrieve(memory_id)
        
        if memory:
            # Cache in short-term memory if configured
            if self.cache_recent_long_term:
                self._cache_long_term_memory(memory)
            
            logger.debug(
                "Memory retrieved from long-term memory",
                memory_id=str(memory_id),
                cached=self.cache_recent_long_term,
            )
            return memory
        
        logger.debug(
            "Memory not found in either store",
            memory_id=str(memory_id),
        )
        
        return None
    
    @timeit
    def search(
        self,
        query: str,
        memory_type: Optional[str] = None,
        limit: int = 10,
        min_importance: float = 0.0,
    ) -> List[Memory]:
        """
        Search for memories across both stores.
        
        Args:
            query: Search query
            memory_type: Optional memory type filter
            limit: Maximum number of results
            min_importance: Minimum importance score
            
        Returns:
            List of matching memories
        """
        # Search both stores in parallel (conceptually)
        short_term_results = self.short_term_memory.search(
            query=query,
            memory_type=memory_type,
            limit=limit,
            min_importance=min_importance,
        )
        
        long_term_results = self.long_term_memory.search(
            query=query,
            memory_type=memory_type,
            limit=limit,
            min_importance=min_importance,
        )
        
        # Combine and deduplicate results
        all_results = self._combine_and_deduplicate(
            short_term_results, long_term_results, limit
        )
        
        logger.debug(
            "Memory search completed across both stores",
            query=query,
            memory_type=memory_type,
            min_importance=min_importance,
            limit=limit,
            short_term_results=len(short_term_results),
            long_term_results=len(long_term_results),
            total_results=len(all_results),
        )
        
        return all_results
    
    @timeit
    def update(self, memory_id: UUID, memory: Memory) -> bool:
        """
        Update a memory in both stores if present.
        
        Args:
            memory_id: Memory ID to update
            memory: New memory data
            
        Returns:
            True if updated successfully in at least one store
        """
        success = False
        
        # Update in short-term memory if present
        short_term_success = self.short_term_memory.update(memory_id, memory)
        
        # Update in long-term memory if present
        long_term_success = self.long_term_memory.update(memory_id, memory)
        
        # If memory is now important enough, ensure it's in long-term
        if (not long_term_success and 
            memory.importance >= self.importance_threshold):
            long_term_success = self.long_term_memory.store(memory) == memory_id
        
        success = short_term_success or long_term_success
        
        if success:
            logger.debug(
                "Memory updated",
                memory_id=str(memory_id),
                short_term_success=short_term_success,
                long_term_success=long_term_success,
                new_importance=memory.importance,
            )
        else:
            logger.warning(
                "Memory not found for update in either store",
                memory_id=str(memory_id),
            )
        
        return success
    
    @timeit
    def delete(self, memory_id: UUID) -> bool:
        """
        Delete a memory from both stores.
        
        Args:
            memory_id: Memory ID to delete
            
        Returns:
            True if deleted successfully from at least one store
        """
        success = False
        
        # Delete from both stores
        short_term_success = self.short_term_memory.delete(memory_id)
        long_term_success = self.long_term_memory.delete(memory_id)
        
        success = short_term_success or long_term_success
        
        # Remove from cache if present
        if memory_id in self.long_term_cache:
            del self.long_term_cache[memory_id]
        
        if success:
            logger.debug(
                "Memory deleted",
                memory_id=str(memory_id),
                short_term_success=short_term_success,
                long_term_success=long_term_success,
            )
        else:
            logger.debug(
                "Memory not found for deletion in either store",
                memory_id=str(memory_id),
            )
        
        return success
    
    @timeit
    def list_all(
        self,
        memory_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Memory]:
        """
        List all memories from both stores.
        
        Args:
            memory_type: Optional memory type filter
            limit: Maximum number of results
            offset: Offset for pagination
            
        Returns:
            List of memories
        """
        # Get from both stores
        short_term_memories = self.short_term_memory.list_all(
            memory_type=memory_type,
            limit=limit + offset,  # Get enough for offset
            offset=0,
        )
        
        long_term_memories = self.long_term_memory.list_all(
            memory_type=memory_type,
            limit=limit + offset,
            offset=0,
        )
        
        # Combine and deduplicate
        all_memories = self._combine_and_deduplicate(
            short_term_memories, long_term_memories, limit + offset
        )
        
        # Apply offset and limit
        result = all_memories[offset:offset + limit]
        
        logger.debug(
            "Listed memories from both stores",
            memory_type=memory_type,
            limit=limit,
            offset=offset,
            short_term_count=len(short_term_memories),
            long_term_count=len(long_term_memories),
            total_count=len(all_memories),
            result_count=len(result),
        )
        
        return result
    
    @timeit
    def consolidate(self) -> int:
        """
        Consolidate important memories from short-term to long-term storage.
        
        Returns:
            Number of memories consolidated
        """
        consolidated_count = 0
        
        # Get all memories from short-term that are important enough
        short_term_memories = self.short_term_memory.list_all(limit=1000)
        
        for memory in short_term_memories:
            if memory.importance >= self.importance_threshold:
                # Check if already in long-term
                existing = self.long_term_memory.retrieve(memory.id)
                
                if not existing:
                    # Store in long-term
                    self.long_term_memory.store(memory)
                    consolidated_count += 1
                    
                    logger.debug(
                        "Memory consolidated to long-term storage",
                        memory_id=str(memory.id),
                        importance=memory.importance,
                    )
        
        # Update last consolidation time
        self.last_consolidation = datetime.now()
        
        logger.info(
            "Memory consolidation completed",
            consolidated_count=consolidated_count,
            total_checked=len(short_term_memories),
            importance_threshold=self.importance_threshold,
        )
        
        return consolidated_count
    
    @timeit
    def search_by_tags(
        self,
        tags: List[str],
        memory_type: Optional[str] = None,
        limit: int = 10,
        min_importance: float = 0.0,
    ) -> List[Memory]:
        """
        Search for memories by tags across both stores.
        
        Args:
            tags: List of tags to search for
            memory_type: Optional memory type filter
            limit: Maximum number of results
            min_importance: Minimum importance score
            
        Returns:
            List of matching memories
        """
        # Search short-term memory
        short_term_results = []
        for memory in self.short_term_memory.list_all(memory_type=memory_type, limit=1000):
            if (any(tag in memory.tags for tag in tags) and
                memory.importance >= min_importance):
                short_term_results.append(memory)
        
        # Search long-term memory
        long_term_results = self.long_term_memory.search_by_tags(
            tags=tags,
            memory_type=memory_type,
            limit=limit,
            min_importance=min_importance,
        )
        
        # Combine and deduplicate
        all_results = self._combine_and_deduplicate(
            short_term_results, long_term_results, limit
        )
        
        logger.debug(
            "Tag-based search completed across both stores",
            tags=tags,
            memory_type=memory_type,
            min_importance=min_importance,
            limit=limit,
            short_term_results=len(short_term_results),
            long_term_results=len(long_term_results),
            total_results=len(all_results),
        )
        
        return all_results
    
    @timeit
    def get_recent(self, limit: int = 10, include_long_term: bool = True) -> List[Memory]:
        """
        Get most recently accessed memories.
        
        Args:
            limit: Maximum number of memories
            include_long_term: Include long-term memories in results
            
        Returns:
            List of recent memories
        """
        # Get recent from short-term
        recent_memories = self.short_term_memory.get_recent(limit=limit)
        
        if include_long_term and len(recent_memories) < limit:
            # Get additional from long-term cache
            cached_ids = sorted(
                self.long_term_cache.keys(),
                key=lambda id: self.long_term_cache[id],
                reverse=True,
            )[:limit - len(recent_memories)]
            
            for memory_id in cached_ids:
                memory = self.long_term_memory.retrieve(memory_id)
                if memory and memory not in recent_memories:
                    recent_memories.append(memory)
        
        logger.debug(
            "Retrieved recent memories",
            limit=limit,
            include_long_term=include_long_term,
            memories_returned=len(recent_memories),
        )
        
        return recent_memories
    
    @timeit
    def get_important(self, limit: int = 10) -> List[Memory]:
        """
        Get most important memories from both stores.
        
        Args:
            limit: Maximum number of memories
            
        Returns:
            List of important memories
        """
        # Get important from both stores
        short_term_important = self.short_term_memory.get_important(limit=limit)
        long_term_important = self._get_important_from_long_term(limit=limit)
        
        # Combine and sort by importance
        all_important = short_term_important + long_term_important
        all_important.sort(key=lambda m: m.importance, reverse=True)
        
        # Apply limit
        result = all_important[:limit]
        
        logger.debug(
            "Retrieved important memories",
            limit=limit,
            short_term_count=len(short_term_important),
            long_term_count=len(long_term_important),
            total_count=len(result),
        )
        
        return result
    
    @timeit
    def get_stats(self) -> Dict[str, Any]:
        """
        Get memory statistics from both stores.
        
        Returns:
            Dictionary with statistics
        """
        short_term_stats = self.short_term_memory.get_stats()
        long_term_stats = self.long_term_memory.get_stats()
        
        stats = {
            "short_term": short_term_stats,
            "long_term": long_term_stats,
            "total_memories": (
                short_term_stats.get("total_memories", 0) +
                long_term_stats.get("total_memories", 0)
            ),
            "cache_size": len(self.long_term_cache),
            "last_consolidation": (
                self.last_consolidation.isoformat()
                if self.last_consolidation else None
            ),
            "importance_threshold": self.importance_threshold,
        }
        
        return stats
    
    def _cache_long_term_memory(self, memory: Memory) -> None:
        """Cache a long-term memory in short-term storage."""
        # Check cache size limit
        if len(self.long_term_cache) >= self.cache_size:
            # Remove least recently accessed
            oldest_id = min(
                self.long_term_cache.keys(),
                key=lambda id: self.long_term_cache[id],
            )
            del self.long_term_cache[oldest_id]
        
        # Store in short-term memory
        self.short_term_memory.store(memory)
        
        # Update cache access time
        self.long_term_cache[memory.id] = datetime.now()
    
    def _get_important_from_long_term(self, limit: int = 10) -> List[Memory]:
        """Get important memories from long-term storage."""
        # This is a simplified implementation
        # In production, you might want to implement proper importance-based retrieval
        try:
            # Get all memories and sort by importance
            all_memories = self.long_term_memory.list_all(limit=1000)
            all_memories.sort(key=lambda m: m.importance, reverse=True)
            return all_memories[:limit]
        except Exception as e:
            logger.error(
                "Failed to get important memories from long-term storage",
                error=str(e),
            )
            return []
    
    def _combine_and_deduplicate(
        self,
        list1: List[Memory],
        list2: List[Memory],
        limit: int,
    ) -> List[Memory]:
        """Combine two lists of memories and remove duplicates."""
        seen_ids = set()
        combined = []
        
        # Add from first list
        for memory in list1:
            if memory.id not in seen_ids:
                seen_ids.add(memory.id)
                combined.append(memory)
        
        # Add from second list
        for memory in list2:
            if memory.id not in seen_ids:
                seen_ids.add(memory.id)
                combined.append(memory)
        
        # Apply limit
        return combined[:limit]
    
    def _check_and_run_consolidation(self) -> None:
        """Check if consolidation should run and run it if needed."""
        if not self.auto_consolidate:
            return
        
        if self.last_consolidation is None:
            # First time, run consolidation
            self.consolidate()
            return
        
        # Check if enough time has passed
        time_since_last = datetime.now() - self.last_consolidation
        if time_since_last >= timedelta(hours=self.consolidation_interval_hours):
            self.consolidate()
    
    def cleanup(self) -> None:
        """Clean up both memory stores."""
        self.short_term_memory.cleanup()
        
        # Clean up old cache entries
        cutoff = datetime.now() - timedelta(hours=24)
        old_entries = [
            memory_id for memory_id, last_access in self.long_term_cache.items()
            if last_access < cutoff
        ]
        
        for memory_id in old_entries:
            del self.long_term_cache[memory_id]
        
        logger.debug(
            "Memory manager cleanup completed",
            cache_entries_removed=len(old_entries),
            remaining_cache_entries=len(self.long_term_cache),
        )
    
    def close(self) -> None:
        """Close both memory stores."""
        self.short_term_memory.cleanup()
        self.long_term_memory.close()
        
        logger.debug("Memory manager closed")