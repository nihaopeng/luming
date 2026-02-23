"""
Long-term memory implementation using ChromaDB.

This module provides persistent vector storage for memories with
semantic search capabilities using ChromaDB.
"""

import json
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

import chromadb
from chromadb.config import Settings
from chromadb.errors import ChromaError

from ..abstractions import MemoryStore
from ..base_types import Memory, MemoryType
from ..logging import get_logger_instance
from ..utils import timeit, retry


logger = get_logger_instance()


class LongTermMemory(MemoryStore):
    """
    Long-term memory implementation using ChromaDB vector database.
    
    Features:
    - Persistent storage with ChromaDB
    - Semantic search using embeddings
    - Metadata filtering (type, tags, importance)
    - Automatic embedding generation
    - Collection management
    """
    
    def __init__(
        self,
        persist_directory: str = "~/.digital-companion/chromadb",
        collection_name: str = "memories",
        embedding_model: str = "all-MiniLM-L6-v2",
        distance_function: str = "cosine",
        create_collection: bool = True,
    ):
        """
        Initialize long-term memory with ChromaDB.
        
        Args:
            persist_directory: Directory to persist ChromaDB data
            collection_name: Name of the ChromaDB collection
            embedding_model: Name of the embedding model to use
            distance_function: Distance function for similarity search
            create_collection: Whether to create collection if it doesn't exist
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.distance_function = distance_function
        
        # Lazy initialization
        self._client = None
        self._collection = None
        self._embedding_function = None
        self._create_collection = create_collection
        
        logger.info(
            "Long-term memory initialized (lazy)",
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedding_model=embedding_model,
            distance_function=distance_function,
        )
    
    def _get_embedding_function(self):
        """Get embedding function based on configuration (lazy)."""
        if self._embedding_function is None:
            # For now, use default embedding function
            # In production, you might want to use sentence-transformers or OpenAI embeddings
            try:
                # Try to import sentence-transformers if available
                from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
                self._embedding_function = SentenceTransformerEmbeddingFunction(model_name=self.embedding_model)
            except (ImportError, ValueError):
                # Fall back to default embedding function
                # ValueError is raised when sentence-transformers package is not installed
                from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
                logger.warning(
                    "Sentence-transformers not available, using default embedding function",
                    embedding_model=self.embedding_model,
                )
                self._embedding_function = DefaultEmbeddingFunction()
        return self._embedding_function
    
    def _get_client(self):
        """Get ChromaDB client (lazy initialization)."""
        if self._client is None:
            try:
                # Create ChromaDB client with persistence
                self._client = chromadb.PersistentClient(
                    path=self.persist_directory,
                    settings=Settings(
                        anonymized_telemetry=False,
                        allow_reset=True,
                    )
                )
                logger.debug(
                    "ChromaDB client initialized",
                    persist_directory=self.persist_directory,
                )
            except Exception as e:
                logger.error(
                    "Failed to initialize ChromaDB client",
                    error=str(e),
                    persist_directory=self.persist_directory,
                )
                raise
        return self._client
    
    def _get_collection(self):
        """Get ChromaDB collection (lazy initialization)."""
        if self._collection is None:
            self._initialize_collection()
        return self._collection
    
    @retry(max_attempts=3, delay=1.0)
    def _initialize_collection(self) -> None:
        """Initialize ChromaDB collection (lazy)."""
        try:
            client = self._get_client()
            embedding_function = self._get_embedding_function()
            
            # Get or create collection
            if self._create_collection:
                try:
                    self._collection = client.get_collection(
                        name=self.collection_name,
                        embedding_function=embedding_function,
                    )
                    logger.debug(
                        "Loaded existing ChromaDB collection",
                        collection_name=self.collection_name,
                    )
                except ChromaError:
                    # Collection doesn't exist, create it
                    self._collection = client.create_collection(
                        name=self.collection_name,
                        embedding_function=embedding_function,
                        metadata={
                            "hnsw:space": self.distance_function,
                            "description": "Digital companion long-term memories",
                            "created_at": datetime.now().isoformat(),
                        },
                    )
                    logger.info(
                        "Created new ChromaDB collection",
                        collection_name=self.collection_name,
                    )
            else:
                # Try to get existing collection
                self._collection = client.get_collection(
                    name=self.collection_name,
                    embedding_function=embedding_function,
                )
                
        except Exception as e:
            logger.error(
                "Failed to initialize ChromaDB collection",
                error=str(e),
                persist_directory=self.persist_directory,
                collection_name=self.collection_name,
            )
            raise
    
    @timeit
    def store(self, memory: Memory) -> UUID:
        """
        Store a memory in ChromaDB (uses upsert for idempotent operations).
        
        Args:
            memory: Memory to store
            
        Returns:
            Memory ID
        """
        return self.upsert(memory)
    
    @timeit
    def upsert(self, memory: Memory) -> UUID:
        """
        Insert or update a memory in ChromaDB (idempotent operation).
        
        Args:
            memory: Memory to upsert
            
        Returns:
            Memory ID
        """
        try:
            # Prepare metadata for ChromaDB
            metadata = self._memory_to_metadata(memory)
            
            # Use upsert for idempotent operations (insert or update)
            self._get_collection().upsert(
                ids=[str(memory.id)],
                documents=[memory.content],
                metadatas=[metadata],
            )
            
            memory_type = memory.type
            if hasattr(memory_type, 'value'):
                memory_type = memory_type.value
            
            logger.debug(
                "Memory upserted in long-term memory",
                memory_id=str(memory.id),
                memory_type=memory_type,
                importance=memory.importance,
            )
            
            return memory.id
            
        except Exception as e:
            logger.error(
                "Failed to upsert memory in long-term memory",
                memory_id=str(memory.id),
                error=str(e),
            )
            raise
    
    @timeit
    def retrieve(self, memory_id: UUID) -> Optional[Memory]:
        """
        Retrieve a memory by ID from ChromaDB.
        
        Args:
            memory_id: Memory ID
            
        Returns:
            Memory if found, None otherwise
        """
        try:
            # Get from ChromaDB
            results = self._get_collection().get(
                ids=[str(memory_id)],
                include=["documents", "metadatas"],
            )
            
            if not results["ids"]:
                return None
            
            # Convert back to Memory object
            memory = self._metadata_to_memory(
                document=results["documents"][0],
                metadata=results["metadatas"][0],
                memory_id=memory_id,
            )
            
            logger.debug(
                "Memory retrieved from long-term memory",
                memory_id=str(memory_id),
                memory_type=memory.type.value if memory else None,
            )
            
            return memory
            
        except Exception as e:
            logger.error(
                "Failed to retrieve memory from long-term memory",
                memory_id=str(memory_id),
                error=str(e),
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
        Search for memories using semantic search.
        
        Args:
            query: Search query (semantic search on content)
            memory_type: Optional memory type filter
            limit: Maximum number of results
            min_importance: Minimum importance score
            
        Returns:
            List of matching memories
        """
        try:
            # Build where filter with proper operators
            where_filter = {}
            conditions = []
            
            if memory_type:
                conditions.append({"type": memory_type})
            
            if min_importance > 0:
                conditions.append({"importance": {"$gte": min_importance}})
            
            # Combine conditions with $and if multiple
            if len(conditions) == 1:
                where_filter = conditions[0]
            elif len(conditions) > 1:
                where_filter = {"$and": conditions}
            
            # Perform semantic search
            results = self._get_collection().query(
                query_texts=[query],
                n_results=limit,
                where=where_filter if where_filter else None,
                include=["documents", "metadatas", "distances"],
            )
            
            # Convert results to Memory objects
            memories = []
            if results["ids"] and len(results["ids"][0]) > 0:
                for i in range(len(results["ids"][0])):
                    memory_id = UUID(results["ids"][0][i])
                    document = results["documents"][0][i]
                    metadata = results["metadatas"][0][i]
                    distance = results["distances"][0][i] if results["distances"] else None
                    
                    memory = self._metadata_to_memory(
                        document=document,
                        metadata=metadata,
                        memory_id=memory_id,
                        distance=distance,
                    )
                    memories.append(memory)
            
            logger.debug(
                "Memory search completed in long-term memory",
                query=query,
                memory_type=memory_type,
                min_importance=min_importance,
                limit=limit,
                results_found=len(memories),
            )
            
            return memories
            
        except Exception as e:
            logger.error(
                "Failed to search memories in long-term memory",
                query=query,
                error=str(e),
            )
            return []
    
    @timeit
    def update(self, memory_id: UUID, memory: Memory) -> bool:
        """
        Update an existing memory in ChromaDB.
        
        Args:
            memory_id: Memory ID to update
            memory: New memory data
            
        Returns:
            True if updated successfully
        """
        try:
            if memory_id != memory.id:
                logger.error(
                    "Memory ID mismatch during update",
                    expected_id=str(memory_id),
                    provided_id=str(memory.id),
                )
                return False
            
            # Use upsert for update
            self.upsert(memory)
            
            logger.debug(
                "Memory updated in long-term memory",
                memory_id=str(memory_id),
                memory_type=memory.type.value,
                new_importance=memory.importance,
            )
            
            return True
            
        except Exception as e:
            logger.error(
                "Failed to update memory in long-term memory",
                memory_id=str(memory_id),
                error=str(e),
            )
            return False
    
    @timeit
    def delete(self, memory_id: UUID) -> bool:
        """
        Delete a memory from ChromaDB.
        
        Args:
            memory_id: Memory ID to delete
            
        Returns:
            True if deleted successfully
        """
        try:
            # Delete from ChromaDB
            self._get_collection().delete(ids=[str(memory_id)])
            
            logger.debug(
                "Memory deleted from long-term memory",
                memory_id=str(memory_id),
            )
            
            return True
            
        except Exception as e:
            logger.error(
                "Failed to delete memory from long-term memory",
                memory_id=str(memory_id),
                error=str(e),
            )
            return False
    
    @timeit
    def list_all(
        self,
        memory_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Memory]:
        """
        List all memories from ChromaDB.
        
        Args:
            memory_type: Optional memory type filter
            limit: Maximum number of results
            offset: Offset for pagination
            
        Returns:
            List of memories
        """
        try:
            # Build where filter
            where_filter = {}
            if memory_type:
                where_filter["type"] = memory_type
            
            # Get all memories with pagination
            # Note: ChromaDB doesn't support offset natively, so we get all and slice
            results = self._get_collection().get(
                where=where_filter if where_filter else None,
                limit=limit + offset,  # Get enough to handle offset
                include=["documents", "metadatas"],
            )
            
            # Apply offset manually
            start_idx = offset
            end_idx = min(offset + limit, len(results["ids"]))
            
            # Convert to Memory objects
            memories = []
            for i in range(start_idx, end_idx):
                memory_id = UUID(results["ids"][i])
                document = results["documents"][i]
                metadata = results["metadatas"][i]
                
                memory = self._metadata_to_memory(
                    document=document,
                    metadata=metadata,
                    memory_id=memory_id,
                )
                memories.append(memory)
            
            logger.debug(
                "Listed memories from long-term memory",
                memory_type=memory_type,
                limit=limit,
                offset=offset,
                memories_returned=len(memories),
            )
            
            return memories
            
        except Exception as e:
            logger.error(
                "Failed to list memories from long-term memory",
                error=str(e),
            )
            return []
    
    @timeit
    def search_by_tags(
        self,
        tags: List[str],
        memory_type: Optional[str] = None,
        limit: int = 10,
        min_importance: float = 0.0,
    ) -> List[Memory]:
        """
        Search for memories by tags.
        
        Args:
            tags: List of tags to search for
            memory_type: Optional memory type filter
            limit: Maximum number of results
            min_importance: Minimum importance score
            
        Returns:
            List of matching memories
        """
        try:
            # Note: ChromaDB doesn't support direct JSON array filtering in where clause
            # We'll get all memories and filter by tags in Python
            where_filter = {}
            conditions = []
            
            if memory_type:
                conditions.append({"type": memory_type})
            
            if min_importance > 0:
                conditions.append({"importance": {"$gte": min_importance}})
            
            # Combine conditions
            if len(conditions) == 1:
                where_filter = conditions[0]
            elif len(conditions) > 1:
                where_filter = {"$and": conditions}
            
            # Get memories with filters
            results = self._get_collection().get(
                where=where_filter if where_filter else None,
                limit=limit * 5,  # Get more to filter by tags
                include=["documents", "metadatas"],
            )
            
            # Filter by tags in Python
            memories = []
            for i in range(len(results["ids"])):
                memory_id = UUID(results["ids"][i])
                document = results["documents"][i]
                metadata = results["metadatas"][i]
                
                # Parse tags from JSON
                memory_tags = json.loads(metadata.get("tags", "[]"))
                
                # Check if any of the search tags are in memory tags
                if any(tag in memory_tags for tag in tags):
                    memory = self._metadata_to_memory(
                        document=document,
                        metadata=metadata,
                        memory_id=memory_id,
                    )
                    memories.append(memory)
                
                # Stop if we have enough results
                if len(memories) >= limit:
                    break
            
            logger.debug(
                "Tag-based search completed in long-term memory",
                tags=tags,
                memory_type=memory_type,
                min_importance=min_importance,
                limit=limit,
                results_found=len(memories),
            )
            
            return memories
            
        except Exception as e:
            logger.error(
                "Failed to search memories by tags in long-term memory",
                tags=tags,
                error=str(e),
            )
            return []
    
    @timeit
    def get_stats(self) -> Dict[str, Any]:
        """
        Get memory statistics.
        
        Returns:
            Dictionary with statistics
        """
        try:
            # Get collection count
            count = self._get_collection().count()
            
            # Get type distribution
            results = self._get_collection().get(include=["metadatas"])
            type_counts = {}
            importance_sum = 0.0
            
            for metadata in results["metadatas"]:
                memory_type = metadata.get("type", "unknown")
                type_counts[memory_type] = type_counts.get(memory_type, 0) + 1
                importance_sum += metadata.get("importance", 0.0)
            
            stats = {
                "total_memories": count,
                "memory_types": type_counts,
                "avg_importance": importance_sum / count if count > 0 else 0.0,
                "collection_name": self.collection_name,
                "embedding_model": self.embedding_model,
            }
            
            return stats
            
        except Exception as e:
            logger.error(
                "Failed to get statistics from long-term memory",
                error=str(e),
            )
            return {
                "total_memories": 0,
                "memory_types": {},
                "avg_importance": 0.0,
                "collection_name": self.collection_name,
                "embedding_model": self.embedding_model,
                "error": str(e),
            }
    
    def _memory_to_metadata(self, memory: Memory) -> Dict[str, Any]:
        """Convert Memory object to ChromaDB metadata."""
        # Handle both enum instance and string value for type
        memory_type = memory.type
        if hasattr(memory_type, 'value'):
            memory_type = memory_type.value
        
        return {
            "type": memory_type,
            "importance": float(memory.importance),
            "tags": json.dumps(memory.tags),
            "timestamp": memory.timestamp.isoformat(),
        }
    
    def _metadata_to_memory(
        self,
        document: str,
        metadata: Dict[str, Any],
        memory_id: UUID,
        distance: Optional[float] = None,
    ) -> Memory:
        """Convert ChromaDB metadata back to Memory object."""
        # Parse tags from JSON
        tags = json.loads(metadata.get("tags", "[]"))
        
        # Get memory type, default to "observation" if not found
        memory_type_str = metadata.get("type", "observation")
        
        # Create Memory object
        memory = Memory(
            id=memory_id,
            content=document,
            type=MemoryType(memory_type_str),
            importance=float(metadata.get("importance", 0.5)),
            tags=tags,
            timestamp=datetime.fromisoformat(metadata.get("timestamp", datetime.now().isoformat())),
        )
        
        # Add distance if provided (for search results)
        if distance is not None:
            memory.metadata = memory.metadata or {}
            memory.metadata["search_distance"] = distance
        
        return memory
    
    def reset(self) -> bool:
        """Reset the collection (delete all memories)."""
        try:
            self._get_client().delete_collection(name=self.collection_name)
            self._collection = None  # Reset collection reference
            self._initialize_collection()  # Reinitialize
            
            logger.info(
                "Long-term memory collection reset",
                collection_name=self.collection_name,
            )
            
            return True
            
        except Exception as e:
            logger.error(
                "Failed to reset long-term memory collection",
                error=str(e),
            )
            return False
    
    def close(self) -> None:
        """Close ChromaDB connection."""
        # ChromaDB PersistentClient doesn't need explicit close
        # but we can clean up references
        self._collection = None
        self._client = None
        self._embedding_function = None
        
        logger.debug("Long-term memory connection closed")