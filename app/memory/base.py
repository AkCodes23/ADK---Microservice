"""
Production-grade abstract base class for memory providers.
Defines the standard interface for all memory implementations.
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from datetime import datetime, timezone


class MemoryProvider(ABC):
    """
    Abstract base class for memory providers.
    All memory implementations (episodic, semantic, procedural) must inherit from this.
    
    This follows the Strategy Pattern, allowing different storage backends
    to be swapped without changing the interface.
    """
    
    @abstractmethod
    async def add(
        self, 
        content: str, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Add content to memory.
        
        Args:
            content: The text content to store.
            metadata: Optional metadata associated with the content.
            
        Returns:
            bool: True if successful, False otherwise.
        """
        pass

    @abstractmethod
    async def search(
        self, 
        query: str, 
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant memories.
        
        Args:
            query: The search query.
            limit: Maximum number of results to return.
            
        Returns:
            List[Dict[str, Any]]: List of retrieved memory items with content and metadata.
        """
        pass

    @abstractmethod
    async def clear(self) -> bool:
        """
        Clear all memory.
        
        Returns:
            bool: True if successful, False otherwise.
        """
        pass
    
    async def get_count(self) -> int:
        """
        Get the number of items in memory.
        
        Returns:
            int: Number of items stored.
        """
        return 0
    
    async def health_check(self) -> Dict[str, Any]:
        """
        Check the health of the memory provider.
        
        Returns:
            Dict with status and health information.
        """
        return {
            "status": "unknown",
            "provider": self.__class__.__name__,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    
    async def initialize(self) -> None:
        """
        Initialize the memory provider.
        Called before first use. Override in subclasses if needed.
        """
        pass
    
    async def shutdown(self) -> None:
        """
        Gracefully shutdown the memory provider.
        Override in subclasses if cleanup is needed.
        """
        pass


class BatchMemoryProvider(MemoryProvider):
    """
    Extended memory provider with batch operation support.
    Use for providers that benefit from batch processing.
    """
    
    @abstractmethod
    async def add_batch(
        self, 
        contents: List[str], 
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> bool:
        """
        Add multiple items to memory in a single batch.
        
        Args:
            contents: List of text contents to store.
            metadatas: Optional list of metadata dicts.
            
        Returns:
            bool: True if all items added successfully.
        """
        pass
    
    async def delete(self, ids: List[str]) -> bool:
        """
        Delete items by ID.
        
        Args:
            ids: List of item IDs to delete.
            
        Returns:
            bool: True if successful.
        """
        return False
    
    async def update(
        self, 
        id: str, 
        content: str = None, 
        metadata: Dict[str, Any] = None
    ) -> bool:
        """
        Update an item by ID.
        
        Args:
            id: Item ID.
            content: New content (optional).
            metadata: New metadata (optional).
            
        Returns:
            bool: True if successful.
        """
        return False


class CacheableMemoryProvider(MemoryProvider):
    """
    Memory provider with caching support.
    """
    
    @abstractmethod
    async def invalidate_cache(self, key: str = None) -> None:
        """
        Invalidate cache entries.
        
        Args:
            key: Specific key to invalidate, or None for all.
        """
        pass
    
    async def get_cache_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.
        
        Returns:
            Dict with cache hit/miss stats.
        """
        return {
            "hits": 0,
            "misses": 0,
            "size": 0
        }
