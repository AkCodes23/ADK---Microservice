"""
Production-grade procedural memory implementation.
Stores and retrieves 'how-to' knowledge, such as tool usage examples.
Features async file operations, in-memory caching, and validation.
"""
import json
import os
import asyncio
import aiofiles
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from dataclasses import dataclass, field

from app.config import config
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

# Metrics lazy loading
_metrics = None


def get_metrics():
    """Lazy load metrics module."""
    global _metrics
    if _metrics is None:
        try:
            from app.memory.metrics import memory_metrics
            _metrics = memory_metrics
        except ImportError:
            _metrics = None
    return _metrics


@dataclass
class CacheEntry:
    """Cache entry with TTL support."""
    data: Any
    expires_at: datetime
    
    def is_expired(self) -> bool:
        return datetime.now(timezone.utc) > self.expires_at


class ProceduralMemoryCache:
    """In-memory cache for procedural memory with TTL."""
    
    def __init__(self, ttl_seconds: int = 300):
        self._cache: Dict[str, CacheEntry] = {}
        self._ttl = timedelta(seconds=ttl_seconds)
        self._lock = asyncio.Lock()
    
    async def get(self, key: str) -> Optional[Any]:
        """Get a cached value if not expired."""
        async with self._lock:
            if key in self._cache:
                entry = self._cache[key]
                if not entry.is_expired():
                    return entry.data
                else:
                    del self._cache[key]
            return None
    
    async def set(self, key: str, value: Any) -> None:
        """Set a cache value with TTL."""
        async with self._lock:
            self._cache[key] = CacheEntry(
                data=value,
                expires_at=datetime.now(timezone.utc) + self._ttl
            )
    
    async def invalidate(self, key: str = None) -> None:
        """Invalidate cache entry or entire cache."""
        async with self._lock:
            if key:
                self._cache.pop(key, None)
            else:
                self._cache.clear()
    
    async def cleanup_expired(self) -> int:
        """Remove expired entries. Returns count of removed items."""
        async with self._lock:
            expired_keys = [
                k for k, v in self._cache.items() 
                if v.is_expired()
            ]
            for key in expired_keys:
                del self._cache[key]
            return len(expired_keys)


class ProceduralMemory:
    """
    Production-grade procedural memory implementation.
    Features:
    - Async file operations with aiofiles
    - In-memory caching with TTL
    - Input validation
    - Metrics integration
    - Multi-tool batch retrieval
    """
    
    def __init__(
        self, 
        examples_file: str = None,
        cache_ttl: int = 300
    ):
        self.examples_file = examples_file or config.memory.procedural_examples_file
        self.examples: Dict[str, List[Dict[str, Any]]] = {}
        self._cache = ProceduralMemoryCache(ttl_seconds=cache_ttl)
        self._initialized = False
        self._lock = asyncio.Lock()
        self._file_lock = asyncio.Lock()

    async def initialize(self) -> None:
        """Initialize procedural memory with async file loading."""
        if self._initialized:
            return
        
        async with self._lock:
            if self._initialized:
                return
            
            await self._load_examples()
            self._initialized = True
            logger.info(f"ProceduralMemory initialized from {self.examples_file}")

    async def _load_examples(self) -> None:
        """Load tool examples from JSON file asynchronously."""
        try:
            # Ensure directory exists
            dir_path = os.path.dirname(self.examples_file)
            if dir_path and not os.path.exists(dir_path):
                os.makedirs(dir_path, exist_ok=True)
            
            if not os.path.exists(self.examples_file):
                # Create default empty file
                await self._save_examples({})
                self.examples = {}
                return
            
            async with aiofiles.open(self.examples_file, 'r', encoding='utf-8') as f:
                content = await f.read()
                self.examples = json.loads(content) if content.strip() else {}
                
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in procedural memory file: {e}")
            self.examples = {}
            
        except Exception as e:
            logger.error(f"Failed to load procedural memory: {e}")
            self.examples = {}

    async def _save_examples(self, data: Dict[str, Any] = None) -> bool:
        """Save tool examples to JSON file asynchronously."""
        async with self._file_lock:
            try:
                data = data if data is not None else self.examples
                
                async with aiofiles.open(self.examples_file, 'w', encoding='utf-8') as f:
                    await f.write(json.dumps(data, indent=2, ensure_ascii=False))
                
                # Invalidate cache on save
                await self._cache.invalidate()
                
                return True
                
            except Exception as e:
                logger.error(f"Failed to save procedural memory: {e}")
                return False

    async def get_tool_examples(
        self, 
        tool_names: List[Any], 
        query: str = None,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant examples for the given tools.
        
        Args:
            tool_names: List of tool objects or tool name strings
            query: Optional query for filtering (future: semantic search)
            limit: Maximum examples to return per tool
            
        Returns:
            List of example dictionaries with tool name and example content
        """
        await self.initialize()
        
        metrics = get_metrics()
        start_time = datetime.now(timezone.utc)
        
        # Normalize tool names
        normalized_names = []
        for tool in tool_names:
            if hasattr(tool, 'name'):
                normalized_names.append(tool.name)
            elif isinstance(tool, str):
                normalized_names.append(tool)
            else:
                normalized_names.append(str(tool))
        
        # Check cache
        cache_key = f"tools:{':'.join(sorted(normalized_names))}"
        cached = await self._cache.get(cache_key)
        if cached is not None:
            if metrics:
                metrics.cache_hits.labels(memory_type="procedural").inc()
            return cached[:limit]
        
        if metrics:
            metrics.cache_misses.labels(memory_type="procedural").inc()
        
        # Gather examples
        relevant_examples = []
        
        for tool_name in normalized_names:
            if tool_name in self.examples:
                tool_examples = self.examples[tool_name]
                
                for example in tool_examples[:limit]:
                    # Handle both old format (string) and new format (dict)
                    if isinstance(example, str):
                        relevant_examples.append({
                            "tool": tool_name,
                            "example": example,
                            "metadata": {}
                        })
                    elif isinstance(example, dict):
                        relevant_examples.append({
                            "tool": tool_name,
                            "example": example.get("content", example.get("example", str(example))),
                            "metadata": example.get("metadata", {})
                        })
        
        # Cache results
        await self._cache.set(cache_key, relevant_examples)
        
        if metrics:
            duration = (datetime.now(timezone.utc) - start_time).total_seconds()
            metrics.operation_duration.labels(
                memory_type="procedural",
                operation="get_examples"
            ).observe(duration)
            metrics.operations_total.labels(
                memory_type="procedural",
                operation="get_examples",
                status="success"
            ).inc()
        
        return relevant_examples[:limit]

    async def add_example(
        self, 
        tool_name: str, 
        example: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Add a new example for a tool.
        
        Args:
            tool_name: Name of the tool
            example: Example usage text
            metadata: Optional metadata (e.g., source, quality score)
            
        Returns:
            bool: True if successful
        """
        await self.initialize()
        
        metrics = get_metrics()
        
        # Validate inputs
        if not tool_name or not tool_name.strip():
            logger.warning("Invalid tool name provided")
            return False
        
        if not example or not example.strip():
            logger.warning("Invalid example provided")
            return False
        
        tool_name = tool_name.strip()
        example = example.strip()
        
        try:
            if tool_name not in self.examples:
                self.examples[tool_name] = []
            
            # Store as structured entry
            entry = {
                "content": example,
                "metadata": metadata or {},
                "created_at": datetime.now(timezone.utc).isoformat()
            }
            
            self.examples[tool_name].append(entry)
            
            # Persist to disk
            success = await self._save_examples()
            
            if success and metrics:
                metrics.operations_total.labels(
                    memory_type="procedural",
                    operation="add_example",
                    status="success"
                ).inc()
            
            return success
            
        except Exception as e:
            logger.error(f"Failed to add example: {e}")
            
            if metrics:
                metrics.operations_total.labels(
                    memory_type="procedural",
                    operation="add_example",
                    status="error"
                ).inc()
            
            return False

    async def add_examples_batch(
        self, 
        examples: List[Dict[str, Any]]
    ) -> int:
        """
        Add multiple examples in batch.
        
        Args:
            examples: List of dicts with 'tool_name', 'example', and optional 'metadata'
            
        Returns:
            Number of successfully added examples
        """
        await self.initialize()
        
        added = 0
        
        for item in examples:
            tool_name = item.get("tool_name")
            example = item.get("example")
            metadata = item.get("metadata")
            
            if tool_name and example:
                if tool_name not in self.examples:
                    self.examples[tool_name] = []
                
                entry = {
                    "content": example.strip(),
                    "metadata": metadata or {},
                    "created_at": datetime.now(timezone.utc).isoformat()
                }
                
                self.examples[tool_name].append(entry)
                added += 1
        
        if added > 0:
            await self._save_examples()
        
        return added

    async def remove_example(
        self, 
        tool_name: str, 
        example_index: int
    ) -> bool:
        """Remove an example by index."""
        await self.initialize()
        
        try:
            if tool_name in self.examples:
                if 0 <= example_index < len(self.examples[tool_name]):
                    self.examples[tool_name].pop(example_index)
                    await self._save_examples()
                    return True
            return False
        except Exception as e:
            logger.error(f"Failed to remove example: {e}")
            return False

    async def get_tools(self) -> List[str]:
        """Get list of all tools with examples."""
        await self.initialize()
        return list(self.examples.keys())

    async def get_tool_example_count(self, tool_name: str) -> int:
        """Get count of examples for a tool."""
        await self.initialize()
        return len(self.examples.get(tool_name, []))

    async def clear(self, tool_name: str = None) -> bool:
        """
        Clear examples for a specific tool or all tools.
        
        Args:
            tool_name: If provided, clear only that tool's examples
            
        Returns:
            bool: True if successful
        """
        await self.initialize()
        
        try:
            if tool_name:
                if tool_name in self.examples:
                    del self.examples[tool_name]
            else:
                self.examples = {}
            
            await self._save_examples()
            await self._cache.invalidate()
            
            metrics = get_metrics()
            if metrics:
                metrics.operations_total.labels(
                    memory_type="procedural",
                    operation="clear",
                    status="success"
                ).inc()
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to clear procedural memory: {e}")
            return False

    async def health_check(self) -> Dict[str, Any]:
        """Check health of procedural memory."""
        await self.initialize()
        
        try:
            tool_count = len(self.examples)
            total_examples = sum(len(v) for v in self.examples.values())
            file_exists = os.path.exists(self.examples_file)
            
            return {
                "status": "healthy",
                "file_path": self.examples_file,
                "file_exists": file_exists,
                "tool_count": tool_count,
                "total_examples": total_examples
            }
            
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e)
            }

    async def export(self) -> Dict[str, Any]:
        """Export all procedural memory data."""
        await self.initialize()
        return {
            "examples": self.examples,
            "exported_at": datetime.now(timezone.utc).isoformat()
        }

    async def import_data(
        self, 
        data: Dict[str, Any], 
        merge: bool = True
    ) -> bool:
        """
        Import procedural memory data.
        
        Args:
            data: Data to import (should contain 'examples' key)
            merge: If True, merge with existing; if False, replace
            
        Returns:
            bool: True if successful
        """
        await self.initialize()
        
        try:
            import_examples = data.get("examples", {})
            
            if merge:
                for tool_name, examples in import_examples.items():
                    if tool_name not in self.examples:
                        self.examples[tool_name] = []
                    self.examples[tool_name].extend(examples)
            else:
                self.examples = import_examples
            
            await self._save_examples()
            return True
            
        except Exception as e:
            logger.error(f"Failed to import data: {e}")
            return False
