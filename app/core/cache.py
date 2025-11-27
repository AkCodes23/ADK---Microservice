"""
Response Caching System.

This module provides caching for LLM responses to reduce
API calls and improve response times.
"""
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import hashlib
import json
import threading
from collections import OrderedDict
import pickle

from app.utils.logger import setup_logger

logger = setup_logger(__name__)


class CacheStrategy(Enum):
    """Cache eviction strategies."""
    LRU = "lru"       # Least Recently Used
    LFU = "lfu"       # Least Frequently Used
    TTL = "ttl"       # Time To Live only
    FIFO = "fifo"     # First In First Out


@dataclass
class CacheEntry:
    """A cached response entry."""
    key: str
    response: Any
    created_at: datetime = field(default_factory=datetime.now)
    last_accessed: datetime = field(default_factory=datetime.now)
    access_count: int = 0
    ttl_seconds: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def is_expired(self) -> bool:
        """Check if entry has expired."""
        if self.ttl_seconds is None:
            return False
        age = (datetime.now() - self.created_at).total_seconds()
        return age > self.ttl_seconds
    
    def access(self) -> None:
        """Record an access to this entry."""
        self.last_accessed = datetime.now()
        self.access_count += 1
    
    def size_bytes(self) -> int:
        """Estimate size in bytes."""
        try:
            return len(pickle.dumps(self.response))
        except Exception:
            return len(str(self.response))


@dataclass
class CacheConfig:
    """Cache configuration."""
    max_entries: int = 1000
    max_size_bytes: int = 100 * 1024 * 1024  # 100MB
    default_ttl_seconds: int = 3600  # 1 hour
    strategy: CacheStrategy = CacheStrategy.LRU
    semantic_matching: bool = False  # Use semantic similarity for cache hits
    similarity_threshold: float = 0.95  # Threshold for semantic matching


class SemanticMatcher:
    """
    Simple semantic matcher for cache keys.
    Uses basic techniques without requiring external embeddings.
    """
    
    @staticmethod
    def normalize(text: str) -> str:
        """Normalize text for comparison."""
        import re
        # Lowercase
        text = text.lower()
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        # Remove punctuation
        text = re.sub(r'[^\w\s]', '', text)
        return text
    
    @staticmethod
    def tokenize(text: str) -> set:
        """Tokenize text into words."""
        return set(SemanticMatcher.normalize(text).split())
    
    @staticmethod
    def jaccard_similarity(text1: str, text2: str) -> float:
        """Calculate Jaccard similarity between two texts."""
        tokens1 = SemanticMatcher.tokenize(text1)
        tokens2 = SemanticMatcher.tokenize(text2)
        
        if not tokens1 or not tokens2:
            return 0.0
        
        intersection = tokens1 & tokens2
        union = tokens1 | tokens2
        
        return len(intersection) / len(union)


class ResponseCache:
    """
    Cache for LLM responses.
    
    Features:
    - Multiple eviction strategies (LRU, LFU, TTL, FIFO)
    - Size-based limits
    - Optional semantic matching
    - Cache statistics
    - Persistence support
    """
    
    def __init__(self, config: Optional[CacheConfig] = None):
        self.config = config or CacheConfig()
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = threading.RLock()
        self._stats = {
            "hits": 0,
            "misses": 0,
            "evictions": 0,
            "size_bytes": 0
        }
        self._matcher = SemanticMatcher()
        
        logger.info(f"ResponseCache initialized with strategy={self.config.strategy.value}")
    
    def _generate_key(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.0,
        **kwargs
    ) -> str:
        """Generate cache key from request parameters."""
        # Only cache deterministic requests (low temperature)
        key_data = {
            "prompt": prompt,
            "model": model,
            "temperature": temperature
        }
        # Include other relevant params
        for k, v in sorted(kwargs.items()):
            if v is not None:
                key_data[k] = v
        
        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.sha256(key_str.encode()).hexdigest()
    
    def get(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.0,
        **kwargs
    ) -> Optional[Any]:
        """
        Get cached response if available.
        
        Args:
            prompt: The prompt text
            model: Model name
            temperature: Temperature setting
            **kwargs: Additional parameters
            
        Returns:
            Cached response or None
        """
        # Don't cache high-temperature requests (non-deterministic)
        if temperature > 0.1:
            return None
        
        key = self._generate_key(prompt, model, temperature, **kwargs)
        
        with self._lock:
            # Exact match
            if key in self._cache:
                entry = self._cache[key]
                if entry.is_expired:
                    self._remove_entry(key)
                    self._stats["misses"] += 1
                    return None
                
                entry.access()
                self._stats["hits"] += 1
                
                # Move to end for LRU
                if self.config.strategy == CacheStrategy.LRU:
                    self._cache.move_to_end(key)
                
                logger.debug(f"Cache hit for key {key[:16]}...")
                return entry.response
            
            # Try semantic matching if enabled
            if self.config.semantic_matching:
                best_match = self._find_semantic_match(prompt)
                if best_match:
                    best_match.access()
                    self._stats["hits"] += 1
                    logger.debug(f"Semantic cache hit")
                    return best_match.response
            
            self._stats["misses"] += 1
            return None
    
    def _find_semantic_match(self, prompt: str) -> Optional[CacheEntry]:
        """Find semantically similar cached prompt."""
        best_entry = None
        best_score = 0.0
        
        for entry in self._cache.values():
            if entry.is_expired:
                continue
            
            # Get original prompt from metadata
            original_prompt = entry.metadata.get("prompt", "")
            if not original_prompt:
                continue
            
            score = self._matcher.jaccard_similarity(prompt, original_prompt)
            if score > self.config.similarity_threshold and score > best_score:
                best_score = score
                best_entry = entry
        
        return best_entry
    
    def put(
        self,
        prompt: str,
        model: str,
        response: Any,
        temperature: float = 0.0,
        ttl_seconds: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        Cache a response.
        
        Args:
            prompt: The prompt text
            model: Model name
            response: The response to cache
            temperature: Temperature setting
            ttl_seconds: Custom TTL
            **kwargs: Additional parameters
            
        Returns:
            Cache key
        """
        # Don't cache high-temperature requests
        if temperature > 0.1:
            return ""
        
        key = self._generate_key(prompt, model, temperature, **kwargs)
        
        with self._lock:
            entry = CacheEntry(
                key=key,
                response=response,
                ttl_seconds=ttl_seconds or self.config.default_ttl_seconds,
                metadata={
                    "prompt": prompt,
                    "model": model,
                    "temperature": temperature,
                    **kwargs
                }
            )
            
            # Check size limits before adding
            entry_size = entry.size_bytes()
            self._ensure_capacity(entry_size)
            
            self._cache[key] = entry
            self._stats["size_bytes"] += entry_size
            
            logger.debug(f"Cached response for key {key[:16]}... ({entry_size} bytes)")
            return key
    
    def _ensure_capacity(self, needed_bytes: int) -> None:
        """Ensure cache has capacity for new entry."""
        # Remove expired entries first
        self._remove_expired()
        
        # Evict by count
        while len(self._cache) >= self.config.max_entries:
            self._evict_one()
        
        # Evict by size
        while (self._stats["size_bytes"] + needed_bytes > 
               self.config.max_size_bytes and self._cache):
            self._evict_one()
    
    def _remove_expired(self) -> int:
        """Remove all expired entries."""
        expired_keys = [
            k for k, v in self._cache.items() if v.is_expired
        ]
        for key in expired_keys:
            self._remove_entry(key)
        return len(expired_keys)
    
    def _evict_one(self) -> None:
        """Evict one entry based on strategy."""
        if not self._cache:
            return
        
        if self.config.strategy == CacheStrategy.LRU:
            # Remove oldest (first) entry
            key = next(iter(self._cache))
        elif self.config.strategy == CacheStrategy.LFU:
            # Remove least frequently used
            key = min(
                self._cache.keys(),
                key=lambda k: self._cache[k].access_count
            )
        elif self.config.strategy == CacheStrategy.FIFO:
            # Remove first entry
            key = next(iter(self._cache))
        else:  # TTL - remove closest to expiration
            key = min(
                self._cache.keys(),
                key=lambda k: (
                    self._cache[k].created_at + 
                    timedelta(seconds=self._cache[k].ttl_seconds or float('inf'))
                )
            )
        
        self._remove_entry(key)
        self._stats["evictions"] += 1
    
    def _remove_entry(self, key: str) -> None:
        """Remove an entry from cache."""
        if key in self._cache:
            entry = self._cache[key]
            self._stats["size_bytes"] -= entry.size_bytes()
            del self._cache[key]
    
    def invalidate(
        self,
        key: Optional[str] = None,
        model: Optional[str] = None,
        pattern: Optional[str] = None
    ) -> int:
        """
        Invalidate cache entries.
        
        Args:
            key: Specific key to invalidate
            model: Invalidate all entries for a model
            pattern: Invalidate entries matching prompt pattern
            
        Returns:
            Number of entries invalidated
        """
        with self._lock:
            keys_to_remove = []
            
            if key:
                if key in self._cache:
                    keys_to_remove.append(key)
            elif model:
                for k, entry in self._cache.items():
                    if entry.metadata.get("model") == model:
                        keys_to_remove.append(k)
            elif pattern:
                import re
                for k, entry in self._cache.items():
                    prompt = entry.metadata.get("prompt", "")
                    if re.search(pattern, prompt):
                        keys_to_remove.append(k)
            
            for k in keys_to_remove:
                self._remove_entry(k)
            
            return len(keys_to_remove)
    
    def clear(self) -> None:
        """Clear the entire cache."""
        with self._lock:
            self._cache.clear()
            self._stats["size_bytes"] = 0
            logger.info("Cache cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with self._lock:
            total_requests = self._stats["hits"] + self._stats["misses"]
            hit_rate = (
                self._stats["hits"] / total_requests * 100
                if total_requests > 0 else 0.0
            )
            
            return {
                "hits": self._stats["hits"],
                "misses": self._stats["misses"],
                "hit_rate": f"{hit_rate:.2f}%",
                "evictions": self._stats["evictions"],
                "entries": len(self._cache),
                "size_bytes": self._stats["size_bytes"],
                "max_entries": self.config.max_entries,
                "max_size_bytes": self.config.max_size_bytes
            }
    
    def save_to_file(self, filepath: str) -> None:
        """Save cache to file."""
        with self._lock:
            data = {
                "entries": {
                    k: {
                        "response": v.response,
                        "created_at": v.created_at.isoformat(),
                        "ttl_seconds": v.ttl_seconds,
                        "metadata": v.metadata
                    }
                    for k, v in self._cache.items()
                    if not v.is_expired
                },
                "stats": self._stats
            }
            
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2, default=str)
            
            logger.info(f"Cache saved to {filepath}")
    
    def load_from_file(self, filepath: str) -> None:
        """Load cache from file."""
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            with self._lock:
                for key, entry_data in data.get("entries", {}).items():
                    entry = CacheEntry(
                        key=key,
                        response=entry_data["response"],
                        created_at=datetime.fromisoformat(entry_data["created_at"]),
                        ttl_seconds=entry_data.get("ttl_seconds"),
                        metadata=entry_data.get("metadata", {})
                    )
                    if not entry.is_expired:
                        self._cache[key] = entry
                
                logger.info(f"Cache loaded from {filepath}: {len(self._cache)} entries")
        except Exception as e:
            logger.warning(f"Failed to load cache from {filepath}: {e}")


# Global cache instance
_cache: Optional[ResponseCache] = None


def get_cache(config: Optional[CacheConfig] = None) -> ResponseCache:
    """Get or create the global cache instance."""
    global _cache
    if _cache is None:
        _cache = ResponseCache(config)
    return _cache


def cached_response(
    ttl_seconds: Optional[int] = None,
    cache: Optional[ResponseCache] = None
):
    """
    Decorator for caching LLM responses.
    
    Usage:
        @cached_response(ttl_seconds=1800)
        async def generate_response(prompt: str, model: str, **kwargs):
            ...
    """
    def decorator(func: Callable):
        async def wrapper(prompt: str, model: str, **kwargs):
            nonlocal cache
            if cache is None:
                cache = get_cache()
            
            temperature = kwargs.get("temperature", 0.0)
            
            # Try cache
            cached = cache.get(prompt, model, temperature, **kwargs)
            if cached is not None:
                return cached
            
            # Call function
            result = await func(prompt, model, **kwargs)
            
            # Cache result
            cache.put(prompt, model, result, temperature, ttl_seconds, **kwargs)
            
            return result
        
        return wrapper
    return decorator
