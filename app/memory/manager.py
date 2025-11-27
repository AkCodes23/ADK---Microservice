"""
Production-grade memory manager orchestrating episodic, semantic, and procedural memory.
Implements advanced circuit breaker, health aggregation, caching, and context compression.
"""
import hashlib
import json
import asyncio
from typing import List, Dict, Any, Optional, Callable
from datetime import datetime, timedelta, timezone
from enum import Enum
from dataclasses import dataclass, field

from app.memory.short_term import RedisMemory, redis_connection_manager
from app.memory.long_term import VectorMemory, VectorMemoryFactory
from app.memory.procedural import ProceduralMemory
from app.memory.compression import MemoryCompressor, compress_if_needed, estimate_tokens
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
            from app.memory.metrics import memory_metrics, record_circuit_breaker_state
            _metrics = memory_metrics
        except ImportError:
            _metrics = None
    return _metrics


class CircuitState(Enum):
    """Circuit breaker states."""
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Failing, reject requests
    HALF_OPEN = "half_open"  # Testing recovery


@dataclass
class CircuitBreakerStats:
    """Statistics for a circuit breaker."""
    failure_count: int = 0
    success_count: int = 0
    last_failure_time: Optional[datetime] = None
    last_success_time: Optional[datetime] = None
    state: CircuitState = CircuitState.CLOSED
    half_open_successes: int = 0


class CircuitBreaker:
    """
    Production-grade circuit breaker with configurable thresholds.
    Supports closed, open, and half-open states.
    """
    
    def __init__(
        self,
        name: str,
        failure_threshold: int = None,
        recovery_timeout: int = None,
        half_open_requests: int = None
    ):
        self.name = name
        self.failure_threshold = failure_threshold or config.circuit_breaker.failure_threshold
        self.recovery_timeout = recovery_timeout or config.circuit_breaker.recovery_timeout
        self.half_open_requests = half_open_requests or config.circuit_breaker.half_open_requests
        self.stats = CircuitBreakerStats()
        self._lock = asyncio.Lock()
    
    @property
    def is_open(self) -> bool:
        """Check if circuit is open (rejecting requests)."""
        return self.stats.state == CircuitState.OPEN
    
    @property
    def is_closed(self) -> bool:
        """Check if circuit is closed (normal operation)."""
        return self.stats.state == CircuitState.CLOSED
    
    async def can_execute(self) -> bool:
        """Check if operation can be executed."""
        async with self._lock:
            if self.stats.state == CircuitState.CLOSED:
                return True
            
            if self.stats.state == CircuitState.OPEN:
                # Check if recovery timeout has passed
                if self.stats.last_failure_time:
                    elapsed = (datetime.now(timezone.utc) - self.stats.last_failure_time).total_seconds()
                    if elapsed >= self.recovery_timeout:
                        self.stats.state = CircuitState.HALF_OPEN
                        self.stats.half_open_successes = 0
                        logger.info(f"Circuit {self.name} entering half-open state")
                        self._record_state_change()
                        return True
                return False
            
            # Half-open: allow limited requests
            return True
    
    async def record_success(self) -> None:
        """Record a successful operation."""
        async with self._lock:
            self.stats.success_count += 1
            self.stats.last_success_time = datetime.now(timezone.utc)
            
            if self.stats.state == CircuitState.HALF_OPEN:
                self.stats.half_open_successes += 1
                if self.stats.half_open_successes >= self.half_open_requests:
                    # Recover to closed state
                    self.stats.state = CircuitState.CLOSED
                    self.stats.failure_count = 0
                    logger.info(f"Circuit {self.name} recovered to closed state")
                    self._record_state_change()
    
    async def record_failure(self, error: Exception = None) -> None:
        """Record a failed operation."""
        async with self._lock:
            self.stats.failure_count += 1
            self.stats.last_failure_time = datetime.now(timezone.utc)
            
            metrics = get_metrics()
            if metrics:
                metrics.circuit_breaker_failures.labels(component=self.name).inc()
            
            if self.stats.state == CircuitState.HALF_OPEN:
                # Any failure in half-open goes back to open
                self.stats.state = CircuitState.OPEN
                logger.warning(f"Circuit {self.name} back to open state after failure in half-open")
                self._record_state_change()
                
            elif self.stats.state == CircuitState.CLOSED:
                if self.stats.failure_count >= self.failure_threshold:
                    self.stats.state = CircuitState.OPEN
                    logger.critical(f"Circuit {self.name} TRIPPED! Too many failures.")
                    self._record_state_change()
                    
                    if metrics:
                        metrics.circuit_breaker_trips.labels(component=self.name).inc()
    
    def _record_state_change(self) -> None:
        """Record circuit state change to metrics."""
        try:
            from app.memory.metrics import record_circuit_breaker_state
            record_circuit_breaker_state(self.name, self.stats.state.value)
        except ImportError:
            pass
    
    def get_stats(self) -> Dict[str, Any]:
        """Get circuit breaker statistics."""
        return {
            "name": self.name,
            "state": self.stats.state.value,
            "failure_count": self.stats.failure_count,
            "success_count": self.stats.success_count,
            "last_failure": self.stats.last_failure_time.isoformat() if self.stats.last_failure_time else None,
            "last_success": self.stats.last_success_time.isoformat() if self.stats.last_success_time else None,
            "threshold": self.failure_threshold,
            "recovery_timeout": self.recovery_timeout
        }


class MemoryCache:
    """
    In-memory LRU cache for frequently accessed data with TTL.
    Features:
    - Bounded max size with LRU eviction
    - TTL-based expiration
    - Thread-safe operations
    """
    
    def __init__(self, ttl_seconds: int = None, max_size: int = 1000):
        self.ttl = ttl_seconds or config.redis.cache_ttl
        self.max_size = max_size
        self._cache: Dict[str, tuple] = {}  # key -> (value, expires_at, access_time)
        self._lock = asyncio.Lock()
    
    async def get(self, key: str) -> Optional[Any]:
        """Get a cached value and update access time for LRU."""
        async with self._lock:
            if key in self._cache:
                value, expires_at, _ = self._cache[key]
                now = datetime.now(timezone.utc)
                if now < expires_at:
                    # Update access time for LRU
                    self._cache[key] = (value, expires_at, now)
                    return value
                else:
                    del self._cache[key]
            return None
    
    async def set(self, key: str, value: Any, ttl: int = None) -> None:
        """Set a cached value with TTL, evicting LRU entries if needed."""
        async with self._lock:
            now = datetime.now(timezone.utc)
            
            # Evict LRU entries if at capacity
            if key not in self._cache and len(self._cache) >= self.max_size:
                await self._evict_lru_unlocked()
            
            expires_at = now + timedelta(seconds=ttl or self.ttl)
            self._cache[key] = (value, expires_at, now)
    
    async def _evict_lru_unlocked(self) -> None:
        """Evict least recently used entries. Must be called with lock held."""
        if not self._cache:
            return
        
        # Sort by access time and remove oldest 10%
        items_to_remove = max(1, len(self._cache) // 10)
        sorted_keys = sorted(
            self._cache.keys(),
            key=lambda k: self._cache[k][2]  # Sort by access_time
        )
        
        for key in sorted_keys[:items_to_remove]:
            del self._cache[key]
    
    async def delete(self, key: str) -> None:
        """Delete a cached value."""
        async with self._lock:
            self._cache.pop(key, None)
    
    async def clear(self) -> None:
        """Clear all cached values."""
        async with self._lock:
            self._cache.clear()
    
    async def cleanup_expired(self) -> int:
        """Remove expired entries. Returns count removed."""
        async with self._lock:
            now = datetime.now(timezone.utc)
            expired = [k for k, (_, exp, _) in self._cache.items() if now >= exp]
            for key in expired:
                del self._cache[key]
            return len(expired)
    
    @property
    def size(self) -> int:
        """Current number of cached items."""
        return len(self._cache)


class MemoryManager:
    """
    Production-grade orchestrator for Episodic, Semantic, and Procedural memory.
    Features:
    - Advanced circuit breaker with state management
    - Redis-based caching with fallback
    - Memory compression/summarization
    - Health aggregation across all components
    - Namespace isolation for multi-tenancy
    - Comprehensive metrics
    """
    
    def __init__(
        self, 
        session_id: str = None,
        namespace: str = "default"
    ):
        self.session_id = session_id
        self.namespace = namespace
        
        # Memory providers
        self.short_term: Optional[RedisMemory] = None
        self.long_term: Optional[VectorMemory] = None
        self.procedural: Optional[ProceduralMemory] = None
        
        # Circuit breakers for each component
        self.circuit_breakers = {
            "redis": CircuitBreaker("redis"),
            "vector": CircuitBreaker("vector"),
            "procedural": CircuitBreaker("procedural")
        }
        
        # Local cache
        self._cache = MemoryCache()
        
        # Compression
        self._compressor = MemoryCompressor()
        
        # State
        self._initialized = False
        self._initialization_errors: List[tuple] = []
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        """
        Initialize all memory components with graceful degradation.
        Components that fail to initialize are logged but don't prevent
        other components from working.
        """
        if self._initialized:
            return
        
        async with self._lock:
            if self._initialized:
                return
            
            initialization_errors = []
            
            # Initialize short-term memory if session provided
            if self.session_id and config.memory.episodic_enabled:
                try:
                    self.short_term = RedisMemory(
                        session_id=self.session_id,
                        namespace=self.namespace
                    )
                    await self.short_term.initialize()
                    logger.info("Short-term (Redis) memory initialized")
                except Exception as e:
                    logger.warning(f"Short-term memory unavailable, using degraded mode: {e}")
                    self.short_term = None
                    initialization_errors.append(("redis", str(e)))
            
            # Initialize long-term memory
            if config.memory.semantic_enabled:
                try:
                    self.long_term = await VectorMemoryFactory.get_instance(
                        namespace=self.namespace
                    )
                    logger.info("Long-term (Vector) memory initialized")
                except Exception as e:
                    logger.warning(f"Long-term memory unavailable, using degraded mode: {e}")
                    self.long_term = None
                    initialization_errors.append(("vector", str(e)))
            
            # Initialize procedural memory
            if config.memory.procedural_enabled:
                try:
                    self.procedural = ProceduralMemory()
                    await self.procedural.initialize()
                    logger.info("Procedural memory initialized")
                except Exception as e:
                    logger.warning(f"Procedural memory unavailable, using degraded mode: {e}")
                    self.procedural = None
                    initialization_errors.append(("procedural", str(e)))
            
            self._initialized = True
            self._initialization_errors = initialization_errors
            
            # Log overall status
            if initialization_errors:
                failed = [e[0] for e in initialization_errors]
                logger.warning(
                    f"MemoryManager initialized in degraded mode. "
                    f"Failed components: {failed}"
                )
            else:
                logger.info(
                    f"MemoryManager fully initialized: session={self.session_id}, "
                    f"namespace={self.namespace}"
                )

    async def _safe_execute(
        self, 
        component: str, 
        func: Callable, 
        *args, 
        **kwargs
    ) -> Optional[Any]:
        """
        Execute operation with circuit breaker protection.
        
        Args:
            component: Component name (redis, vector, procedural)
            func: Async function to execute
            *args, **kwargs: Arguments to pass to function
            
        Returns:
            Result of function or None if circuit is open/failed
        """
        circuit = self.circuit_breakers.get(component)
        
        if circuit and not await circuit.can_execute():
            logger.warning(f"Circuit open for {component}. Skipping operation.")
            return None
        
        try:
            result = await func(*args, **kwargs)
            
            if circuit:
                await circuit.record_success()
            
            return result
            
        except Exception as e:
            logger.error(f"Error in {component}: {e}")
            
            if circuit:
                await circuit.record_failure(e)
            
            return None

    async def _get_cached_vector_result(self, query: str) -> Optional[List[Dict]]:
        """Check cache for vector search results."""
        # Try local cache first
        query_hash = hashlib.md5(query.encode()).hexdigest()
        cache_key = f"vector_cache:{query_hash}"
        
        cached = await self._cache.get(cache_key)
        if cached:
            metrics = get_metrics()
            if metrics:
                metrics.cache_hits.labels(memory_type="semantic").inc()
            return cached
        
        # Try Redis cache if available
        if self.short_term and self.short_term.use_redis and self.short_term._redis_client:
            try:
                redis_cached = await self.short_term._redis_client.get(cache_key)
                if redis_cached:
                    metrics = get_metrics()
                    if metrics:
                        metrics.cache_hits.labels(memory_type="semantic").inc()
                    return json.loads(redis_cached)
            except Exception:
                pass
        
        metrics = get_metrics()
        if metrics:
            metrics.cache_misses.labels(memory_type="semantic").inc()
        
        return None

    async def _cache_vector_result(self, query: str, results: List[Dict]) -> None:
        """Cache vector search results."""
        query_hash = hashlib.md5(query.encode()).hexdigest()
        cache_key = f"vector_cache:{query_hash}"
        
        # Cache locally
        await self._cache.set(cache_key, results)
        
        # Cache in Redis if available
        if self.short_term and self.short_term.use_redis and self.short_term._redis_client:
            try:
                await self.short_term._redis_client.setex(
                    cache_key, 
                    config.redis.cache_ttl, 
                    json.dumps(results)
                )
            except Exception:
                pass

    async def get_full_context(
        self, 
        query: str, 
        tools: List[Any] = None,
        compress: bool = True
    ) -> str:
        """
        Retrieve and format context from all memory sources.
        
        Args:
            query: The query to search for relevant context
            tools: List of tools for procedural memory
            compress: Whether to apply compression if needed
            
        Returns:
            Formatted context string
        """
        await self.initialize()
        
        context_parts = []
        metrics = get_metrics()
        start_time = datetime.now(timezone.utc)
        
        # 1. Semantic Memory (Knowledge Base)
        if self.long_term and config.memory.semantic_enabled:
            cached_results = await self._get_cached_vector_result(query)
            
            if cached_results is not None:
                semantic_results = cached_results
            else:
                semantic_results = await self._safe_execute(
                    "vector",
                    self.long_term.search,
                    query,
                    limit=config.memory.semantic_search_limit
                )
                if semantic_results:
                    await self._cache_vector_result(query, semantic_results)
            
            if semantic_results:
                context_parts.append("📚 RELEVANT KNOWLEDGE (Semantic Memory):")
                for item in semantic_results:
                    similarity = item.get('similarity', 0)
                    context_parts.append(f"  • [{similarity:.0%}] {item['content']}")
                context_parts.append("")
        
        # 2. Episodic Memory (Conversation History)
        if self.short_term and config.memory.episodic_enabled:
            history = await self._safe_execute(
                "redis",
                self.short_term.search,
                limit=config.memory.episodic_context_window
            )
            
            if history:
                # Check if compression is needed
                if compress and await self._compressor.should_compress(history):
                    compressed_history, result = await compress_if_needed(
                        history,
                        preserve_recent=3
                    )
                    if result:
                        history = compressed_history
                        logger.info(
                            f"Compressed conversation history: "
                            f"{result.compression_ratio:.0%} reduction"
                        )
                
                context_parts.append("💬 CONVERSATION HISTORY (Episodic Memory):")
                for msg in history:
                    content = msg.get('content', '')
                    if msg.get('metadata', {}).get('is_summary'):
                        context_parts.append(f"  📝 {content}")
                    else:
                        context_parts.append(f"  • {content}")
                context_parts.append("")
        
        # 3. Procedural Memory (Tool Examples)
        if self.procedural and tools and config.memory.procedural_enabled:
            procedural_examples = await self._safe_execute(
                "procedural",
                self.procedural.get_tool_examples,
                tools,
                query
            )
            
            if procedural_examples:
                context_parts.append("🔧 TOOL USAGE EXAMPLES (Procedural Memory):")
                for item in procedural_examples:
                    if isinstance(item, dict):
                        tool = item.get('tool', 'unknown')
                        example = item.get('example', str(item))
                        context_parts.append(f"  • [{tool}] {example}")
                    else:
                        context_parts.append(f"  • {item}")
                context_parts.append("")
        
        full_context = "\n".join(context_parts)
        
        # Apply final compression if context is too large
        if compress and config.memory_compression.enabled:
            token_count = estimate_tokens(full_context)
            if token_count > config.memory_compression.max_tokens:
                compressed, _ = await self._compressor.compress_context(
                    full_context,
                    target_tokens=config.memory_compression.max_tokens
                )
                full_context = compressed
        
        if metrics:
            duration = (datetime.now(timezone.utc) - start_time).total_seconds()
            metrics.operation_duration.labels(
                memory_type="all",
                operation="get_full_context"
            ).observe(duration)
        
        return full_context

    async def add_interaction(
        self, 
        user_input: str, 
        agent_response: str,
        metadata: Dict[str, Any] = None
    ) -> None:
        """
        Save an interaction to episodic memory.
        
        Args:
            user_input: The user's message
            agent_response: The agent's response
            metadata: Optional metadata
        """
        await self.initialize()
        
        if self.short_term and config.memory.episodic_enabled:
            base_metadata = metadata or {}
            
            await self._safe_execute(
                "redis",
                self.short_term.add,
                f"User: {user_input}",
                {**base_metadata, "role": "user"}
            )
            
            await self._safe_execute(
                "redis",
                self.short_term.add,
                f"Assistant: {agent_response}",
                {**base_metadata, "role": "assistant"}
            )

    async def save_knowledge(
        self, 
        content: str, 
        metadata: Dict[str, Any] = None
    ) -> bool:
        """
        Save knowledge to semantic memory.
        
        Args:
            content: Text content to store
            metadata: Optional metadata
            
        Returns:
            True if successful
        """
        await self.initialize()
        
        if self.long_term and config.memory.semantic_enabled:
            return await self._safe_execute(
                "vector",
                self.long_term.add,
                content,
                metadata
            ) or False
        
        return False

    async def save_knowledge_batch(
        self, 
        contents: List[str], 
        metadatas: List[Dict[str, Any]] = None
    ) -> bool:
        """
        Save multiple knowledge items in batch.
        
        Args:
            contents: List of text contents
            metadatas: Optional list of metadata dicts
            
        Returns:
            True if successful
        """
        await self.initialize()
        
        if self.long_term and config.memory.semantic_enabled:
            return await self._safe_execute(
                "vector",
                self.long_term.add_batch,
                contents,
                metadatas
            ) or False
        
        return False

    async def add_tool_example(
        self, 
        tool_name: str, 
        example: str,
        metadata: Dict[str, Any] = None
    ) -> bool:
        """
        Add a tool usage example to procedural memory.
        
        Args:
            tool_name: Name of the tool
            example: Example usage
            metadata: Optional metadata
            
        Returns:
            True if successful
        """
        await self.initialize()
        
        if self.procedural and config.memory.procedural_enabled:
            return await self._safe_execute(
                "procedural",
                self.procedural.add_example,
                tool_name,
                example,
                metadata
            ) or False
        
        return False

    async def search_knowledge(
        self, 
        query: str, 
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Search semantic memory for relevant knowledge.
        
        Args:
            query: Search query
            limit: Maximum results
            
        Returns:
            List of matching knowledge items
        """
        await self.initialize()
        
        if self.long_term and config.memory.semantic_enabled:
            # Check cache first
            cached = await self._get_cached_vector_result(query)
            if cached:
                return cached[:limit]
            
            results = await self._safe_execute(
                "vector",
                self.long_term.search,
                query,
                limit
            )
            
            if results:
                await self._cache_vector_result(query, results)
                return results
        
        return []

    async def clear_session(self) -> bool:
        """Clear current session's episodic memory."""
        if self.short_term:
            return await self.short_term.clear()
        return False

    async def clear_all(self) -> Dict[str, bool]:
        """Clear all memory stores."""
        results = {}
        
        if self.short_term:
            results["episodic"] = await self.short_term.clear()
        
        if self.long_term:
            results["semantic"] = await self.long_term.clear()
        
        if self.procedural:
            results["procedural"] = await self.procedural.clear()
        
        await self._cache.clear()
        results["cache"] = True
        
        return results

    async def health_check(self) -> Dict[str, Any]:
        """
        Comprehensive health check across all memory components.
        
        Returns:
            Health status for each component
        """
        health = {
            "status": "healthy",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "components": {},
            "circuit_breakers": {}
        }
        
        # Check each component
        components_healthy = True
        
        # Redis health
        if self.short_term:
            try:
                redis_health = await self.short_term.health_check()
                health["components"]["redis"] = redis_health
                if redis_health.get("status") != "healthy":
                    components_healthy = False
            except Exception as e:
                health["components"]["redis"] = {"status": "error", "error": str(e)}
                components_healthy = False
        
        # Vector store health
        if self.long_term:
            try:
                vector_health = await self.long_term.health_check()
                health["components"]["chromadb"] = vector_health
                if vector_health.get("status") != "healthy":
                    components_healthy = False
            except Exception as e:
                health["components"]["chromadb"] = {"status": "error", "error": str(e)}
                components_healthy = False
        
        # Procedural memory health
        if self.procedural:
            try:
                procedural_health = await self.procedural.health_check()
                health["components"]["procedural"] = procedural_health
                if procedural_health.get("status") != "healthy":
                    components_healthy = False
            except Exception as e:
                health["components"]["procedural"] = {"status": "error", "error": str(e)}
                components_healthy = False
        
        # Circuit breaker states
        for name, circuit in self.circuit_breakers.items():
            health["circuit_breakers"][name] = circuit.get_stats()
        
        # Overall status
        if not components_healthy:
            health["status"] = "degraded"
        
        # Check if any circuit is open
        for name, circuit in self.circuit_breakers.items():
            if circuit.is_open:
                health["status"] = "degraded"
                break
        
        return health

    async def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics including degradation status."""
        stats = {
            "session_id": self.session_id,
            "namespace": self.namespace,
            "initialized": self._initialized,
            "degraded_mode": len(self._initialization_errors) > 0,
            "initialization_errors": self._initialization_errors,
            "components": {}
        }
        
        if self.short_term:
            stats["components"]["episodic"] = {
                "enabled": config.memory.episodic_enabled,
                "available": True,
                "count": await self.short_term.get_count() if self.short_term else 0,
                "using_redis": self.short_term.use_redis if self.short_term else False
            }
        else:
            stats["components"]["episodic"] = {
                "enabled": config.memory.episodic_enabled,
                "available": False,
                "reason": "Initialization failed or disabled"
            }
        
        if self.long_term:
            stats["components"]["semantic"] = {
                "enabled": config.memory.semantic_enabled,
                "available": True,
                "count": await self.long_term.get_count() if self.long_term else 0,
                "collection": self.long_term.collection_name if self.long_term else None
            }
        else:
            stats["components"]["semantic"] = {
                "enabled": config.memory.semantic_enabled,
                "available": False,
                "reason": "Initialization failed or disabled"
            }
        
        if self.procedural:
            stats["components"]["procedural"] = {
                "enabled": config.memory.procedural_enabled,
                "available": True,
                "tools": await self.procedural.get_tools() if self.procedural else []
            }
        else:
            stats["components"]["procedural"] = {
                "enabled": config.memory.procedural_enabled,
                "available": False,
                "reason": "Initialization failed or disabled"
            }
        
        return stats


class MemoryManagerFactory:
    """Factory for creating and managing MemoryManager instances."""
    
    _instances: Dict[str, MemoryManager] = {}
    _lock: asyncio.Lock = asyncio.Lock()
    
    @classmethod
    async def get_instance(
        cls,
        session_id: str = None,
        namespace: str = "default"
    ) -> MemoryManager:
        """
        Get or create a MemoryManager instance.
        
        Args:
            session_id: Session identifier
            namespace: Tenant namespace
            
        Returns:
            Initialized MemoryManager
        """
        key = f"{namespace}:{session_id or 'global'}"
        
        async with cls._lock:
            if key not in cls._instances:
                instance = MemoryManager(
                    session_id=session_id,
                    namespace=namespace
                )
                await instance.initialize()
                cls._instances[key] = instance
            
            return cls._instances[key]
    
    @classmethod
    async def remove_instance(cls, session_id: str, namespace: str = "default") -> bool:
        """Remove a MemoryManager instance."""
        key = f"{namespace}:{session_id or 'global'}"
        
        async with cls._lock:
            if key in cls._instances:
                del cls._instances[key]
                return True
            return False
    
    @classmethod
    async def shutdown_all(cls) -> None:
        """Shutdown all MemoryManager instances."""
        async with cls._lock:
            cls._instances.clear()
        
        # Shutdown vector memory factory
        await VectorMemoryFactory.shutdown_all()
        
        # Close Redis connections
        await redis_connection_manager.close()
