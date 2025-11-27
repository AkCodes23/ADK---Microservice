"""
Production-grade short-term (episodic) memory implementation using Redis.
Supports connection pooling, authentication, SSL, cluster mode, and retry policies.
"""
import json
import os
import asyncio
from typing import List, Dict, Any, Optional
from datetime import datetime, timezone
import redis.asyncio as redis
from redis.asyncio.connection import ConnectionPool
from redis.asyncio.retry import Retry
from redis.backoff import ExponentialBackoff
from redis.exceptions import (
    ConnectionError, 
    TimeoutError, 
    RedisError,
    BusyLoadingError,
    ReadOnlyError
)

from app.memory.base import MemoryProvider
from app.config import config
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

# Import metrics (lazy to avoid circular imports)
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


class RedisConnectionManager:
    """
    Singleton connection pool manager for Redis.
    Handles connection pooling, authentication, SSL, and cluster mode.
    """
    
    _instance: Optional['RedisConnectionManager'] = None
    _lock: asyncio.Lock = asyncio.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    async def initialize(self) -> None:
        """Initialize the connection pool."""
        if self._initialized:
            return
        
        async with self._lock:
            if self._initialized:
                return
            
            redis_config = config.redis
            
            # Build connection kwargs
            connection_kwargs = {
                "decode_responses": True,
                "socket_timeout": redis_config.socket_timeout,
                "socket_connect_timeout": redis_config.socket_connect_timeout,
                "retry_on_timeout": redis_config.retry_on_timeout,
                "max_connections": redis_config.max_connections,
            }
            
            # Add password if configured
            if redis_config.password:
                connection_kwargs["password"] = redis_config.password
            
            # Add SSL configuration
            if redis_config.ssl:
                connection_kwargs["ssl"] = True
                connection_kwargs["ssl_cert_reqs"] = redis_config.ssl_cert_reqs
            
            # Create retry strategy with exponential backoff
            retry = Retry(
                ExponentialBackoff(
                    base=redis_config.retry_base_delay,
                    cap=redis_config.retry_max_delay
                ),
                retries=redis_config.max_retries,
                supported_errors=(
                    ConnectionError,
                    TimeoutError,
                    BusyLoadingError,
                    ReadOnlyError,
                )
            )
            connection_kwargs["retry"] = retry
            
            try:
                if redis_config.cluster_mode and redis_config.cluster_node_list:
                    # Cluster mode
                    from redis.asyncio.cluster import RedisCluster
                    self._client = RedisCluster.from_url(
                        redis_config.url,
                        **connection_kwargs
                    )
                    logger.info("Redis cluster connection pool initialized")
                else:
                    # Single node / Sentinel mode
                    self._pool = ConnectionPool.from_url(
                        redis_config.url,
                        **connection_kwargs
                    )
                    self._client = redis.Redis(connection_pool=self._pool)
                    logger.info("Redis connection pool initialized")
                
                # Verify connection
                await self._client.ping()
                self._initialized = True
                self._healthy = True
                
            except Exception as e:
                logger.error(f"Failed to initialize Redis connection pool: {e}")
                self._client = None
                self._initialized = True
                self._healthy = False
    
    async def get_client(self) -> Optional[redis.Redis]:
        """Get a Redis client from the pool."""
        if not self._initialized:
            await self.initialize()
        return self._client if self._healthy else None
    
    async def health_check(self) -> Dict[str, Any]:
        """Check Redis health status."""
        if not self._initialized:
            await self.initialize()
        
        try:
            if self._client:
                start = datetime.now(timezone.utc)
                await self._client.ping()
                latency_ms = (datetime.now(timezone.utc) - start).total_seconds() * 1000
                
                info = await self._client.info("server")
                
                return {
                    "status": "healthy",
                    "latency_ms": round(latency_ms, 2),
                    "redis_version": info.get("redis_version", "unknown"),
                    "connected_clients": info.get("connected_clients", 0),
                    "used_memory_human": info.get("used_memory_human", "unknown"),
                }
            else:
                return {"status": "disconnected", "error": "No client available"}
        except Exception as e:
            self._healthy = False
            return {"status": "unhealthy", "error": str(e)}
    
    async def close(self) -> None:
        """Close all connections."""
        if hasattr(self, '_client') and self._client:
            await self._client.close()
            self._client = None
        if hasattr(self, '_pool') and self._pool:
            await self._pool.disconnect()
            self._pool = None
        self._initialized = False
        self._healthy = False


# Global connection manager
redis_connection_manager = RedisConnectionManager()


class RedisMemory(MemoryProvider):
    """
    Production-grade short-term memory implementation using Redis.
    Features:
    - Connection pooling with automatic reconnection
    - Retry with exponential backoff
    - Graceful fallback to in-memory storage
    - Prometheus metrics integration
    - Health check support
    - TTL management
    """
    
    def __init__(
        self, 
        session_id: str, 
        redis_url: str = None,
        namespace: str = "default"
    ):
        self.session_id = session_id
        self.namespace = namespace
        self.key = f"session:{namespace}:{session_id}:history"
        self.redis_url = redis_url or config.redis.url
        self.ttl = config.redis.session_ttl
        
        # Fallback in-memory store
        self.in_memory_store: List[Dict[str, Any]] = []
        self.use_redis = False
        self._connection_checked = False
        self._redis_client: Optional[redis.Redis] = None

    async def initialize(self) -> None:
        """Initialize Redis connection with production-grade setup."""
        if self._connection_checked:
            return

        try:
            self._redis_client = await redis_connection_manager.get_client()
            
            if self._redis_client:
                await self._redis_client.ping()
                self.use_redis = True
                logger.info(f"Redis connected for session {self.session_id}")
                
                metrics = get_metrics()
                if metrics:
                    metrics.connection_status.labels(
                        component="redis", 
                        status="connected"
                    ).set(1)
            else:
                logger.warning("Redis client not available. Using in-memory fallback.")
                self.use_redis = False
                
        except Exception as e:
            logger.warning(f"Redis connection failed: {e}. Using in-memory fallback.")
            self.use_redis = False
            
            metrics = get_metrics()
            if metrics:
                metrics.connection_status.labels(
                    component="redis", 
                    status="disconnected"
                ).set(1)
        finally:
            self._connection_checked = True

    async def add(self, content: str, metadata: Optional[Dict[str, Any]] = None) -> bool:
        """
        Add a message to the session history with retry logic.
        
        Args:
            content: The text content to store
            metadata: Optional metadata (role, timestamp, etc.)
        
        Returns:
            bool: True if successful
        """
        await self.initialize()
        
        metrics = get_metrics()
        start_time = datetime.now(timezone.utc)
        
        message = {
            "content": content,
            "metadata": metadata or {},
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        data = json.dumps(message)

        try:
            if self.use_redis and self._redis_client:
                # Add to list
                await self._redis_client.rpush(self.key, data)
                
                # Set/refresh TTL
                await self._redis_client.expire(self.key, self.ttl)
                
                # Trim to max items (sliding window)
                max_items = config.memory.episodic_max_items
                await self._redis_client.ltrim(self.key, -max_items, -1)
                
                if metrics:
                    duration = (datetime.now(timezone.utc) - start_time).total_seconds()
                    metrics.operation_duration.labels(
                        memory_type="episodic",
                        operation="add"
                    ).observe(duration)
                    metrics.operations_total.labels(
                        memory_type="episodic",
                        operation="add",
                        status="success"
                    ).inc()
                
                return True
            else:
                # Fallback to in-memory
                self.in_memory_store.append(message)
                max_items = config.memory.episodic_max_items
                if len(self.in_memory_store) > max_items:
                    self.in_memory_store = self.in_memory_store[-max_items:]
                return True
                
        except (ConnectionError, TimeoutError) as e:
            logger.error(f"Redis operation failed: {e}. Falling back to memory.")
            self.use_redis = False
            self.in_memory_store.append(message)
            
            if metrics:
                metrics.operations_total.labels(
                    memory_type="episodic",
                    operation="add",
                    status="fallback"
                ).inc()
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to add memory: {e}")
            
            if metrics:
                metrics.operations_total.labels(
                    memory_type="episodic",
                    operation="add",
                    status="error"
                ).inc()
            
            return False

    async def search(self, query: str = None, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Retrieve recent conversation history.
        
        Args:
            query: Ignored for episodic memory (sliding window retrieval)
            limit: Maximum number of messages to return
            
        Returns:
            List of message dictionaries
        """
        await self.initialize()
        
        metrics = get_metrics()
        start_time = datetime.now(timezone.utc)

        try:
            if self.use_redis and self._redis_client:
                # Get last N messages
                items = await self._redis_client.lrange(self.key, -limit, -1)
                results = [json.loads(item) for item in items]
                
                if metrics:
                    duration = (datetime.now(timezone.utc) - start_time).total_seconds()
                    metrics.operation_duration.labels(
                        memory_type="episodic",
                        operation="search"
                    ).observe(duration)
                    metrics.operations_total.labels(
                        memory_type="episodic",
                        operation="search",
                        status="success"
                    ).inc()
                
                return results
            else:
                return self.in_memory_store[-limit:]
                
        except (ConnectionError, TimeoutError) as e:
            logger.error(f"Redis search failed: {e}. Using in-memory fallback.")
            self.use_redis = False
            
            if metrics:
                metrics.operations_total.labels(
                    memory_type="episodic",
                    operation="search",
                    status="fallback"
                ).inc()
            
            return self.in_memory_store[-limit:]
            
        except Exception as e:
            logger.error(f"Failed to retrieve memory: {e}")
            
            if metrics:
                metrics.operations_total.labels(
                    memory_type="episodic",
                    operation="search",
                    status="error"
                ).inc()
            
            return []

    async def get_count(self) -> int:
        """Get the number of messages in history."""
        await self.initialize()
        
        try:
            if self.use_redis and self._redis_client:
                return await self._redis_client.llen(self.key)
            else:
                return len(self.in_memory_store)
        except Exception:
            return len(self.in_memory_store)

    async def clear(self) -> bool:
        """Clear session history."""
        metrics = get_metrics()
        
        try:
            if self.use_redis and self._redis_client:
                await self._redis_client.delete(self.key)
            
            self.in_memory_store = []
            
            if metrics:
                metrics.operations_total.labels(
                    memory_type="episodic",
                    operation="clear",
                    status="success"
                ).inc()
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to clear memory: {e}")
            
            if metrics:
                metrics.operations_total.labels(
                    memory_type="episodic",
                    operation="clear",
                    status="error"
                ).inc()
            
            return False

    async def get_all(self) -> List[Dict[str, Any]]:
        """Get all messages in history."""
        return await self.search(limit=config.memory.episodic_max_items)

    async def health_check(self) -> Dict[str, Any]:
        """Check the health of this memory instance."""
        return await redis_connection_manager.health_check()


class RedisMemoryFactory:
    """Factory for creating RedisMemory instances with shared connection pool."""
    
    @staticmethod
    async def create(
        session_id: str, 
        namespace: str = "default"
    ) -> RedisMemory:
        """
        Create a new RedisMemory instance.
        
        Args:
            session_id: Unique session identifier
            namespace: Tenant namespace for multi-tenancy
            
        Returns:
            Initialized RedisMemory instance
        """
        memory = RedisMemory(session_id=session_id, namespace=namespace)
        await memory.initialize()
        return memory
