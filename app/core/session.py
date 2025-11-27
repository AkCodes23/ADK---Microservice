"""
Production-grade session management with Redis persistence.
Sessions survive restarts and can be shared across instances.
"""
import json
import asyncio
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta, timezone
import uuid

from app.config import config
from app.utils.logger import setup_logger

logger = setup_logger(__name__)


class Session:
    """
    Represents a conversation session.
    Supports serialization for Redis persistence.
    """
    
    def __init__(
        self, 
        session_id: str = None, 
        agent_name: str = None,
        namespace: str = "default",
        metadata: Dict[str, Any] = None
    ):
        self.session_id = session_id or str(uuid.uuid4())
        self.agent_name = agent_name
        self.namespace = namespace
        self.created_at = datetime.now(timezone.utc)
        self.last_accessed = datetime.now(timezone.utc)
        self.messages: List[Dict] = []
        self.metadata: Dict[str, Any] = metadata or {}
    
    def add_message(self, role: str, content: str, metadata: Dict = None) -> None:
        """Add a message to the session."""
        self.messages.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "metadata": metadata or {}
        })
        self.last_accessed = datetime.now(timezone.utc)
    
    def get_messages(self, limit: int = None) -> List[Dict]:
        """Get messages, optionally limited to most recent."""
        if limit:
            return self.messages[-limit:]
        return self.messages
    
    def clear(self) -> None:
        """Clear all messages."""
        self.messages = []
        self.last_accessed = datetime.now(timezone.utc)
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize session to dictionary."""
        return {
            "session_id": self.session_id,
            "agent_name": self.agent_name,
            "namespace": self.namespace,
            "created_at": self.created_at.isoformat(),
            "last_accessed": self.last_accessed.isoformat(),
            "messages": self.messages,
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Session':
        """Deserialize session from dictionary."""
        session = cls(
            session_id=data.get("session_id"),
            agent_name=data.get("agent_name"),
            namespace=data.get("namespace", "default"),
            metadata=data.get("metadata", {})
        )
        session.created_at = datetime.fromisoformat(data["created_at"])
        session.last_accessed = datetime.fromisoformat(data["last_accessed"])
        session.messages = data.get("messages", [])
        return session
    
    def to_json(self) -> str:
        """Serialize session to JSON string."""
        return json.dumps(self.to_dict())
    
    @classmethod
    def from_json(cls, json_str: str) -> 'Session':
        """Deserialize session from JSON string."""
        return cls.from_dict(json.loads(json_str))


class SessionManager:
    """
    Production-grade session manager with Redis persistence.
    Falls back to in-memory storage when Redis is unavailable.
    
    Features:
    - Redis persistence for session survival across restarts
    - In-memory fallback for resilience
    - TTL-based automatic cleanup
    - Namespace isolation for multi-tenancy
    - Metrics integration
    """
    
    def __init__(self, namespace: str = "default"):
        self.namespace = namespace
        self.sessions: Dict[str, Session] = {}
        self._redis_client = None
        self._use_redis = False
        self._initialized = False
        self._lock = asyncio.Lock()
        
        # Key prefix for Redis
        self._key_prefix = f"session:{namespace}:"
        
        logger.info(f"SessionManager created for namespace: {namespace}")
    
    async def initialize(self) -> None:
        """Initialize Redis connection for session persistence."""
        if self._initialized:
            return
        
        async with self._lock:
            if self._initialized:
                return
            
            try:
                from app.memory.short_term import redis_connection_manager
                
                self._redis_client = await redis_connection_manager.get_client()
                
                if self._redis_client:
                    await self._redis_client.ping()
                    self._use_redis = True
                    logger.info("SessionManager connected to Redis for persistence")
                else:
                    logger.warning("Redis not available, using in-memory session storage")
                    self._use_redis = False
                
            except Exception as e:
                logger.warning(f"Failed to connect to Redis: {e}. Using in-memory fallback.")
                self._use_redis = False
            
            self._initialized = True
    
    def _get_redis_key(self, session_id: str) -> str:
        """Generate Redis key for a session."""
        return f"{self._key_prefix}{session_id}"
    
    async def create_session(
        self, 
        agent_name: str = None,
        session_id: str = None,
        metadata: Dict[str, Any] = None
    ) -> Session:
        """
        Create a new session.
        
        Args:
            agent_name: Name of the agent for this session
            session_id: Optional custom session ID
            metadata: Optional session metadata
            
        Returns:
            Created Session object
        """
        await self.initialize()
        
        session = Session(
            session_id=session_id,
            agent_name=agent_name,
            namespace=self.namespace,
            metadata=metadata
        )
        
        # Store locally
        self.sessions[session.session_id] = session
        
        # Persist to Redis
        await self._persist_session(session)
        
        logger.info(f"Created session {session.session_id} for agent {agent_name}")
        
        # Record metrics
        self._record_session_metric("create", "success")
        
        return session
    
    async def _persist_session(self, session: Session) -> bool:
        """Persist session to Redis."""
        if not self._use_redis or not self._redis_client:
            return False
        
        try:
            key = self._get_redis_key(session.session_id)
            await self._redis_client.setex(
                key,
                config.redis.session_ttl,
                session.to_json()
            )
            return True
        except Exception as e:
            logger.error(f"Failed to persist session: {e}")
            return False
    
    async def get_session(self, session_id: str) -> Optional[Session]:
        """
        Get a session by ID.
        Checks local cache first, then Redis.
        
        Args:
            session_id: Session identifier
            
        Returns:
            Session object or None if not found
        """
        await self.initialize()
        
        # Check local cache
        if session_id in self.sessions:
            session = self.sessions[session_id]
            session.last_accessed = datetime.now(timezone.utc)
            return session
        
        # Try Redis
        if self._use_redis and self._redis_client:
            try:
                key = self._get_redis_key(session_id)
                data = await self._redis_client.get(key)
                
                if data:
                    session = Session.from_json(data)
                    session.last_accessed = datetime.now(timezone.utc)
                    
                    # Cache locally
                    self.sessions[session_id] = session
                    
                    # Refresh TTL
                    await self._persist_session(session)
                    
                    return session
            except Exception as e:
                logger.error(f"Failed to retrieve session from Redis: {e}")
        
        return None
    
    async def update_session(self, session: Session) -> bool:
        """
        Update a session in storage.
        
        Args:
            session: Session to update
            
        Returns:
            True if successful
        """
        session.last_accessed = datetime.now(timezone.utc)
        self.sessions[session.session_id] = session
        return await self._persist_session(session)
    
    async def delete_session(self, session_id: str) -> bool:
        """
        Delete a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            True if session was deleted
        """
        await self.initialize()
        
        deleted = False
        
        # Remove from local cache
        if session_id in self.sessions:
            del self.sessions[session_id]
            deleted = True
        
        # Remove from Redis
        if self._use_redis and self._redis_client:
            try:
                key = self._get_redis_key(session_id)
                result = await self._redis_client.delete(key)
                deleted = deleted or result > 0
            except Exception as e:
                logger.error(f"Failed to delete session from Redis: {e}")
        
        if deleted:
            logger.info(f"Deleted session {session_id}")
            self._record_session_metric("delete", "success")
        
        return deleted
    
    async def list_sessions(self, include_redis: bool = True) -> List[str]:
        """
        List all session IDs.
        
        Args:
            include_redis: Whether to include Redis sessions
            
        Returns:
            List of session IDs
        """
        await self.initialize()
        
        session_ids = set(self.sessions.keys())
        
        # Include Redis sessions
        if include_redis and self._use_redis and self._redis_client:
            try:
                pattern = f"{self._key_prefix}*"
                cursor = 0
                
                while True:
                    cursor, keys = await self._redis_client.scan(
                        cursor=cursor,
                        match=pattern,
                        count=100
                    )
                    
                    for key in keys:
                        # Extract session ID from key
                        session_id = key[len(self._key_prefix):]
                        session_ids.add(session_id)
                    
                    if cursor == 0:
                        break
                        
            except Exception as e:
                logger.error(f"Failed to list sessions from Redis: {e}")
        
        return list(session_ids)
    
    async def cleanup_old_sessions(self, max_age_hours: int = 24) -> int:
        """
        Remove sessions older than max_age_hours.
        Redis sessions expire automatically via TTL.
        
        Args:
            max_age_hours: Maximum session age in hours
            
        Returns:
            Number of sessions cleaned up
        """
        await self.initialize()
        
        cutoff = datetime.utcnow() - timedelta(hours=max_age_hours)
        to_delete = []
        
        for session_id, session in self.sessions.items():
            if session.last_accessed < cutoff:
                to_delete.append(session_id)
        
        for session_id in to_delete:
            await self.delete_session(session_id)
        
        if to_delete:
            logger.info(f"Cleaned up {len(to_delete)} old sessions")
        
        return len(to_delete)
    
    async def get_session_count(self) -> int:
        """Get total number of sessions."""
        return len(await self.list_sessions())
    
    async def add_message_to_session(
        self, 
        session_id: str, 
        role: str, 
        content: str,
        metadata: Dict = None
    ) -> bool:
        """
        Add a message to a session.
        
        Args:
            session_id: Session identifier
            role: Message role (user, assistant, system)
            content: Message content
            metadata: Optional message metadata
            
        Returns:
            True if successful
        """
        session = await self.get_session(session_id)
        
        if not session:
            return False
        
        session.add_message(role, content, metadata)
        await self._persist_session(session)
        
        return True
    
    async def health_check(self) -> Dict[str, Any]:
        """Check health of session manager."""
        await self.initialize()
        
        health = {
            "status": "healthy",
            "namespace": self.namespace,
            "using_redis": self._use_redis,
            "local_session_count": len(self.sessions)
        }
        
        if self._use_redis and self._redis_client:
            try:
                await self._redis_client.ping()
                health["redis_status"] = "connected"
            except Exception as e:
                health["redis_status"] = "error"
                health["redis_error"] = str(e)
                health["status"] = "degraded"
        
        return health
    
    def _record_session_metric(self, operation: str, status: str) -> None:
        """Record session operation metric."""
        try:
            from app.memory.metrics import memory_metrics
            memory_metrics.session_operations.labels(
                operation=operation,
                status=status
            ).inc()
        except ImportError:
            pass


class SessionManagerFactory:
    """Factory for creating namespace-isolated SessionManagers."""
    
    _instances: Dict[str, SessionManager] = {}
    _lock: asyncio.Lock = asyncio.Lock()
    
    @classmethod
    async def get_instance(cls, namespace: str = "default") -> SessionManager:
        """
        Get or create a SessionManager for a namespace.
        
        Args:
            namespace: Tenant namespace
            
        Returns:
            SessionManager instance
        """
        async with cls._lock:
            if namespace not in cls._instances:
                manager = SessionManager(namespace=namespace)
                await manager.initialize()
                cls._instances[namespace] = manager
            
            return cls._instances[namespace]
    
    @classmethod
    async def shutdown_all(cls) -> None:
        """Shutdown all session managers."""
        async with cls._lock:
            cls._instances.clear()


# Global session manager instance (default namespace)
# Use SessionManagerFactory for multi-tenant scenarios
session_manager = SessionManager()


async def get_session_manager(namespace: str = "default") -> SessionManager:
    """
    Get a session manager for the given namespace.
    
    Args:
        namespace: Tenant namespace
        
    Returns:
        SessionManager instance
    """
    return await SessionManagerFactory.get_instance(namespace)
