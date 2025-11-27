"""
Agent Pool for High Concurrency.

This module provides connection pooling for agent instances
to handle high concurrency efficiently.
"""
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field
from enum import Enum
from queue import Queue, Empty, Full
import threading
import time
from datetime import datetime
from contextlib import contextmanager

from app.utils.logger import setup_logger

logger = setup_logger(__name__)


class PoolItemState(Enum):
    """State of a pooled agent instance."""
    AVAILABLE = "available"
    IN_USE = "in_use"
    UNHEALTHY = "unhealthy"
    WARMING_UP = "warming_up"


@dataclass
class PooledAgent:
    """Wrapper for a pooled agent instance."""
    agent: Any
    created_at: datetime = field(default_factory=datetime.now)
    last_used: Optional[datetime] = None
    use_count: int = 0
    state: PoolItemState = PoolItemState.AVAILABLE
    error_count: int = 0
    
    def mark_used(self) -> None:
        """Mark the agent as being used."""
        self.last_used = datetime.now()
        self.use_count += 1
        self.state = PoolItemState.IN_USE
    
    def mark_available(self) -> None:
        """Mark the agent as available."""
        self.state = PoolItemState.AVAILABLE
    
    def mark_error(self) -> None:
        """Mark an error occurrence."""
        self.error_count += 1
        if self.error_count >= 3:
            self.state = PoolItemState.UNHEALTHY


class AgentPool:
    """
    Pool of agent instances for high concurrency.
    
    Features:
    - Connection pooling with min/max size
    - Health checking
    - Automatic scaling
    - Request queuing
    - Timeout handling
    """
    
    def __init__(
        self,
        agent_factory: Callable[[], Any],
        agent_name: str,
        min_size: int = 1,
        max_size: int = 10,
        acquire_timeout: float = 30.0,
        max_idle_time: float = 300.0,
        health_check_interval: float = 60.0
    ):
        self.agent_factory = agent_factory
        self.agent_name = agent_name
        self.min_size = min_size
        self.max_size = max_size
        self.acquire_timeout = acquire_timeout
        self.max_idle_time = max_idle_time
        self.health_check_interval = health_check_interval
        
        self._pool: Queue[PooledAgent] = Queue(maxsize=max_size)
        self._all_instances: List[PooledAgent] = []
        self._lock = threading.RLock()
        self._shutdown = False
        
        # Statistics
        self._total_acquired = 0
        self._total_released = 0
        self._total_timeouts = 0
        self._total_errors = 0
        self._wait_time_total = 0.0
        
        # Initialize minimum pool size
        self._initialize_pool()
        
        logger.info(
            f"AgentPool '{agent_name}' initialized (min={min_size}, max={max_size})"
        )
    
    def _initialize_pool(self) -> None:
        """Initialize the pool with minimum number of instances."""
        for _ in range(self.min_size):
            try:
                self._create_instance()
            except Exception as e:
                logger.error(f"Failed to create initial pool instance: {e}")
    
    def _create_instance(self) -> Optional[PooledAgent]:
        """Create a new agent instance and add to pool."""
        with self._lock:
            if len(self._all_instances) >= self.max_size:
                return None
            
            try:
                agent = self.agent_factory()
                pooled = PooledAgent(agent=agent, state=PoolItemState.AVAILABLE)
                self._all_instances.append(pooled)
                self._pool.put_nowait(pooled)
                logger.debug(f"Created new pool instance for '{self.agent_name}'")
                return pooled
            except Exception as e:
                logger.error(f"Failed to create pool instance: {e}")
                return None
    
    def acquire(self, timeout: Optional[float] = None) -> Optional[PooledAgent]:
        """
        Acquire an agent from the pool.
        
        Args:
            timeout: Timeout in seconds (uses default if None)
            
        Returns:
            PooledAgent wrapper or None if timeout
        """
        if self._shutdown:
            raise RuntimeError("Pool is shutting down")
        
        timeout = timeout or self.acquire_timeout
        start_time = time.time()
        
        try:
            # Try to get from pool
            pooled = self._pool.get(timeout=timeout)
            
            # Skip unhealthy instances
            while pooled.state == PoolItemState.UNHEALTHY:
                # Try to get another
                try:
                    pooled = self._pool.get_nowait()
                except Empty:
                    # Create new if possible
                    pooled = self._create_instance()
                    if not pooled:
                        self._total_timeouts += 1
                        return None
                    break
            
            pooled.mark_used()
            self._total_acquired += 1
            self._wait_time_total += time.time() - start_time
            
            return pooled
            
        except Empty:
            # Pool empty, try to create new instance
            pooled = self._create_instance()
            if pooled:
                pooled = self._pool.get_nowait()
                pooled.mark_used()
                self._total_acquired += 1
                self._wait_time_total += time.time() - start_time
                return pooled
            
            self._total_timeouts += 1
            logger.warning(f"Timeout acquiring agent from pool '{self.agent_name}'")
            return None
    
    def release(self, pooled: PooledAgent, error: bool = False) -> None:
        """
        Release an agent back to the pool.
        
        Args:
            pooled: The pooled agent to release
            error: Whether an error occurred during use
        """
        if error:
            pooled.mark_error()
            self._total_errors += 1
        
        pooled.mark_available()
        
        try:
            self._pool.put_nowait(pooled)
            self._total_released += 1
        except Full:
            # Pool full, discard instance
            with self._lock:
                if pooled in self._all_instances:
                    self._all_instances.remove(pooled)
    
    @contextmanager
    def acquire_context(self, timeout: Optional[float] = None):
        """
        Context manager for acquiring and releasing agents.
        
        Usage:
            with pool.acquire_context() as agent:
                result = agent.run(query)
        """
        pooled = self.acquire(timeout)
        if not pooled:
            raise TimeoutError(f"Failed to acquire agent from pool '{self.agent_name}'")
        
        error = False
        try:
            yield pooled.agent
        except Exception:
            error = True
            raise
        finally:
            self.release(pooled, error=error)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get pool statistics."""
        with self._lock:
            available = sum(1 for p in self._all_instances if p.state == PoolItemState.AVAILABLE)
            in_use = sum(1 for p in self._all_instances if p.state == PoolItemState.IN_USE)
            unhealthy = sum(1 for p in self._all_instances if p.state == PoolItemState.UNHEALTHY)
            
            avg_wait = (
                self._wait_time_total / self._total_acquired 
                if self._total_acquired > 0 else 0
            )
            
            return {
                "agent_name": self.agent_name,
                "total_instances": len(self._all_instances),
                "available": available,
                "in_use": in_use,
                "unhealthy": unhealthy,
                "min_size": self.min_size,
                "max_size": self.max_size,
                "total_acquired": self._total_acquired,
                "total_released": self._total_released,
                "total_timeouts": self._total_timeouts,
                "total_errors": self._total_errors,
                "avg_wait_time_ms": avg_wait * 1000
            }
    
    def shutdown(self) -> None:
        """Shutdown the pool and cleanup resources."""
        self._shutdown = True
        with self._lock:
            self._all_instances.clear()
            while not self._pool.empty():
                try:
                    self._pool.get_nowait()
                except Empty:
                    break
        logger.info(f"AgentPool '{self.agent_name}' shutdown complete")


class AgentPoolManager:
    """
    Manager for multiple agent pools.
    
    Provides centralized management of pools for different agent types.
    """
    
    def __init__(self):
        self._pools: Dict[str, AgentPool] = {}
        self._lock = threading.Lock()
        logger.info("AgentPoolManager initialized")
    
    def create_pool(
        self,
        agent_name: str,
        agent_factory: Callable[[], Any],
        min_size: int = 1,
        max_size: int = 10,
        **kwargs
    ) -> AgentPool:
        """
        Create a new agent pool.
        
        Args:
            agent_name: Name of the agent type
            agent_factory: Factory function to create agent instances
            min_size: Minimum pool size
            max_size: Maximum pool size
            **kwargs: Additional pool configuration
            
        Returns:
            The created AgentPool
        """
        with self._lock:
            if agent_name in self._pools:
                return self._pools[agent_name]
            
            pool = AgentPool(
                agent_factory=agent_factory,
                agent_name=agent_name,
                min_size=min_size,
                max_size=max_size,
                **kwargs
            )
            self._pools[agent_name] = pool
            return pool
    
    def get_pool(self, agent_name: str) -> Optional[AgentPool]:
        """Get an existing pool by agent name."""
        return self._pools.get(agent_name)
    
    def acquire(self, agent_name: str, timeout: Optional[float] = None) -> Optional[Any]:
        """
        Acquire an agent from the named pool.
        
        Args:
            agent_name: Name of the agent pool
            timeout: Acquisition timeout
            
        Returns:
            PooledAgent or None
        """
        pool = self._pools.get(agent_name)
        if not pool:
            return None
        return pool.acquire(timeout)
    
    def release(self, agent_name: str, pooled: PooledAgent, error: bool = False) -> None:
        """Release an agent back to its pool."""
        pool = self._pools.get(agent_name)
        if pool:
            pool.release(pooled, error)
    
    def get_all_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get statistics for all pools."""
        return {name: pool.get_stats() for name, pool in self._pools.items()}
    
    def shutdown_all(self) -> None:
        """Shutdown all pools."""
        for pool in self._pools.values():
            pool.shutdown()
        self._pools.clear()
        logger.info("All agent pools shutdown")


# Global pool manager
pool_manager = AgentPoolManager()


def get_pool_manager() -> AgentPoolManager:
    """Get the global pool manager."""
    return pool_manager
