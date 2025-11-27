from prometheus_client import Counter, Histogram, Gauge, generate_latest, REGISTRY
from prometheus_client import CONTENT_TYPE_LATEST
from fastapi import Response
import time
from typing import Optional, Dict, Any

# ============================================================================
# Agent Metrics
# ============================================================================

agent_requests_total = Counter(
    'agent_requests_total',
    'Total number of agent requests',
    ['agent_name', 'status']
)

agent_request_duration = Histogram(
    'agent_request_duration_seconds',
    'Time spent processing agent requests',
    ['agent_name'],
    buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0]
)

active_sessions = Gauge(
    'active_sessions',
    'Number of active conversation sessions'
)

loaded_agents = Gauge(
    'loaded_agents',
    'Number of loaded agents'
)

# ============================================================================
# Memory Metrics (integrated from memory/metrics.py)
# ============================================================================

# Short-term memory (Redis)
redis_operations_total = Counter(
    'redis_operations_total',
    'Total Redis memory operations',
    ['operation', 'status']
)

redis_operation_duration = Histogram(
    'redis_operation_duration_seconds',
    'Redis operation latency',
    ['operation'],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
)

redis_connection_pool_size = Gauge(
    'redis_connection_pool_size',
    'Current Redis connection pool size'
)

redis_connection_pool_available = Gauge(
    'redis_connection_pool_available',
    'Available Redis connections in pool'
)

# Long-term memory (Vector/ChromaDB)
vector_operations_total = Counter(
    'vector_operations_total',
    'Total vector memory operations',
    ['operation', 'status']
)

vector_operation_duration = Histogram(
    'vector_operation_duration_seconds',
    'Vector operation latency',
    ['operation'],
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0]
)

vector_collection_size = Gauge(
    'vector_collection_size',
    'Number of vectors in collection',
    ['collection']
)

# Procedural memory
procedural_operations_total = Counter(
    'procedural_operations_total',
    'Total procedural memory operations',
    ['operation', 'status']
)

procedural_examples_count = Gauge(
    'procedural_examples_count',
    'Number of stored procedural examples',
    ['tool_name']
)

# Memory Manager
memory_manager_operations_total = Counter(
    'memory_manager_operations_total',
    'Total memory manager operations',
    ['operation', 'memory_type', 'status']
)

memory_manager_cache_hits = Counter(
    'memory_manager_cache_hits_total',
    'Memory manager cache hits',
    ['cache_level']
)

memory_manager_cache_misses = Counter(
    'memory_manager_cache_misses_total',
    'Memory manager cache misses',
    ['cache_level']
)

# Circuit breaker
circuit_breaker_state = Gauge(
    'circuit_breaker_state',
    'Circuit breaker state (0=closed, 1=open, 2=half-open)',
    ['memory_type']
)

circuit_breaker_failures = Counter(
    'circuit_breaker_failures_total',
    'Circuit breaker failure count',
    ['memory_type']
)

# Compression
compression_operations_total = Counter(
    'compression_operations_total',
    'Memory compression operations',
    ['status']
)

compression_ratio = Histogram(
    'compression_ratio',
    'Compression ratio (original/compressed tokens)',
    buckets=[1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
)

tokens_before_compression = Gauge(
    'tokens_before_compression',
    'Token count before compression'
)

tokens_after_compression = Gauge(
    'tokens_after_compression',
    'Token count after compression'
)

# S3 Sync
s3_sync_operations_total = Counter(
    's3_sync_operations_total',
    'S3 sync operations',
    ['operation', 'status']
)

s3_sync_duration = Histogram(
    's3_sync_duration_seconds',
    'S3 sync operation duration',
    ['operation'],
    buckets=[0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0]
)


class MetricsMiddleware:
    """Middleware to track metrics."""
    
    def __init__(self, agent_name: str):
        self.agent_name = agent_name
        self.start_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = time.time() - self.start_time
        agent_request_duration.labels(agent_name=self.agent_name).observe(duration)
        
        status = 'error' if exc_type else 'success'
        agent_requests_total.labels(agent_name=self.agent_name, status=status).inc()


class MemoryMetricsTracker:
    """Centralized memory metrics tracker for all memory components."""
    
    @staticmethod
    def record_redis_operation(operation: str, status: str, duration: float):
        """Record Redis operation metrics."""
        redis_operations_total.labels(operation=operation, status=status).inc()
        redis_operation_duration.labels(operation=operation).observe(duration)
    
    @staticmethod
    def record_vector_operation(operation: str, status: str, duration: float):
        """Record vector memory operation metrics."""
        vector_operations_total.labels(operation=operation, status=status).inc()
        vector_operation_duration.labels(operation=operation).observe(duration)
    
    @staticmethod
    def record_procedural_operation(operation: str, status: str):
        """Record procedural memory operation."""
        procedural_operations_total.labels(operation=operation, status=status).inc()
    
    @staticmethod
    def record_cache_access(cache_level: str, hit: bool):
        """Record cache hit/miss."""
        if hit:
            memory_manager_cache_hits.labels(cache_level=cache_level).inc()
        else:
            memory_manager_cache_misses.labels(cache_level=cache_level).inc()
    
    @staticmethod
    def record_circuit_breaker_state(memory_type: str, state: int):
        """Record circuit breaker state (0=closed, 1=open, 2=half-open)."""
        circuit_breaker_state.labels(memory_type=memory_type).set(state)
    
    @staticmethod
    def record_compression(success: bool, ratio: float = None, 
                          before_tokens: int = None, after_tokens: int = None):
        """Record compression metrics."""
        status = 'success' if success else 'error'
        compression_operations_total.labels(status=status).inc()
        
        if success and ratio is not None:
            compression_ratio.observe(ratio)
        if before_tokens is not None:
            tokens_before_compression.set(before_tokens)
        if after_tokens is not None:
            tokens_after_compression.set(after_tokens)
    
    @staticmethod
    def record_s3_sync(operation: str, status: str, duration: float):
        """Record S3 sync metrics."""
        s3_sync_operations_total.labels(operation=operation, status=status).inc()
        s3_sync_duration.labels(operation=operation).observe(duration)
    
    @staticmethod
    def update_collection_size(collection: str, size: int):
        """Update vector collection size gauge."""
        vector_collection_size.labels(collection=collection).set(size)
    
    @staticmethod
    def update_procedural_examples(tool_name: str, count: int):
        """Update procedural examples count."""
        procedural_examples_count.labels(tool_name=tool_name).set(count)
    
    @staticmethod
    def update_redis_pool_stats(pool_size: int, available: int):
        """Update Redis connection pool stats."""
        redis_connection_pool_size.set(pool_size)
        redis_connection_pool_available.set(available)


def get_metrics():
    """Generate Prometheus metrics."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


def get_memory_metrics_summary() -> Dict[str, Any]:
    """Get a summary of memory-related metrics for API responses."""
    summary = {
        "redis": {
            "operations": {},
            "connection_pool": {
                "size": redis_connection_pool_size._value.get(),
                "available": redis_connection_pool_available._value.get()
            }
        },
        "vector": {
            "operations": {},
            "collections": {}
        },
        "procedural": {
            "operations": {}
        },
        "cache": {
            "l1_hits": 0,
            "l1_misses": 0,
            "l2_hits": 0,
            "l2_misses": 0
        },
        "compression": {
            "total_operations": 0,
            "success_rate": 0.0
        }
    }
    
    return summary
