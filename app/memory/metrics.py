"""
Production-grade Prometheus metrics for memory operations.
Provides comprehensive observability for episodic, semantic, and procedural memory.
"""
from prometheus_client import Counter, Histogram, Gauge, Info
from typing import Optional


class MemoryMetrics:
    """
    Centralized metrics for all memory operations.
    Integrates with Prometheus for monitoring and alerting.
    """
    
    _instance: Optional['MemoryMetrics'] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize_metrics()
        return cls._instance
    
    def _initialize_metrics(self) -> None:
        """Initialize all Prometheus metrics."""
        
        # Operation counters
        self.operations_total = Counter(
            'memory_operations_total',
            'Total number of memory operations',
            ['memory_type', 'operation', 'status']
        )
        
        # Operation duration histograms
        self.operation_duration = Histogram(
            'memory_operation_duration_seconds',
            'Time spent on memory operations',
            ['memory_type', 'operation'],
            buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0]
        )
        
        # Connection status gauges
        self.connection_status = Gauge(
            'memory_connection_status',
            'Connection status for memory backends (1=connected, 0=disconnected)',
            ['component', 'status']
        )
        
        # Cache metrics
        self.cache_hits = Counter(
            'memory_cache_hits_total',
            'Total number of cache hits',
            ['memory_type']
        )
        
        self.cache_misses = Counter(
            'memory_cache_misses_total',
            'Total number of cache misses',
            ['memory_type']
        )
        
        self.cache_size = Gauge(
            'memory_cache_size',
            'Current size of memory caches',
            ['memory_type']
        )
        
        # Search result metrics
        self.search_results = Histogram(
            'memory_search_results_count',
            'Number of results returned by search operations',
            ['memory_type'],
            buckets=[0, 1, 2, 5, 10, 20, 50, 100]
        )
        
        # Batch operation metrics
        self.batch_size = Histogram(
            'memory_batch_size',
            'Size of batch operations',
            ['memory_type'],
            buckets=[1, 5, 10, 25, 50, 100, 250, 500, 1000]
        )
        
        # Embedding metrics
        self.embedding_duration = Histogram(
            'memory_embedding_duration_seconds',
            'Time spent generating embeddings',
            ['model'],
            buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5]
        )
        
        self.embedding_errors = Counter(
            'memory_embedding_errors_total',
            'Total number of embedding generation errors',
            ['model', 'error_type']
        )
        
        # Circuit breaker metrics
        self.circuit_breaker_state = Gauge(
            'memory_circuit_breaker_state',
            'Circuit breaker state (0=closed, 1=open, 2=half-open)',
            ['component']
        )
        
        self.circuit_breaker_failures = Counter(
            'memory_circuit_breaker_failures_total',
            'Total number of failures tracked by circuit breaker',
            ['component']
        )
        
        self.circuit_breaker_trips = Counter(
            'memory_circuit_breaker_trips_total',
            'Total number of circuit breaker trips',
            ['component']
        )
        
        # Memory size metrics
        self.memory_items = Gauge(
            'memory_items_total',
            'Total number of items in memory',
            ['memory_type', 'namespace']
        )
        
        self.memory_bytes = Gauge(
            'memory_size_bytes',
            'Approximate size of memory in bytes',
            ['memory_type', 'namespace']
        )
        
        # Compression metrics
        self.compression_operations = Counter(
            'memory_compression_operations_total',
            'Total number of compression/summarization operations',
            ['status']
        )
        
        self.compression_ratio = Histogram(
            'memory_compression_ratio',
            'Ratio of original to compressed size',
            buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        )
        
        self.tokens_before_compression = Histogram(
            'memory_tokens_before_compression',
            'Token count before compression',
            buckets=[100, 500, 1000, 2000, 3000, 4000, 5000, 10000]
        )
        
        self.tokens_after_compression = Histogram(
            'memory_tokens_after_compression',
            'Token count after compression',
            buckets=[50, 100, 200, 300, 400, 500, 750, 1000]
        )
        
        # Session metrics
        self.active_sessions = Gauge(
            'memory_active_sessions',
            'Number of active memory sessions'
        )
        
        self.session_operations = Counter(
            'memory_session_operations_total',
            'Total session operations',
            ['operation', 'status']
        )
        
        # S3 sync metrics
        self.s3_sync_operations = Counter(
            'memory_s3_sync_operations_total',
            'Total S3 sync operations',
            ['direction', 'status']
        )
        
        self.s3_sync_duration = Histogram(
            'memory_s3_sync_duration_seconds',
            'Time spent on S3 sync operations',
            ['direction'],
            buckets=[1.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0]
        )
        
        # Health check metrics
        self.health_check_duration = Histogram(
            'memory_health_check_duration_seconds',
            'Time spent on health checks',
            ['component'],
            buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25]
        )
        
        self.health_check_status = Gauge(
            'memory_health_check_status',
            'Health check status (1=healthy, 0=unhealthy)',
            ['component']
        )
        
        # Info metric for version tracking
        self.memory_info = Info(
            'memory_module',
            'Information about the memory module'
        )
        self.memory_info.info({
            'version': '2.0.0',
            'features': 'episodic,semantic,procedural,compression,s3'
        })


# Global metrics instance
memory_metrics = MemoryMetrics()


def record_operation(
    memory_type: str,
    operation: str,
    status: str = "success",
    duration: float = None
) -> None:
    """
    Convenience function to record an operation.
    
    Args:
        memory_type: Type of memory (episodic, semantic, procedural)
        operation: Operation name (add, search, clear, etc.)
        status: Operation status (success, error, fallback)
        duration: Operation duration in seconds
    """
    memory_metrics.operations_total.labels(
        memory_type=memory_type,
        operation=operation,
        status=status
    ).inc()
    
    if duration is not None:
        memory_metrics.operation_duration.labels(
            memory_type=memory_type,
            operation=operation
        ).observe(duration)


def record_cache_access(memory_type: str, hit: bool) -> None:
    """Record a cache access."""
    if hit:
        memory_metrics.cache_hits.labels(memory_type=memory_type).inc()
    else:
        memory_metrics.cache_misses.labels(memory_type=memory_type).inc()


def record_circuit_breaker_state(component: str, state: str) -> None:
    """
    Record circuit breaker state.
    
    Args:
        component: Component name (redis, vector, etc.)
        state: State (closed=0, open=1, half-open=2)
    """
    state_map = {"closed": 0, "open": 1, "half-open": 2}
    memory_metrics.circuit_breaker_state.labels(
        component=component
    ).set(state_map.get(state, 0))


def record_health_status(component: str, healthy: bool) -> None:
    """Record health check status."""
    memory_metrics.health_check_status.labels(
        component=component
    ).set(1 if healthy else 0)
