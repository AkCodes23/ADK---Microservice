"""
Memory module for ADK Microservice.
Provides production-grade episodic, semantic, and procedural memory.
"""

from app.memory.base import MemoryProvider, BatchMemoryProvider, CacheableMemoryProvider
from app.memory.short_term import RedisMemory, RedisMemoryFactory, redis_connection_manager
from app.memory.procedural import ProceduralMemory
from app.memory.compression import MemoryCompressor, compress_if_needed, estimate_tokens
from app.memory.metrics import memory_metrics

# Optional ChromaDB imports (may not be available on Python 3.14+)
try:
    from app.memory.long_term import VectorMemory, VectorMemoryFactory, CHROMADB_AVAILABLE
except ImportError:
    VectorMemory = None
    VectorMemoryFactory = None
    CHROMADB_AVAILABLE = False

# Manager imports
from app.memory.manager import MemoryManager, MemoryManagerFactory

__all__ = [
    # Base classes
    "MemoryProvider",
    "BatchMemoryProvider",
    "CacheableMemoryProvider",
    
    # Short-term (Redis)
    "RedisMemory",
    "RedisMemoryFactory",
    "redis_connection_manager",
    
    # Long-term (Vector - optional)
    "VectorMemory",
    "VectorMemoryFactory",
    "CHROMADB_AVAILABLE",
    
    # Procedural
    "ProceduralMemory",
    
    # Manager
    "MemoryManager",
    "MemoryManagerFactory",
    
    # Compression
    "MemoryCompressor",
    "compress_if_needed",
    "estimate_tokens",
    
    # Metrics
    "memory_metrics",
]
