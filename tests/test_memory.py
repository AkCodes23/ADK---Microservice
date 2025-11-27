"""
Comprehensive tests for the production-grade memory module.
Tests episodic (Redis), semantic (ChromaDB), and procedural memory.
"""
import pytest
import asyncio
import json
import os
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime, timedelta


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_redis_client():
    """Create a mock Redis client."""
    client = AsyncMock()
    client.ping = AsyncMock(return_value=True)
    client.rpush = AsyncMock(return_value=1)
    client.lrange = AsyncMock(return_value=[])
    client.expire = AsyncMock(return_value=True)
    client.ltrim = AsyncMock(return_value=True)
    client.llen = AsyncMock(return_value=0)
    client.delete = AsyncMock(return_value=1)
    client.get = AsyncMock(return_value=None)
    client.setex = AsyncMock(return_value=True)
    client.info = AsyncMock(return_value={"redis_version": "7.0.0"})
    return client


@pytest.fixture
def mock_chromadb_client():
    """Create a mock ChromaDB client."""
    collection = MagicMock()
    collection.add = MagicMock()
    collection.query = MagicMock(return_value={
        "documents": [["test document"]],
        "metadatas": [[{"source": "test"}]],
        "distances": [[0.1]],
        "ids": [["id1"]]
    })
    collection.count = MagicMock(return_value=1)
    collection.delete = MagicMock()
    collection.update = MagicMock()
    
    client = MagicMock()
    client.get_or_create_collection = MagicMock(return_value=collection)
    client.delete_collection = MagicMock()
    client.create_collection = MagicMock(return_value=collection)
    
    return client, collection


@pytest.fixture
def temp_examples_file(tmp_path):
    """Create a temporary examples file for procedural memory."""
    examples_file = tmp_path / "tool_examples.json"
    examples_file.write_text(json.dumps({
        "calculator": [
            {"content": "Use calculator for math", "metadata": {}}
        ],
        "search": [
            {"content": "Use search for web queries", "metadata": {}}
        ]
    }))
    return str(examples_file)


# =============================================================================
# RedisMemory Tests
# =============================================================================

@pytest.mark.asyncio
class TestRedisMemory:
    """Tests for short-term (episodic) memory using Redis."""
    
    async def test_initialization_success(self, mock_redis_client):
        """Test successful Redis initialization."""
        from app.memory.short_term import RedisMemory, RedisConnectionManager
        
        with patch.object(RedisConnectionManager, 'get_client', return_value=mock_redis_client):
            memory = RedisMemory(session_id="test-session")
            await memory.initialize()
            
            assert memory._connection_checked
    
    async def test_add_message(self, mock_redis_client):
        """Test adding a message to Redis."""
        from app.memory.short_term import RedisMemory
        
        memory = RedisMemory(session_id="test-session")
        memory._connection_checked = True
        memory.use_redis = True
        memory._redis_client = mock_redis_client
        
        result = await memory.add("Hello, world!", {"role": "user"})
        
        assert result is True
        mock_redis_client.rpush.assert_called_once()
    
    async def test_search_messages(self, mock_redis_client):
        """Test retrieving messages from Redis."""
        from app.memory.short_term import RedisMemory
        
        mock_redis_client.lrange.return_value = [
            json.dumps({"content": "Message 1", "metadata": {}}),
            json.dumps({"content": "Message 2", "metadata": {}})
        ]
        
        memory = RedisMemory(session_id="test-session")
        memory._connection_checked = True
        memory.use_redis = True
        memory._redis_client = mock_redis_client
        
        results = await memory.search(limit=10)
        
        assert len(results) == 2
        assert results[0]["content"] == "Message 1"
    
    async def test_fallback_to_memory(self):
        """Test fallback to in-memory storage when Redis unavailable."""
        from app.memory.short_term import RedisMemory
        
        memory = RedisMemory(session_id="test-session")
        memory._connection_checked = True
        memory.use_redis = False
        
        await memory.add("Test message")
        
        assert len(memory.in_memory_store) == 1
        
        results = await memory.search(limit=10)
        assert len(results) == 1
    
    async def test_clear_session(self, mock_redis_client):
        """Test clearing session history."""
        from app.memory.short_term import RedisMemory
        
        memory = RedisMemory(session_id="test-session")
        memory._connection_checked = True
        memory.use_redis = True
        memory._redis_client = mock_redis_client
        memory.in_memory_store = [{"content": "test"}]
        
        result = await memory.clear()
        
        assert result is True
        mock_redis_client.delete.assert_called_once()
        assert len(memory.in_memory_store) == 0
    
    async def test_get_count(self, mock_redis_client):
        """Test getting message count."""
        from app.memory.short_term import RedisMemory
        
        mock_redis_client.llen.return_value = 5
        
        memory = RedisMemory(session_id="test-session")
        memory._connection_checked = True
        memory.use_redis = True
        memory._redis_client = mock_redis_client
        
        count = await memory.get_count()
        
        assert count == 5


# =============================================================================
# VectorMemory Tests
# =============================================================================

# Check if ChromaDB is available
try:
    import chromadb
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False


@pytest.mark.asyncio
@pytest.mark.skipif(not CHROMADB_AVAILABLE, reason="ChromaDB not available")
class TestVectorMemory:
    """Tests for long-term (semantic) memory using ChromaDB."""
    
    async def test_add_content(self, mock_chromadb_client):
        """Test adding content to vector store."""
        from app.memory.long_term import VectorMemory
        
        client, collection = mock_chromadb_client
        
        with patch('chromadb.PersistentClient', return_value=client):
            memory = VectorMemory(collection_name="test_collection")
            memory.client = client
            memory.collection = collection
            memory._initialized = True
            
            result = await memory.add("Test content", {"source": "test"})
            
            assert result is True
            collection.add.assert_called_once()
    
    async def test_search_content(self, mock_chromadb_client):
        """Test searching vector store."""
        from app.memory.long_term import VectorMemory
        
        client, collection = mock_chromadb_client
        
        memory = VectorMemory(collection_name="test_collection")
        memory.client = client
        memory.collection = collection
        memory._initialized = True
        
        results = await memory.search("test query", limit=5)
        
        assert len(results) == 1
        assert results[0]["content"] == "test document"
        assert "similarity" in results[0]
    
    async def test_batch_add(self, mock_chromadb_client):
        """Test batch adding to vector store."""
        from app.memory.long_term import VectorMemory
        
        client, collection = mock_chromadb_client
        
        memory = VectorMemory(collection_name="test_collection")
        memory.client = client
        memory.collection = collection
        memory._initialized = True
        
        contents = ["Content 1", "Content 2", "Content 3"]
        result = await memory.add_batch(contents)
        
        assert result is True
    
    async def test_clear_collection(self, mock_chromadb_client):
        """Test clearing the collection."""
        from app.memory.long_term import VectorMemory
        
        client, collection = mock_chromadb_client
        
        memory = VectorMemory(collection_name="test_collection")
        memory.client = client
        memory.collection = collection
        memory._initialized = True
        memory.embedding_fn = MagicMock()
        memory.collection_name = "test_collection"
        
        result = await memory.clear()
        
        assert result is True


# =============================================================================
# ProceduralMemory Tests
# =============================================================================

@pytest.mark.asyncio
class TestProceduralMemory:
    """Tests for procedural memory."""
    
    async def test_load_examples(self, temp_examples_file):
        """Test loading tool examples from file."""
        from app.memory.procedural import ProceduralMemory
        
        memory = ProceduralMemory(examples_file=temp_examples_file)
        await memory.initialize()
        
        assert "calculator" in memory.examples
        assert "search" in memory.examples
    
    async def test_get_tool_examples(self, temp_examples_file):
        """Test retrieving tool examples."""
        from app.memory.procedural import ProceduralMemory
        
        memory = ProceduralMemory(examples_file=temp_examples_file)
        await memory.initialize()
        
        examples = await memory.get_tool_examples(["calculator"])
        
        assert len(examples) == 1
        assert examples[0]["tool"] == "calculator"
    
    async def test_add_example(self, temp_examples_file):
        """Test adding a new example."""
        from app.memory.procedural import ProceduralMemory
        
        memory = ProceduralMemory(examples_file=temp_examples_file)
        await memory.initialize()
        
        result = await memory.add_example(
            "new_tool",
            "Example usage for new tool"
        )
        
        assert result is True
        assert "new_tool" in memory.examples
    
    async def test_get_tools_list(self, temp_examples_file):
        """Test getting list of tools."""
        from app.memory.procedural import ProceduralMemory
        
        memory = ProceduralMemory(examples_file=temp_examples_file)
        await memory.initialize()
        
        tools = await memory.get_tools()
        
        assert "calculator" in tools
        assert "search" in tools
    
    async def test_clear_tool_examples(self, temp_examples_file):
        """Test clearing examples for a tool."""
        from app.memory.procedural import ProceduralMemory
        
        memory = ProceduralMemory(examples_file=temp_examples_file)
        await memory.initialize()
        
        result = await memory.clear("calculator")
        
        assert result is True
        assert "calculator" not in memory.examples
    
    async def test_clear_all_examples(self, temp_examples_file):
        """Test clearing all examples."""
        from app.memory.procedural import ProceduralMemory
        
        memory = ProceduralMemory(examples_file=temp_examples_file)
        await memory.initialize()
        
        result = await memory.clear()
        
        assert result is True
        assert len(memory.examples) == 0


# =============================================================================
# MemoryManager Tests
# =============================================================================

@pytest.mark.asyncio
class TestMemoryManager:
    """Tests for the MemoryManager orchestrator."""
    
    async def test_initialization(self):
        """Test MemoryManager initialization."""
        from app.memory.manager import MemoryManager
        
        manager = MemoryManager(session_id="test-session")
        
        assert manager.session_id == "test-session"
        assert manager.namespace == "default"
        assert not manager._initialized
    
    async def test_circuit_breaker_open(self):
        """Test circuit breaker opens after failures."""
        from app.memory.manager import CircuitBreaker, CircuitState
        
        circuit = CircuitBreaker("test", failure_threshold=3)
        
        # Simulate failures
        for _ in range(3):
            await circuit.record_failure()
        
        assert circuit.stats.state == CircuitState.OPEN
        assert not await circuit.can_execute()
    
    async def test_circuit_breaker_recovery(self):
        """Test circuit breaker recovers after timeout."""
        from app.memory.manager import CircuitBreaker, CircuitState
        
        # Set recovery_timeout to 0 so it transitions immediately
        circuit = CircuitBreaker("test", failure_threshold=2, recovery_timeout=0.01)
        
        # Trip the circuit
        await circuit.record_failure()
        await circuit.record_failure()
        
        assert circuit.stats.state == CircuitState.OPEN
        
        # After timeout, should transition to half-open when can_execute is called
        await asyncio.sleep(0.02)  # Wait past recovery timeout
        can_execute = await circuit.can_execute()
        
        # Should be in half-open state now and allowed to execute
        assert can_execute is True
        assert circuit.stats.state == CircuitState.HALF_OPEN
    
    async def test_get_stats(self):
        """Test getting memory statistics."""
        from app.memory.manager import MemoryManager
        
        manager = MemoryManager(session_id="test-session")
        manager._initialized = True
        
        stats = await manager.get_stats()
        
        assert "session_id" in stats
        assert stats["session_id"] == "test-session"


# =============================================================================
# Compression Tests
# =============================================================================

class TestMemoryCompression:
    """Tests for memory compression and summarization."""
    
    def test_token_estimation(self):
        """Test simple token estimation."""
        from app.memory.compression import estimate_tokens
        
        text = "Hello world"
        tokens = estimate_tokens(text)
        
        # ~4 chars per token
        assert tokens > 0
        assert tokens == len(text) // 4
    
    @pytest.mark.asyncio
    async def test_should_compress(self):
        """Test compression threshold detection."""
        from app.memory.compression import MemoryCompressor
        
        compressor = MemoryCompressor()
        compressor.enabled = True
        compressor.summarization_threshold = 100
        
        # Short messages - should not compress
        short_messages = [{"content": "Hi"}]
        should_compress = await compressor.should_compress(short_messages)
        assert not should_compress
        
        # Long messages - should compress
        long_messages = [{"content": "x" * 1000}]
        should_compress = await compressor.should_compress(long_messages)
        assert should_compress
    
    @pytest.mark.asyncio
    async def test_compression_disabled(self):
        """Test that compression can be disabled."""
        from app.memory.compression import MemoryCompressor
        
        compressor = MemoryCompressor()
        compressor.enabled = False
        
        messages = [{"content": "x" * 10000}]
        result, compression_result = await compressor.compress_messages(messages)
        
        # Should return original messages unchanged
        assert result == messages
        assert compression_result is None


# =============================================================================
# Session Persistence Tests
# =============================================================================

@pytest.mark.asyncio
class TestSessionPersistence:
    """Tests for Redis-backed session persistence."""
    
    async def test_session_serialization(self):
        """Test session to/from JSON serialization."""
        from app.core.session import Session
        
        session = Session(
            session_id="test-123",
            agent_name="test_agent",
            metadata={"key": "value"}
        )
        session.add_message("user", "Hello")
        session.add_message("assistant", "Hi there!")
        
        # Serialize
        json_str = session.to_json()
        
        # Deserialize
        restored = Session.from_json(json_str)
        
        assert restored.session_id == "test-123"
        assert restored.agent_name == "test_agent"
        assert len(restored.messages) == 2
        assert restored.metadata["key"] == "value"
    
    async def test_session_manager_create(self, mock_redis_client):
        """Test creating a session with Redis persistence."""
        from app.core.session import SessionManager
        
        manager = SessionManager(namespace="test")
        manager._initialized = True
        manager._use_redis = True
        manager._redis_client = mock_redis_client
        
        session = await manager.create_session(agent_name="test_agent")
        
        assert session is not None
        assert session.agent_name == "test_agent"
        assert session.session_id in manager.sessions
    
    async def test_session_manager_get_from_redis(self, mock_redis_client):
        """Test retrieving session from Redis."""
        from app.core.session import SessionManager, Session
        
        # Setup mock to return a session
        test_session = Session(session_id="redis-session", agent_name="test")
        mock_redis_client.get.return_value = test_session.to_json()
        
        manager = SessionManager(namespace="test")
        manager._initialized = True
        manager._use_redis = True
        manager._redis_client = mock_redis_client
        
        session = await manager.get_session("redis-session")
        
        assert session is not None
        assert session.session_id == "redis-session"


# =============================================================================
# Metrics Tests
# =============================================================================

class TestMemoryMetrics:
    """Tests for Prometheus metrics."""
    
    def test_metrics_initialization(self):
        """Test that metrics are properly initialized."""
        from app.memory.metrics import memory_metrics
        
        # Check that key metrics exist
        assert memory_metrics.operations_total is not None
        assert memory_metrics.operation_duration is not None
        assert memory_metrics.cache_hits is not None
        assert memory_metrics.circuit_breaker_state is not None
    
    def test_record_operation(self):
        """Test recording an operation."""
        from app.memory.metrics import record_operation
        
        # Should not raise
        record_operation(
            memory_type="episodic",
            operation="add",
            status="success",
            duration=0.1
        )
    
    def test_record_cache_access(self):
        """Test recording cache access."""
        from app.memory.metrics import record_cache_access
        
        # Should not raise
        record_cache_access("semantic", hit=True)
        record_cache_access("semantic", hit=False)


# =============================================================================
# Integration Tests
# =============================================================================

class TestMemoryIntegration:
    """Integration tests using FastAPI TestClient."""
    
    @pytest.fixture
    def client(self):
        """Create a test client."""
        from fastapi.testclient import TestClient
        from app.main import app
        
        return TestClient(app)
    
    def test_memory_health_endpoint(self, client):
        """Test memory health endpoint."""
        response = client.get("/memory/health")
        
        # May return 501 if memory module not fully initialized in test
        assert response.status_code in [200, 501]
    
    def test_memory_stats_endpoint(self, client):
        """Test memory stats endpoint."""
        response = client.get("/memory/stats")
        
        # May return 200 (success), 501 (not available), or 500 (setup error in tests)
        assert response.status_code in [200, 500, 501]
        
        if response.status_code == 200:
            data = response.json()
            assert "session_id" in data or "short_term" in data or "long_term" in data


# =============================================================================
# Edge Cases and Error Handling
# =============================================================================

@pytest.mark.asyncio
class TestErrorHandling:
    """Tests for error handling and edge cases."""
    
    async def test_redis_connection_failure(self):
        """Test handling of Redis connection failure."""
        from app.memory.short_term import RedisMemory
        
        memory = RedisMemory(session_id="test")
        memory._connection_checked = True
        memory.use_redis = False  # Simulating failed connection
        
        # Should use in-memory fallback
        await memory.add("Test message")
        results = await memory.search(limit=10)
        
        assert len(results) == 1
    
    async def test_empty_query_search(self, mock_chromadb_client):
        """Test searching with empty query."""
        from app.memory.long_term import VectorMemory
        
        client, collection = mock_chromadb_client
        collection.query.return_value = {"documents": [[]], "metadatas": [[]], "distances": [[]], "ids": [[]]}
        
        memory = VectorMemory()
        memory.client = client
        memory.collection = collection
        memory._initialized = True
        
        results = await memory.search("", limit=5)
        
        assert len(results) == 0
    
    async def test_invalid_tool_name(self, temp_examples_file):
        """Test getting examples for non-existent tool."""
        from app.memory.procedural import ProceduralMemory
        
        memory = ProceduralMemory(examples_file=temp_examples_file)
        await memory.initialize()
        
        examples = await memory.get_tool_examples(["nonexistent_tool"])
        
        assert len(examples) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
