"""
Tests for the Agent Registry System.
"""
import pytest
from unittest.mock import MagicMock, patch
from app.core.registry import (
    AgentRegistry,
    AgentLoader,
    AgentCapability,
    AgentMetadata,
    AgentRegistration,
    register_agent,
    get_registry,
)


class TestAgentRegistry:
    """Test the AgentRegistry class."""
    
    def setup_method(self):
        """Reset registry before each test."""
        # Get fresh registry instance
        self.registry = get_registry()
        # Note: We don't clear in tests to avoid affecting other tests
    
    def test_singleton_pattern(self):
        """Test registry follows singleton pattern."""
        registry1 = get_registry()
        registry2 = get_registry()
        
        assert registry1 is registry2
    
    def test_register_agent(self):
        """Test registering an agent."""
        registry = get_registry()
        
        mock_agent = MagicMock()
        mock_agent.name = "test_singleton_agent"
        
        metadata = AgentMetadata(
            name="test_singleton_agent",
            description="Test agent",
            version="1.0.0",
            author="test",
            capabilities={AgentCapability.CHAT},
            tags=["test"]
        )
        
        # Register
        registry.register(
            name="test_singleton_agent",
            agent=mock_agent,
            factory=lambda: mock_agent,
            metadata=metadata
        )
        
        # Check registration
        assert "test_singleton_agent" in registry.list_agents()
    
    def test_get_agent(self):
        """Test retrieving a registered agent."""
        registry = get_registry()
        
        mock_agent = MagicMock()
        mock_agent.name = "retrieval_test_agent"
        
        registry.register(
            name="retrieval_test_agent",
            agent=mock_agent,
            factory=lambda: mock_agent
        )
        
        retrieved = registry.get("retrieval_test_agent")
        assert retrieved is not None
    
    def test_get_nonexistent_agent(self):
        """Test getting non-existent agent returns None."""
        registry = get_registry()
        
        result = registry.get("nonexistent_agent_xyz")
        assert result is None
    
    def test_list_agents(self):
        """Test listing all registered agents."""
        registry = get_registry()
        agents = registry.list_agents()
        
        assert isinstance(agents, list)
    
    def test_find_by_capability(self):
        """Test finding agents by capability."""
        registry = get_registry()
        
        mock_agent = MagicMock()
        mock_agent.name = "capability_test_agent"
        
        metadata = AgentMetadata(
            name="capability_test_agent",
            description="Test",
            capabilities={AgentCapability.REASONING}
        )
        
        registry.register(
            name="capability_test_agent",
            agent=mock_agent,
            factory=lambda: mock_agent,
            metadata=metadata
        )
        
        agents = registry.find_by_capability(AgentCapability.REASONING)
        assert "capability_test_agent" in agents
    
    def test_find_by_tag(self):
        """Test finding agents by tag."""
        registry = get_registry()
        
        mock_agent = MagicMock()
        mock_agent.name = "tag_test_agent"
        
        metadata = AgentMetadata(
            name="tag_test_agent",
            description="Test",
            tags=["unique_test_tag"]
        )
        
        registry.register(
            name="tag_test_agent",
            agent=mock_agent,
            factory=lambda: mock_agent,
            metadata=metadata
        )
        
        agents = registry.find_by_tag("unique_test_tag")
        assert "tag_test_agent" in agents
    
    def test_get_metadata(self):
        """Test retrieving agent metadata."""
        registry = get_registry()
        
        mock_agent = MagicMock()
        
        metadata = AgentMetadata(
            name="metadata_test_agent",
            description="A test agent",
            version="2.0.0",
            author="tester"
        )
        
        registry.register(
            name="metadata_test_agent",
            agent=mock_agent,
            factory=lambda: mock_agent,
            metadata=metadata
        )
        
        retrieved_meta = registry.get_metadata("metadata_test_agent")
        
        assert retrieved_meta is not None
        assert retrieved_meta.description == "A test agent"
        assert retrieved_meta.version == "2.0.0"


class TestAgentMetadata:
    """Test the AgentMetadata class."""
    
    def test_metadata_creation(self):
        """Test creating metadata."""
        metadata = AgentMetadata(
            name="test",
            description="Test agent",
            version="1.0.0",
            author="developer",
            capabilities={AgentCapability.CHAT, AgentCapability.REASONING},
            tags=["test", "example"]
        )
        
        assert metadata.name == "test"
        assert metadata.version == "1.0.0"
        assert len(metadata.capabilities) == 2
        assert len(metadata.tags) == 2
    
    def test_metadata_defaults(self):
        """Test metadata default values."""
        metadata = AgentMetadata(
            name="minimal",
            description="Minimal agent"
        )
        
        assert metadata.version == "1.0.0"
        assert metadata.capabilities == set()
        assert metadata.tags == []
    
    def test_metadata_to_dict(self):
        """Test metadata serialization."""
        metadata = AgentMetadata(
            name="test",
            description="Test",
            capabilities={AgentCapability.CODE_GENERATION}
        )
        
        result = metadata.to_dict()
        
        assert result["name"] == "test"
        assert "code_generation" in result["capabilities"]


class TestAgentRegistration:
    """Test the AgentRegistration class."""
    
    def test_registration_creation(self):
        """Test creating a registration."""
        mock_agent = MagicMock()
        factory = lambda: mock_agent
        
        registration = AgentRegistration(
            agent=mock_agent,
            factory=factory,
            metadata=AgentMetadata(
                name="test",
                description="Test"
            )
        )
        
        assert registration.agent is mock_agent
        assert registration.factory is factory
        assert registration.metadata is not None


class TestAgentCapability:
    """Test the AgentCapability enum."""
    
    def test_all_capabilities_exist(self):
        """Test all expected capabilities are defined."""
        expected = [
            "CHAT", "REASONING", "CODE_GENERATION", "DATA_ANALYSIS",
            "WEB_SEARCH", "FILE_OPERATIONS", "MULTI_AGENT", "MEMORY"
        ]
        
        for cap in expected:
            assert hasattr(AgentCapability, cap)
    
    def test_capability_values(self):
        """Test capability string values."""
        assert AgentCapability.CHAT.value == "chat"
        assert AgentCapability.REASONING.value == "reasoning"


class TestRegisterAgentDecorator:
    """Test the register_agent decorator."""
    
    def test_decorator_with_name(self):
        """Test decorator with explicit name."""
        @register_agent(name="decorated_agent_test")
        class TestAgentClass:
            name = "decorated_agent_test"
        
        # Should be registered (decorator registers on class definition)
        registry = get_registry()
        # Note: The decorator creates a factory, actual agent may not be instantiated
    
    def test_decorator_with_capabilities(self):
        """Test decorator with capabilities."""
        @register_agent(
            name="capable_decorated_agent",
            capabilities={AgentCapability.CHAT}
        )
        class CapableAgent:
            name = "capable_decorated_agent"


class TestAgentLoader:
    """Test the AgentLoader class."""
    
    def test_loader_initialization(self):
        """Test loader initializes with registry."""
        registry = get_registry()
        loader = AgentLoader(registry)
        
        assert loader.registry is registry
    
    def test_loader_with_registry(self):
        """Test loader works with registry."""
        # This tests the actual agent loading
        registry = get_registry()
        loader = AgentLoader(registry)
        
        # The agents should already be loaded from app startup
        # Just verify the loader works with the registry
        agents = registry.list_agents()
        assert isinstance(agents, list)


class TestCapabilityStringConversion:
    """Test capability string to enum conversion."""
    
    def test_string_to_capability(self):
        """Test converting strings to capabilities."""
        from app.core.registry import AgentCapability
        
        # Test direct enum value match
        assert AgentCapability("chat") == AgentCapability.CHAT
        assert AgentCapability("reasoning") == AgentCapability.REASONING
    
    def test_capability_in_list(self):
        """Test capabilities work in lists."""
        caps = [AgentCapability.CHAT, AgentCapability.REASONING]
        
        assert AgentCapability.CHAT in caps
        assert AgentCapability.DATA_ANALYSIS not in caps


class TestRegistryThreadSafety:
    """Test registry thread safety."""
    
    def test_concurrent_access(self):
        """Test registry handles concurrent access."""
        import threading
        
        registry = get_registry()
        results = []
        
        def access_registry():
            try:
                agents = registry.list_agents()
                results.append(len(agents))
            except Exception as e:
                results.append(f"error: {e}")
        
        threads = [threading.Thread(target=access_registry) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        # All should succeed
        assert all(isinstance(r, int) for r in results)
