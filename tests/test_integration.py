import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


class TestAPIEndpoints:
    
    def test_root_endpoint(self):
        """Test root endpoint returns service info."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["service"] == "Google ADK Microservice"
        assert data["version"] == "2.1.0"
        assert "agents" in data
        assert "registered_agents" in data  # New field from registry
    
    def test_health_endpoint(self):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "agents_loaded" in data
        assert "uptime_seconds" in data
    
    def test_list_agents(self):
        """Test listing all agents."""
        response = client.get("/agents")
        assert response.status_code == 200
        data = response.json()
        assert "agents" in data
        assert isinstance(data["agents"], list)
    
    def test_get_agent_info(self):
        """Test getting agent information."""
        # First get list of agents
        agents_response = client.get("/agents")
        agents = agents_response.json()["agents"]
        
        if agents:
            # Test getting info for first agent
            agent_name = agents[0]
            response = client.get(f"/agents/{agent_name}")
            assert response.status_code == 200
            data = response.json()
            assert data["name"] == agent_name
            assert "description" in data
            assert "model" in data
    
    def test_get_nonexistent_agent_info(self):
        """Test getting info for non-existent agent."""
        response = client.get("/agents/nonexistent")
        assert response.status_code == 404
    
    def test_run_agent(self):
        """Test running an agent."""
        # Get available agents
        agents_response = client.get("/agents")
        agents = agents_response.json()["agents"]
        
        if agents:
            agent_name = agents[0]
            response = client.post(
                f"/agents/{agent_name}/run",
                json={"input_text": "Hello, test!"}
            )
            assert response.status_code == 200
            data = response.json()
            assert data["agent_name"] == agent_name
            assert "response" in data
            assert data["status"] == "success"
    
    def test_run_nonexistent_agent(self):
        """Test running a non-existent agent."""
        response = client.post(
            "/agents/nonexistent/run",
            json={"input_text": "test"}
        )
        assert response.status_code == 404


class TestSessionManagement:
    
    def test_create_session(self):
        """Test creating a new session."""
        response = client.post("/sessions", json={})
        assert response.status_code == 200
        data = response.json()
        assert "session_id" in data
        assert "created_at" in data
        assert data["message_count"] == 0
    
    def test_get_session(self):
        """Test getting session information."""
        # Create a session first
        create_response = client.post("/sessions", json={})
        session_id = create_response.json()["session_id"]
        
        # Get session info
        response = client.get(f"/sessions/{session_id}")
        assert response.status_code == 200
        data = response.json()
        assert data["session_id"] == session_id
    
    def test_list_sessions(self):
        """Test listing all sessions."""
        response = client.get("/sessions")
        assert response.status_code == 200
        data = response.json()
        assert "sessions" in data
    
    def test_delete_session(self):
        """Test deleting a session."""
        # Create a session first
        create_response = client.post("/sessions", json={})
        session_id = create_response.json()["session_id"]
        
        # Delete it
        response = client.delete(f"/sessions/{session_id}")
        assert response.status_code == 200
        
        # Verify it's deleted
        get_response = client.get(f"/sessions/{session_id}")
        assert get_response.status_code == 404
    
    def test_run_agent_with_session(self):
        """Test running an agent with session continuity."""
        # Create session
        session_response = client.post("/sessions", json={})
        session_id = session_response.json()["session_id"]
        
        # Get available agents
        agents_response = client.get("/agents")
        agents = agents_response.json()["agents"]
        
        if agents:
            agent_name = agents[0]
            # Run agent with session
            response = client.post(
                f"/agents/{agent_name}/run",
                json={
                    "input_text": "Hello!",
                    "session_id": session_id
                }
            )
            assert response.status_code == 200
            data = response.json()
            assert data["session_id"] == session_id
            
            # Check session has messages
            session_info = client.get(f"/sessions/{session_id}")
            assert session_info.json()["message_count"] == 2  # user + assistant


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
