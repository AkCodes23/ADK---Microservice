import requests
import sys

def test_api():
    base_url = "http://localhost:8080"
    
    # Test Root
    try:
        resp = requests.get(f"{base_url}/")
        print(f"Root endpoint: {resp.status_code} - {resp.json()}")
    except Exception as e:
        print(f"Failed to connect to root: {e}")
        return

    # Test List Agents
    try:
        resp = requests.get(f"{base_url}/agents")
        print(f"List Agents: {resp.status_code} - {resp.json()}")
    except Exception as e:
        print(f"Failed to list agents: {e}")

    # Test Run Agent
    try:
        payload = {"input_text": "Hello, ADK!"}
        resp = requests.post(f"{base_url}/agents/research/run", json=payload)
        print(f"Run Agent: {resp.status_code} - {resp.json()}")
    except Exception as e:
        print(f"Failed to run agent: {e}")

if __name__ == "__main__":
    test_api()
