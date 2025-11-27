"""Comprehensive test of all ADK agents"""
import requests
import json
import time
import pytest

BASE_URL = "http://localhost:8080"


def server_is_running():
    """Check if the server is running."""
    try:
        requests.get(f"{BASE_URL}/health", timeout=2)
        return True
    except requests.exceptions.ConnectionError:
        return False


@pytest.mark.skipif(not server_is_running(), reason="Server not running at localhost:8080")
def test_health():
    """Test health endpoint"""
    print("=" * 60)
    print("TESTING HEALTH ENDPOINT")
    print("=" * 60)
    response = requests.get(f"{BASE_URL}/health")
    data = response.json()
    print(f"Status Code: {response.status_code}")
    print(f"Agents Loaded: {data.get('agents_loaded')}")
    print(f"Status: {data.get('status')}")
    return response.status_code == 200 and data.get('agents_loaded') == 22


@pytest.mark.skipif(not server_is_running(), reason="Server not running at localhost:8080")
def test_agents_list():
    """Test listing all agents"""
    print("\n" + "=" * 60)
    print("TESTING AGENT LISTING")
    print("=" * 60)
    response = requests.get(f"{BASE_URL}/agents")
    data = response.json()
    agents = data.get('agents', [])
    print(f"Total Agents: {len(agents)}")
    print(f"Agents: {', '.join(agents[:5])}... (showing first 5)")
    return len(agents) == 22


@pytest.mark.skipif(not server_is_running(), reason="Server not running at localhost:8080")
def test_sample_agents():
    """Test sample agents from each category"""
    print("\n" + "=" * 60)
    print("TESTING AGENT EXECUTION (Sample from each category)")
    print("=" * 60)
    
    test_cases = [
        ("prompt_engineer", "Optimize: explain quantum computing"),
        ("creative_writer", "Write a haiku about technology"),
        ("tech_support", "My code has a bug"),
        ("rag_architect", "Best vector database?"),
        ("regex_expert", "Regex for US phone numbers")
    ]
    
    results = []
    for agent_name, query in test_cases:
        try:
            print(f"\nTesting: {agent_name}")
            print(f"Query: {query}")
            
            response = requests.post(
                f"{BASE_URL}/agents/{agent_name}/run",
                json={"input_text": query},
                timeout=30
            )
            
            data = response.json()
            status = response.status_code
            response_text = data.get('response', '')
            
            # Check if response is actual content (not error)
            is_valid = (
                status == 200 and 
                len(response_text) > 50 and
                not response_text.startswith('Error:')
            )
            
            print(f"Status: {status}")
            print(f"Response Length: {len(response_text)} chars")
            print(f"Valid Response: {'✓' if is_valid else '✗'}")
            
            if not is_valid:
                print(f"Response Preview: {response_text[:200]}")
            
            results.append({
                'agent': agent_name,
                'status': status,
                'valid': is_valid,
                'response_length': len(response_text)
            })
            
            time.sleep(2)  # Rate limiting
            
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({
                'agent': agent_name,
                'status': 'error',
                'valid': False,
                'error': str(e)
            })
    
    return results

def main():
    print("\n" + "🚀" + " ADK MICROSERVICE COMPREHENSIVE TEST " + "🚀")
    
    # Test 1: Health
    health_ok = test_health()
    
    # Test 2: Agent Listing
    listing_ok = test_agents_list()
    
    # Test 3: Sample Agent Execution
    execution_results = test_sample_agents()
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    print(f"Health Check: {'✓ PASS' if health_ok else '✗ FAIL'}")
    print(f"Agent Listing: {'✓ PASS' if listing_ok else '✗ FAIL'}")
    
    valid_agents = sum(1 for r in execution_results if r.get('valid'))
    total_agents = len(execution_results)
    print(f"Agent Execution: {valid_agents}/{total_agents} agents returned valid responses")
    
    if valid_agents < total_agents:
        print("\nFailed Agents:")
        for r in execution_results:
            if not r.get('valid'):
                print(f"  - {r['agent']}: {r.get('error', 'Invalid response')}")
    
    overall = health_ok and listing_ok and (valid_agents == total_agents)
    print(f"\nOVERALL: {'✅ ALL TESTS PASSED' if overall else '⚠️ SOME TESTS FAILED'}")
    
    return overall

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
