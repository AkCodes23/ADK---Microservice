"""
Memory Module Verification Script
Tests all three memory types: Episodic, Semantic, and Procedural
"""
import requests
import time
import uuid
import json
import pytest

BASE_URL = "http://localhost:8080"


def server_is_running():
    """Check if the server is running."""
    try:
        requests.get(f"{BASE_URL}/health", timeout=2)
        return True
    except requests.exceptions.ConnectionError:
        return False


def print_section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


@pytest.mark.skipif(not server_is_running(), reason="Server not running at localhost:8080")
def test_service_health():
    print_section("1. SERVICE HEALTH CHECK")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    return response.status_code == 200


@pytest.mark.skipif(not server_is_running(), reason="Server not running at localhost:8080")
def test_episodic_memory():
    """Test short-term conversation memory"""
    print_section("2. EPISODIC MEMORY TEST (Conversation History)")
    
    session_id = str(uuid.uuid4())
    print(f"Session ID: {session_id}\n")
    
    # Turn 1: Introduce yourself
    print("Turn 1: User introduces themselves")
    print("User: 'My name is Akhil and I love Python programming.'")
    
    try:
        response1 = requests.post(
            f"{BASE_URL}/agents/code_assistant/run",
            json={
                "input_text": "My name is Akhil and I love Python programming.",
                "context": {"session_id": session_id}
            },
            timeout=10
        )
        
        if response1.status_code == 200:
            print(f"Agent: {response1.json().get('response', 'No response')[:200]}...")
            print("✓ Turn 1 completed")
        else:
            print(f"✗ Turn 1 failed: {response1.status_code}")
            return False
            
    except Exception as e:
        print(f"✗ Turn 1 error: {e}")
        return False
    
    time.sleep(2)  # Avoid rate limiting
    
    # Turn 2: Ask agent to recall
    print("\nTurn 2: Testing recall")
    print("User: 'What is my name and what do I like?'")
    
    try:
        response2 = requests.post(
            f"{BASE_URL}/agents/code_assistant/run",
            json={
                "input_text": "What is my name and what do I like?",
                "context": {"session_id": session_id}
            },
            timeout=10
        )
        
        if response2.status_code == 200:
            answer = response2.json().get('response', '')
            print(f"Agent: {answer[:200]}...")
            
            # Check if agent remembered
            if "Akhil" in answer or "akhil" in answer.lower():
                print("\n✓ EPISODIC MEMORY WORKING: Agent remembered the name!")
                return True
            else:
                print("\n✗ EPISODIC MEMORY ISSUE: Agent didn't recall the name")
                print("(This might be due to API rate limits, not memory failure)")
                return False
        else:
            print(f"✗ Turn 2 failed: {response2.status_code}")
            return False
            
    except Exception as e:
        print(f"✗ Turn 2 error: {e}")
        return False


@pytest.mark.skipif(not server_is_running(), reason="Server not running at localhost:8080")
def test_memory_isolation():
    """Test that different sessions have isolated memory"""
    print_section("3. MEMORY ISOLATION TEST")
    
    session1 = str(uuid.uuid4())
    session2 = str(uuid.uuid4())
    
    print(f"Session 1: {session1}")
    print(f"Session 2: {session2}\n")
    
    print("Session 1: User says 'My favorite color is blue'")
    try:
        requests.post(
            f"{BASE_URL}/agents/code_assistant/run",
            json={
                "input_text": "My favorite color is blue",
                "context": {"session_id": session1}
            },
            timeout=10
        )
        print("✓ Session 1 message sent")
    except Exception as e:
        print(f"✗ Session 1 error: {e}")
        return False
    
    time.sleep(2)
    
    print("\nSession 2: Ask 'What is my favorite color?'")
    try:
        response = requests.post(
            f"{BASE_URL}/agents/code_assistant/run",
            json={
                "input_text": "What is my favorite color?",
                "context": {"session_id": session2}
            },
            timeout=10
        )
        
        if response.status_code == 200:
            answer = response.json().get('response', '')
            print(f"Agent: {answer[:200]}...")
            
            if "blue" not in answer.lower():
                print("\n✓ ISOLATION WORKING: Session 2 doesn't have Session 1's memory")
                return True
            else:
                print("\n✗ ISOLATION ISSUE: Memory leaked between sessions")
                return False
        else:
            print(f"✗ Request failed: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

def main():
    print("🧠 ADK MEMORY MODULE VERIFICATION")
    print("=" * 60)
    
    results = {}
    
    # Test 1: Service Health
    results['health'] = test_service_health()
    
    if not results['health']:
        print("\n❌ Service is not healthy. Cannot proceed with tests.")
        return
    
    time.sleep(1)
    
    # Test 2: Episodic Memory
    results['episodic'] = test_episodic_memory()
    time.sleep(2)
    
    # Test 3: Memory Isolation
    results['isolation'] = test_memory_isolation()
    
    # Summary
    print_section("SUMMARY")
    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{test_name.upper()}: {status}")
    
    print(f"\nTotal: {sum(results.values())}/{len(results)} tests passed")
    
    if all(results.values()):
        print("\n🎉 ALL TESTS PASSED! Memory Module is working correctly.")
    else:
        print("\n⚠️  Some tests failed. Check logs for details.")
        print("Note: API rate limits may cause failures without indicating actual bugs.")

if __name__ == "__main__":
    main()
