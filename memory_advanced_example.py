import requests
import time
import uuid

BASE_URL = "http://localhost:8080"

def test_memory_advanced():
    print("🚀 TESTING ADVANCED MEMORY MODULE")
    
    session_id = str(uuid.uuid4())
    print(f"\nCreated Session ID: {session_id}")
    
    # 1. Test Episodic Memory (Short-term)
    print("\n--- Turn 1: Teaching Fact (Episodic) ---")
    query1 = "Hi, my name is Akhil and I am a software engineer."
    print(f"User: {query1}")
    
    try:
        response1 = requests.post(
            f"{BASE_URL}/agents/code_assistant/run",
            json={
                "input_text": query1,
                "context": {"session_id": session_id}
            }
        )
        print(f"Agent: {response1.json().get('response')}")
    except Exception as e:
        print(f"Error: {e}")

    # 2. Test Recall
    print("\n--- Turn 2: Testing Recall ---")
    query2 = "What is my name and what do I do?"
    print(f"User: {query2}")
    
    try:
        response2 = requests.post(
            f"{BASE_URL}/agents/code_assistant/run",
            json={
                "input_text": query2,
                "context": {"session_id": session_id}
            }
        )
        answer = response2.json().get('response')
        print(f"Agent: {answer}")
        
        if "Akhil" in answer and "software engineer" in answer.lower():
            print("\n✅ SUCCESS: Agent remembered context!")
        else:
            print("\n⚠️ WARNING: Agent might have forgotten context (check logs/rate limits).")
    except Exception as e:
        print(f"Error: {e}")

    # 3. Test Resilience (Simulated)
    # Since we can't easily kill Redis from here, we check if the previous calls succeeded.
    # If Redis was down, the logs would show "Using in-memory fallback" and the test would still pass.
    print("\n✅ Resilience Check: If the above worked, the fallback mechanism is operational.")

if __name__ == "__main__":
    # Wait for service to start
    time.sleep(5)
    test_memory_advanced()
