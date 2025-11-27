"""Simple Memory Test"""
import requests
import uuid
import time

BASE_URL = "http://localhost:8080"
session_id = str(uuid.uuid4())

print("Testing Memory Module...")
print(f"Session ID: {session_id}\n")

# Test 1
print("=" * 50)
print("TEST 1: Teaching the agent a fact")
print("=" * 50)
print("Sending: 'My name is Akhil'")

try:
    r1 = requests.post(
        f"{BASE_URL}/agents/code_assistant/run",
        json={"input_text": "My name is Akhil", "context": {"session_id": session_id}},
        timeout=15
    )
    print(f"Status: {r1.status_code}")
    if r1.status_code == 200:
        print(f"Response: {r1.json().get('response', 'No response')[:150]}")
    else:
        print(f"Error: {r1.text}")
except Exception as e:
    print(f"Error: {e}")


print("\nWaiting 3 seconds...")
time.sleep(3)

# Test 2
print("\n" + "=" * 50)
print("TEST 2: Asking agent to recall")
print("=" * 50)
print("Sending: 'What is my name?'")

try:
    r2 = requests.post(
        f"{BASE_URL}/agents/code_assistant/run",
        json={"input_text": "What is my name?", "context": {"session_id": session_id}},
        timeout=15
    )
    print(f"Status: {r2.status_code}")
    if r2.status_code == 200:
        response = r2.json().get('response', '')
        print(f"Response: {response[:150]}")
        
        if "Akhil" in response:
            print("\n✅ SUCCESS! Agent remembered the name!")
        else:
            print("\n❌ Agent did not recall the name")
    else:
        print(f"Error: {r2.text}")
except Exception as e:
    print(f"Error: {e}")

print("\n" + "=" * 50)
print("Test complete")
