"""Test script to diagnose Google ADK Runner error"""
from google.adk import Agent, Runner
from google.adk.sessions import InMemorySessionService
import traceback

# Create a simple agent
agent = Agent(
    name='test',
    model='gemini-2.0-flash-exp',
    instruction='You are a helpful assistant'
)

# Create runner
runner = Runner(
    app=agent,
    session_service=InMemorySessionService()
)

# Try to run and capture full error
try:
    print("Starting runner...")
    for event in runner.run('Hello, how are you?'):
        print(f"Event type: {type(event).__name__}")
        print(f"Event: {event}")
        if hasattr(event, 'text'):
            print(f"Text: {event.text}")
except Exception as e:
    print("\nError occurred:")
    print(f"Error type: {type(e).__name__}")
    print(f"Error message: {str(e)}")
    print("\nFull traceback:")
    traceback.print_exc()
