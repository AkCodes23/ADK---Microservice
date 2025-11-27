"""Test direct agent execution without Runner"""
from google.adk import Agent
import traceback

try:
    # Create agent
    agent = Agent(
        name='test',
        model='gemini-2.0-flash-exp',
        instruction='You are a helpful assistant'
    )
    
    print("Agent created successfully")
    print(f"Agent type: {type(agent)}")
    print(f"Agent name: {agent.name}")
    
    # List all public methods
    methods = [m for m in dir(agent) if not m.startswith('_') and callable(getattr(agent, m))]
    print(f"\nAgent methods: {methods}")
    
    # Try different ways to execute
    print("\n=== Testing execution methods ===")
    
    # Method 1: Check if there's a send or query method
    if hasattr(agent, 'send'):
        print("Trying agent.send()...")
        response = agent.send("Hello")
        print(f"Response: {response}")
    
    # Method 2: Check for generate method  
    if hasattr(agent, 'generate'):
        print("Trying agent.generate()...")
        response = agent.generate("Hello")
        print(f"Response: {response}")
        
    # Method 3: Check for __call__
    if callable(agent):
        print("Trying agent()...")
        response = agent("Hello")
        print(f"Response: {response}")
        
except Exception as e:
    print(f"\nError: {type(e).__name__}: {str(e)}")
    traceback.print_exc()
