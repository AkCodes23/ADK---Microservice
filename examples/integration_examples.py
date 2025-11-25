"""
Integration Examples for ADK Microservice
Demonstrates how to integrate the ADK service into your applications.
"""

# Example 1: Simple Question/Answer
def example_simple_qa():
    """Simple one-off question to an agent."""
    from client import ask_agent
    
    response = ask_agent("researcher", "What is machine learning?")
    print(f"Answer: {response}")


# Example 2: Using the Client
def example_with_client():
    """Using the full client for multiple operations."""
    from client import ADKClient
    
    # Initialize client
    client = ADKClient("http://localhost:8080")
    
    # Check service health
    health = client.health_check()
    print(f"Service status: {health['status']}")
    
    # List available agents
    agents = client.list_agents()
    print(f"Available agents: {agents}")
    
    # Get agent info
    info = client.get_agent_info("researcher")
    print(f"Agent: {info['name']}, Tools: {info['tools']}")
    
    # Run agent
    response = client.run_agent("researcher", "Explain quantum computing")
    print(f"Response: {response.response}")


# Example 3: Conversational Interface
def example_conversation():
    """Multi-turn conversation with session management."""
    from client import ADKClient, ADKConversation
    
    client = ADKClient("http://localhost:8080")
    conversation = ADKConversation(client, "researcher")
    
    # Have a conversation
    print(conversation.send("What is Python?"))
    print(conversation.send("What are its main features?"))
    print(conversation.send("Give me an example"))
    
    # Check conversation history
    history = conversation.get_history()
    print(f"Messages in conversation: {history.message_count}")
    
    # End conversation
    conversation.end()


# Example 4: Integration in a Web Application (Flask)
def example_flask_integration():
    """Integrate ADK into a Flask web application."""
    from flask import Flask, request, jsonify
    from client import ADKClient
    
    app = Flask(__name__)
    adk_client = ADKClient("http://localhost:8080")
    
    @app.route('/api/ask', methods=['POST'])
    def ask():
        """Endpoint to ask agents questions."""
        data = request.json
        agent_name = data.get('agent', 'researcher')
        question = data.get('question')
        
        response = adk_client.run_agent(agent_name, question)
        
        return jsonify({
            'answer': response.response,
            'agent': response.agent_name
        })
    
    return app


# Example 5: Integration in FastAPI
def example_fastapi_integration():
    """Integrate ADK into a FastAPI application."""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    from client import ADKClient
    
    app = FastAPI()
    adk_client = ADKClient("http://localhost:8080")
    
    class QuestionRequest(BaseModel):
        agent: str = "researcher"
        question: str
    
    @app.post("/api/ask")
    async def ask_question(req: QuestionRequest):
        """Ask an ADK agent a question."""
        try:
            response = adk_client.run_agent(req.agent, req.question)
            return {
                "answer": response.response,
                "agent": response.agent_name,
                "status": response.status
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    return app


# Example 6: Chatbot Integration
def example_chatbot():
    """Build a simple chatbot using ADK."""
    from client import ADKClient, ADKConversation
    
    client = ADKClient("http://localhost:8080")
    conversation = ADKConversation(client, "researcher")
    
    print("Chatbot started! Type 'quit' to exit.")
    
    while True:
        user_input = input("You: ")
        if user_input.lower() == 'quit':
            conversation.end()
            break
        
        response = conversation.send(user_input)
        print(f"Bot: {response}")


# Example 7: Microservice-to-Microservice Communication
def example_service_to_service():
    """ADK service called from another microservice."""
    from client import ADKClient
    import os
    
    # Get ADK service URL from environment
    adk_url = os.getenv('ADK_SERVICE_URL', 'http://adk-service:8080')
    api_key = os.getenv('ADK_API_KEY')
    
    client = ADKClient(adk_url, api_key=api_key)
    
    def process_user_query(query: str) -> str:
        """Process query using ADK service."""
        try:
            response = client.run_agent("researcher", query)
            return response.response
        except Exception as e:
            print(f"Error calling ADK service: {e}")
            return "Service unavailable"


# Example 8: Batch Processing
def example_batch_processing():
    """Process multiple queries in batch."""
    from client import ADKClient
    from concurrent.futures import ThreadPoolExecutor
    
    client = ADKClient("http://localhost:8080")
    
    questions = [
        "What is AI?",
        "What is machine learning?",
        "What is deep learning?",
        "What are neural networks?"
    ]
    
    def ask_question(question):
        response = client.run_agent("researcher", question)
        return (question, response.response)
    
    # Process in parallel
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(ask_question, questions))
    
    for question, answer in results:
        print(f"Q: {question}")
        print(f"A: {answer}\n")


# Example 9: Error Handling
def example_error_handling():
    """Proper error handling when integrating."""
    from client import ADKClient
    import requests
    
    client = ADKClient("http://localhost:8080")
    
    try:
        # Check if service is available
        client.health_check()
        
        # Try to use an agent
        response = client.run_agent("researcher", "Hello")
        print(response.response)
        
    except requests.exceptions.ConnectionError:
        print("Error: ADK service is not available")
    except requests.exceptions.HTTPError as e:
        print(f"HTTP Error: {e.response.status_code}")
    except Exception as e:
        print(f"Unexpected error: {e}")


if __name__ == "__main__":
    print("=== ADK Integration Examples ===\n")
    
    # Run examples
    print("1. Simple Q&A:")
    example_simple_qa()
    
    print("\n2. Using Client:")
    example_with_client()
    
    print("\n3. Conversation:")
    example_conversation()
    
    print("\n8. Batch Processing:")
    example_batch_processing()
