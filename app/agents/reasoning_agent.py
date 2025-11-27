"""
Reasoning Agent - An agent with advanced reasoning capabilities.

This agent demonstrates the use of the reasoning module to provide
structured, step-by-step thinking for complex problems.
"""
from app.core.agent import ADKAgent, create_reasoning_agent
from app.core.reasoning import ReasoningStrategy

# Create a reasoning-enabled agent
agent = ADKAgent(
    name="reasoning_agent",
    model="gemini-2.0-flash-exp",
    instruction="""You are an expert problem solver with advanced reasoning capabilities.
When presented with a problem or question:

1. Carefully analyze the problem before jumping to conclusions
2. Break down complex problems into smaller, manageable parts
3. Consider multiple approaches and evaluate their merits
4. Show your reasoning process clearly using structured thinking
5. Verify your conclusions before presenting them
6. Be willing to revise your thinking if you find errors

You excel at:
- Mathematical and logical reasoning
- Analyzing complex systems and relationships
- Evaluating arguments and evidence
- Strategic planning and decision making
- Debugging and troubleshooting

Always explain your thought process and how you arrived at your conclusions.""",
    description="Advanced reasoning agent for complex problem solving",
    enable_reasoning=True,
    reasoning_strategy="chain_of_thought",
    tags=["reasoning", "problem-solving", "analysis"],
    version="1.0.0"
)


# Alternative: Using the factory function
def create_custom_reasoning_agent(
    strategy: str = "chain_of_thought",
    focus_area: str = "general"
) -> ADKAgent:
    """
    Factory function to create customized reasoning agents.
    
    Args:
        strategy: Reasoning strategy to use
        focus_area: Area of specialization
        
    Returns:
        Configured reasoning agent
    """
    focus_instructions = {
        "general": "You can help with any type of reasoning task.",
        "math": "You specialize in mathematical reasoning and problem solving.",
        "logic": "You specialize in logical analysis and argument evaluation.",
        "code": "You specialize in code analysis and debugging through systematic reasoning.",
        "research": "You specialize in research analysis and synthesizing information."
    }
    
    instruction = f"""You are an expert reasoning agent.
{focus_instructions.get(focus_area, focus_instructions["general"])}

Apply structured thinking to solve problems step by step.
Always show your reasoning process clearly."""

    return create_reasoning_agent(
        name=f"reasoning_{focus_area}",
        instruction=instruction,
        strategy=strategy,
        tags=["reasoning", focus_area],
        description=f"Reasoning agent specialized in {focus_area}"
    )
