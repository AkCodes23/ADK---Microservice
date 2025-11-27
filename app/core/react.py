"""
ReAct (Reasoning + Acting) Pattern Implementation.

This module implements the ReAct pattern where agents alternate
between reasoning about what to do and taking actions (tool calls).
"""
from typing import Dict, Any, Optional, List, Callable, Tuple
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import json
import re

from app.utils.logger import setup_logger

logger = setup_logger(__name__)


class ReActStepType(Enum):
    """Types of steps in ReAct loop."""
    THOUGHT = "thought"
    ACTION = "action"
    OBSERVATION = "observation"
    ANSWER = "answer"


@dataclass
class ReActStep:
    """A single step in the ReAct process."""
    step_number: int
    step_type: ReActStepType
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step_number,
            "type": self.step_type.value,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata
        }


@dataclass
class ReActTrace:
    """Complete trace of a ReAct execution."""
    query: str
    steps: List[ReActStep] = field(default_factory=list)
    final_answer: Optional[str] = None
    started_at: datetime = field(default_factory=datetime.now)
    completed_at: Optional[datetime] = None
    success: bool = False
    error: Optional[str] = None
    
    def add_thought(self, thought: str, **metadata) -> ReActStep:
        """Add a thought step."""
        step = ReActStep(
            step_number=len(self.steps) + 1,
            step_type=ReActStepType.THOUGHT,
            content=thought,
            metadata=metadata
        )
        self.steps.append(step)
        return step
    
    def add_action(self, action: str, tool: str = None, args: Dict = None) -> ReActStep:
        """Add an action step."""
        step = ReActStep(
            step_number=len(self.steps) + 1,
            step_type=ReActStepType.ACTION,
            content=action,
            metadata={"tool": tool, "args": args}
        )
        self.steps.append(step)
        return step
    
    def add_observation(self, observation: str, **metadata) -> ReActStep:
        """Add an observation step."""
        step = ReActStep(
            step_number=len(self.steps) + 1,
            step_type=ReActStepType.OBSERVATION,
            content=observation,
            metadata=metadata
        )
        self.steps.append(step)
        return step
    
    def set_answer(self, answer: str) -> None:
        """Set the final answer."""
        self.final_answer = answer
        self.completed_at = datetime.now()
        self.success = True
        
        step = ReActStep(
            step_number=len(self.steps) + 1,
            step_type=ReActStepType.ANSWER,
            content=answer
        )
        self.steps.append(step)
    
    def set_error(self, error: str) -> None:
        """Set error state."""
        self.error = error
        self.completed_at = datetime.now()
        self.success = False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "steps": [s.to_dict() for s in self.steps],
            "final_answer": self.final_answer,
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "success": self.success,
            "error": self.error,
            "duration_ms": (
                (self.completed_at - self.started_at).total_seconds() * 1000
                if self.completed_at else None
            )
        }
    
    def to_prompt_context(self) -> str:
        """Convert trace to prompt context for continuation."""
        lines = []
        for step in self.steps:
            if step.step_type == ReActStepType.THOUGHT:
                lines.append(f"Thought: {step.content}")
            elif step.step_type == ReActStepType.ACTION:
                lines.append(f"Action: {step.content}")
            elif step.step_type == ReActStepType.OBSERVATION:
                lines.append(f"Observation: {step.content}")
            elif step.step_type == ReActStepType.ANSWER:
                lines.append(f"Answer: {step.content}")
        return "\n".join(lines)


class ReActAgent:
    """
    Agent that implements the ReAct pattern.
    
    The ReAct loop:
    1. Thought: Reason about the current state
    2. Action: Choose and execute a tool
    3. Observation: Process the tool result
    4. Repeat until answer is found or max steps reached
    """
    
    REACT_PROMPT = """You are an AI assistant that uses the ReAct (Reasoning and Acting) pattern.

For each query, you should:
1. Think about what you need to do
2. Take an action using available tools
3. Observe the result
4. Repeat until you have the answer

Available tools:
{tools_description}

Format your response as:
Thought: [your reasoning about what to do next]
Action: [tool_name]: [tool_input as JSON]
(wait for observation)
...continue until you have the answer...
Thought: [final reasoning]
Answer: [your final answer]

Current conversation:
{context}

Question: {query}
"""
    
    def __init__(
        self,
        llm_call: Callable[[str], str],
        tools: Dict[str, Callable],
        max_steps: int = 10,
        verbose: bool = False
    ):
        """
        Initialize ReAct agent.
        
        Args:
            llm_call: Function to call LLM with a prompt
            tools: Dictionary of tool_name -> tool_function
            max_steps: Maximum number of thought-action-observation cycles
            verbose: Whether to log detailed trace
        """
        self.llm_call = llm_call
        self.tools = tools
        self.max_steps = max_steps
        self.verbose = verbose
        
        logger.info(f"ReActAgent initialized with {len(tools)} tools")
    
    def _get_tools_description(self) -> str:
        """Generate description of available tools."""
        descriptions = []
        for name, func in self.tools.items():
            doc = func.__doc__ or "No description available"
            descriptions.append(f"- {name}: {doc.strip()}")
        return "\n".join(descriptions)
    
    def _parse_response(self, response: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """
        Parse LLM response to extract thought, action, or answer.
        
        Returns:
            Tuple of (thought, action, answer) - only one will be non-None
        """
        thought = None
        action = None
        answer = None
        
        # Check for answer
        answer_match = re.search(r"Answer:\s*(.+?)(?:\n|$)", response, re.DOTALL)
        if answer_match:
            answer = answer_match.group(1).strip()
        
        # Check for thought
        thought_match = re.search(r"Thought:\s*(.+?)(?=Action:|Answer:|$)", response, re.DOTALL)
        if thought_match:
            thought = thought_match.group(1).strip()
        
        # Check for action
        action_match = re.search(r"Action:\s*(.+?)(?=Thought:|Observation:|Answer:|$)", response, re.DOTALL)
        if action_match:
            action = action_match.group(1).strip()
        
        return thought, action, answer
    
    def _parse_action(self, action_str: str) -> Tuple[str, Dict[str, Any]]:
        """
        Parse action string to get tool name and arguments.
        
        Format: tool_name: {"arg1": "value1", ...}
        """
        # Try parsing as "tool_name: json_args"
        if ":" in action_str:
            parts = action_str.split(":", 1)
            tool_name = parts[0].strip()
            try:
                args = json.loads(parts[1].strip())
            except json.JSONDecodeError:
                # Not JSON, treat as single string argument
                args = {"input": parts[1].strip()}
        else:
            # Just tool name
            tool_name = action_str.strip()
            args = {}
        
        return tool_name, args
    
    def _execute_tool(self, tool_name: str, args: Dict[str, Any]) -> str:
        """Execute a tool and return the result."""
        if tool_name not in self.tools:
            return f"Error: Unknown tool '{tool_name}'. Available tools: {list(self.tools.keys())}"
        
        try:
            tool = self.tools[tool_name]
            result = tool(**args)
            return str(result)
        except Exception as e:
            return f"Error executing {tool_name}: {str(e)}"
    
    def run(self, query: str, context: str = "") -> ReActTrace:
        """
        Run the ReAct loop for a query.
        
        Args:
            query: The user's question or request
            context: Optional conversation context
            
        Returns:
            ReActTrace with the complete execution trace
        """
        trace = ReActTrace(query=query)
        
        # Build initial prompt
        prompt = self.REACT_PROMPT.format(
            tools_description=self._get_tools_description(),
            context=context,
            query=query
        )
        
        for step in range(self.max_steps):
            try:
                # Call LLM
                response = self.llm_call(prompt)
                
                if self.verbose:
                    logger.debug(f"ReAct step {step + 1}: {response[:200]}...")
                
                # Parse response
                thought, action, answer = self._parse_response(response)
                
                # Record thought
                if thought:
                    trace.add_thought(thought)
                
                # Check for answer
                if answer:
                    trace.set_answer(answer)
                    return trace
                
                # Execute action
                if action:
                    tool_name, args = self._parse_action(action)
                    trace.add_action(action, tool=tool_name, args=args)
                    
                    # Execute tool
                    observation = self._execute_tool(tool_name, args)
                    trace.add_observation(observation)
                    
                    # Update prompt with observation
                    prompt += f"\n{trace.to_prompt_context()}\n"
                else:
                    # No action and no answer, something went wrong
                    trace.set_error("Agent did not produce action or answer")
                    return trace
                    
            except Exception as e:
                trace.set_error(str(e))
                logger.error(f"ReAct error at step {step + 1}: {e}")
                return trace
        
        # Max steps reached
        trace.set_error(f"Max steps ({self.max_steps}) reached without answer")
        return trace
    
    async def run_async(self, query: str, context: str = "") -> ReActTrace:
        """Async version of run."""
        # For now, just wrap sync version
        # TODO: Implement proper async with async LLM call
        import asyncio
        return await asyncio.get_event_loop().run_in_executor(
            None, self.run, query, context
        )


class ReActMixin:
    """
    Mixin to add ReAct capabilities to agents.
    
    Usage:
        class MyAgent(ADKAgent, ReActMixin):
            def __init__(self, ...):
                super().__init__(...)
                self.init_react(tools={...})
    """
    
    _react_agent: Optional[ReActAgent] = None
    _react_enabled: bool = False
    
    def init_react(
        self,
        tools: Dict[str, Callable],
        max_steps: int = 10
    ) -> None:
        """Initialize ReAct capabilities."""
        def llm_call(prompt: str) -> str:
            # Use the agent's run method
            return self.run_sync(prompt)
        
        self._react_agent = ReActAgent(
            llm_call=llm_call,
            tools=tools,
            max_steps=max_steps
        )
        self._react_enabled = True
        logger.info(f"ReAct initialized for agent with {len(tools)} tools")
    
    def react(self, query: str, context: str = "") -> ReActTrace:
        """
        Run a query using the ReAct pattern.
        
        Args:
            query: User's question
            context: Optional context
            
        Returns:
            ReActTrace with execution details
        """
        if not self._react_agent:
            raise RuntimeError("ReAct not initialized. Call init_react() first.")
        
        return self._react_agent.run(query, context)
    
    async def react_async(self, query: str, context: str = "") -> ReActTrace:
        """Async version of react."""
        if not self._react_agent:
            raise RuntimeError("ReAct not initialized. Call init_react() first.")
        
        return await self._react_agent.run_async(query, context)


def create_react_agent(
    llm_call: Callable[[str], str],
    tools: Dict[str, Callable],
    max_steps: int = 10,
    verbose: bool = False
) -> ReActAgent:
    """Factory function to create a ReAct agent."""
    return ReActAgent(
        llm_call=llm_call,
        tools=tools,
        max_steps=max_steps,
        verbose=verbose
    )
