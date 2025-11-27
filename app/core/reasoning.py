"""
Reasoning and Thinking Module for ADK Agents.

This module provides structured reasoning capabilities including:
- Chain-of-Thought (CoT) reasoning
- Tree-of-Thought (ToT) reasoning  
- Self-reflection and critique
- Step-by-step problem decomposition
- Reasoning trace logging and debugging
"""
from typing import List, Dict, Any, Optional, Callable, Union
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod
import json
import asyncio
from datetime import datetime

from app.utils.logger import setup_logger
from app.config import config

logger = setup_logger(__name__)


class ReasoningStrategy(Enum):
    """Available reasoning strategies."""
    CHAIN_OF_THOUGHT = "chain_of_thought"
    TREE_OF_THOUGHT = "tree_of_thought"
    SELF_REFLECTION = "self_reflection"
    STEP_BY_STEP = "step_by_step"
    ANALOGICAL = "analogical"
    DECOMPOSITION = "decomposition"


@dataclass
class ThoughtStep:
    """Represents a single step in the reasoning process."""
    step_number: int
    thought: str
    reasoning_type: str
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step_number,
            "thought": self.thought,
            "type": self.reasoning_type,
            "confidence": self.confidence,
            "metadata": self.metadata,
            "timestamp": self.timestamp.isoformat()
        }


@dataclass
class ReasoningTrace:
    """Complete trace of a reasoning process."""
    query: str
    strategy: ReasoningStrategy
    steps: List[ThoughtStep] = field(default_factory=list)
    conclusion: Optional[str] = None
    total_confidence: float = 1.0
    started_at: datetime = field(default_factory=datetime.now)
    completed_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_step(self, thought: str, reasoning_type: str = "thinking", 
                 confidence: float = 1.0, metadata: Dict[str, Any] = None) -> ThoughtStep:
        """Add a new thought step to the trace."""
        step = ThoughtStep(
            step_number=len(self.steps) + 1,
            thought=thought,
            reasoning_type=reasoning_type,
            confidence=confidence,
            metadata=metadata or {}
        )
        self.steps.append(step)
        return step
    
    def complete(self, conclusion: str) -> None:
        """Mark the reasoning process as complete."""
        self.conclusion = conclusion
        self.completed_at = datetime.now()
        if self.steps:
            self.total_confidence = sum(s.confidence for s in self.steps) / len(self.steps)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "strategy": self.strategy.value,
            "steps": [s.to_dict() for s in self.steps],
            "conclusion": self.conclusion,
            "total_confidence": self.total_confidence,
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "metadata": self.metadata
        }
    
    def to_prompt_context(self) -> str:
        """Convert the reasoning trace to context that can be injected into prompts."""
        lines = [f"<reasoning strategy='{self.strategy.value}'>"]
        for step in self.steps:
            lines.append(f"  <step {step.step_number} type='{step.reasoning_type}' confidence='{step.confidence:.2f}'>")
            lines.append(f"    {step.thought}")
            lines.append(f"  </step>")
        if self.conclusion:
            lines.append(f"  <conclusion confidence='{self.total_confidence:.2f}'>{self.conclusion}</conclusion>")
        lines.append("</reasoning>")
        return "\n".join(lines)


class ReasoningModule(ABC):
    """Abstract base class for reasoning modules."""
    
    @abstractmethod
    async def reason(self, query: str, context: Dict[str, Any] = None) -> ReasoningTrace:
        """Perform reasoning on the given query."""
        pass
    
    @abstractmethod
    def get_prompt_template(self) -> str:
        """Get the prompt template for this reasoning strategy."""
        pass


class ChainOfThoughtReasoning(ReasoningModule):
    """
    Chain-of-Thought reasoning implementation.
    
    Guides the model to think step-by-step through a problem,
    making each step explicit in the reasoning chain.
    """
    
    def __init__(self, max_steps: int = 10):
        self.max_steps = max_steps
    
    def get_prompt_template(self) -> str:
        return """Let's approach this step-by-step:

Query: {query}

Please think through this carefully:

Step 1: First, let me understand what is being asked...
Step 2: Now, let me identify the key components...
Step 3: Next, I'll analyze each component...
[Continue with numbered steps as needed]

Final Answer: [Your conclusion based on the reasoning above]

Important: Show your complete reasoning process. Each step should build logically on the previous ones."""

    async def reason(self, query: str, context: Dict[str, Any] = None) -> ReasoningTrace:
        """Perform chain-of-thought reasoning."""
        trace = ReasoningTrace(query=query, strategy=ReasoningStrategy.CHAIN_OF_THOUGHT)
        
        # Add initial understanding step
        trace.add_step(
            thought=f"Understanding the query: '{query}'",
            reasoning_type="comprehension",
            confidence=0.9
        )
        
        # The actual reasoning will be done by the LLM with the prompt template
        # This sets up the trace structure for parsing the response
        
        return trace


class TreeOfThoughtReasoning(ReasoningModule):
    """
    Tree-of-Thought reasoning implementation.
    
    Explores multiple reasoning paths and evaluates them
    to find the best solution.
    """
    
    def __init__(self, num_branches: int = 3, depth: int = 3):
        self.num_branches = num_branches
        self.depth = depth
    
    def get_prompt_template(self) -> str:
        return """Let's explore multiple approaches to solve this:

Query: {query}

I'll consider {num_branches} different approaches and evaluate each:

**Approach 1:**
- Initial thought: ...
- Development: ...
- Evaluation: [Score: X/10]

**Approach 2:**
- Initial thought: ...
- Development: ...
- Evaluation: [Score: X/10]

**Approach 3:**
- Initial thought: ...
- Development: ...
- Evaluation: [Score: X/10]

**Best Approach Selection:**
Based on the evaluations, I'll proceed with Approach [N] because...

**Final Answer:** [Your conclusion using the best approach]"""

    async def reason(self, query: str, context: Dict[str, Any] = None) -> ReasoningTrace:
        """Perform tree-of-thought reasoning."""
        trace = ReasoningTrace(query=query, strategy=ReasoningStrategy.TREE_OF_THOUGHT)
        
        trace.add_step(
            thought=f"Generating {self.num_branches} potential approaches to: '{query}'",
            reasoning_type="branching",
            confidence=0.85
        )
        
        return trace


class SelfReflectionReasoning(ReasoningModule):
    """
    Self-reflection reasoning implementation.
    
    The model critiques its own thinking and iteratively
    improves its response.
    """
    
    def __init__(self, reflection_rounds: int = 2):
        self.reflection_rounds = reflection_rounds
    
    def get_prompt_template(self) -> str:
        return """Let me think about this and then reflect on my reasoning:

Query: {query}

**Initial Thinking:**
[My first attempt at answering this...]

**Self-Critique (Round 1):**
- What did I do well?
- What might be wrong or incomplete?
- What am I uncertain about?
- What alternative perspectives should I consider?

**Improved Answer (Round 1):**
[Revised answer addressing the critique...]

**Self-Critique (Round 2):**
- Is this answer better? Why?
- Are there still gaps or errors?
- How confident am I now?

**Final Answer:**
[My best, most refined answer after reflection]

**Confidence Level:** [High/Medium/Low] because..."""

    async def reason(self, query: str, context: Dict[str, Any] = None) -> ReasoningTrace:
        """Perform self-reflection reasoning."""
        trace = ReasoningTrace(query=query, strategy=ReasoningStrategy.SELF_REFLECTION)
        
        trace.add_step(
            thought="Initial response formulation",
            reasoning_type="initial",
            confidence=0.7
        )
        
        for i in range(self.reflection_rounds):
            trace.add_step(
                thought=f"Self-critique round {i + 1}",
                reasoning_type="critique",
                confidence=0.8 + (i * 0.05)
            )
        
        return trace


class DecompositionReasoning(ReasoningModule):
    """
    Problem decomposition reasoning implementation.
    
    Breaks down complex problems into smaller, manageable sub-problems.
    """
    
    def get_prompt_template(self) -> str:
        return """Let me decompose this problem into smaller parts:

Query: {query}

**Problem Analysis:**
Main problem: [Restate the core problem]

**Sub-Problems Identified:**
1. [Sub-problem 1]: ...
2. [Sub-problem 2]: ...
3. [Sub-problem 3]: ...
[Add more as needed]

**Solving Each Sub-Problem:**

*Sub-problem 1:*
- Approach: ...
- Solution: ...

*Sub-problem 2:*
- Approach: ...
- Solution: ...

*Sub-problem 3:*
- Approach: ...
- Solution: ...

**Integration:**
Combining the solutions...

**Final Answer:**
[Complete answer integrating all sub-solutions]"""

    async def reason(self, query: str, context: Dict[str, Any] = None) -> ReasoningTrace:
        """Perform decomposition reasoning."""
        trace = ReasoningTrace(query=query, strategy=ReasoningStrategy.DECOMPOSITION)
        
        trace.add_step(
            thought="Analyzing problem structure",
            reasoning_type="analysis",
            confidence=0.9
        )
        
        trace.add_step(
            thought="Identifying sub-problems",
            reasoning_type="decomposition",
            confidence=0.85
        )
        
        return trace


class AnalogicalReasoning(ReasoningModule):
    """
    Analogical reasoning implementation.
    
    Uses analogies and similar problems to guide thinking.
    """
    
    def get_prompt_template(self) -> str:
        return """Let me find similar problems or analogies to help solve this:

Query: {query}

**Finding Analogies:**
This reminds me of...
1. [Similar problem/concept 1]: ...
2. [Similar problem/concept 2]: ...

**Mapping the Analogy:**
- What corresponds to what?
- How does the solution transfer?

**Applying Insights:**
Based on these analogies...

**Final Answer:**
[Answer informed by analogical reasoning]"""

    async def reason(self, query: str, context: Dict[str, Any] = None) -> ReasoningTrace:
        """Perform analogical reasoning."""
        trace = ReasoningTrace(query=query, strategy=ReasoningStrategy.ANALOGICAL)
        
        trace.add_step(
            thought="Searching for relevant analogies",
            reasoning_type="analogy_search",
            confidence=0.8
        )
        
        return trace


class ThinkingEngine:
    """
    Main thinking engine that orchestrates reasoning strategies.
    
    This is the primary interface for adding reasoning capabilities
    to ADK agents. It can automatically select the best reasoning
    strategy or use a specified one.
    """
    
    # Registry of available reasoning modules
    STRATEGIES: Dict[ReasoningStrategy, type] = {
        ReasoningStrategy.CHAIN_OF_THOUGHT: ChainOfThoughtReasoning,
        ReasoningStrategy.TREE_OF_THOUGHT: TreeOfThoughtReasoning,
        ReasoningStrategy.SELF_REFLECTION: SelfReflectionReasoning,
        ReasoningStrategy.DECOMPOSITION: DecompositionReasoning,
        ReasoningStrategy.ANALOGICAL: AnalogicalReasoning,
    }
    
    def __init__(
        self,
        default_strategy: ReasoningStrategy = ReasoningStrategy.CHAIN_OF_THOUGHT,
        enable_auto_select: bool = True,
        max_reasoning_depth: int = 5,
        enable_trace_logging: bool = True
    ):
        self.default_strategy = default_strategy
        self.enable_auto_select = enable_auto_select
        self.max_reasoning_depth = max_reasoning_depth
        self.enable_trace_logging = enable_trace_logging
        self._reasoning_history: List[ReasoningTrace] = []
        self._modules: Dict[ReasoningStrategy, ReasoningModule] = {}
        
        # Initialize all reasoning modules
        self._initialize_modules()
        
        logger.info(f"ThinkingEngine initialized with default strategy: {default_strategy.value}")
    
    def _initialize_modules(self) -> None:
        """Initialize all reasoning module instances."""
        for strategy, module_class in self.STRATEGIES.items():
            self._modules[strategy] = module_class()
    
    def _classify_query(self, query: str) -> ReasoningStrategy:
        """
        Classify a query to determine the best reasoning strategy.
        
        Uses heuristics to match query types to strategies.
        """
        query_lower = query.lower()
        
        # Check for decomposition indicators
        decomposition_keywords = ["complex", "multiple", "steps", "parts", "break down", "analyze"]
        if any(kw in query_lower for kw in decomposition_keywords):
            return ReasoningStrategy.DECOMPOSITION
        
        # Check for comparison/evaluation indicators (tree of thought)
        comparison_keywords = ["compare", "evaluate", "best", "pros and cons", "options", "alternatives"]
        if any(kw in query_lower for kw in comparison_keywords):
            return ReasoningStrategy.TREE_OF_THOUGHT
        
        # Check for analogy indicators
        analogy_keywords = ["similar", "like", "example", "analogy", "reminds"]
        if any(kw in query_lower for kw in analogy_keywords):
            return ReasoningStrategy.ANALOGICAL
        
        # Check for validation/verification indicators (self-reflection)
        reflection_keywords = ["verify", "check", "validate", "sure", "correct", "accurate"]
        if any(kw in query_lower for kw in reflection_keywords):
            return ReasoningStrategy.SELF_REFLECTION
        
        # Default to chain of thought
        return ReasoningStrategy.CHAIN_OF_THOUGHT
    
    def get_reasoning_prompt(
        self,
        query: str,
        strategy: ReasoningStrategy = None,
        context: Dict[str, Any] = None
    ) -> str:
        """
        Generate a reasoning-enhanced prompt for the given query.
        
        Args:
            query: The user's query
            strategy: Optional specific strategy to use
            context: Optional additional context
            
        Returns:
            Enhanced prompt with reasoning instructions
        """
        if strategy is None:
            if self.enable_auto_select:
                strategy = self._classify_query(query)
            else:
                strategy = self.default_strategy
        
        module = self._modules.get(strategy)
        if not module:
            logger.warning(f"Unknown strategy {strategy}, falling back to chain of thought")
            module = self._modules[ReasoningStrategy.CHAIN_OF_THOUGHT]
            strategy = ReasoningStrategy.CHAIN_OF_THOUGHT
        
        template = module.get_prompt_template()
        
        # Format the template with the query
        prompt = template.format(
            query=query,
            num_branches=getattr(module, 'num_branches', 3)
        )
        
        logger.debug(f"Generated reasoning prompt using {strategy.value} strategy")
        return prompt
    
    async def think(
        self,
        query: str,
        strategy: ReasoningStrategy = None,
        context: Dict[str, Any] = None
    ) -> ReasoningTrace:
        """
        Initiate a thinking/reasoning process.
        
        Args:
            query: The query to reason about
            strategy: Optional specific strategy
            context: Optional context
            
        Returns:
            ReasoningTrace capturing the thinking process
        """
        if strategy is None:
            if self.enable_auto_select:
                strategy = self._classify_query(query)
            else:
                strategy = self.default_strategy
        
        module = self._modules.get(strategy)
        if not module:
            module = self._modules[ReasoningStrategy.CHAIN_OF_THOUGHT]
        
        logger.info(f"Starting reasoning with {strategy.value} strategy")
        
        trace = await module.reason(query, context)
        
        if self.enable_trace_logging:
            self._reasoning_history.append(trace)
        
        return trace
    
    def wrap_instruction_with_reasoning(
        self,
        base_instruction: str,
        strategy: ReasoningStrategy = None
    ) -> str:
        """
        Wrap a base instruction with reasoning guidelines.
        
        Args:
            base_instruction: The original agent instruction
            strategy: Optional specific reasoning strategy
            
        Returns:
            Enhanced instruction with reasoning capabilities
        """
        strategy = strategy or self.default_strategy
        
        reasoning_prefix = f"""You have structured reasoning capabilities. When answering questions:

1. **Think Step-by-Step**: Break down complex problems into smaller steps
2. **Show Your Work**: Explain your reasoning process clearly
3. **Self-Verify**: Check your answers for correctness
4. **Be Explicit**: Make your thought process visible

Reasoning Strategy: {strategy.value.replace('_', ' ').title()}

When appropriate, structure your thinking using:
- <thinking>...</thinking> tags for internal reasoning
- <step N>...</step> tags for sequential steps
- <reflection>...</reflection> tags for self-critique

---

"""
        
        return reasoning_prefix + base_instruction
    
    def get_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent reasoning history."""
        return [trace.to_dict() for trace in self._reasoning_history[-limit:]]
    
    def clear_history(self) -> None:
        """Clear reasoning history."""
        self._reasoning_history.clear()
    
    def register_strategy(
        self,
        strategy: ReasoningStrategy,
        module: ReasoningModule
    ) -> None:
        """Register a custom reasoning module."""
        self._modules[strategy] = module
        logger.info(f"Registered custom reasoning module for {strategy.value}")


class ReasoningConfig:
    """Configuration for reasoning behavior."""
    
    def __init__(
        self,
        enabled: bool = True,
        default_strategy: ReasoningStrategy = ReasoningStrategy.CHAIN_OF_THOUGHT,
        auto_select: bool = True,
        max_depth: int = 5,
        trace_logging: bool = True,
        inject_into_prompt: bool = True,
        show_thinking_tags: bool = True
    ):
        self.enabled = enabled
        self.default_strategy = default_strategy
        self.auto_select = auto_select
        self.max_depth = max_depth
        self.trace_logging = trace_logging
        self.inject_into_prompt = inject_into_prompt
        self.show_thinking_tags = show_thinking_tags
    
    @classmethod
    def from_env(cls) -> "ReasoningConfig":
        """Create config from environment variables."""
        import os
        
        return cls(
            enabled=os.getenv("REASONING_ENABLED", "true").lower() == "true",
            default_strategy=ReasoningStrategy(
                os.getenv("REASONING_DEFAULT_STRATEGY", "chain_of_thought")
            ),
            auto_select=os.getenv("REASONING_AUTO_SELECT", "true").lower() == "true",
            max_depth=int(os.getenv("REASONING_MAX_DEPTH", "5")),
            trace_logging=os.getenv("REASONING_TRACE_LOGGING", "true").lower() == "true",
        )


# Convenience function for creating a thinking engine with common settings
def create_thinking_engine(
    strategy: Union[str, ReasoningStrategy] = "chain_of_thought",
    **kwargs
) -> ThinkingEngine:
    """
    Create a ThinkingEngine with the specified configuration.
    
    Args:
        strategy: Default reasoning strategy (string or enum)
        **kwargs: Additional configuration options
        
    Returns:
        Configured ThinkingEngine instance
    """
    if isinstance(strategy, str):
        strategy = ReasoningStrategy(strategy)
    
    return ThinkingEngine(
        default_strategy=strategy,
        **kwargs
    )
