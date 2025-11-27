"""
Tests for the Reasoning and Thinking Module.
"""
import pytest
from app.core.reasoning import (
    ThinkingEngine,
    ReasoningStrategy,
    ReasoningTrace,
    ThoughtStep,
    ChainOfThoughtReasoning,
    TreeOfThoughtReasoning,
    SelfReflectionReasoning,
    DecompositionReasoning,
    AnalogicalReasoning,
    create_thinking_engine,
)


class TestThinkingEngine:
    """Test the ThinkingEngine class."""
    
    def test_initialization(self):
        """Test engine initializes with default settings."""
        engine = ThinkingEngine()
        assert engine.default_strategy == ReasoningStrategy.CHAIN_OF_THOUGHT
        assert engine.enable_auto_select is True
        assert engine.max_reasoning_depth == 5
    
    def test_initialization_with_custom_strategy(self):
        """Test engine with custom strategy."""
        engine = ThinkingEngine(
            default_strategy=ReasoningStrategy.TREE_OF_THOUGHT,
            enable_auto_select=False
        )
        assert engine.default_strategy == ReasoningStrategy.TREE_OF_THOUGHT
        assert engine.enable_auto_select is False
    
    def test_get_reasoning_prompt_cot(self):
        """Test chain-of-thought prompt generation."""
        engine = ThinkingEngine(default_strategy=ReasoningStrategy.CHAIN_OF_THOUGHT)
        prompt = engine.get_reasoning_prompt("What is 2+2?")
        
        assert "step-by-step" in prompt.lower()
        assert "What is 2+2?" in prompt
    
    def test_get_reasoning_prompt_tot(self):
        """Test tree-of-thought prompt generation."""
        engine = ThinkingEngine(default_strategy=ReasoningStrategy.TREE_OF_THOUGHT)
        prompt = engine.get_reasoning_prompt(
            "Compare Python and JavaScript",
            strategy=ReasoningStrategy.TREE_OF_THOUGHT
        )
        
        assert "approach" in prompt.lower()
    
    def test_auto_strategy_selection(self):
        """Test automatic strategy selection based on query."""
        engine = ThinkingEngine(enable_auto_select=True)
        
        # Decomposition keywords should trigger decomposition
        complex_query = "Break down this complex multi-step problem"
        prompt = engine.get_reasoning_prompt(complex_query)
        # Should contain decomposition-style content
        assert len(prompt) > 0
        
        # Comparison keywords should trigger tree of thought
        comparison_query = "Compare the pros and cons of these options"
        prompt = engine.get_reasoning_prompt(comparison_query)
        assert len(prompt) > 0
    
    def test_wrap_instruction_with_reasoning(self):
        """Test wrapping instructions with reasoning guidelines."""
        engine = ThinkingEngine()
        base_instruction = "You are a helpful assistant."
        
        wrapped = engine.wrap_instruction_with_reasoning(base_instruction)
        
        assert "You are a helpful assistant." in wrapped
        assert "Think Step-by-Step" in wrapped
        assert "<thinking>" in wrapped
    
    def test_history_tracking(self):
        """Test reasoning history is tracked."""
        engine = ThinkingEngine(enable_trace_logging=True)
        
        # Initially empty
        assert engine.get_history() == []
        
        # Clear history
        engine.clear_history()
        assert engine.get_history() == []


class TestReasoningTrace:
    """Test the ReasoningTrace class."""
    
    def test_trace_creation(self):
        """Test creating a reasoning trace."""
        trace = ReasoningTrace(
            query="What is AI?",
            strategy=ReasoningStrategy.CHAIN_OF_THOUGHT
        )
        
        assert trace.query == "What is AI?"
        assert trace.strategy == ReasoningStrategy.CHAIN_OF_THOUGHT
        assert trace.steps == []
        assert trace.conclusion is None
    
    def test_add_step(self):
        """Test adding steps to trace."""
        trace = ReasoningTrace(
            query="Test",
            strategy=ReasoningStrategy.CHAIN_OF_THOUGHT
        )
        
        step = trace.add_step(
            thought="Understanding the question",
            reasoning_type="comprehension",
            confidence=0.9
        )
        
        assert len(trace.steps) == 1
        assert step.step_number == 1
        assert step.thought == "Understanding the question"
        assert step.confidence == 0.9
    
    def test_complete_trace(self):
        """Test completing a trace with conclusion."""
        trace = ReasoningTrace(
            query="Test",
            strategy=ReasoningStrategy.CHAIN_OF_THOUGHT
        )
        
        trace.add_step("Step 1", confidence=0.8)
        trace.add_step("Step 2", confidence=1.0)
        trace.complete("Final answer")
        
        assert trace.conclusion == "Final answer"
        assert trace.completed_at is not None
        assert trace.total_confidence == 0.9  # Average
    
    def test_to_dict(self):
        """Test trace serialization."""
        trace = ReasoningTrace(
            query="Test",
            strategy=ReasoningStrategy.CHAIN_OF_THOUGHT
        )
        trace.add_step("Step 1")
        
        result = trace.to_dict()
        
        assert result["query"] == "Test"
        assert result["strategy"] == "chain_of_thought"
        assert len(result["steps"]) == 1
    
    def test_to_prompt_context(self):
        """Test trace to prompt context conversion."""
        trace = ReasoningTrace(
            query="Test",
            strategy=ReasoningStrategy.CHAIN_OF_THOUGHT
        )
        trace.add_step("Analyzing the problem", reasoning_type="analysis")
        trace.complete("Answer found")
        
        context = trace.to_prompt_context()
        
        assert "<reasoning" in context
        assert "chain_of_thought" in context
        assert "<step 1" in context
        assert "<conclusion" in context


class TestReasoningModules:
    """Test individual reasoning modules."""
    
    def test_chain_of_thought_template(self):
        """Test CoT template."""
        cot = ChainOfThoughtReasoning()
        template = cot.get_prompt_template()
        
        assert "step-by-step" in template.lower()
        assert "{query}" in template
    
    def test_tree_of_thought_template(self):
        """Test ToT template."""
        tot = TreeOfThoughtReasoning(num_branches=3)
        template = tot.get_prompt_template()
        
        assert "approach" in template.lower()
        assert "{query}" in template
    
    def test_self_reflection_template(self):
        """Test self-reflection template."""
        sr = SelfReflectionReasoning()
        template = sr.get_prompt_template()
        
        assert "critique" in template.lower()
        assert "reflect" in template.lower() or "reflection" in template.lower()
    
    def test_decomposition_template(self):
        """Test decomposition template."""
        decomp = DecompositionReasoning()
        template = decomp.get_prompt_template()
        
        assert "sub-problem" in template.lower()
    
    def test_analogical_template(self):
        """Test analogical reasoning template."""
        analog = AnalogicalReasoning()
        template = analog.get_prompt_template()
        
        assert "analog" in template.lower()


class TestThoughtStep:
    """Test the ThoughtStep class."""
    
    def test_thought_step_creation(self):
        """Test creating a thought step."""
        step = ThoughtStep(
            step_number=1,
            thought="Initial analysis",
            reasoning_type="analysis",
            confidence=0.85
        )
        
        assert step.step_number == 1
        assert step.thought == "Initial analysis"
        assert step.confidence == 0.85
    
    def test_thought_step_to_dict(self):
        """Test thought step serialization."""
        step = ThoughtStep(
            step_number=1,
            thought="Test",
            reasoning_type="thinking"
        )
        
        result = step.to_dict()
        
        assert result["step"] == 1
        assert result["thought"] == "Test"
        assert result["type"] == "thinking"


class TestFactoryFunction:
    """Test the create_thinking_engine factory."""
    
    def test_create_with_string_strategy(self):
        """Test creating engine with string strategy."""
        engine = create_thinking_engine("tree_of_thought")
        
        assert engine.default_strategy == ReasoningStrategy.TREE_OF_THOUGHT
    
    def test_create_with_enum_strategy(self):
        """Test creating engine with enum strategy."""
        engine = create_thinking_engine(ReasoningStrategy.SELF_REFLECTION)
        
        assert engine.default_strategy == ReasoningStrategy.SELF_REFLECTION
    
    def test_create_with_kwargs(self):
        """Test creating engine with additional kwargs."""
        engine = create_thinking_engine(
            "chain_of_thought",
            enable_auto_select=False,
            max_reasoning_depth=10
        )
        
        assert engine.enable_auto_select is False
        assert engine.max_reasoning_depth == 10
