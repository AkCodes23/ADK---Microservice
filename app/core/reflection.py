"""
Reflection Loop Implementation.

This module implements a reflection loop pattern where the agent
can critique and improve its own responses.
"""
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import json

from google import genai
from google.genai import types

from app.config import settings
from app.utils.logger import setup_logger

logger = setup_logger(__name__)


class ReflectionQuality(Enum):
    """Quality assessment levels."""
    EXCELLENT = "excellent"
    GOOD = "good"
    ACCEPTABLE = "acceptable"
    NEEDS_IMPROVEMENT = "needs_improvement"
    POOR = "poor"


@dataclass
class ReflectionCritique:
    """A critique of a response."""
    quality: ReflectionQuality
    score: float  # 0.0 to 1.0
    strengths: List[str] = field(default_factory=list)
    weaknesses: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    should_revise: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "quality": self.quality.value,
            "score": self.score,
            "strengths": self.strengths,
            "weaknesses": self.weaknesses,
            "suggestions": self.suggestions,
            "should_revise": self.should_revise
        }


@dataclass
class ReflectionIteration:
    """A single iteration in the reflection loop."""
    iteration: int
    response: str
    critique: ReflectionCritique
    revised_response: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class ReflectionResult:
    """Result of a reflection loop."""
    original_prompt: str
    final_response: str
    iterations: List[ReflectionIteration] = field(default_factory=list)
    total_iterations: int = 0
    improvement_score: float = 0.0  # How much the response improved
    final_quality: ReflectionQuality = ReflectionQuality.ACCEPTABLE
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_prompt": self.original_prompt,
            "final_response": self.final_response,
            "total_iterations": self.total_iterations,
            "improvement_score": self.improvement_score,
            "final_quality": self.final_quality.value,
            "iterations": [
                {
                    "iteration": it.iteration,
                    "response": it.response[:200] + "..." if len(it.response) > 200 else it.response,
                    "critique": it.critique.to_dict(),
                    "was_revised": it.revised_response is not None
                }
                for it in self.iterations
            ]
        }


class ReflectionAgent:
    """
    Agent that implements a reflection loop.
    
    The reflection loop:
    1. Generate initial response
    2. Critique the response
    3. If quality is below threshold, revise
    4. Repeat until quality threshold met or max iterations reached
    """
    
    def __init__(
        self,
        model: str = "gemini-2.0-flash-exp",
        max_iterations: int = 3,
        quality_threshold: float = 0.8,
        critique_prompt: Optional[str] = None,
        revision_prompt: Optional[str] = None
    ):
        self.model = model
        self.max_iterations = max_iterations
        self.quality_threshold = quality_threshold
        
        self.critique_prompt = critique_prompt or self._default_critique_prompt()
        self.revision_prompt = revision_prompt or self._default_revision_prompt()
        
        self._client = genai.Client(api_key=settings.gemini_api_key)
        
        logger.info(
            f"ReflectionAgent initialized with model={model}, "
            f"max_iterations={max_iterations}, threshold={quality_threshold}"
        )
    
    def _default_critique_prompt(self) -> str:
        return """Analyze and critique the following response to the given prompt.

PROMPT: {prompt}

RESPONSE: {response}

Evaluate the response on these criteria:
1. Accuracy - Is the information correct?
2. Completeness - Does it fully address the prompt?
3. Clarity - Is it clear and well-structured?
4. Relevance - Does it stay on topic?
5. Helpfulness - Does it provide actionable/useful information?

Provide your critique in the following JSON format:
{{
    "quality": "excellent|good|acceptable|needs_improvement|poor",
    "score": 0.0-1.0,
    "strengths": ["strength 1", "strength 2"],
    "weaknesses": ["weakness 1", "weakness 2"],
    "suggestions": ["suggestion 1", "suggestion 2"],
    "should_revise": true|false
}}

Be honest and constructive. Only suggest revision if there are significant issues."""
    
    def _default_revision_prompt(self) -> str:
        return """Revise the following response based on the critique provided.

ORIGINAL PROMPT: {prompt}

ORIGINAL RESPONSE: {response}

CRITIQUE:
Quality: {quality}
Weaknesses: {weaknesses}
Suggestions: {suggestions}

Please provide an improved response that addresses the weaknesses and incorporates the suggestions while maintaining the strengths of the original response.

IMPROVED RESPONSE:"""
    
    async def reflect(
        self,
        prompt: str,
        initial_response: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> ReflectionResult:
        """
        Run the reflection loop on a prompt.
        
        Args:
            prompt: The original prompt
            initial_response: Optional initial response (if already generated)
            context: Optional additional context
            
        Returns:
            ReflectionResult with final response and iteration history
        """
        iterations = []
        
        # Generate initial response if not provided
        if initial_response is None:
            initial_response = await self._generate_response(prompt, context)
        
        current_response = initial_response
        first_score = None
        
        for i in range(self.max_iterations):
            # Critique the response
            critique = await self._critique_response(prompt, current_response)
            
            if first_score is None:
                first_score = critique.score
            
            iteration = ReflectionIteration(
                iteration=i + 1,
                response=current_response,
                critique=critique
            )
            
            # Check if quality threshold met
            if critique.score >= self.quality_threshold or not critique.should_revise:
                iterations.append(iteration)
                break
            
            # Revise the response
            revised_response = await self._revise_response(
                prompt, current_response, critique
            )
            iteration.revised_response = revised_response
            iterations.append(iteration)
            
            current_response = revised_response
        
        # Calculate improvement
        final_score = iterations[-1].critique.score if iterations else first_score or 0
        improvement = final_score - (first_score or 0)
        
        return ReflectionResult(
            original_prompt=prompt,
            final_response=current_response,
            iterations=iterations,
            total_iterations=len(iterations),
            improvement_score=improvement,
            final_quality=iterations[-1].critique.quality if iterations else ReflectionQuality.ACCEPTABLE
        )
    
    async def _generate_response(
        self,
        prompt: str,
        context: Optional[Dict[str, Any]] = None
    ) -> str:
        """Generate initial response."""
        full_prompt = prompt
        if context:
            context_str = "\n".join(f"{k}: {v}" for k, v in context.items())
            full_prompt = f"Context:\n{context_str}\n\n{prompt}"
        
        response = await self._client.aio.models.generate_content(
            model=self.model,
            contents=full_prompt,
            config=types.GenerateContentConfig(
                temperature=0.7,
                max_output_tokens=2048
            )
        )
        
        return response.text
    
    async def _critique_response(
        self,
        prompt: str,
        response: str
    ) -> ReflectionCritique:
        """Critique a response."""
        critique_input = self.critique_prompt.format(
            prompt=prompt,
            response=response
        )
        
        result = await self._client.aio.models.generate_content(
            model=self.model,
            contents=critique_input,
            config=types.GenerateContentConfig(
                temperature=0.3,  # Lower temperature for more consistent critique
                max_output_tokens=1024
            )
        )
        
        # Parse the JSON response
        try:
            # Extract JSON from response
            text = result.text
            json_start = text.find('{')
            json_end = text.rfind('}') + 1
            if json_start >= 0 and json_end > json_start:
                json_str = text[json_start:json_end]
                data = json.loads(json_str)
                
                quality_map = {
                    "excellent": ReflectionQuality.EXCELLENT,
                    "good": ReflectionQuality.GOOD,
                    "acceptable": ReflectionQuality.ACCEPTABLE,
                    "needs_improvement": ReflectionQuality.NEEDS_IMPROVEMENT,
                    "poor": ReflectionQuality.POOR
                }
                
                return ReflectionCritique(
                    quality=quality_map.get(data.get("quality", "acceptable"), ReflectionQuality.ACCEPTABLE),
                    score=float(data.get("score", 0.5)),
                    strengths=data.get("strengths", []),
                    weaknesses=data.get("weaknesses", []),
                    suggestions=data.get("suggestions", []),
                    should_revise=data.get("should_revise", False)
                )
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Failed to parse critique: {e}")
        
        # Default critique if parsing fails
        return ReflectionCritique(
            quality=ReflectionQuality.ACCEPTABLE,
            score=0.6,
            strengths=["Response was generated"],
            weaknesses=["Could not parse critique"],
            suggestions=[],
            should_revise=False
        )
    
    async def _revise_response(
        self,
        prompt: str,
        response: str,
        critique: ReflectionCritique
    ) -> str:
        """Revise a response based on critique."""
        revision_input = self.revision_prompt.format(
            prompt=prompt,
            response=response,
            quality=critique.quality.value,
            weaknesses=", ".join(critique.weaknesses),
            suggestions=", ".join(critique.suggestions)
        )
        
        result = await self._client.aio.models.generate_content(
            model=self.model,
            contents=revision_input,
            config=types.GenerateContentConfig(
                temperature=0.5,
                max_output_tokens=2048
            )
        )
        
        return result.text


def create_reflection_agent(
    max_iterations: int = 3,
    quality_threshold: float = 0.8,
    **kwargs
) -> ReflectionAgent:
    """Factory function to create a ReflectionAgent."""
    return ReflectionAgent(
        max_iterations=max_iterations,
        quality_threshold=quality_threshold,
        **kwargs
    )


# Self-critique decorator for any async function
def with_reflection(
    max_iterations: int = 2,
    quality_threshold: float = 0.75
):
    """
    Decorator to add reflection to any async function that returns a response.
    
    Usage:
        @with_reflection(max_iterations=2)
        async def generate_answer(prompt: str) -> str:
            ...
    """
    def decorator(func: Callable):
        agent = ReflectionAgent(
            max_iterations=max_iterations,
            quality_threshold=quality_threshold
        )
        
        async def wrapper(prompt: str, *args, **kwargs) -> str:
            # Generate initial response
            initial = await func(prompt, *args, **kwargs)
            
            # Reflect and improve
            result = await agent.reflect(prompt, initial_response=initial)
            
            return result.final_response
        
        return wrapper
    return decorator
