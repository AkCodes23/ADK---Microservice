"""
Plan-and-Execute Pattern Implementation.

This module implements the Plan-and-Execute pattern where
the agent first creates a plan and then executes it step by step.
"""
from typing import Dict, Any, Optional, List, Callable, Awaitable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import json

from google import genai
from google.genai import types

from app.config import settings
from app.utils.logger import setup_logger

logger = setup_logger(__name__)


class StepStatus(Enum):
    """Status of a plan step."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class PlanStep:
    """A single step in the execution plan."""
    id: int
    description: str
    action: str  # The action to take (e.g., "search", "analyze", "generate")
    inputs: Dict[str, Any] = field(default_factory=dict)
    expected_output: str = ""
    dependencies: List[int] = field(default_factory=list)
    status: StepStatus = StepStatus.PENDING
    result: Optional[Any] = None
    error: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    
    @property
    def duration(self) -> Optional[float]:
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "action": self.action,
            "inputs": self.inputs,
            "expected_output": self.expected_output,
            "dependencies": self.dependencies,
            "status": self.status.value,
            "result": str(self.result)[:200] if self.result else None,
            "error": self.error,
            "duration": self.duration
        }


@dataclass
class ExecutionPlan:
    """A complete execution plan."""
    goal: str
    steps: List[PlanStep] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def is_complete(self) -> bool:
        return all(
            s.status in (StepStatus.COMPLETED, StepStatus.SKIPPED)
            for s in self.steps
        )
    
    @property
    def has_failed(self) -> bool:
        return any(s.status == StepStatus.FAILED for s in self.steps)
    
    @property
    def progress(self) -> float:
        if not self.steps:
            return 1.0
        completed = sum(
            1 for s in self.steps
            if s.status in (StepStatus.COMPLETED, StepStatus.SKIPPED)
        )
        return completed / len(self.steps)
    
    def get_next_steps(self) -> List[PlanStep]:
        """Get steps that are ready to execute."""
        ready = []
        for step in self.steps:
            if step.status != StepStatus.PENDING:
                continue
            
            # Check dependencies
            deps_met = all(
                self.steps[dep_id - 1].status == StepStatus.COMPLETED
                for dep_id in step.dependencies
                if dep_id <= len(self.steps)
            )
            
            if deps_met:
                ready.append(step)
        
        return ready
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "goal": self.goal,
            "steps": [s.to_dict() for s in self.steps],
            "created_at": self.created_at.isoformat(),
            "is_complete": self.is_complete,
            "has_failed": self.has_failed,
            "progress": f"{self.progress * 100:.0f}%"
        }


@dataclass
class ExecutionResult:
    """Result of plan execution."""
    plan: ExecutionPlan
    final_output: Any
    success: bool
    total_duration: float = 0.0
    steps_completed: int = 0
    steps_failed: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "plan": self.plan.to_dict(),
            "final_output": str(self.final_output)[:500] if self.final_output else None,
            "success": self.success,
            "total_duration": f"{self.total_duration:.2f}s",
            "steps_completed": self.steps_completed,
            "steps_failed": self.steps_failed
        }


class PlanAndExecuteAgent:
    """
    Agent that implements the Plan-and-Execute pattern.
    
    1. Receives a complex goal
    2. Creates a detailed plan with steps
    3. Executes each step in order
    4. Aggregates results into final output
    """
    
    # Default action handlers
    _default_actions: Dict[str, Callable] = {}
    
    def __init__(
        self,
        model: str = "gemini-2.0-flash-exp",
        actions: Optional[Dict[str, Callable]] = None,
        max_steps: int = 10,
        allow_replanning: bool = True,
        planning_prompt: Optional[str] = None,
        execution_prompt: Optional[str] = None
    ):
        self.model = model
        self.actions = actions or {}
        self.max_steps = max_steps
        self.allow_replanning = allow_replanning
        
        self.planning_prompt = planning_prompt or self._default_planning_prompt()
        self.execution_prompt = execution_prompt or self._default_execution_prompt()
        
        self._client = genai.Client(api_key=settings.gemini_api_key)
        
        logger.info(f"PlanAndExecuteAgent initialized with {len(self.actions)} actions")
    
    def _default_planning_prompt(self) -> str:
        return """Create a detailed execution plan to achieve the following goal.

GOAL: {goal}

AVAILABLE ACTIONS:
{actions}

Create a plan with clear, actionable steps. Each step should specify:
- A unique ID (starting from 1)
- A clear description
- The action to use (from available actions)
- Required inputs
- Expected output
- Dependencies (IDs of steps that must complete first)

Output the plan as JSON:
{{
    "steps": [
        {{
            "id": 1,
            "description": "Step description",
            "action": "action_name",
            "inputs": {{"key": "value"}},
            "expected_output": "What this step should produce",
            "dependencies": []
        }}
    ]
}}

Keep the plan concise but complete. Maximum {max_steps} steps."""
    
    def _default_execution_prompt(self) -> str:
        return """Execute the following step in the plan.

OVERALL GOAL: {goal}

CURRENT STEP:
ID: {step_id}
Description: {description}
Action: {action}
Inputs: {inputs}
Expected Output: {expected_output}

PREVIOUS RESULTS:
{previous_results}

Execute this step and provide the result. Be thorough but concise."""
    
    def register_action(
        self,
        name: str,
        handler: Callable[..., Awaitable[Any]],
        description: str = ""
    ) -> None:
        """Register an action handler."""
        self.actions[name] = handler
        logger.debug(f"Registered action: {name}")
    
    async def plan(
        self,
        goal: str,
        context: Optional[Dict[str, Any]] = None
    ) -> ExecutionPlan:
        """
        Create an execution plan for a goal.
        
        Args:
            goal: The goal to achieve
            context: Optional additional context
            
        Returns:
            ExecutionPlan with steps to execute
        """
        # Build action descriptions
        action_descriptions = []
        for name, handler in self.actions.items():
            doc = handler.__doc__ or "No description"
            action_descriptions.append(f"- {name}: {doc.strip().split(chr(10))[0]}")
        
        # Add default actions
        action_descriptions.extend([
            "- analyze: Analyze information and draw conclusions",
            "- generate: Generate text or content",
            "- search: Search for information",
            "- summarize: Summarize content"
        ])
        
        planning_input = self.planning_prompt.format(
            goal=goal,
            actions="\n".join(action_descriptions),
            max_steps=self.max_steps
        )
        
        if context:
            context_str = "\n".join(f"{k}: {v}" for k, v in context.items())
            planning_input = f"CONTEXT:\n{context_str}\n\n{planning_input}"
        
        response = await self._client.aio.models.generate_content(
            model=self.model,
            contents=planning_input,
            config=types.GenerateContentConfig(
                temperature=0.5,
                max_output_tokens=2048
            )
        )
        
        # Parse plan from response
        plan = self._parse_plan(goal, response.text)
        logger.info(f"Created plan with {len(plan.steps)} steps for goal: {goal[:50]}...")
        
        return plan
    
    def _parse_plan(self, goal: str, response: str) -> ExecutionPlan:
        """Parse execution plan from LLM response."""
        try:
            # Extract JSON from response
            text = response
            json_start = text.find('{')
            json_end = text.rfind('}') + 1
            
            if json_start >= 0 and json_end > json_start:
                json_str = text[json_start:json_end]
                data = json.loads(json_str)
                
                steps = []
                for step_data in data.get("steps", [])[:self.max_steps]:
                    step = PlanStep(
                        id=step_data.get("id", len(steps) + 1),
                        description=step_data.get("description", ""),
                        action=step_data.get("action", "generate"),
                        inputs=step_data.get("inputs", {}),
                        expected_output=step_data.get("expected_output", ""),
                        dependencies=step_data.get("dependencies", [])
                    )
                    steps.append(step)
                
                return ExecutionPlan(goal=goal, steps=steps)
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Failed to parse plan: {e}")
        
        # Fallback: single step plan
        return ExecutionPlan(
            goal=goal,
            steps=[
                PlanStep(
                    id=1,
                    description="Execute the goal directly",
                    action="generate",
                    inputs={"prompt": goal},
                    expected_output="Response to the goal"
                )
            ]
        )
    
    async def execute(
        self,
        plan: ExecutionPlan,
        on_step_complete: Optional[Callable[[PlanStep], None]] = None
    ) -> ExecutionResult:
        """
        Execute a plan step by step.
        
        Args:
            plan: The plan to execute
            on_step_complete: Optional callback for each step completion
            
        Returns:
            ExecutionResult with final output
        """
        start_time = datetime.now()
        previous_results: Dict[int, Any] = {}
        
        while not plan.is_complete and not plan.has_failed:
            next_steps = plan.get_next_steps()
            
            if not next_steps:
                logger.warning("No steps ready to execute but plan not complete")
                break
            
            for step in next_steps:
                step.status = StepStatus.IN_PROGRESS
                step.start_time = datetime.now()
                
                try:
                    # Get previous results for dependencies
                    dep_results = {
                        dep_id: previous_results.get(dep_id)
                        for dep_id in step.dependencies
                    }
                    
                    # Execute the step
                    result = await self._execute_step(
                        plan.goal, step, dep_results, previous_results
                    )
                    
                    step.result = result
                    step.status = StepStatus.COMPLETED
                    previous_results[step.id] = result
                    
                    logger.debug(f"Step {step.id} completed: {step.description[:50]}...")
                    
                except Exception as e:
                    step.error = str(e)
                    step.status = StepStatus.FAILED
                    logger.error(f"Step {step.id} failed: {e}")
                    
                    # If replanning is allowed, try to adapt
                    if self.allow_replanning:
                        await self._replan_after_failure(plan, step)
                
                step.end_time = datetime.now()
                
                if on_step_complete:
                    on_step_complete(step)
        
        # Generate final output
        final_output = await self._synthesize_results(plan, previous_results)
        
        end_time = datetime.now()
        
        return ExecutionResult(
            plan=plan,
            final_output=final_output,
            success=plan.is_complete and not plan.has_failed,
            total_duration=(end_time - start_time).total_seconds(),
            steps_completed=sum(1 for s in plan.steps if s.status == StepStatus.COMPLETED),
            steps_failed=sum(1 for s in plan.steps if s.status == StepStatus.FAILED)
        )
    
    async def _execute_step(
        self,
        goal: str,
        step: PlanStep,
        dep_results: Dict[int, Any],
        all_results: Dict[int, Any]
    ) -> Any:
        """Execute a single step."""
        # Check for custom action handler
        if step.action in self.actions:
            handler = self.actions[step.action]
            return await handler(
                step=step,
                inputs=step.inputs,
                dependencies=dep_results
            )
        
        # Default: use LLM to execute
        previous_results_str = "\n".join(
            f"Step {sid}: {str(result)[:200]}"
            for sid, result in all_results.items()
        ) or "No previous results"
        
        execution_input = self.execution_prompt.format(
            goal=goal,
            step_id=step.id,
            description=step.description,
            action=step.action,
            inputs=json.dumps(step.inputs, indent=2),
            expected_output=step.expected_output,
            previous_results=previous_results_str
        )
        
        response = await self._client.aio.models.generate_content(
            model=self.model,
            contents=execution_input,
            config=types.GenerateContentConfig(
                temperature=0.7,
                max_output_tokens=2048
            )
        )
        
        return response.text
    
    async def _replan_after_failure(
        self,
        plan: ExecutionPlan,
        failed_step: PlanStep
    ) -> None:
        """Attempt to replan after a step failure."""
        logger.info(f"Attempting to replan after step {failed_step.id} failure")
        
        # Mark dependent steps as skipped
        for step in plan.steps:
            if failed_step.id in step.dependencies:
                step.status = StepStatus.SKIPPED
                logger.debug(f"Skipped step {step.id} due to dependency failure")
    
    async def _synthesize_results(
        self,
        plan: ExecutionPlan,
        results: Dict[int, Any]
    ) -> str:
        """Synthesize final output from step results."""
        if not results:
            return "No results generated"
        
        # If only one step, return its result
        if len(results) == 1:
            return str(list(results.values())[0])
        
        # Synthesize multiple results
        synthesis_prompt = f"""Synthesize the following step results into a final comprehensive answer.

GOAL: {plan.goal}

STEP RESULTS:
"""
        for step in plan.steps:
            if step.id in results:
                synthesis_prompt += f"\n## Step {step.id}: {step.description}\n"
                synthesis_prompt += f"{str(results[step.id])[:500]}\n"
        
        synthesis_prompt += "\n\nProvide a comprehensive final answer that integrates all the results above."
        
        response = await self._client.aio.models.generate_content(
            model=self.model,
            contents=synthesis_prompt,
            config=types.GenerateContentConfig(
                temperature=0.5,
                max_output_tokens=2048
            )
        )
        
        return response.text
    
    async def run(
        self,
        goal: str,
        context: Optional[Dict[str, Any]] = None,
        on_step_complete: Optional[Callable[[PlanStep], None]] = None
    ) -> ExecutionResult:
        """
        Plan and execute in one call.
        
        Args:
            goal: The goal to achieve
            context: Optional additional context
            on_step_complete: Optional callback for step completion
            
        Returns:
            ExecutionResult
        """
        plan = await self.plan(goal, context)
        return await self.execute(plan, on_step_complete)


def create_plan_execute_agent(
    actions: Optional[Dict[str, Callable]] = None,
    max_steps: int = 10,
    **kwargs
) -> PlanAndExecuteAgent:
    """Factory function to create a PlanAndExecuteAgent."""
    return PlanAndExecuteAgent(
        actions=actions,
        max_steps=max_steps,
        **kwargs
    )
