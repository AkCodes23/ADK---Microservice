"""
Token Budget Management.

This module provides token tracking and budget management
to control costs and prevent runaway usage.
"""
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timedelta
import threading
from collections import defaultdict
import json

from app.utils.logger import setup_logger

logger = setup_logger(__name__)


class BudgetPeriod(Enum):
    """Budget period types."""
    HOURLY = "hourly"
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    TOTAL = "total"


class BudgetAction(Enum):
    """Actions to take when budget is exceeded."""
    BLOCK = "block"       # Reject the request
    WARN = "warn"         # Log warning but allow
    THROTTLE = "throttle" # Slow down requests
    NOTIFY = "notify"     # Send notification


@dataclass
class TokenUsage:
    """Token usage record."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    timestamp: datetime = field(default_factory=datetime.now)
    model: str = ""
    agent: str = ""
    user_id: Optional[str] = None
    request_id: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "timestamp": self.timestamp.isoformat(),
            "model": self.model,
            "agent": self.agent,
            "user_id": self.user_id,
            "request_id": self.request_id
        }


@dataclass
class BudgetLimit:
    """Budget limit configuration."""
    max_tokens: int
    period: BudgetPeriod
    action: BudgetAction = BudgetAction.BLOCK
    warning_threshold: float = 0.8  # Warn at 80% usage
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_tokens": self.max_tokens,
            "period": self.period.value,
            "action": self.action.value,
            "warning_threshold": self.warning_threshold
        }


@dataclass
class BudgetStatus:
    """Current budget status."""
    limit: BudgetLimit
    used_tokens: int
    remaining_tokens: int
    usage_percentage: float
    is_exceeded: bool
    is_warning: bool
    period_start: datetime
    period_end: datetime
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "limit": self.limit.to_dict(),
            "used_tokens": self.used_tokens,
            "remaining_tokens": self.remaining_tokens,
            "usage_percentage": self.usage_percentage,
            "is_exceeded": self.is_exceeded,
            "is_warning": self.is_warning,
            "period_start": self.period_start.isoformat(),
            "period_end": self.period_end.isoformat()
        }


class BudgetExceededError(Exception):
    """Exception raised when budget is exceeded."""
    
    def __init__(self, entity: str, status: BudgetStatus):
        self.entity = entity
        self.status = status
        super().__init__(
            f"Token budget exceeded for {entity}: "
            f"{status.used_tokens}/{status.limit.max_tokens} tokens used"
        )


class TokenBudgetManager:
    """
    Manager for token budgets.
    
    Features:
    - Per-user budgets
    - Per-agent budgets
    - Global budgets
    - Multiple time periods
    - Usage tracking and history
    """
    
    def __init__(self):
        self._limits: Dict[str, List[BudgetLimit]] = defaultdict(list)
        self._usage: Dict[str, List[TokenUsage]] = defaultdict(list)
        self._lock = threading.RLock()
        self._callbacks: List[Callable[[str, BudgetStatus], None]] = []
        
        # Cost tracking (approximate costs per 1K tokens)
        self._cost_per_1k: Dict[str, Dict[str, float]] = {
            "gemini-2.0-flash-exp": {"input": 0.00, "output": 0.00},  # Free tier
            "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
            "gpt-4o": {"input": 0.005, "output": 0.015},
            "claude-3-haiku": {"input": 0.00025, "output": 0.00125}
        }
        
        logger.info("TokenBudgetManager initialized")
    
    def set_limit(
        self,
        entity: str,
        max_tokens: int,
        period: BudgetPeriod,
        action: BudgetAction = BudgetAction.BLOCK,
        warning_threshold: float = 0.8
    ) -> None:
        """
        Set a budget limit for an entity.
        
        Args:
            entity: User ID, agent name, or "global"
            max_tokens: Maximum tokens allowed in period
            period: Budget period
            action: Action when exceeded
            warning_threshold: Percentage to trigger warning
        """
        with self._lock:
            limit = BudgetLimit(
                max_tokens=max_tokens,
                period=period,
                action=action,
                warning_threshold=warning_threshold
            )
            
            # Replace existing limit for same period
            self._limits[entity] = [
                l for l in self._limits[entity]
                if l.period != period
            ]
            self._limits[entity].append(limit)
            
            logger.info(
                f"Set budget limit for '{entity}': {max_tokens} tokens/{period.value}"
            )
    
    def record_usage(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        model: str,
        agent: str,
        user_id: Optional[str] = None,
        request_id: Optional[str] = None
    ) -> Dict[str, BudgetStatus]:
        """
        Record token usage and check budgets.
        
        Args:
            prompt_tokens: Input token count
            completion_tokens: Output token count
            model: Model name
            agent: Agent name
            user_id: Optional user ID
            request_id: Optional request ID
            
        Returns:
            Dictionary of entity -> BudgetStatus for entities that are warning/exceeded
        """
        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            model=model,
            agent=agent,
            user_id=user_id,
            request_id=request_id
        )
        
        with self._lock:
            # Record for all relevant entities
            entities = ["global", agent]
            if user_id:
                entities.append(f"user:{user_id}")
            
            for entity in entities:
                self._usage[entity].append(usage)
            
            # Check budgets and collect warnings
            warnings = {}
            for entity in entities:
                for limit in self._limits.get(entity, []):
                    status = self._get_budget_status(entity, limit)
                    if status.is_exceeded or status.is_warning:
                        warnings[entity] = status
                        self._trigger_callbacks(entity, status)
            
            return warnings
    
    def check_budget(
        self,
        entity: str,
        estimated_tokens: int = 0
    ) -> List[BudgetStatus]:
        """
        Check budget status before making a request.
        
        Args:
            entity: Entity to check (user ID, agent name, or "global")
            estimated_tokens: Estimated tokens for upcoming request
            
        Returns:
            List of BudgetStatus for all limits
            
        Raises:
            BudgetExceededError: If budget exceeded and action is BLOCK
        """
        with self._lock:
            statuses = []
            
            for limit in self._limits.get(entity, []):
                status = self._get_budget_status(entity, limit)
                
                # Check if adding estimated tokens would exceed
                if estimated_tokens > 0:
                    would_use = status.used_tokens + estimated_tokens
                    if would_use > limit.max_tokens:
                        status = BudgetStatus(
                            limit=limit,
                            used_tokens=status.used_tokens,
                            remaining_tokens=limit.max_tokens - status.used_tokens,
                            usage_percentage=(would_use / limit.max_tokens) * 100,
                            is_exceeded=True,
                            is_warning=True,
                            period_start=status.period_start,
                            period_end=status.period_end
                        )
                
                statuses.append(status)
                
                if status.is_exceeded and limit.action == BudgetAction.BLOCK:
                    raise BudgetExceededError(entity, status)
            
            return statuses
    
    def _get_budget_status(self, entity: str, limit: BudgetLimit) -> BudgetStatus:
        """Get current budget status for an entity and limit."""
        now = datetime.now()
        period_start, period_end = self._get_period_bounds(limit.period, now)
        
        # Sum usage in period
        used_tokens = sum(
            u.total_tokens for u in self._usage.get(entity, [])
            if period_start <= u.timestamp <= period_end
        )
        
        remaining = max(0, limit.max_tokens - used_tokens)
        percentage = (used_tokens / limit.max_tokens) * 100 if limit.max_tokens > 0 else 0
        
        return BudgetStatus(
            limit=limit,
            used_tokens=used_tokens,
            remaining_tokens=remaining,
            usage_percentage=percentage,
            is_exceeded=used_tokens >= limit.max_tokens,
            is_warning=percentage >= limit.warning_threshold * 100,
            period_start=period_start,
            period_end=period_end
        )
    
    def _get_period_bounds(
        self,
        period: BudgetPeriod,
        now: datetime
    ) -> tuple[datetime, datetime]:
        """Get start and end of budget period."""
        if period == BudgetPeriod.HOURLY:
            start = now.replace(minute=0, second=0, microsecond=0)
            end = start + timedelta(hours=1)
        elif period == BudgetPeriod.DAILY:
            start = now.replace(hour=0, minute=0, second=0, microsecond=0)
            end = start + timedelta(days=1)
        elif period == BudgetPeriod.WEEKLY:
            start = now - timedelta(days=now.weekday())
            start = start.replace(hour=0, minute=0, second=0, microsecond=0)
            end = start + timedelta(weeks=1)
        elif period == BudgetPeriod.MONTHLY:
            start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
            if now.month == 12:
                end = start.replace(year=now.year + 1, month=1)
            else:
                end = start.replace(month=now.month + 1)
        else:  # TOTAL
            start = datetime.min
            end = datetime.max
        
        return start, end
    
    def add_callback(
        self,
        callback: Callable[[str, BudgetStatus], None]
    ) -> None:
        """Add a callback for budget warnings/exceeded events."""
        self._callbacks.append(callback)
    
    def _trigger_callbacks(self, entity: str, status: BudgetStatus) -> None:
        """Trigger all registered callbacks."""
        for callback in self._callbacks:
            try:
                callback(entity, status)
            except Exception as e:
                logger.error(f"Budget callback error: {e}")
    
    def get_usage_report(
        self,
        entity: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None
    ) -> Dict[str, Any]:
        """
        Get usage report for an entity.
        
        Args:
            entity: Entity to report on (None for all)
            start_time: Start of report period
            end_time: End of report period
            
        Returns:
            Usage report dictionary
        """
        with self._lock:
            entities = [entity] if entity else list(self._usage.keys())
            start_time = start_time or datetime.min
            end_time = end_time or datetime.now()
            
            report = {}
            
            for e in entities:
                usage_list = [
                    u for u in self._usage.get(e, [])
                    if start_time <= u.timestamp <= end_time
                ]
                
                total_prompt = sum(u.prompt_tokens for u in usage_list)
                total_completion = sum(u.completion_tokens for u in usage_list)
                total = total_prompt + total_completion
                
                # Calculate costs by model
                costs_by_model = defaultdict(float)
                for u in usage_list:
                    if u.model in self._cost_per_1k:
                        costs = self._cost_per_1k[u.model]
                        cost = (
                            (u.prompt_tokens / 1000) * costs["input"] +
                            (u.completion_tokens / 1000) * costs["output"]
                        )
                        costs_by_model[u.model] += cost
                
                report[e] = {
                    "prompt_tokens": total_prompt,
                    "completion_tokens": total_completion,
                    "total_tokens": total,
                    "request_count": len(usage_list),
                    "costs_by_model": dict(costs_by_model),
                    "total_cost": sum(costs_by_model.values()),
                    "limits": [l.to_dict() for l in self._limits.get(e, [])]
                }
            
            return report
    
    def cleanup_old_usage(self, max_age_days: int = 30) -> int:
        """
        Clean up old usage records.
        
        Args:
            max_age_days: Maximum age of records to keep
            
        Returns:
            Number of records removed
        """
        cutoff = datetime.now() - timedelta(days=max_age_days)
        removed = 0
        
        with self._lock:
            for entity in self._usage:
                before = len(self._usage[entity])
                self._usage[entity] = [
                    u for u in self._usage[entity]
                    if u.timestamp >= cutoff
                ]
                removed += before - len(self._usage[entity])
        
        logger.info(f"Cleaned up {removed} old usage records")
        return removed


# Global budget manager
budget_manager = TokenBudgetManager()


def get_budget_manager() -> TokenBudgetManager:
    """Get the global budget manager."""
    return budget_manager


def track_tokens(
    prompt_tokens: int,
    completion_tokens: int,
    model: str,
    agent: str,
    user_id: Optional[str] = None
) -> Dict[str, BudgetStatus]:
    """Convenience function to track token usage."""
    return budget_manager.record_usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        model=model,
        agent=agent,
        user_id=user_id
    )
