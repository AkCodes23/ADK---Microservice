"""
Feature Flags Module

Provides a flexible feature flag system for controlling feature rollouts,
A/B testing, and gradual deployments.

Features:
- Multiple flag types (boolean, percentage, user-based)
- Environment-based overrides
- Remote configuration support
- Caching and performance optimization
- Audit logging for flag changes
"""

import asyncio
import hashlib
import json
import os
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any, Set, Callable, TypeVar, Generic
from dataclasses import dataclass, field
from enum import Enum
import logging
import random

logger = logging.getLogger(__name__)

T = TypeVar('T')


# ====================
# Flag Types
# ====================

class FlagType(Enum):
    """Types of feature flags."""
    BOOLEAN = "boolean"
    PERCENTAGE = "percentage"
    USER_LIST = "user_list"
    GROUP = "group"
    TIME_BASED = "time_based"
    VARIANT = "variant"
    CUSTOM = "custom"


class FlagStatus(Enum):
    """Status of a feature flag."""
    ENABLED = "enabled"
    DISABLED = "disabled"
    PARTIAL = "partial"  # For percentage-based flags


# ====================
# Data Models
# ====================

@dataclass
class FlagContext:
    """Context for evaluating a feature flag."""
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    environment: str = "development"
    groups: Set[str] = field(default_factory=set)
    attributes: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    
    def get_hash_key(self) -> str:
        """Get a consistent hash key for this context."""
        key_parts = [
            self.user_id or "",
            self.session_id or "",
            self.environment,
        ]
        return hashlib.md5(":".join(key_parts).encode()).hexdigest()


@dataclass
class FlagVariant:
    """A variant for multi-variant flags."""
    name: str
    weight: int  # Weight for random selection (0-100)
    value: Any = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "weight": self.weight, "value": self.value}


@dataclass
class FeatureFlag:
    """Definition of a feature flag."""
    key: str
    name: str
    description: str = ""
    flag_type: FlagType = FlagType.BOOLEAN
    default_value: Any = False
    
    # Boolean/simple configuration
    enabled: bool = False
    
    # Percentage rollout
    percentage: int = 0  # 0-100
    
    # User targeting
    enabled_users: Set[str] = field(default_factory=set)
    disabled_users: Set[str] = field(default_factory=set)
    
    # Group targeting
    enabled_groups: Set[str] = field(default_factory=set)
    
    # Time-based
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    
    # Variants for A/B testing
    variants: List[FlagVariant] = field(default_factory=list)
    
    # Environment overrides
    environment_overrides: Dict[str, bool] = field(default_factory=dict)
    
    # Metadata
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    created_by: Optional[str] = None
    tags: Set[str] = field(default_factory=set)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "key": self.key,
            "name": self.name,
            "description": self.description,
            "flag_type": self.flag_type.value,
            "default_value": self.default_value,
            "enabled": self.enabled,
            "percentage": self.percentage,
            "enabled_users": list(self.enabled_users),
            "disabled_users": list(self.disabled_users),
            "enabled_groups": list(self.enabled_groups),
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "variants": [v.to_dict() for v in self.variants],
            "environment_overrides": self.environment_overrides,
            "tags": list(self.tags),
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'FeatureFlag':
        """Create from dictionary."""
        return cls(
            key=data["key"],
            name=data["name"],
            description=data.get("description", ""),
            flag_type=FlagType(data.get("flag_type", "boolean")),
            default_value=data.get("default_value", False),
            enabled=data.get("enabled", False),
            percentage=data.get("percentage", 0),
            enabled_users=set(data.get("enabled_users", [])),
            disabled_users=set(data.get("disabled_users", [])),
            enabled_groups=set(data.get("enabled_groups", [])),
            start_time=datetime.fromisoformat(data["start_time"]) if data.get("start_time") else None,
            end_time=datetime.fromisoformat(data["end_time"]) if data.get("end_time") else None,
            variants=[
                FlagVariant(v["name"], v["weight"], v.get("value"))
                for v in data.get("variants", [])
            ],
            environment_overrides=data.get("environment_overrides", {}),
            tags=set(data.get("tags", [])),
        )


@dataclass
class FlagEvaluation:
    """Result of evaluating a feature flag."""
    flag_key: str
    enabled: bool
    value: Any
    variant: Optional[str] = None
    reason: str = ""
    context_hash: str = ""
    evaluated_at: datetime = field(default_factory=datetime.now)


# ====================
# Flag Storage
# ====================

class FlagStorage(ABC):
    """Abstract base class for flag storage."""
    
    @abstractmethod
    async def get_flag(self, key: str) -> Optional[FeatureFlag]:
        """Get a flag by key."""
        pass
    
    @abstractmethod
    async def set_flag(self, flag: FeatureFlag):
        """Set a flag."""
        pass
    
    @abstractmethod
    async def delete_flag(self, key: str) -> bool:
        """Delete a flag."""
        pass
    
    @abstractmethod
    async def list_flags(self, tags: Optional[Set[str]] = None) -> List[FeatureFlag]:
        """List all flags."""
        pass


class InMemoryFlagStorage(FlagStorage):
    """In-memory flag storage."""
    
    def __init__(self):
        self._flags: Dict[str, FeatureFlag] = {}
    
    async def get_flag(self, key: str) -> Optional[FeatureFlag]:
        return self._flags.get(key)
    
    async def set_flag(self, flag: FeatureFlag):
        flag.updated_at = datetime.now()
        self._flags[flag.key] = flag
    
    async def delete_flag(self, key: str) -> bool:
        if key in self._flags:
            del self._flags[key]
            return True
        return False
    
    async def list_flags(self, tags: Optional[Set[str]] = None) -> List[FeatureFlag]:
        flags = list(self._flags.values())
        if tags:
            flags = [f for f in flags if f.tags & tags]
        return flags


class FileFlagStorage(FlagStorage):
    """File-based flag storage (JSON)."""
    
    def __init__(self, filepath: str = "feature_flags.json"):
        self.filepath = filepath
        self._flags: Dict[str, FeatureFlag] = {}
        self._loaded = False
    
    async def _load(self):
        """Load flags from file."""
        if self._loaded:
            return
        
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, 'r') as f:
                    data = json.load(f)
                    self._flags = {
                        k: FeatureFlag.from_dict(v) 
                        for k, v in data.items()
                    }
            except Exception as e:
                logger.error(f"Failed to load flags: {e}")
        
        self._loaded = True
    
    async def _save(self):
        """Save flags to file."""
        try:
            with open(self.filepath, 'w') as f:
                data = {k: v.to_dict() for k, v in self._flags.items()}
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save flags: {e}")
    
    async def get_flag(self, key: str) -> Optional[FeatureFlag]:
        await self._load()
        return self._flags.get(key)
    
    async def set_flag(self, flag: FeatureFlag):
        await self._load()
        flag.updated_at = datetime.now()
        self._flags[flag.key] = flag
        await self._save()
    
    async def delete_flag(self, key: str) -> bool:
        await self._load()
        if key in self._flags:
            del self._flags[key]
            await self._save()
            return True
        return False
    
    async def list_flags(self, tags: Optional[Set[str]] = None) -> List[FeatureFlag]:
        await self._load()
        flags = list(self._flags.values())
        if tags:
            flags = [f for f in flags if f.tags & tags]
        return flags


class EnvironmentFlagStorage(FlagStorage):
    """Environment variable-based flag storage."""
    
    def __init__(self, prefix: str = "FEATURE_"):
        self.prefix = prefix
    
    async def get_flag(self, key: str) -> Optional[FeatureFlag]:
        env_key = f"{self.prefix}{key.upper()}"
        value = os.environ.get(env_key)
        
        if value is not None:
            enabled = value.lower() in ("true", "1", "yes", "on")
            return FeatureFlag(
                key=key,
                name=key,
                description=f"Environment flag: {env_key}",
                enabled=enabled,
                default_value=enabled,
            )
        
        return None
    
    async def set_flag(self, flag: FeatureFlag):
        env_key = f"{self.prefix}{flag.key.upper()}"
        os.environ[env_key] = "true" if flag.enabled else "false"
    
    async def delete_flag(self, key: str) -> bool:
        env_key = f"{self.prefix}{key.upper()}"
        if env_key in os.environ:
            del os.environ[env_key]
            return True
        return False
    
    async def list_flags(self, tags: Optional[Set[str]] = None) -> List[FeatureFlag]:
        flags = []
        for key, value in os.environ.items():
            if key.startswith(self.prefix):
                flag_key = key[len(self.prefix):].lower()
                enabled = value.lower() in ("true", "1", "yes", "on")
                flags.append(FeatureFlag(
                    key=flag_key,
                    name=flag_key,
                    enabled=enabled,
                    default_value=enabled,
                ))
        return flags


# ====================
# Flag Evaluator
# ====================

class FlagEvaluator:
    """Evaluates feature flags based on context."""
    
    def __init__(self, storage: FlagStorage):
        self.storage = storage
        self._cache: Dict[str, FeatureFlag] = {}
        self._cache_ttl: Dict[str, datetime] = {}
        self._cache_duration = timedelta(minutes=5)
    
    async def _get_flag(self, key: str) -> Optional[FeatureFlag]:
        """Get flag with caching."""
        now = datetime.now()
        
        # Check cache
        if key in self._cache:
            if now < self._cache_ttl.get(key, now):
                return self._cache[key]
        
        # Fetch from storage
        flag = await self.storage.get_flag(key)
        
        if flag:
            self._cache[key] = flag
            self._cache_ttl[key] = now + self._cache_duration
        
        return flag
    
    def _hash_to_percentage(self, key: str, context: FlagContext) -> int:
        """Convert context to a consistent percentage (0-99)."""
        hash_input = f"{key}:{context.user_id or context.session_id or ''}"
        hash_value = int(hashlib.md5(hash_input.encode()).hexdigest(), 16)
        return hash_value % 100
    
    def _select_variant(self, flag: FeatureFlag, context: FlagContext) -> Optional[FlagVariant]:
        """Select a variant based on weights."""
        if not flag.variants:
            return None
        
        # Get consistent random value for this context
        hash_input = f"{flag.key}:variant:{context.user_id or context.session_id or ''}"
        hash_value = int(hashlib.md5(hash_input.encode()).hexdigest(), 16)
        roll = hash_value % 100
        
        cumulative = 0
        for variant in flag.variants:
            cumulative += variant.weight
            if roll < cumulative:
                return variant
        
        return flag.variants[-1] if flag.variants else None
    
    async def evaluate(
        self,
        key: str,
        context: Optional[FlagContext] = None,
        default: Any = False,
    ) -> FlagEvaluation:
        """Evaluate a feature flag."""
        context = context or FlagContext()
        flag = await self._get_flag(key)
        
        if not flag:
            return FlagEvaluation(
                flag_key=key,
                enabled=bool(default),
                value=default,
                reason="flag_not_found",
                context_hash=context.get_hash_key(),
            )
        
        # Check environment override
        if context.environment in flag.environment_overrides:
            enabled = flag.environment_overrides[context.environment]
            return FlagEvaluation(
                flag_key=key,
                enabled=enabled,
                value=enabled,
                reason="environment_override",
                context_hash=context.get_hash_key(),
            )
        
        # Check disabled users
        if context.user_id and context.user_id in flag.disabled_users:
            return FlagEvaluation(
                flag_key=key,
                enabled=False,
                value=False,
                reason="user_disabled",
                context_hash=context.get_hash_key(),
            )
        
        # Check enabled users
        if context.user_id and context.user_id in flag.enabled_users:
            return self._evaluate_enabled(flag, context, "user_enabled")
        
        # Check groups
        if context.groups & flag.enabled_groups:
            return self._evaluate_enabled(flag, context, "group_enabled")
        
        # Check time-based
        if flag.flag_type == FlagType.TIME_BASED:
            now = context.timestamp
            if flag.start_time and now < flag.start_time:
                return FlagEvaluation(
                    flag_key=key,
                    enabled=False,
                    value=False,
                    reason="before_start_time",
                    context_hash=context.get_hash_key(),
                )
            if flag.end_time and now > flag.end_time:
                return FlagEvaluation(
                    flag_key=key,
                    enabled=False,
                    value=False,
                    reason="after_end_time",
                    context_hash=context.get_hash_key(),
                )
            return self._evaluate_enabled(flag, context, "time_based_active")
        
        # Check percentage rollout
        if flag.flag_type == FlagType.PERCENTAGE or flag.percentage > 0:
            user_percentage = self._hash_to_percentage(key, context)
            if user_percentage < flag.percentage:
                return self._evaluate_enabled(flag, context, f"percentage_rollout_{flag.percentage}")
            else:
                return FlagEvaluation(
                    flag_key=key,
                    enabled=False,
                    value=False,
                    reason=f"percentage_excluded_{flag.percentage}",
                    context_hash=context.get_hash_key(),
                )
        
        # Default evaluation
        if flag.enabled:
            return self._evaluate_enabled(flag, context, "globally_enabled")
        
        return FlagEvaluation(
            flag_key=key,
            enabled=False,
            value=flag.default_value,
            reason="globally_disabled",
            context_hash=context.get_hash_key(),
        )
    
    def _evaluate_enabled(
        self,
        flag: FeatureFlag,
        context: FlagContext,
        reason: str,
    ) -> FlagEvaluation:
        """Create an enabled evaluation, potentially with variant."""
        variant = None
        value = True
        
        if flag.variants:
            selected = self._select_variant(flag, context)
            if selected:
                variant = selected.name
                value = selected.value if selected.value is not None else True
        
        return FlagEvaluation(
            flag_key=flag.key,
            enabled=True,
            value=value,
            variant=variant,
            reason=reason,
            context_hash=context.get_hash_key(),
        )
    
    def clear_cache(self):
        """Clear the flag cache."""
        self._cache.clear()
        self._cache_ttl.clear()


# ====================
# Feature Flag Manager
# ====================

class FeatureFlagManager:
    """High-level manager for feature flags."""
    
    def __init__(
        self,
        storage: Optional[FlagStorage] = None,
        default_environment: str = "development",
    ):
        self.storage = storage or InMemoryFlagStorage()
        self.evaluator = FlagEvaluator(self.storage)
        self.default_environment = default_environment
        self._audit_log: List[Dict[str, Any]] = []
    
    async def is_enabled(
        self,
        key: str,
        user_id: Optional[str] = None,
        groups: Optional[Set[str]] = None,
        attributes: Optional[Dict[str, Any]] = None,
        default: bool = False,
    ) -> bool:
        """Check if a feature flag is enabled."""
        context = FlagContext(
            user_id=user_id,
            environment=self.default_environment,
            groups=groups or set(),
            attributes=attributes or {},
        )
        
        result = await self.evaluator.evaluate(key, context, default)
        return result.enabled
    
    async def get_value(
        self,
        key: str,
        user_id: Optional[str] = None,
        groups: Optional[Set[str]] = None,
        default: Any = None,
    ) -> Any:
        """Get the value of a feature flag (for variants)."""
        context = FlagContext(
            user_id=user_id,
            environment=self.default_environment,
            groups=groups or set(),
        )
        
        result = await self.evaluator.evaluate(key, context, default)
        return result.value
    
    async def get_variant(
        self,
        key: str,
        user_id: Optional[str] = None,
        groups: Optional[Set[str]] = None,
    ) -> Optional[str]:
        """Get the selected variant for a feature flag."""
        context = FlagContext(
            user_id=user_id,
            environment=self.default_environment,
            groups=groups or set(),
        )
        
        result = await self.evaluator.evaluate(key, context)
        return result.variant
    
    async def create_flag(
        self,
        key: str,
        name: str,
        description: str = "",
        flag_type: FlagType = FlagType.BOOLEAN,
        enabled: bool = False,
        percentage: int = 0,
        created_by: Optional[str] = None,
        tags: Optional[Set[str]] = None,
    ) -> FeatureFlag:
        """Create a new feature flag."""
        flag = FeatureFlag(
            key=key,
            name=name,
            description=description,
            flag_type=flag_type,
            enabled=enabled,
            percentage=percentage,
            created_by=created_by,
            tags=tags or set(),
        )
        
        await self.storage.set_flag(flag)
        self._log_audit("create", key, created_by)
        
        return flag
    
    async def update_flag(
        self,
        key: str,
        enabled: Optional[bool] = None,
        percentage: Optional[int] = None,
        updated_by: Optional[str] = None,
        **kwargs,
    ) -> Optional[FeatureFlag]:
        """Update a feature flag."""
        flag = await self.storage.get_flag(key)
        if not flag:
            return None
        
        if enabled is not None:
            flag.enabled = enabled
        if percentage is not None:
            flag.percentage = percentage
        
        for attr, value in kwargs.items():
            if hasattr(flag, attr):
                setattr(flag, attr, value)
        
        flag.updated_at = datetime.now()
        await self.storage.set_flag(flag)
        self.evaluator.clear_cache()
        self._log_audit("update", key, updated_by)
        
        return flag
    
    async def delete_flag(self, key: str, deleted_by: Optional[str] = None) -> bool:
        """Delete a feature flag."""
        result = await self.storage.delete_flag(key)
        if result:
            self.evaluator.clear_cache()
            self._log_audit("delete", key, deleted_by)
        return result
    
    async def list_flags(self, tags: Optional[Set[str]] = None) -> List[FeatureFlag]:
        """List all feature flags."""
        return await self.storage.list_flags(tags)
    
    async def add_user_to_flag(
        self,
        key: str,
        user_id: str,
        enabled: bool = True,
    ) -> bool:
        """Add a user to a flag's enabled/disabled list."""
        flag = await self.storage.get_flag(key)
        if not flag:
            return False
        
        if enabled:
            flag.enabled_users.add(user_id)
            flag.disabled_users.discard(user_id)
        else:
            flag.disabled_users.add(user_id)
            flag.enabled_users.discard(user_id)
        
        await self.storage.set_flag(flag)
        self.evaluator.clear_cache()
        return True
    
    async def set_percentage(self, key: str, percentage: int) -> bool:
        """Set the rollout percentage for a flag."""
        if not 0 <= percentage <= 100:
            raise ValueError("Percentage must be between 0 and 100")
        
        flag = await self.storage.get_flag(key)
        if not flag:
            return False
        
        flag.percentage = percentage
        flag.flag_type = FlagType.PERCENTAGE
        await self.storage.set_flag(flag)
        self.evaluator.clear_cache()
        return True
    
    async def add_variant(
        self,
        key: str,
        variant_name: str,
        weight: int,
        value: Any = None,
    ) -> bool:
        """Add a variant to a flag."""
        flag = await self.storage.get_flag(key)
        if not flag:
            return False
        
        flag.variants.append(FlagVariant(variant_name, weight, value))
        flag.flag_type = FlagType.VARIANT
        await self.storage.set_flag(flag)
        self.evaluator.clear_cache()
        return True
    
    def _log_audit(self, action: str, key: str, user: Optional[str]):
        """Log an audit entry."""
        self._audit_log.append({
            "action": action,
            "flag_key": key,
            "user": user,
            "timestamp": datetime.now().isoformat(),
        })
    
    def get_audit_log(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get recent audit log entries."""
        return self._audit_log[-limit:]


# ====================
# Decorators
# ====================

def feature_flag(
    key: str,
    default: Any = None,
    fallback_func: Optional[Callable] = None,
):
    """Decorator to conditionally execute a function based on a feature flag."""
    def decorator(func: Callable):
        async def async_wrapper(*args, **kwargs):
            manager = get_feature_flags()
            if await manager.is_enabled(key):
                return await func(*args, **kwargs) if asyncio.iscoroutinefunction(func) else func(*args, **kwargs)
            elif fallback_func:
                return await fallback_func(*args, **kwargs) if asyncio.iscoroutinefunction(fallback_func) else fallback_func(*args, **kwargs)
            return default
        
        def sync_wrapper(*args, **kwargs):
            # For sync functions, run async check in event loop
            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
            
            enabled = loop.run_until_complete(get_feature_flags().is_enabled(key))
            if enabled:
                return func(*args, **kwargs)
            elif fallback_func:
                return fallback_func(*args, **kwargs)
            return default
        
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper
    
    return decorator


# ====================
# Global Instance
# ====================

_manager_instance: Optional[FeatureFlagManager] = None


def get_feature_flags(
    storage: Optional[FlagStorage] = None,
    environment: Optional[str] = None,
) -> FeatureFlagManager:
    """Get the global feature flag manager."""
    global _manager_instance
    
    if _manager_instance is None:
        env = environment or os.environ.get("ENVIRONMENT", "development")
        _manager_instance = FeatureFlagManager(
            storage=storage or InMemoryFlagStorage(),
            default_environment=env,
        )
    
    return _manager_instance


def reset_feature_flags():
    """Reset the global feature flag manager."""
    global _manager_instance
    _manager_instance = None


# ====================
# Pre-defined Flags
# ====================

async def setup_default_flags(manager: FeatureFlagManager):
    """Setup default feature flags for the application."""
    defaults = [
        {
            "key": "new_reasoning_engine",
            "name": "New Reasoning Engine",
            "description": "Use the new thinking/reasoning engine for agents",
            "enabled": True,
        },
        {
            "key": "streaming_responses",
            "name": "Streaming Responses",
            "description": "Enable streaming responses via WebSocket",
            "enabled": True,
        },
        {
            "key": "multi_model_support",
            "name": "Multi-Model Support",
            "description": "Allow using multiple AI models",
            "enabled": True,
        },
        {
            "key": "advanced_caching",
            "name": "Advanced Caching",
            "description": "Enable advanced response caching",
            "percentage": 50,
            "flag_type": FlagType.PERCENTAGE,
        },
        {
            "key": "experimental_features",
            "name": "Experimental Features",
            "description": "Enable experimental features for beta users",
            "enabled": False,
        },
    ]
    
    for flag_data in defaults:
        existing = await manager.storage.get_flag(flag_data["key"])
        if not existing:
            await manager.create_flag(**flag_data)
