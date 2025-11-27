"""
Prompt Versioning System.

This module provides version control for prompts,
enabling A/B testing, rollback, and prompt analytics.
"""
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import hashlib
import json
import threading
import re
from collections import defaultdict

from app.utils.logger import setup_logger

logger = setup_logger(__name__)


class PromptStatus(Enum):
    """Prompt version status."""
    DRAFT = "draft"
    ACTIVE = "active"
    DEPRECATED = "deprecated"
    ARCHIVED = "archived"


@dataclass
class PromptVariable:
    """A variable in a prompt template."""
    name: str
    description: str = ""
    default_value: Optional[str] = None
    required: bool = True
    validator: Optional[Callable[[str], bool]] = None


@dataclass
class PromptVersion:
    """A versioned prompt."""
    id: str
    name: str
    template: str
    version: str
    status: PromptStatus = PromptStatus.DRAFT
    description: str = ""
    variables: List[PromptVariable] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    created_by: str = ""
    parent_version: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Performance tracking
    usage_count: int = 0
    success_count: int = 0
    avg_response_time: float = 0.0
    avg_token_count: float = 0.0
    
    def __post_init__(self):
        if not self.id:
            self.id = self._generate_id()
    
    def _generate_id(self) -> str:
        """Generate unique ID for this version."""
        content = f"{self.name}:{self.version}:{self.template}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]
    
    def render(self, **kwargs) -> str:
        """
        Render the prompt template with variables.
        
        Args:
            **kwargs: Variable values
            
        Returns:
            Rendered prompt string
        """
        result = self.template
        
        for var in self.variables:
            value = kwargs.get(var.name, var.default_value)
            
            if value is None and var.required:
                raise ValueError(f"Missing required variable: {var.name}")
            
            if value is not None:
                if var.validator and not var.validator(value):
                    raise ValueError(f"Invalid value for {var.name}: {value}")
                
                # Replace {{variable}} or {variable} patterns
                result = result.replace(f"{{{{{var.name}}}}}", str(value))
                result = result.replace(f"{{{var.name}}}", str(value))
        
        return result
    
    def record_usage(
        self,
        success: bool,
        response_time: float,
        token_count: int
    ) -> None:
        """Record usage metrics for this prompt version."""
        self.usage_count += 1
        if success:
            self.success_count += 1
        
        # Rolling average
        n = self.usage_count
        self.avg_response_time = (
            (self.avg_response_time * (n - 1) + response_time) / n
        )
        self.avg_token_count = (
            (self.avg_token_count * (n - 1) + token_count) / n
        )
    
    @property
    def success_rate(self) -> float:
        """Get success rate percentage."""
        if self.usage_count == 0:
            return 0.0
        return (self.success_count / self.usage_count) * 100
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "template": self.template,
            "version": self.version,
            "status": self.status.value,
            "description": self.description,
            "variables": [
                {"name": v.name, "description": v.description, 
                 "default_value": v.default_value, "required": v.required}
                for v in self.variables
            ],
            "created_at": self.created_at.isoformat(),
            "created_by": self.created_by,
            "parent_version": self.parent_version,
            "metadata": self.metadata,
            "metrics": {
                "usage_count": self.usage_count,
                "success_count": self.success_count,
                "success_rate": f"{self.success_rate:.1f}%",
                "avg_response_time": f"{self.avg_response_time:.2f}s",
                "avg_token_count": f"{self.avg_token_count:.0f}"
            }
        }


@dataclass
class ABTest:
    """A/B test configuration."""
    id: str
    name: str
    prompt_name: str
    variants: Dict[str, float]  # version_id -> traffic percentage
    created_at: datetime = field(default_factory=datetime.now)
    end_date: Optional[datetime] = None
    is_active: bool = True
    winner: Optional[str] = None
    
    def select_variant(self) -> str:
        """Select a variant based on traffic distribution."""
        import random
        r = random.random() * 100
        cumulative = 0.0
        
        for version_id, percentage in self.variants.items():
            cumulative += percentage
            if r <= cumulative:
                return version_id
        
        # Fallback to first variant
        return list(self.variants.keys())[0]


class PromptRegistry:
    """
    Registry for versioned prompts.
    
    Features:
    - Version control (create, update, rollback)
    - A/B testing
    - Usage analytics
    - Variable management
    """
    
    def __init__(self):
        self._prompts: Dict[str, Dict[str, PromptVersion]] = defaultdict(dict)
        self._active: Dict[str, str] = {}  # name -> active version id
        self._ab_tests: Dict[str, ABTest] = {}
        self._lock = threading.RLock()
        
        logger.info("PromptRegistry initialized")
    
    def register(
        self,
        name: str,
        template: str,
        version: str,
        description: str = "",
        variables: Optional[List[Dict[str, Any]]] = None,
        created_by: str = "",
        make_active: bool = False,
        parent_version: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> PromptVersion:
        """
        Register a new prompt version.
        
        Args:
            name: Prompt name
            template: Prompt template with {{variable}} placeholders
            version: Version string (e.g., "1.0.0")
            description: Description of this version
            variables: List of variable definitions
            created_by: Creator identifier
            make_active: Whether to make this the active version
            parent_version: Parent version ID (for tracking history)
            metadata: Additional metadata
            
        Returns:
            The created PromptVersion
        """
        # Parse variables from template if not provided
        if variables is None:
            variables = self._extract_variables(template)
        
        prompt_vars = [
            PromptVariable(
                name=v.get("name", v) if isinstance(v, dict) else v,
                description=v.get("description", "") if isinstance(v, dict) else "",
                default_value=v.get("default_value") if isinstance(v, dict) else None,
                required=v.get("required", True) if isinstance(v, dict) else True
            )
            for v in variables
        ]
        
        prompt = PromptVersion(
            id="",  # Will be generated
            name=name,
            template=template,
            version=version,
            description=description,
            variables=prompt_vars,
            created_by=created_by,
            parent_version=parent_version,
            metadata=metadata or {}
        )
        
        with self._lock:
            self._prompts[name][prompt.id] = prompt
            
            if make_active or name not in self._active:
                self._active[name] = prompt.id
                prompt.status = PromptStatus.ACTIVE
            
            logger.info(f"Registered prompt '{name}' version {version} (id={prompt.id})")
            return prompt
    
    def _extract_variables(self, template: str) -> List[str]:
        """Extract variable names from template."""
        # Match {{variable}} and {variable} patterns
        pattern = r'\{\{?(\w+)\}?\}'
        matches = re.findall(pattern, template)
        return list(set(matches))
    
    def get(
        self,
        name: str,
        version_id: Optional[str] = None,
        use_ab_test: bool = True
    ) -> Optional[PromptVersion]:
        """
        Get a prompt version.
        
        Args:
            name: Prompt name
            version_id: Specific version ID (None for active)
            use_ab_test: Whether to use A/B test variant selection
            
        Returns:
            PromptVersion or None
        """
        with self._lock:
            if name not in self._prompts:
                return None
            
            # Check for active A/B test
            if use_ab_test and name in self._ab_tests:
                test = self._ab_tests[name]
                if test.is_active:
                    version_id = test.select_variant()
            
            if version_id:
                return self._prompts[name].get(version_id)
            
            # Get active version
            active_id = self._active.get(name)
            if active_id:
                return self._prompts[name].get(active_id)
            
            return None
    
    def get_all_versions(self, name: str) -> List[PromptVersion]:
        """Get all versions of a prompt."""
        with self._lock:
            return list(self._prompts.get(name, {}).values())
    
    def set_active(self, name: str, version_id: str) -> bool:
        """Set the active version for a prompt."""
        with self._lock:
            if name not in self._prompts:
                return False
            if version_id not in self._prompts[name]:
                return False
            
            # Deprecate current active
            old_id = self._active.get(name)
            if old_id and old_id in self._prompts[name]:
                self._prompts[name][old_id].status = PromptStatus.DEPRECATED
            
            # Set new active
            self._active[name] = version_id
            self._prompts[name][version_id].status = PromptStatus.ACTIVE
            
            logger.info(f"Set active version for '{name}': {version_id}")
            return True
    
    def rollback(self, name: str, to_version_id: str) -> bool:
        """Rollback to a previous version."""
        return self.set_active(name, to_version_id)
    
    def render(
        self,
        name: str,
        version_id: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Render a prompt with variables.
        
        Args:
            name: Prompt name
            version_id: Specific version (None for active)
            **kwargs: Variable values
            
        Returns:
            Rendered prompt string
        """
        prompt = self.get(name, version_id)
        if not prompt:
            raise ValueError(f"Prompt not found: {name}")
        
        return prompt.render(**kwargs)
    
    # A/B Testing
    
    def create_ab_test(
        self,
        name: str,
        prompt_name: str,
        variants: Dict[str, float],
        end_date: Optional[datetime] = None
    ) -> ABTest:
        """
        Create an A/B test for a prompt.
        
        Args:
            name: Test name
            prompt_name: Prompt to test
            variants: Dict of version_id -> traffic percentage (should sum to 100)
            end_date: Optional end date for the test
            
        Returns:
            ABTest object
        """
        # Validate variants
        total = sum(variants.values())
        if abs(total - 100) > 0.01:
            raise ValueError(f"Variant percentages must sum to 100, got {total}")
        
        for version_id in variants:
            if version_id not in self._prompts.get(prompt_name, {}):
                raise ValueError(f"Unknown version: {version_id}")
        
        test = ABTest(
            id=hashlib.sha256(f"{name}:{prompt_name}".encode()).hexdigest()[:16],
            name=name,
            prompt_name=prompt_name,
            variants=variants,
            end_date=end_date
        )
        
        with self._lock:
            self._ab_tests[prompt_name] = test
            logger.info(f"Created A/B test '{name}' for prompt '{prompt_name}'")
            return test
    
    def end_ab_test(self, prompt_name: str, winner_id: Optional[str] = None) -> bool:
        """
        End an A/B test and optionally set winner.
        
        Args:
            prompt_name: Prompt name
            winner_id: Winning version ID to make active
            
        Returns:
            True if test was ended
        """
        with self._lock:
            if prompt_name not in self._ab_tests:
                return False
            
            test = self._ab_tests[prompt_name]
            test.is_active = False
            
            if winner_id:
                test.winner = winner_id
                self.set_active(prompt_name, winner_id)
            
            del self._ab_tests[prompt_name]
            logger.info(f"Ended A/B test for '{prompt_name}', winner: {winner_id}")
            return True
    
    def get_ab_test_results(self, prompt_name: str) -> Optional[Dict[str, Any]]:
        """Get A/B test results for a prompt."""
        with self._lock:
            if prompt_name not in self._ab_tests:
                return None
            
            test = self._ab_tests[prompt_name]
            results = {
                "test_name": test.name,
                "prompt_name": test.prompt_name,
                "is_active": test.is_active,
                "variants": {}
            }
            
            for version_id in test.variants:
                prompt = self._prompts[prompt_name].get(version_id)
                if prompt:
                    results["variants"][version_id] = {
                        "version": prompt.version,
                        "traffic_percentage": test.variants[version_id],
                        "usage_count": prompt.usage_count,
                        "success_rate": f"{prompt.success_rate:.1f}%",
                        "avg_response_time": f"{prompt.avg_response_time:.2f}s"
                    }
            
            return results
    
    # Analytics
    
    def record_usage(
        self,
        name: str,
        version_id: str,
        success: bool,
        response_time: float,
        token_count: int
    ) -> None:
        """Record usage metrics for a prompt version."""
        with self._lock:
            if name in self._prompts and version_id in self._prompts[name]:
                self._prompts[name][version_id].record_usage(
                    success, response_time, token_count
                )
    
    def get_analytics(self, name: str) -> Dict[str, Any]:
        """Get analytics for all versions of a prompt."""
        with self._lock:
            if name not in self._prompts:
                return {}
            
            return {
                "prompt_name": name,
                "active_version": self._active.get(name),
                "has_ab_test": name in self._ab_tests,
                "versions": [
                    p.to_dict() for p in self._prompts[name].values()
                ]
            }
    
    def export_prompts(self, filepath: str) -> None:
        """Export all prompts to a JSON file."""
        with self._lock:
            data = {
                "prompts": {
                    name: {
                        vid: v.to_dict() for vid, v in versions.items()
                    }
                    for name, versions in self._prompts.items()
                },
                "active": self._active,
                "exported_at": datetime.now().isoformat()
            }
            
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2, default=str)
            
            logger.info(f"Exported prompts to {filepath}")
    
    def import_prompts(self, filepath: str) -> int:
        """Import prompts from a JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        count = 0
        for name, versions in data.get("prompts", {}).items():
            for vid, vdata in versions.items():
                self.register(
                    name=vdata["name"],
                    template=vdata["template"],
                    version=vdata["version"],
                    description=vdata.get("description", ""),
                    variables=vdata.get("variables"),
                    created_by=vdata.get("created_by", ""),
                    metadata=vdata.get("metadata")
                )
                count += 1
        
        logger.info(f"Imported {count} prompt versions from {filepath}")
        return count


# Global registry
_registry: Optional[PromptRegistry] = None


def get_prompt_registry() -> PromptRegistry:
    """Get the global prompt registry."""
    global _registry
    if _registry is None:
        _registry = PromptRegistry()
    return _registry


# Convenience functions

def register_prompt(
    name: str,
    template: str,
    version: str = "1.0.0",
    **kwargs
) -> PromptVersion:
    """Register a prompt with the global registry."""
    return get_prompt_registry().register(name, template, version, **kwargs)


def get_prompt(name: str, **render_kwargs) -> str:
    """Get and render a prompt from the global registry."""
    return get_prompt_registry().render(name, **render_kwargs)
