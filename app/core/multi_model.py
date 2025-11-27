"""
Multi-Model Support for ADK.

This module provides support for multiple LLM providers:
- Google Gemini (default)
- OpenAI GPT models
- Anthropic Claude
- Local LLMs via Ollama
- Azure OpenAI
"""
from typing import Dict, Any, Optional, List, Union, Callable
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod
import os
import asyncio
from datetime import datetime

from app.utils.logger import setup_logger
from app.config import config

logger = setup_logger(__name__)


class ModelProvider(Enum):
    """Supported model providers."""
    GEMINI = "gemini"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"
    AZURE_OPENAI = "azure_openai"
    CUSTOM = "custom"


@dataclass
class ModelConfig:
    """Configuration for a model."""
    provider: ModelProvider
    model_name: str
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 4096
    timeout: float = 60.0
    extra_params: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider.value,
            "model_name": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout
        }


@dataclass
class ModelResponse:
    """Standardized response from any model."""
    content: str
    model: str
    provider: ModelProvider
    usage: Dict[str, int] = field(default_factory=dict)
    finish_reason: Optional[str] = None
    latency_ms: float = 0.0
    raw_response: Optional[Any] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "model": self.model,
            "provider": self.provider.value,
            "usage": self.usage,
            "finish_reason": self.finish_reason,
            "latency_ms": self.latency_ms
        }


class BaseModelClient(ABC):
    """Abstract base class for model clients."""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.provider = config.provider
        self._initialized = False
    
    @abstractmethod
    def initialize(self) -> bool:
        """Initialize the client. Returns True if successful."""
        pass
    
    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> ModelResponse:
        """Generate a response synchronously."""
        pass
    
    @abstractmethod
    async def generate_async(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> ModelResponse:
        """Generate a response asynchronously."""
        pass
    
    def is_available(self) -> bool:
        """Check if the model client is available."""
        return self._initialized


class GeminiClient(BaseModelClient):
    """Client for Google Gemini models."""
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.client = None
    
    def initialize(self) -> bool:
        try:
            from google import genai
            
            api_key = self.config.api_key or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                logger.error("Gemini API key not found")
                return False
            
            self.client = genai.Client(api_key=api_key)
            self._initialized = True
            logger.info(f"Gemini client initialized: {self.config.model_name}")
            return True
        except ImportError:
            logger.error("google-genai package not installed")
            return False
        except Exception as e:
            logger.error(f"Failed to initialize Gemini client: {e}")
            return False
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> ModelResponse:
        import time
        start = time.time()
        
        contents = prompt
        if system_prompt:
            contents = f"{system_prompt}\n\n{prompt}"
        
        response = self.client.models.generate_content(
            model=self.config.model_name,
            contents=contents,
            config={
                "temperature": kwargs.get("temperature", self.config.temperature),
                "max_output_tokens": kwargs.get("max_tokens", self.config.max_tokens)
            }
        )
        
        latency = (time.time() - start) * 1000
        
        return ModelResponse(
            content=response.text,
            model=self.config.model_name,
            provider=self.provider,
            usage={
                "prompt_tokens": getattr(response, "prompt_token_count", 0),
                "completion_tokens": getattr(response, "candidates_token_count", 0)
            },
            latency_ms=latency,
            raw_response=response
        )
    
    async def generate_async(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> ModelResponse:
        return await asyncio.get_event_loop().run_in_executor(
            None, lambda: self.generate(prompt, system_prompt, **kwargs)
        )


class OpenAIClient(BaseModelClient):
    """Client for OpenAI models."""
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.client = None
    
    def initialize(self) -> bool:
        try:
            from openai import OpenAI
            
            api_key = self.config.api_key or os.getenv("OPENAI_API_KEY")
            if not api_key:
                logger.error("OpenAI API key not found")
                return False
            
            self.client = OpenAI(
                api_key=api_key,
                base_url=self.config.api_base
            )
            self._initialized = True
            logger.info(f"OpenAI client initialized: {self.config.model_name}")
            return True
        except ImportError:
            logger.error("openai package not installed")
            return False
        except Exception as e:
            logger.error(f"Failed to initialize OpenAI client: {e}")
            return False
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> ModelResponse:
        import time
        start = time.time()
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        response = self.client.chat.completions.create(
            model=self.config.model_name,
            messages=messages,
            temperature=kwargs.get("temperature", self.config.temperature),
            max_tokens=kwargs.get("max_tokens", self.config.max_tokens)
        )
        
        latency = (time.time() - start) * 1000
        
        return ModelResponse(
            content=response.choices[0].message.content,
            model=self.config.model_name,
            provider=self.provider,
            usage={
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            },
            finish_reason=response.choices[0].finish_reason,
            latency_ms=latency,
            raw_response=response
        )
    
    async def generate_async(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> ModelResponse:
        try:
            from openai import AsyncOpenAI
            import time
            
            api_key = self.config.api_key or os.getenv("OPENAI_API_KEY")
            async_client = AsyncOpenAI(api_key=api_key, base_url=self.config.api_base)
            
            start = time.time()
            
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            
            response = await async_client.chat.completions.create(
                model=self.config.model_name,
                messages=messages,
                temperature=kwargs.get("temperature", self.config.temperature),
                max_tokens=kwargs.get("max_tokens", self.config.max_tokens)
            )
            
            latency = (time.time() - start) * 1000
            
            return ModelResponse(
                content=response.choices[0].message.content,
                model=self.config.model_name,
                provider=self.provider,
                usage={
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens
                },
                finish_reason=response.choices[0].finish_reason,
                latency_ms=latency,
                raw_response=response
            )
        except ImportError:
            return await asyncio.get_event_loop().run_in_executor(
                None, lambda: self.generate(prompt, system_prompt, **kwargs)
            )


class AnthropicClient(BaseModelClient):
    """Client for Anthropic Claude models."""
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.client = None
    
    def initialize(self) -> bool:
        try:
            from anthropic import Anthropic
            
            api_key = self.config.api_key or os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                logger.error("Anthropic API key not found")
                return False
            
            self.client = Anthropic(api_key=api_key)
            self._initialized = True
            logger.info(f"Anthropic client initialized: {self.config.model_name}")
            return True
        except ImportError:
            logger.error("anthropic package not installed")
            return False
        except Exception as e:
            logger.error(f"Failed to initialize Anthropic client: {e}")
            return False
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> ModelResponse:
        import time
        start = time.time()
        
        response = self.client.messages.create(
            model=self.config.model_name,
            max_tokens=kwargs.get("max_tokens", self.config.max_tokens),
            system=system_prompt or "",
            messages=[{"role": "user", "content": prompt}]
        )
        
        latency = (time.time() - start) * 1000
        
        return ModelResponse(
            content=response.content[0].text,
            model=self.config.model_name,
            provider=self.provider,
            usage={
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens
            },
            finish_reason=response.stop_reason,
            latency_ms=latency,
            raw_response=response
        )
    
    async def generate_async(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> ModelResponse:
        return await asyncio.get_event_loop().run_in_executor(
            None, lambda: self.generate(prompt, system_prompt, **kwargs)
        )


class OllamaClient(BaseModelClient):
    """Client for local Ollama models."""
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.base_url = config.api_base or "http://localhost:11434"
    
    def initialize(self) -> bool:
        try:
            import requests
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                self._initialized = True
                logger.info(f"Ollama client initialized: {self.config.model_name}")
                return True
            return False
        except Exception as e:
            logger.error(f"Failed to connect to Ollama: {e}")
            return False
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> ModelResponse:
        import requests
        import time
        
        start = time.time()
        
        data = {
            "model": self.config.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", self.config.temperature)
            }
        }
        
        if system_prompt:
            data["system"] = system_prompt
        
        response = requests.post(
            f"{self.base_url}/api/generate",
            json=data,
            timeout=self.config.timeout
        )
        response.raise_for_status()
        result = response.json()
        
        latency = (time.time() - start) * 1000
        
        return ModelResponse(
            content=result.get("response", ""),
            model=self.config.model_name,
            provider=self.provider,
            usage={
                "prompt_tokens": result.get("prompt_eval_count", 0),
                "completion_tokens": result.get("eval_count", 0)
            },
            latency_ms=latency,
            raw_response=result
        )
    
    async def generate_async(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> ModelResponse:
        return await asyncio.get_event_loop().run_in_executor(
            None, lambda: self.generate(prompt, system_prompt, **kwargs)
        )


class ModelManager:
    """
    Manager for multiple model clients.
    
    Features:
    - Multiple provider support
    - Automatic fallback
    - Load balancing
    - Cost tracking
    """
    
    def __init__(self):
        self._clients: Dict[str, BaseModelClient] = {}
        self._primary: Optional[str] = None
        self._fallback_chain: List[str] = []
        self._usage_stats: Dict[str, Dict[str, int]] = {}
        
        logger.info("ModelManager initialized")
    
    def register_client(
        self,
        name: str,
        config: ModelConfig,
        is_primary: bool = False
    ) -> bool:
        """
        Register a model client.
        
        Args:
            name: Unique name for this client
            config: Model configuration
            is_primary: Whether this is the primary model
            
        Returns:
            True if registration successful
        """
        client_class = {
            ModelProvider.GEMINI: GeminiClient,
            ModelProvider.OPENAI: OpenAIClient,
            ModelProvider.ANTHROPIC: AnthropicClient,
            ModelProvider.OLLAMA: OllamaClient
        }.get(config.provider)
        
        if not client_class:
            logger.error(f"Unknown provider: {config.provider}")
            return False
        
        client = client_class(config)
        if not client.initialize():
            logger.warning(f"Failed to initialize client: {name}")
            return False
        
        self._clients[name] = client
        self._usage_stats[name] = {"calls": 0, "tokens": 0, "errors": 0}
        
        if is_primary or not self._primary:
            self._primary = name
        
        logger.info(f"Registered model client: {name} (primary={is_primary})")
        return True
    
    def set_fallback_chain(self, names: List[str]) -> None:
        """Set the fallback chain for automatic failover."""
        self._fallback_chain = [n for n in names if n in self._clients]
        logger.info(f"Fallback chain set: {self._fallback_chain}")
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        client_name: Optional[str] = None,
        use_fallback: bool = True,
        **kwargs
    ) -> ModelResponse:
        """
        Generate a response using the specified or primary client.
        
        Args:
            prompt: User prompt
            system_prompt: System prompt
            client_name: Specific client to use (optional)
            use_fallback: Whether to try fallback on failure
            **kwargs: Additional generation parameters
            
        Returns:
            ModelResponse from the model
        """
        clients_to_try = []
        
        if client_name and client_name in self._clients:
            clients_to_try.append(client_name)
        elif self._primary:
            clients_to_try.append(self._primary)
        
        if use_fallback:
            clients_to_try.extend([c for c in self._fallback_chain if c not in clients_to_try])
        
        last_error = None
        
        for name in clients_to_try:
            client = self._clients[name]
            try:
                response = client.generate(prompt, system_prompt, **kwargs)
                self._usage_stats[name]["calls"] += 1
                self._usage_stats[name]["tokens"] += (
                    response.usage.get("prompt_tokens", 0) +
                    response.usage.get("completion_tokens", 0)
                )
                return response
            except Exception as e:
                self._usage_stats[name]["errors"] += 1
                last_error = e
                logger.warning(f"Client {name} failed: {e}, trying fallback...")
        
        raise RuntimeError(f"All model clients failed. Last error: {last_error}")
    
    async def generate_async(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        client_name: Optional[str] = None,
        use_fallback: bool = True,
        **kwargs
    ) -> ModelResponse:
        """Async version of generate."""
        clients_to_try = []
        
        if client_name and client_name in self._clients:
            clients_to_try.append(client_name)
        elif self._primary:
            clients_to_try.append(self._primary)
        
        if use_fallback:
            clients_to_try.extend([c for c in self._fallback_chain if c not in clients_to_try])
        
        last_error = None
        
        for name in clients_to_try:
            client = self._clients[name]
            try:
                response = await client.generate_async(prompt, system_prompt, **kwargs)
                self._usage_stats[name]["calls"] += 1
                self._usage_stats[name]["tokens"] += (
                    response.usage.get("prompt_tokens", 0) +
                    response.usage.get("completion_tokens", 0)
                )
                return response
            except Exception as e:
                self._usage_stats[name]["errors"] += 1
                last_error = e
                logger.warning(f"Client {name} failed: {e}, trying fallback...")
        
        raise RuntimeError(f"All model clients failed. Last error: {last_error}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get usage statistics."""
        return {
            "primary": self._primary,
            "fallback_chain": self._fallback_chain,
            "clients": {
                name: {
                    "provider": client.provider.value,
                    "model": client.config.model_name,
                    "available": client.is_available(),
                    **self._usage_stats.get(name, {})
                }
                for name, client in self._clients.items()
            }
        }


# Global model manager
model_manager = ModelManager()


def get_model_manager() -> ModelManager:
    """Get the global model manager."""
    return model_manager


def setup_default_models() -> None:
    """Setup default model configuration from environment."""
    # Gemini (primary)
    if os.getenv("GOOGLE_API_KEY"):
        model_manager.register_client(
            "gemini",
            ModelConfig(
                provider=ModelProvider.GEMINI,
                model_name=os.getenv("GEMINI_MODEL", "gemini-2.0-flash-exp")
            ),
            is_primary=True
        )
    
    # OpenAI (fallback)
    if os.getenv("OPENAI_API_KEY"):
        model_manager.register_client(
            "openai",
            ModelConfig(
                provider=ModelProvider.OPENAI,
                model_name=os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            )
        )
    
    # Anthropic (fallback)
    if os.getenv("ANTHROPIC_API_KEY"):
        model_manager.register_client(
            "anthropic",
            ModelConfig(
                provider=ModelProvider.ANTHROPIC,
                model_name=os.getenv("ANTHROPIC_MODEL", "claude-3-haiku-20240307")
            )
        )
    
    # Set fallback chain
    model_manager.set_fallback_chain(["openai", "anthropic"])
