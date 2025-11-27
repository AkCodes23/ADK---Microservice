"""
Production-grade memory compression and summarization module.
Uses LLM-based context summarization when episodic memory exceeds token limits.
"""
import asyncio
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timezone
from dataclasses import dataclass

import google.generativeai as genai

from app.config import config
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

# Metrics lazy loading
_metrics = None


def get_metrics():
    """Lazy load metrics module."""
    global _metrics
    if _metrics is None:
        try:
            from app.memory.metrics import memory_metrics
            _metrics = memory_metrics
        except ImportError:
            _metrics = None
    return _metrics


def estimate_tokens(text: str) -> int:
    """
    Estimate token count for text.
    Uses a simple heuristic: ~4 characters per token for English.
    For more accurate counting, use tiktoken library.
    
    Args:
        text: Input text
        
    Returns:
        Estimated token count
    """
    if not text:
        return 0
    
    # Simple estimation: ~4 chars per token
    # This is a reasonable approximation for most text
    return len(text) // 4


def estimate_tokens_accurate(text: str) -> int:
    """
    More accurate token estimation using tiktoken if available.
    Falls back to simple estimation if tiktoken is not installed.
    """
    try:
        import tiktoken
        # Use cl100k_base encoding (GPT-4, ChatGPT)
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    except ImportError:
        return estimate_tokens(text)


@dataclass
class CompressionResult:
    """Result of a compression operation."""
    original_text: str
    compressed_text: str
    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    summary_generated: bool
    timestamp: str


class MemoryCompressor:
    """
    Handles memory compression and summarization.
    Uses LLM to generate concise summaries when context exceeds limits.
    """
    
    def __init__(self):
        self.enabled = config.memory_compression.enabled
        self.max_tokens = config.memory_compression.max_tokens
        self.summarization_threshold = config.memory_compression.summarization_threshold
        self.summary_max_tokens = config.memory_compression.summary_max_tokens
        self.model_name = config.memory_compression.summarization_model
        self._model = None
    
    def _get_model(self):
        """Get or create the Gemini model instance."""
        if self._model is None:
            genai.configure(api_key=config.GOOGLE_API_KEY)
            self._model = genai.GenerativeModel(self.model_name)
        return self._model
    
    async def should_compress(self, messages: List[Dict[str, Any]]) -> bool:
        """
        Determine if messages need compression.
        
        Args:
            messages: List of message dictionaries
            
        Returns:
            True if compression is needed
        """
        if not self.enabled:
            return False
        
        total_text = self._messages_to_text(messages)
        token_count = estimate_tokens(total_text)
        
        return token_count > self.summarization_threshold
    
    def _messages_to_text(self, messages: List[Dict[str, Any]]) -> str:
        """Convert messages to plain text."""
        lines = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                lines.append(content)
            elif isinstance(content, dict):
                lines.append(str(content))
        return "\n".join(lines)
    
    async def compress_messages(
        self, 
        messages: List[Dict[str, Any]],
        preserve_recent: int = 3
    ) -> Tuple[List[Dict[str, Any]], Optional[CompressionResult]]:
        """
        Compress a list of messages by summarizing older ones.
        
        Args:
            messages: List of message dictionaries
            preserve_recent: Number of recent messages to keep verbatim
            
        Returns:
            Tuple of (compressed messages, compression result)
        """
        if not self.enabled or not messages:
            return messages, None
        
        metrics = get_metrics()
        start_time = datetime.now(timezone.utc)
        
        try:
            # Split messages into old (to summarize) and recent (to preserve)
            if len(messages) <= preserve_recent:
                return messages, None
            
            old_messages = messages[:-preserve_recent]
            recent_messages = messages[-preserve_recent:]
            
            # Check if summarization is needed
            old_text = self._messages_to_text(old_messages)
            original_tokens = estimate_tokens(old_text)
            
            if original_tokens < self.summarization_threshold // 2:
                # Not enough content to warrant summarization
                return messages, None
            
            # Generate summary
            summary = await self._generate_summary(old_text, old_messages)
            
            if not summary:
                logger.warning("Failed to generate summary, returning original")
                return messages, None
            
            compressed_tokens = estimate_tokens(summary)
            
            # Create summary message
            summary_message = {
                "content": f"[CONVERSATION SUMMARY]\n{summary}",
                "metadata": {
                    "is_summary": True,
                    "summarized_count": len(old_messages),
                    "original_tokens": original_tokens,
                    "compressed_tokens": compressed_tokens
                },
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            
            # Combine summary with recent messages
            compressed_messages = [summary_message] + recent_messages
            
            # Calculate compression ratio
            compression_ratio = compressed_tokens / original_tokens if original_tokens > 0 else 1.0
            
            result = CompressionResult(
                original_text=old_text,
                compressed_text=summary,
                original_tokens=original_tokens,
                compressed_tokens=compressed_tokens,
                compression_ratio=compression_ratio,
                summary_generated=True,
                timestamp=datetime.now(timezone.utc).isoformat()
            )
            
            # Record metrics
            if metrics:
                metrics.compression_operations.labels(status="success").inc()
                metrics.compression_ratio.observe(compression_ratio)
                metrics.tokens_before_compression.observe(original_tokens)
                metrics.tokens_after_compression.observe(compressed_tokens)
            
            logger.info(
                f"Compressed {len(old_messages)} messages: "
                f"{original_tokens} -> {compressed_tokens} tokens "
                f"({compression_ratio:.2%} ratio)"
            )
            
            return compressed_messages, result
            
        except Exception as e:
            logger.error(f"Compression failed: {e}")
            
            if metrics:
                metrics.compression_operations.labels(status="error").inc()
            
            return messages, None
    
    async def _generate_summary(
        self, 
        text: str, 
        messages: List[Dict[str, Any]]
    ) -> Optional[str]:
        """
        Generate a summary of the conversation history.
        
        Args:
            text: Plain text of messages
            messages: Original message list
            
        Returns:
            Summary text or None if failed
        """
        try:
            model = self._get_model()
            
            # Build prompt
            prompt = f"""You are a conversation summarizer. Create a concise summary of the following conversation history that preserves:
1. Key topics discussed
2. Important decisions or conclusions
3. Action items or next steps
4. Relevant context for continuing the conversation

Keep the summary under {self.summary_max_tokens} tokens. Focus on information that would be useful for continuing this conversation.

CONVERSATION HISTORY:
{text}

SUMMARY:"""
            
            # Generate summary
            response = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: model.generate_content(
                    prompt,
                    generation_config={
                        "max_output_tokens": self.summary_max_tokens,
                        "temperature": 0.3  # Lower temperature for factual summary
                    }
                )
            )
            
            if response and response.text:
                return response.text.strip()
            
            return None
            
        except Exception as e:
            logger.error(f"Summary generation failed: {e}")
            return None
    
    async def compress_context(
        self, 
        context: str,
        target_tokens: int = None
    ) -> Tuple[str, Optional[CompressionResult]]:
        """
        Compress a context string to fit within token limits.
        
        Args:
            context: Full context string
            target_tokens: Target token count (uses config if not provided)
            
        Returns:
            Tuple of (compressed context, compression result)
        """
        if not self.enabled:
            return context, None
        
        target_tokens = target_tokens or self.max_tokens
        current_tokens = estimate_tokens(context)
        
        if current_tokens <= target_tokens:
            return context, None
        
        metrics = get_metrics()
        
        try:
            model = self._get_model()
            
            prompt = f"""Condense the following context to be more concise while preserving all critical information. 
Target length: approximately {target_tokens} tokens (roughly {target_tokens * 4} characters).

CONTEXT:
{context}

CONDENSED CONTEXT:"""
            
            response = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: model.generate_content(
                    prompt,
                    generation_config={
                        "max_output_tokens": target_tokens,
                        "temperature": 0.2
                    }
                )
            )
            
            if response and response.text:
                compressed = response.text.strip()
                compressed_tokens = estimate_tokens(compressed)
                
                result = CompressionResult(
                    original_text=context,
                    compressed_text=compressed,
                    original_tokens=current_tokens,
                    compressed_tokens=compressed_tokens,
                    compression_ratio=compressed_tokens / current_tokens,
                    summary_generated=True,
                    timestamp=datetime.now(timezone.utc).isoformat()
                )
                
                if metrics:
                    metrics.compression_operations.labels(status="success").inc()
                    metrics.compression_ratio.observe(result.compression_ratio)
                
                return compressed, result
            
            return context, None
            
        except Exception as e:
            logger.error(f"Context compression failed: {e}")
            
            if metrics:
                metrics.compression_operations.labels(status="error").inc()
            
            return context, None


class SlidingWindowCompressor:
    """
    Alternative compression strategy using sliding window with summarization.
    Maintains a rolling summary of older messages.
    """
    
    def __init__(
        self,
        window_size: int = 10,
        summary_trigger: int = 20
    ):
        self.window_size = window_size
        self.summary_trigger = summary_trigger
        self.compressor = MemoryCompressor()
        self.rolling_summary: Optional[str] = None
        self.summarized_count: int = 0
    
    async def add_message(
        self, 
        messages: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Process messages and compress if needed.
        
        Returns messages with potential summarization of older content.
        """
        if len(messages) < self.summary_trigger:
            return messages
        
        # Compress older messages
        compressed, result = await self.compressor.compress_messages(
            messages,
            preserve_recent=self.window_size
        )
        
        if result:
            self.rolling_summary = result.compressed_text
            self.summarized_count += result.original_tokens
        
        return compressed
    
    def get_summary(self) -> Optional[str]:
        """Get the current rolling summary."""
        return self.rolling_summary


# Global compressor instance
memory_compressor = MemoryCompressor()


async def compress_if_needed(
    messages: List[Dict[str, Any]],
    preserve_recent: int = 3
) -> Tuple[List[Dict[str, Any]], Optional[CompressionResult]]:
    """
    Convenience function to compress messages if needed.
    
    Args:
        messages: List of message dictionaries
        preserve_recent: Number of recent messages to keep verbatim
        
    Returns:
        Tuple of (compressed messages, compression result)
    """
    return await memory_compressor.compress_messages(messages, preserve_recent)
