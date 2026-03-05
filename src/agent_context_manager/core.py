"""
Core ContextManager class for intelligent context management.
Based on TokenOptimizer but extended with priority management and cost optimization.
"""

import re
import json
import tiktoken
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum


class Priority(Enum):
    """Priority levels for context messages."""
    CRITICAL = 4  # System prompts, critical instructions
    HIGH = 3      # Recent user messages, important information
    MEDIUM = 2    # Assistant responses, relevant context
    LOW = 1       # Historical data, examples, background
    TRIVIAL = 0   # Can be dropped first


@dataclass
class ContextMessage:
    """Enhanced message with priority and metadata."""
    content: str
    role: str = "user"
    priority: Priority = Priority.MEDIUM
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=lambda: 0.0)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "content": self.content,
            "role": self.role,
            "priority": self.priority.value,
            "metadata": self.metadata,
            "timestamp": self.timestamp,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ContextMessage":
        """Create from dictionary."""
        return cls(
            content=data["content"],
            role=data.get("role", "user"),
            priority=Priority(data.get("priority", Priority.MEDIUM.value)),
            metadata=data.get("metadata", {}),
            timestamp=data.get("timestamp", 0.0),
        )


class ContextManager:
    """
    Intelligent context manager for AI agents.
    
    Features:
    1. Token counting and monitoring
    2. Priority-based message management
    3. Intelligent compression when near limits
    4. Cost optimization integration
    5. Usage statistics and reporting
    """
    
    def __init__(
        self,
        model: str = "gpt-4",
        max_tokens: int = 128000,
        compression_threshold: float = 0.8,  # Compress when 80% full
        encoding_name: str = "cl100k_base",
        enable_cost_optimization: bool = False,
        budget_guard_api_key: Optional[str] = None,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.compression_threshold = compression_threshold
        self.enable_cost_optimization = enable_cost_optimization
        self.budget_guard_api_key = budget_guard_api_key
        
        # Initialize encoding
        try:
            self.encoding = tiktoken.get_encoding(encoding_name)
        except ValueError:
            print(f"Warning: Encoding '{encoding_name}' not found. Using 'cl100k_base'.")
            self.encoding = tiktoken.get_encoding("cl100k_base")
        
        # Message storage
        self.messages: List[ContextMessage] = []
        
        # Statistics
        self.stats = {
            "total_messages": 0,
            "total_tokens_processed": 0,
            "compressions_performed": 0,
            "tokens_saved": 0,
            "cost_savings": 0.0,
        }
        
        # Initialize cost optimizer if enabled
        self.cost_optimizer = None
        if enable_cost_optimization and budget_guard_api_key:
            try:
                from .cost_integration import CostOptimizer
                self.cost_optimizer = CostOptimizer(api_key=budget_guard_api_key, model=model)
            except ImportError:
                print("Warning: Cost optimization requires agent-budget-guard package")
    
    def estimate_tokens(self, text: str) -> int:
        """Estimate token count for text."""
        return len(self.encoding.encode(text))
    
    def strip_redundant_whitespace(self, text: str) -> str:
        """Remove redundant whitespace to save tokens."""
        return re.sub(r'\s+', ' ', text).strip()
    
    def add_message(
        self,
        content: str,
        role: str = "user",
        priority: Priority = Priority.MEDIUM,
        metadata: Optional[Dict[str, Any]] = None,
        auto_compress: bool = True,
    ) -> ContextMessage:
        """
        Add a message to context with priority.
        
        Args:
            content: Message content
            role: Message role (system, user, assistant)
            priority: Priority level
            metadata: Additional metadata
            auto_compress: Automatically compress if near limit
            
        Returns:
            The created ContextMessage
        """
        # Clean content
        clean_content = self.strip_redundant_whitespace(content)
        tokens = self.estimate_tokens(clean_content)
        
        # Create message
        message = ContextMessage(
            content=clean_content,
            role=role,
            priority=priority,
            metadata=metadata or {},
            timestamp=len(self.messages),  # Simple timestamp
        )
        
        # Add to messages
        self.messages.append(message)
        
        # Update statistics
        self.stats["total_messages"] += 1
        self.stats["total_tokens_processed"] += tokens
        
        # Check if compression is needed
        current_tokens = self.get_current_token_count()
        if auto_compress and current_tokens > self.max_tokens * self.compression_threshold:
            self.compress_context()
        
        return message
    
    def get_current_token_count(self) -> int:
        """Get total tokens in current context."""
        return sum(self.estimate_tokens(msg.content) for msg in self.messages)
    
    def get_usage_percentage(self) -> float:
        """Get current context usage as percentage."""
        return self.get_current_token_count() / self.max_tokens
    
    def compress_context(self, target_percentage: float = 0.7) -> Tuple[int, int]:
        """
        Compress context to target percentage of max tokens.
        
        Args:
            target_percentage: Target usage after compression (0.0-1.0)
            
        Returns:
            Tuple of (tokens_before, tokens_after)
        """
        tokens_before = self.get_current_token_count()
        target_tokens = int(self.max_tokens * target_percentage)
        
        if tokens_before <= target_tokens:
            return tokens_before, tokens_before
        
        # Sort messages by priority (lowest first) and timestamp (oldest first)
        messages_to_compress = sorted(
            self.messages,
            key=lambda msg: (msg.priority.value, msg.timestamp)
        )
        
        # Calculate how many tokens we need to remove
        tokens_to_remove = tokens_before - target_tokens
        
        # Try to compress low-priority messages first
        removed_tokens = 0
        new_messages = []
        
        for message in reversed(messages_to_compress):  # Start with lowest priority
            if removed_tokens >= tokens_to_remove:
                # Keep all remaining messages
                new_messages.append(message)
                continue
            
            message_tokens = self.estimate_tokens(message.content)
            
            if message.priority == Priority.TRIVIAL:
                # Drop trivial messages completely
                removed_tokens += message_tokens
                continue
            elif message.priority == Priority.LOW:
                # Try to compress low-priority messages
                compressed_content = self._compress_message(message.content, compression_ratio=0.5)
                compressed_tokens = self.estimate_tokens(compressed_content)
                tokens_saved = message_tokens - compressed_tokens
                
                if tokens_saved > 0:
                    message.content = compressed_content
                    removed_tokens += tokens_saved
                    new_messages.append(message)
                else:
                    # If compression doesn't save tokens, keep as is
                    new_messages.append(message)
            else:
                # Keep medium/high/critical messages
                new_messages.append(message)
        
        # Update messages (preserve original order for remaining messages)
        self.messages = sorted(new_messages, key=lambda msg: msg.timestamp)
        
        tokens_after = self.get_current_token_count()
        
        # Update statistics
        self.stats["compressions_performed"] += 1
        self.stats["tokens_saved"] += (tokens_before - tokens_after)
        
        # Calculate cost savings if cost optimizer is available
        if self.cost_optimizer:
            cost_per_token = self.cost_optimizer.get_cost_per_token()
            self.stats["cost_savings"] += (tokens_before - tokens_after) * cost_per_token
        
        return tokens_before, tokens_after
    
    def _compress_message(self, content: str, compression_ratio: float = 0.5) -> str:
        """
        Basic message compression.
        
        TODO: Replace with more intelligent semantic compression.
        """
        # Simple compression: remove redundant phrases, shorten sentences
        # This is a placeholder - should be replaced with LLM-based compression
        
        # Remove excessive whitespace (already done)
        # Remove common redundant phrases
        redundant_phrases = [
            "I would like to", "I want to", "please", "kindly",
            "as you can see", "as I mentioned", "in other words",
            "that being said", "needless to say",
        ]
        
        compressed = content
        for phrase in redundant_phrases:
            compressed = compressed.replace(phrase, "")
        
        # If still too long, truncate
        target_tokens = int(self.estimate_tokens(content) * compression_ratio)
        if self.estimate_tokens(compressed) > target_tokens:
            compressed = self._truncate_by_tokens(compressed, target_tokens)
        
        return compressed.strip()
    
    def _truncate_by_tokens(self, text: str, max_tokens: int) -> str:
        """Truncate text to fit within max tokens."""
        tokens = self.encoding.encode(text)
        if len(tokens) <= max_tokens:
            return text
        
        return self.encoding.decode(tokens[:max_tokens])
    
    def get_optimized_context(self, format_for_api: bool = True) -> List[Dict[str, Any]]:
        """
        Get optimized context, compressing if necessary.
        
        Args:
            format_for_api: Format as OpenAI-style messages
            
        Returns:
            List of messages (formatted or as ContextMessage objects)
        """
        # Check if compression is needed
        if self.get_usage_percentage() > self.compression_threshold:
            self.compress_context()
        
        if format_for_api:
            return [
                {"role": msg.role, "content": msg.content}
                for msg in self.messages
            ]
        else:
            return [msg.to_dict() for msg in self.messages]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current statistics."""
        current_tokens = self.get_current_token_count()
        usage_percentage = self.get_usage_percentage()
        
        return {
            **self.stats,
            "current_tokens": current_tokens,
            "max_tokens": self.max_tokens,
            "usage_percentage": usage_percentage,
            "compression_threshold": self.compression_threshold,
            "messages_count": len(self.messages),
            "needs_compression": usage_percentage > self.compression_threshold,
        }
    
    def clear_context(self) -> None:
        """Clear all messages from context."""
        self.messages.clear()
    
    def save_context(self, filepath: str) -> None:
        """Save context to file."""
        data = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [msg.to_dict() for msg in self.messages],
            "stats": self.stats,
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load_context(self, filepath: str) -> None:
        """Load context from file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.model = data.get("model", self.model)
        self.max_tokens = data.get("max_tokens", self.max_tokens)
        self.messages = [ContextMessage.from_dict(msg) for msg in data.get("messages", [])]
        self.stats.update(data.get("stats", {}))


# Simple test
if __name__ == "__main__":
    # Create context manager
    manager = ContextManager(max_tokens=1000, compression_threshold=0.8)
    
    # Add messages with different priorities
    manager.add_message(
        content="You are a helpful AI assistant. Always be concise and accurate.",
        role="system",
        priority=Priority.CRITICAL
    )
    
    manager.add_message(
        content="What is the capital of France?",
        role="user",
        priority=Priority.HIGH
    )
    
    manager.add_message(
        content="The capital of France is Paris. Paris is known for its rich history, culture, and landmarks like the Eiffel Tower.",
        role="assistant",
        priority=Priority.MEDIUM
    )
    
    # Add some low-priority historical context
    for i in range(10):
        manager.add_message(
            content=f"Historical fact {i+1}: This is some background information that might not be critical.",
            role="assistant",
            priority=Priority.LOW
        )
    
    # Check stats
    stats = manager.get_stats()
    print(f"Current tokens: {stats['current_tokens']}/{stats['max_tokens']}")
    print(f"Usage: {stats['usage_percentage']:.1%}")
    print(f"Messages: {stats['messages_count']}")
    
    # Get optimized context
    optimized = manager.get_optimized_context()
    print(f"\nOptimized context has {len(optimized)} messages")
    
    # Force compression
    print("\n--- Forcing compression ---")
    tokens_before, tokens_after = manager.compress_context(target_percentage=0.5)
    print(f"Compressed from {tokens_before} to {tokens_after} tokens")
    print(f"Saved {tokens_before - tokens_after} tokens")
    
    # Final stats
    stats = manager.get_stats()
    print(f"\nFinal tokens: {stats['current_tokens']}/{stats['max_tokens']}")
    print(f"Total compressions: {stats['compressions_performed']}")
    print(f"Total tokens saved: {stats['tokens_saved']}")