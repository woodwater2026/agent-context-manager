"""
Priority management for context messages.
Determines importance of messages based on role, content, and context.
"""

import re
from typing import List, Dict, Any, Optional
from enum import Enum
from .core import Priority, ContextMessage


class PriorityRule:
    """Rule for assigning priority to messages."""
    
    def __init__(
        self,
        name: str,
        condition: callable,
        priority: Priority,
        weight: float = 1.0,
    ):
        self.name = name
        self.condition = condition
        self.priority = priority
        self.weight = weight
    
    def matches(self, message: ContextMessage) -> bool:
        """Check if message matches this rule."""
        return self.condition(message)


class PriorityManager:
    """
    Manages priority rules and assigns priorities to messages.
    
    Rules can be based on:
    - Role (system, user, assistant)
    - Content keywords
    - Position in conversation
    - Metadata
    - Custom conditions
    """
    
    def __init__(self):
        self.rules: List[PriorityRule] = []
        self._setup_default_rules()
    
    def _setup_default_rules(self) -> None:
        """Setup default priority rules."""
        
        # Role-based rules
        self.add_rule(
            name="system_role",
            condition=lambda msg: msg.role == "system",
            priority=Priority.CRITICAL,
            weight=2.0,
        )
        
        self.add_rule(
            name="user_role",
            condition=lambda msg: msg.role == "user",
            priority=Priority.HIGH,
            weight=1.5,
        )
        
        self.add_rule(
            name="assistant_role",
            condition=lambda msg: msg.role == "assistant",
            priority=Priority.MEDIUM,
            weight=1.0,
        )
        
        # Content-based rules
        critical_keywords = [
            "error", "critical", "important", "urgent", "must", "required",
            "essential", "vital", "crucial", "imperative",
        ]
        
        self.add_rule(
            name="critical_keywords",
            condition=lambda msg: any(
                keyword in msg.content.lower()
                for keyword in critical_keywords
            ),
            priority=Priority.CRITICAL,
            weight=1.2,
        )
        
        # Recency rule (handled separately in ContextManager)
        self.add_rule(
            name="recent_messages",
            condition=lambda msg: getattr(msg, 'is_recent', False),
            priority=Priority.HIGH,
            weight=1.3,
        )
        
        # Length-based rules (short important messages)
        self.add_rule(
            name="short_directive",
            condition=lambda msg: len(msg.content.split()) <= 10 and msg.role == "user",
            priority=Priority.HIGH,
            weight=1.1,
        )
        
        # Question detection
        self.add_rule(
            name="is_question",
            condition=lambda msg: msg.content.strip().endswith("?"),
            priority=Priority.HIGH,
            weight=1.1,
        )
    
    def add_rule(
        self,
        name: str,
        condition: callable,
        priority: Priority,
        weight: float = 1.0,
    ) -> None:
        """Add a priority rule."""
        rule = PriorityRule(name, condition, priority, weight)
        self.rules.append(rule)
    
    def remove_rule(self, name: str) -> None:
        """Remove a rule by name."""
        self.rules = [rule for rule in self.rules if rule.name != name]
    
    def get_priority_score(self, message: ContextMessage) -> float:
        """
        Calculate priority score for a message.
        Higher score = higher priority.
        """
        score = 0.0
        
        # Base score from message's current priority
        score += message.priority.value * 10
        
        # Apply rules
        for rule in self.rules:
            if rule.matches(message):
                score += rule.priority.value * rule.weight
        
        # Adjust based on metadata
        if "importance" in message.metadata:
            score += message.metadata["importance"] * 5
        
        return score
    
    def assign_priority(
        self,
        message: ContextMessage,
        context_messages: Optional[List[ContextMessage]] = None,
    ) -> ContextMessage:
        """
        Assign priority to a message based on rules and context.
        
        Args:
            message: Message to assign priority to
            context_messages: Other messages in context (for contextual analysis)
            
        Returns:
            Message with updated priority
        """
        score = self.get_priority_score(message)
        
        # Convert score to priority level
        if score >= 40:
            message.priority = Priority.CRITICAL
        elif score >= 30:
            message.priority = Priority.HIGH
        elif score >= 20:
            message.priority = Priority.MEDIUM
        elif score >= 10:
            message.priority = Priority.LOW
        else:
            message.priority = Priority.TRIVIAL
        
        return message
    
    def analyze_conversation(self, messages: List[ContextMessage]) -> Dict[str, Any]:
        """
        Analyze conversation for priority patterns.
        
        Returns:
            Dictionary with analysis results
        """
        if not messages:
            return {"error": "No messages to analyze"}
        
        # Count by priority
        priority_counts = {p.name: 0 for p in Priority}
        for msg in messages:
            priority_counts[msg.priority.name] += 1
        
        # Calculate average priority
        total_score = sum(self.get_priority_score(msg) for msg in messages)
        avg_score = total_score / len(messages) if messages else 0
        
        # Identify critical sections
        critical_sections = []
        for i, msg in enumerate(messages):
            if msg.priority == Priority.CRITICAL:
                # Get context around critical message
                start = max(0, i - 2)
                end = min(len(messages), i + 3)
                context = messages[start:end]
                critical_sections.append({
                    "index": i,
                    "message": msg.content[:100] + "..." if len(msg.content) > 100 else msg.content,
                    "context_size": len(context),
                })
        
        return {
            "total_messages": len(messages),
            "priority_distribution": priority_counts,
            "average_priority_score": avg_score,
            "critical_sections_count": len(critical_sections),
            "critical_sections": critical_sections[:5],  # Limit to first 5
            "compression_recommendation": self._get_compression_recommendation(messages),
        }
    
    def _get_compression_recommendation(self, messages: List[ContextMessage]) -> Dict[str, Any]:
        """Get recommendations for context compression."""
        if not messages:
            return {"action": "no_compression_needed", "reason": "Empty context"}
        
        # Count low priority messages
        low_priority_count = sum(
            1 for msg in messages
            if msg.priority in [Priority.LOW, Priority.TRIVIAL]
        )
        
        total_messages = len(messages)
        low_priority_percentage = low_priority_count / total_messages if total_messages > 0 else 0
        
        if low_priority_percentage > 0.3:  # More than 30% low priority
            return {
                "action": "compress_low_priority",
                "reason": f"{low_priority_percentage:.1%} of messages are low priority",
                "estimated_savings": f"{low_priority_count} messages",
            }
        elif total_messages > 50:
            return {
                "action": "consider_compression",
                "reason": f"Large context ({total_messages} messages)",
                "estimated_savings": "20-30% with intelligent compression",
            }
        else:
            return {
                "action": "no_compression_needed",
                "reason": "Context size and priority distribution are optimal",
            }
    
    def optimize_priorities(
        self,
        messages: List[ContextMessage],
        preserve_critical: bool = True,
    ) -> List[ContextMessage]:
        """
        Optimize priorities for a list of messages.
        
        Args:
            messages: Messages to optimize
            preserve_critical: Whether to preserve existing CRITICAL priorities
            
        Returns:
            Messages with optimized priorities
        """
        optimized = []
        
        for i, msg in enumerate(messages):
            # Preserve critical if requested
            if preserve_critical and msg.priority == Priority.CRITICAL:
                optimized.append(msg)
                continue
            
            # Mark recent messages (last 5 messages)
            msg.is_recent = i >= len(messages) - 5
            
            # Assign new priority
            optimized_msg = self.assign_priority(msg, messages)
            optimized.append(optimized_msg)
        
        return optimized


# Example usage
if __name__ == "__main__":
    # Create priority manager
    manager = PriorityManager()
    
    # Create test messages
    messages = [
        ContextMessage(
            content="You are a helpful AI assistant.",
            role="system",
            priority=Priority.MEDIUM,  # Will be upgraded to CRITICAL
        ),
        ContextMessage(
            content="What is the capital of France? This is very important!",
            role="user",
            priority=Priority.MEDIUM,
        ),
        ContextMessage(
            content="The capital of France is Paris.",
            role="assistant",
            priority=Priority.MEDIUM,
        ),
        ContextMessage(
            content="Here is some historical background about France...",
            role="assistant",
            priority=Priority.MEDIUM,
        ),
    ]
    
    # Optimize priorities
    optimized = manager.optimize_priorities(messages)
    
    print("Original priorities:")
    for msg in messages:
        print(f"  {msg.role}: {msg.priority.name} - {msg.content[:50]}...")
    
    print("\nOptimized priorities:")
    for msg in optimized:
        print(f"  {msg.role}: {msg.priority.name} - {msg.content[:50]}...")
    
    # Analyze conversation
    analysis = manager.analyze_conversation(optimized)
    print(f"\nAnalysis:")
    print(f"  Total messages: {analysis['total_messages']}")
    print(f"  Priority distribution: {analysis['priority_distribution']}")
    print(f"  Compression recommendation: {analysis['compression_recommendation']['action']}")
    print(f"  Reason: {analysis['compression_recommendation']['reason']}")