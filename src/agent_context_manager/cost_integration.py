"""
Cost optimization integration with Budget Guard.
Enables cost-aware context management decisions.
"""

import os
import json
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass
import subprocess
import sys


@dataclass
class CostMetrics:
    """Cost metrics for context management."""
    tokens_used: int = 0
    tokens_saved: int = 0
    cost_incurred: float = 0.0
    cost_saved: float = 0.0
    cost_per_token: float = 0.0
    optimization_score: float = 0.0  # Higher = better optimization


class CostOptimizer:
    """
    Integrates with Budget Guard for cost-aware context management.
    
    Uses Budget Guard's cost tracking to:
    1. Get current cost per token for different models
    2. Track cost savings from context optimization
    3. Make cost-aware compression decisions
    4. Report cost metrics
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4",
        budget_guard_path: Optional[str] = None,
    ):
        self.model = model
        self.api_key = api_key or os.getenv("BUDGET_GUARD_API_KEY")
        self.budget_guard_path = budget_guard_path or self._find_budget_guard()
        
        # Cost data cache
        self.cost_cache: Dict[str, float] = {}
        self.metrics = CostMetrics()
        
        # Model cost mapping (fallback if Budget Guard not available)
        self.model_costs = {
            # OpenAI
            "gpt-4": 0.03 / 1000,  # $0.03 per 1K tokens input
            "gpt-4-turbo": 0.01 / 1000,
            "gpt-3.5-turbo": 0.0015 / 1000,
            
            # Anthropic
            "claude-3-opus": 0.075 / 1000,
            "claude-3-sonnet": 0.015 / 1000,
            "claude-3-haiku": 0.0008 / 1000,
            
            # Google
            "gemini-pro": 0.0025 / 1000,
            "gemini-flash": 0.00075 / 1000,
            
            # DeepSeek
            "deepseek-chat": 0.0007 / 1000,
            
            # Default
            "default": 0.01 / 1000,
        }
    
    def _find_budget_guard(self) -> Optional[str]:
        """Find Budget Guard installation."""
        # Check common locations
        locations = [
            "~/.openclaw/workspace/skills/agent-budget-guard/scripts/budget.py",
            "/usr/local/bin/budget-guard",
            subprocess.run(["which", "budget-guard"], capture_output=True, text=True).stdout.strip(),
            subprocess.run(["which", "budget"], capture_output=True, text=True).stdout.strip(),
        ]
        
        for location in locations:
            if location and os.path.exists(os.path.expanduser(location)):
                return os.path.expanduser(location)
        
        return None
    
    def get_cost_per_token(self, model: Optional[str] = None) -> float:
        """
        Get cost per token for a model.
        
        Tries to get from Budget Guard first, falls back to hardcoded values.
        """
        model = model or self.model
        
        # Check cache
        cache_key = f"{model}_cost"
        if cache_key in self.cost_cache:
            return self.cost_cache[cache_key]
        
        # Try to get from Budget Guard
        cost = self._get_cost_from_budget_guard(model)
        
        # Fallback to hardcoded values
        if cost is None:
            cost = self.model_costs.get(model, self.model_costs["default"])
        
        # Cache result
        self.cost_cache[cache_key] = cost
        self.metrics.cost_per_token = cost
        
        return cost
    
    def _get_cost_from_budget_guard(self, model: str) -> Optional[float]:
        """Get cost data from Budget Guard."""
        if not self.budget_guard_path or not os.path.exists(self.budget_guard_path):
            return None
        
        try:
            # Run Budget Guard to get cost data
            cmd = [
                sys.executable,
                self.budget_guard_path,
                "cost",
                "--model", model,
                "--json",
            ]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=5,
            )
            
            if result.returncode == 0:
                data = json.loads(result.stdout)
                if "cost_per_token" in data:
                    return data["cost_per_token"]
                elif "input_cost_per_1k" in data:
                    return data["input_cost_per_1k"] / 1000
            
        except (subprocess.TimeoutExpired, json.JSONDecodeError, KeyError, FileNotFoundError):
            pass
        
        return None
    
    def track_compression(
        self,
        tokens_before: int,
        tokens_after: int,
        model: Optional[str] = None,
    ) -> CostMetrics:
        """
        Track cost savings from compression.
        
        Args:
            tokens_before: Tokens before compression
            tokens_after: Tokens after compression
            model: Model name (uses instance model if None)
            
        Returns:
            CostMetrics with savings data
        """
        model = model or self.model
        cost_per_token = self.get_cost_per_token(model)
        
        tokens_saved = tokens_before - tokens_after
        cost_saved = tokens_saved * cost_per_token
        
        # Update metrics
        self.metrics.tokens_used += tokens_after
        self.metrics.tokens_saved += tokens_saved
        self.metrics.cost_incurred += tokens_after * cost_per_token
        self.metrics.cost_saved += cost_saved
        
        # Calculate optimization score
        # Higher score = better optimization (more savings relative to original)
        if tokens_before > 0:
            compression_ratio = tokens_after / tokens_before
            savings_ratio = tokens_saved / tokens_before
            self.metrics.optimization_score = savings_ratio * 100  # Percentage saved
        
        return CostMetrics(
            tokens_used=tokens_after,
            tokens_saved=tokens_saved,
            cost_incurred=tokens_after * cost_per_token,
            cost_saved=cost_saved,
            cost_per_token=cost_per_token,
            optimization_score=self.metrics.optimization_score,
        )
    
    def get_compression_recommendation(
        self,
        current_tokens: int,
        max_tokens: int,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Get cost-aware compression recommendation.
        
        Args:
            current_tokens: Current token count
            max_tokens: Maximum allowed tokens
            model: Model name
            
        Returns:
            Dictionary with recommendation
        """
        model = model or self.model
        cost_per_token = self.get_cost_per_token(model)
        
        usage_percentage = current_tokens / max_tokens if max_tokens > 0 else 1.0
        excess_tokens = max(0, current_tokens - max_tokens)
        
        # Calculate potential savings
        potential_savings = {}
        
        # Scenario 1: Compress to 80% of max
        target_80 = int(max_tokens * 0.8)
        if current_tokens > target_80:
            tokens_saved_80 = current_tokens - target_80
            cost_saved_80 = tokens_saved_80 * cost_per_token
            potential_savings["compress_to_80_percent"] = {
                "tokens_saved": tokens_saved_80,
                "cost_saved": cost_saved_80,
                "new_token_count": target_80,
            }
        
        # Scenario 2: Compress to 50% of max (aggressive)
        target_50 = int(max_tokens * 0.5)
        if current_tokens > target_50:
            tokens_saved_50 = current_tokens - target_50
            cost_saved_50 = tokens_saved_50 * cost_per_token
            potential_savings["compress_to_50_percent"] = {
                "tokens_saved": tokens_saved_50,
                "cost_saved": cost_saved_50,
                "new_token_count": target_50,
            }
        
        # Determine recommendation
        if usage_percentage > 0.9:
            recommendation = "compress_aggressively"
            reason = f"Critical: {usage_percentage:.1%} of context used"
            action = "Compress to 50% of max tokens immediately"
        elif usage_percentage > 0.8:
            recommendation = "compress_moderately"
            reason = f"High: {usage_percentage:.1%} of context used"
            action = "Compress to 80% of max tokens"
        elif usage_percentage > 0.7:
            recommendation = "consider_compression"
            reason = f"Moderate: {usage_percentage:.1%} of context used"
            action = "Monitor and compress if approaching limit"
        else:
            recommendation = "no_compression_needed"
            reason = f"Low: {usage_percentage:.1%} of context used"
            action = "No compression needed at this time"
        
        return {
            "recommendation": recommendation,
            "reason": reason,
            "action": action,
            "current_tokens": current_tokens,
            "max_tokens": max_tokens,
            "usage_percentage": usage_percentage,
            "excess_tokens": excess_tokens,
            "cost_per_token": cost_per_token,
            "current_cost_per_hour": self._estimate_hourly_cost(current_tokens, cost_per_token),
            "potential_savings": potential_savings,
            "metrics": self.metrics.__dict__,
        }
    
    def _estimate_hourly_cost(self, current_tokens: int, cost_per_token: float) -> float:
        """Estimate hourly cost based on current token usage pattern."""
        # Assuming 3 heartbeats per hour, each with similar token usage
        heartbeats_per_hour = 3
        return current_tokens * cost_per_token * heartbeats_per_hour
    
    def get_cost_report(self, days: int = 1) -> Dict[str, Any]:
        """
        Get cost report from Budget Guard.
        
        Args:
            days: Number of days to include in report
            
        Returns:
            Cost report data
        """
        if not self.budget_guard_path:
            return {"error": "Budget Guard not found", "metrics": self.metrics.__dict__}
        
        try:
            cmd = [
                sys.executable,
                self.budget_guard_path,
                "summary",
                "--days", str(days),
                "--json",
            ]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=10,
            )
            
            if result.returncode == 0:
                return json.loads(result.stdout)
            else:
                return {
                    "error": f"Budget Guard returned {result.returncode}",
                    "stderr": result.stderr,
                    "metrics": self.metrics.__dict__,
                }
                
        except Exception as e:
            return {
                "error": str(e),
                "metrics": self.metrics.__dict__,
            }
    
    def log_to_budget_guard(
        self,
        task: str,
        tokens_in: int,
        tokens_out: int,
        model: Optional[str] = None,
    ) -> bool:
        """
        Log context management activity to Budget Guard.
        
        Args:
            task: Task description
            tokens_in: Input tokens
            tokens_out: Output tokens (after compression)
            model: Model name
            
        Returns:
            True if logged successfully
        """
        if not self.budget_guard_path or not self.api_key:
            return False
        
        model = model or self.model
        
        try:
            cmd = [
                sys.executable,
                self.budget_guard_path,
                "track",
                "--model", model,
                "--in", str(tokens_in),
                "--out", str(tokens_out),
                "--task", f"context_manager:{task}",
            ]
            
            # Set API key in environment
            env = os.environ.copy()
            env["BUDGET_GUARD_API_KEY"] = self.api_key
            
            result = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=5,
            )
            
            return result.returncode == 0
            
        except Exception:
            return False


# Example usage
if __name__ == "__main__":
    # Create cost optimizer
    optimizer = CostOptimizer(model="gpt-4")
    
    # Get cost per token
    cost = optimizer.get_cost_per_token()
    print(f"Cost per token for gpt-4: ${cost:.8f}")
    print(f"Cost per 1K tokens: ${cost * 1000:.4f}")
    
    # Track compression savings
    metrics = optimizer.track_compression(
        tokens_before=1000,
        tokens_after=700,
    )
    
    print(f"\nCompression metrics:")
    print(f"  Tokens saved: {metrics.tokens_saved}")
    print(f"  Cost saved: ${metrics.cost_saved:.6f}")
    print(f"  Optimization score: {metrics.optimization_score:.1f}%")
    
    # Get compression recommendation
    recommendation = optimizer.get_compression_recommendation(
        current_tokens=900,
        max_tokens=1000,
    )
    
    print(f"\nCompression recommendation:")
    print(f"  Recommendation: {recommendation['recommendation']}")
    print(f"  Reason: {recommendation['reason']}")
    print(f"  Action: {recommendation['action']}")
    
    if "potential_savings" in recommendation:
        for scenario, data in recommendation["potential_savings"].items():
            print(f"  {scenario}: Save {data['tokens_saved']} tokens (${data['cost_saved']:.6f})")