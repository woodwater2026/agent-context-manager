"""
Agent Context Manager - Intelligent context management for AI agents with cost optimization.
"""

from .core import ContextManager, Priority, ContextMessage
from .priority import PriorityManager
from .compressor import SemanticCompressor
from .cost_integration import CostOptimizer
from .monitor import ContextMonitor

__version__ = "0.1.0"
__author__ = "Water Woods"
__email__ = "woodwater2026@gmail.com"

__all__ = [
    "ContextManager",
    "ContextMessage",
    "Priority",
    "PriorityManager",
    "SemanticCompressor",
    "CostOptimizer",
    "ContextMonitor",
]
