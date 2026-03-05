"""
ContextMonitor: tracks token usage over time and renders a simple dashboard.
"""

import time
from collections import deque
from typing import Deque, Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field


@dataclass
class TokenSnapshot:
    """A single timestamped reading of token usage."""
    timestamp: float
    token_count: int
    message_count: int
    usage_pct: float
    label: str = ""


class ContextMonitor:
    """
    Monitors token usage over time.

    Usage::

        monitor = ContextMonitor(max_tokens=128_000)
        monitor.record(ctx_manager.get_current_token_count(),
                       ctx_manager.get_stats()['messages_count'])
        monitor.print_dashboard()
    """

    def __init__(
        self,
        max_tokens: int = 128_000,
        history_size: int = 100,
        alert_threshold: float = 0.85,
    ):
        """
        Args:
            max_tokens: Model context window size.
            history_size: How many snapshots to keep in memory.
            alert_threshold: Fraction of max_tokens that triggers a warning.
        """
        self.max_tokens = max_tokens
        self.history_size = history_size
        self.alert_threshold = alert_threshold

        self._history: Deque[TokenSnapshot] = deque(maxlen=history_size)
        self._compression_events: List[Tuple[float, int, int]] = []  # (ts, before, after)
        self._start_time: float = time.time()

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record(
        self,
        token_count: int,
        message_count: int = 0,
        label: str = "",
    ) -> TokenSnapshot:
        """Record a new snapshot of current token usage."""
        usage_pct = token_count / self.max_tokens if self.max_tokens else 0.0
        snap = TokenSnapshot(
            timestamp=time.time(),
            token_count=token_count,
            message_count=message_count,
            usage_pct=usage_pct,
            label=label,
        )
        self._history.append(snap)
        return snap

    def record_compression(self, tokens_before: int, tokens_after: int) -> None:
        """Log a compression event."""
        self._compression_events.append((time.time(), tokens_before, tokens_after))

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------

    def latest(self) -> Optional[TokenSnapshot]:
        """Return the most recent snapshot, or None if empty."""
        return self._history[-1] if self._history else None

    def peak(self) -> Optional[TokenSnapshot]:
        """Return the snapshot with the highest token count."""
        if not self._history:
            return None
        return max(self._history, key=lambda s: s.token_count)

    def trend(self, last_n: int = 5) -> str:
        """
        Return 'rising', 'falling', or 'stable' based on recent snapshots.
        """
        snapshots = list(self._history)[-last_n:]
        if len(snapshots) < 2:
            return "stable"
        first = snapshots[0].token_count
        last = snapshots[-1].token_count
        delta = last - first
        if delta > first * 0.05:
            return "rising"
        elif delta < -first * 0.05:
            return "falling"
        return "stable"

    def summary(self) -> Dict[str, Any]:
        """Return a summary dict of current monitoring state."""
        latest = self.latest()
        peak = self.peak()
        return {
            "max_tokens": self.max_tokens,
            "current_tokens": latest.token_count if latest else 0,
            "current_usage_pct": latest.usage_pct if latest else 0.0,
            "peak_tokens": peak.token_count if peak else 0,
            "snapshots_recorded": len(self._history),
            "compressions_logged": len(self._compression_events),
            "trend": self.trend(),
            "alert": (latest.usage_pct >= self.alert_threshold) if latest else False,
            "uptime_seconds": time.time() - self._start_time,
        }

    def total_tokens_saved(self) -> int:
        """Sum of tokens removed across all compression events."""
        return sum(b - a for _, b, a in self._compression_events)

    # ------------------------------------------------------------------
    # Dashboard
    # ------------------------------------------------------------------

    def print_dashboard(self, width: int = 60) -> None:
        """Print a simple ASCII dashboard to stdout."""
        summary = self.summary()
        latest = self.latest()

        line = "─" * width
        print(f"\n┌{line}┐")
        print(f"│{'  Context Monitor Dashboard':^{width}}│")
        print(f"├{line}┤")

        # Usage bar
        pct = summary["current_usage_pct"]
        bar_width = width - 20
        filled = int(bar_width * pct)
        bar_char = "█" if pct < self.alert_threshold else "▓"
        bar = bar_char * filled + "░" * (bar_width - filled)
        status = "⚠ ALERT" if summary["alert"] else "OK"
        print(f"│  Usage: [{bar}] {pct:.1%} {status:<8}│")

        # Token counts
        cur = summary["current_tokens"]
        mx = summary["max_tokens"]
        pk = summary["peak_tokens"]
        print(f"│  Current : {cur:>8,} / {mx:>8,} tokens{' ' * (width - 36)}│")
        print(f"│  Peak    : {pk:>8,} tokens{' ' * (width - 24)}│")

        # Messages
        if latest and latest.message_count:
            print(f"│  Messages: {latest.message_count:>8}{' ' * (width - 19)}│")

        # Trend & compressions
        trend = summary["trend"]
        trend_arrow = {"rising": "↑", "falling": "↓", "stable": "→"}.get(trend, "→")
        print(f"│  Trend   : {trend_arrow} {trend:<10}{' ' * (width - 22)}│")

        comp_count = summary["compressions_logged"]
        saved = self.total_tokens_saved()
        print(f"│  Compressions: {comp_count:<4}  Tokens saved: {saved:>8,}{' ' * (width - 41)}│")

        # Uptime
        uptime = summary["uptime_seconds"]
        h, r = divmod(int(uptime), 3600)
        m, s = divmod(r, 60)
        print(f"│  Uptime  : {h:02d}h {m:02d}m {s:02d}s{' ' * (width - 24)}│")

        print(f"└{line}┘\n")

    def print_history(self, last_n: int = 10) -> None:
        """Print the last N snapshots as a table."""
        snapshots = list(self._history)[-last_n:]
        if not snapshots:
            print("No history recorded yet.")
            return

        print(f"\n{'Timestamp':<22} {'Tokens':>8} {'Usage':>7} {'Msgs':>5}  Label")
        print("─" * 60)
        for s in snapshots:
            ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(s.timestamp))
            print(f"{ts:<22} {s.token_count:>8,} {s.usage_pct:>6.1%} {s.message_count:>5}  {s.label}")
        print()
