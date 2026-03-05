"""
CLI entry point for agent-context-manager.

Commands:
  monitor   — live dashboard showing token usage from a saved context file
  optimize  — compress a saved context file and report savings
  report    — print a stats report for a saved context file
"""

import argparse
import json
import os
import sys
import time
from typing import Optional


def _load_context_data(path: str) -> dict:
    """Load a JSON context file created by ContextManager.save_context()."""
    if not os.path.exists(path):
        print(f"Error: file not found: {path}", file=sys.stderr)
        sys.exit(1)
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Sub-commands
# ---------------------------------------------------------------------------

def cmd_monitor(args: argparse.Namespace) -> None:
    """Live dashboard: polls a context file and reprints the dashboard."""
    from .core import ContextManager, Priority
    from .monitor import ContextMonitor

    interval = getattr(args, "interval", 5)
    monitor = ContextMonitor(max_tokens=args.max_tokens)

    if args.file:
        # One-shot: load file and show dashboard
        data = _load_context_data(args.file)
        cm = ContextManager(
            model=data.get("model", "gpt-4"),
            max_tokens=data.get("max_tokens", args.max_tokens),
        )
        cm.load_context(args.file)
        monitor.max_tokens = cm.max_tokens
        stats = cm.get_stats()
        monitor.record(
            token_count=stats["current_tokens"],
            message_count=stats["messages_count"],
            label=os.path.basename(args.file),
        )
        monitor.print_dashboard()
    else:
        # Interactive demo mode: generate fake data to show the dashboard works
        print("No --file specified. Running demo mode (Ctrl+C to stop).")
        tokens = 1000
        msgs = 5
        try:
            for i in range(20):
                monitor.record(tokens, msgs, label=f"step-{i}")
                monitor.print_dashboard()
                tokens = min(tokens + 800, args.max_tokens)
                msgs += 1
                if tokens >= args.max_tokens * 0.5:
                    before = tokens
                    tokens = int(tokens * 0.6)
                    monitor.record_compression(before, tokens)
                time.sleep(interval)
        except KeyboardInterrupt:
            print("\nMonitor stopped.")


def cmd_optimize(args: argparse.Namespace) -> None:
    """Compress a context file and save the result."""
    from .core import ContextManager, Priority
    from .compressor import SemanticCompressor

    cm = ContextManager()
    cm.load_context(args.file)
    compressor = SemanticCompressor()

    stats_before = cm.get_stats()
    tokens_before = stats_before["current_tokens"]
    msgs_before = stats_before["messages_count"]

    target = getattr(args, "target", 0.7)

    # Compress each message's content
    for msg in cm.messages:
        if msg.priority.value >= 3:  # HIGH or CRITICAL — skip
            continue
        msg.content = compressor.compress(msg.content, target_ratio=target)

    tokens_after = cm.get_current_token_count()

    print(f"File      : {args.file}")
    print(f"Messages  : {msgs_before}")
    print(f"Tokens    : {tokens_before:,} → {tokens_after:,}")
    print(f"Saved     : {tokens_before - tokens_after:,} ({1 - tokens_after/max(tokens_before,1):.1%})")

    if args.output:
        cm.save_context(args.output)
        print(f"Saved to  : {args.output}")
    elif args.inplace:
        cm.save_context(args.file)
        print(f"Updated   : {args.file}")
    else:
        print("(Use --output <path> or --inplace to save changes.)")


def cmd_report(args: argparse.Namespace) -> None:
    """Print a human-readable stats report for a context file."""
    from .core import ContextManager
    from .priority import PriorityManager

    cm = ContextManager()
    cm.load_context(args.file)
    stats = cm.get_stats()
    pm = PriorityManager()
    analysis = pm.analyze_conversation(cm.messages)

    print(f"\n{'='*50}")
    print(f"  Context Report: {os.path.basename(args.file)}")
    print(f"{'='*50}")
    print(f"  Model          : {cm.model}")
    print(f"  Max tokens     : {cm.max_tokens:,}")
    print(f"  Current tokens : {stats['current_tokens']:,}  ({stats['usage_percentage']:.1%})")
    print(f"  Messages       : {stats['messages_count']}")
    print(f"  Compressions   : {stats['compressions_performed']}")
    print(f"  Tokens saved   : {stats['tokens_saved']:,}")
    print(f"  Needs compress : {'YES' if stats['needs_compression'] else 'no'}")
    print()
    print(f"  Priority distribution:")
    for level, count in analysis.get("priority_distribution", {}).items():
        bar = "█" * count
        print(f"    {level:<10} {count:>4}  {bar}")
    rec = analysis.get("compression_recommendation", {})
    print(f"\n  Recommendation : {rec.get('action', 'n/a')}")
    print(f"  Reason         : {rec.get('reason', 'n/a')}")
    print(f"{'='*50}\n")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="agent-context-manager",
        description="Intelligent context management for AI agents.",
    )
    parser.add_argument("--version", action="version", version="0.1.0")

    sub = parser.add_subparsers(dest="command", required=True)

    # --- monitor ---
    p_monitor = sub.add_parser("monitor", help="Show live token usage dashboard.")
    p_monitor.add_argument("--file", "-f", default="", help="Context file to load.")
    p_monitor.add_argument(
        "--max-tokens", type=int, default=128_000,
        dest="max_tokens", help="Model context window size."
    )
    p_monitor.add_argument(
        "--interval", "-i", type=float, default=2.0,
        help="Refresh interval in seconds (demo mode)."
    )

    # --- optimize ---
    p_optimize = sub.add_parser("optimize", help="Compress a context file.")
    p_optimize.add_argument("file", help="Context JSON file to optimize.")
    p_optimize.add_argument(
        "--target", "-t", type=float, default=0.7,
        help="Target compression ratio per message (default 0.7)."
    )
    p_optimize.add_argument("--output", "-o", default="", help="Output file path.")
    p_optimize.add_argument(
        "--inplace", action="store_true",
        help="Overwrite the input file."
    )

    # --- report ---
    p_report = sub.add_parser("report", help="Print stats report for a context file.")
    p_report.add_argument("file", help="Context JSON file to report on.")

    parsed = parser.parse_args(argv)

    dispatch = {
        "monitor": cmd_monitor,
        "optimize": cmd_optimize,
        "report": cmd_report,
    }
    dispatch[parsed.command](parsed)


if __name__ == "__main__":
    main()
