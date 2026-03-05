"""
Tests for ContextManager (core.py).

Covers: add, compress, stats, priority behaviour, save/load,
        SemanticCompressor, ContextMonitor.
"""

import json
import os
import tempfile
import time

import pytest

from agent_context_manager import ContextManager, Priority, ContextMessage
from agent_context_manager.compressor import SemanticCompressor
from agent_context_manager.monitor import ContextMonitor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_manager(max_tokens: int = 2000, threshold: float = 0.8) -> ContextManager:
    return ContextManager(max_tokens=max_tokens, compression_threshold=threshold)


# ===========================================================================
# 1. add_message
# ===========================================================================

class TestAddMessage:
    def test_add_single_message_increments_count(self):
        cm = make_manager()
        cm.add_message("Hello world", role="user", priority=Priority.MEDIUM)
        assert len(cm.messages) == 1

    def test_add_message_returns_context_message(self):
        cm = make_manager()
        msg = cm.add_message("Test content", role="assistant")
        assert isinstance(msg, ContextMessage)
        assert msg.content == "Test content"
        assert msg.role == "assistant"

    def test_add_multiple_messages_preserves_order(self):
        cm = make_manager()
        cm.add_message("first", role="user")
        cm.add_message("second", role="user")
        cm.add_message("third", role="user")
        assert [m.content for m in cm.messages] == ["first", "second", "third"]

    def test_add_message_strips_redundant_whitespace(self):
        cm = make_manager()
        msg = cm.add_message("hello   world\t\nfoo")
        # Multiple spaces collapsed to single space
        assert "  " not in msg.content

    def test_add_message_updates_stats(self):
        cm = make_manager()
        cm.add_message("some text", priority=Priority.HIGH)
        stats = cm.get_stats()
        assert stats["total_messages"] == 1
        assert stats["total_tokens_processed"] > 0

    def test_add_message_with_metadata(self):
        cm = make_manager()
        msg = cm.add_message("meta msg", metadata={"source": "test", "seq": 42})
        assert msg.metadata["source"] == "test"
        assert msg.metadata["seq"] == 42


# ===========================================================================
# 2. get_stats
# ===========================================================================

class TestGetStats:
    def test_stats_keys_present(self):
        cm = make_manager()
        stats = cm.get_stats()
        required = {
            "total_messages", "current_tokens", "max_tokens",
            "usage_percentage", "messages_count", "needs_compression",
            "compressions_performed", "tokens_saved",
        }
        assert required.issubset(set(stats.keys()))

    def test_stats_reflect_messages(self):
        cm = make_manager()
        for i in range(5):
            cm.add_message(f"message {i}", priority=Priority.LOW)
        stats = cm.get_stats()
        assert stats["messages_count"] == 5
        assert stats["current_tokens"] > 0

    def test_usage_percentage_calculation(self):
        cm = make_manager(max_tokens=10000)
        cm.add_message("a " * 50, priority=Priority.LOW)  # ~50 tokens
        stats = cm.get_stats()
        assert 0.0 < stats["usage_percentage"] < 1.0
        expected = cm.get_current_token_count() / 10000
        assert abs(stats["usage_percentage"] - expected) < 1e-6

    def test_needs_compression_false_when_below_threshold(self):
        cm = make_manager(max_tokens=100000, threshold=0.8)
        cm.add_message("short", priority=Priority.LOW)
        assert not cm.get_stats()["needs_compression"]


# ===========================================================================
# 3. compress_context
# ===========================================================================

class TestCompress:
    def test_compress_reduces_tokens(self):
        # Use a small max_tokens so the content exceeds the target
        cm = make_manager(max_tokens=500)
        for i in range(30):
            cm.add_message(
                f"Low priority historical fact number {i}. " * 5,
                priority=Priority.LOW,
            )
        tokens_before = cm.get_current_token_count()
        t_b, t_a = cm.compress_context(target_percentage=0.5)
        assert t_a < tokens_before

    def test_compress_increments_stats(self):
        # max_tokens=200 → 40% = 80 tokens; 20 msgs × ~20 tokens = ~400 tokens → must compress
        cm = make_manager(max_tokens=200)
        for i in range(20):
            cm.add_message("word " * 20, priority=Priority.TRIVIAL)
        cm.compress_context(target_percentage=0.4)
        assert cm.stats["compressions_performed"] >= 1

    def test_compress_respects_critical_priority(self):
        cm = make_manager(max_tokens=500)
        critical_content = "CRITICAL: Do not remove this message ever."
        cm.add_message(critical_content, role="system", priority=Priority.CRITICAL)
        for i in range(20):
            cm.add_message("filler word " * 10, priority=Priority.TRIVIAL)
        cm.compress_context(target_percentage=0.3)
        contents = [m.content for m in cm.messages]
        assert critical_content in contents

    def test_compress_returns_before_after_tuple(self):
        cm = make_manager(max_tokens=2000)
        for i in range(10):
            cm.add_message("word " * 15, priority=Priority.LOW)
        result = cm.compress_context(target_percentage=0.5)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_compress_noop_when_below_target(self):
        cm = make_manager(max_tokens=100000)
        cm.add_message("tiny", priority=Priority.LOW)
        t_b, t_a = cm.compress_context(target_percentage=0.9)
        assert t_b == t_a  # Already well under 90%


# ===========================================================================
# 4. Priority behaviour
# ===========================================================================

class TestPriority:
    def test_priority_values_ordered(self):
        assert Priority.CRITICAL.value > Priority.HIGH.value
        assert Priority.HIGH.value > Priority.MEDIUM.value
        assert Priority.MEDIUM.value > Priority.LOW.value
        assert Priority.LOW.value > Priority.TRIVIAL.value

    def test_message_priority_stored(self):
        cm = make_manager()
        msg = cm.add_message("hello", priority=Priority.HIGH)
        assert msg.priority == Priority.HIGH

    def test_trivial_messages_dropped_first(self):
        cm = make_manager(max_tokens=200)
        trivial_content = "trivial content that should be dropped"
        cm.add_message(trivial_content, priority=Priority.TRIVIAL)
        # Add enough filler to trigger compression
        for _ in range(10):
            cm.add_message("word " * 10, priority=Priority.TRIVIAL)
        cm.compress_context(target_percentage=0.3)
        contents = [m.content for m in cm.messages]
        # At least some trivial messages should have been removed
        assert len(contents) < 11

    def test_critical_outlasts_trivial(self):
        cm = make_manager(max_tokens=300)
        cm.add_message("keep me", priority=Priority.CRITICAL)
        for _ in range(15):
            cm.add_message("drop me " * 5, priority=Priority.TRIVIAL)
        cm.compress_context(target_percentage=0.2)
        contents = [m.content for m in cm.messages]
        assert "keep me" in contents


# ===========================================================================
# 5. save / load
# ===========================================================================

class TestSaveLoad:
    def test_save_creates_file(self):
        cm = make_manager()
        cm.add_message("save test", priority=Priority.MEDIUM)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            cm.save_context(path)
            assert os.path.exists(path)
        finally:
            os.unlink(path)

    def test_load_restores_messages(self):
        cm = make_manager()
        cm.add_message("alpha", role="user", priority=Priority.HIGH)
        cm.add_message("beta", role="assistant", priority=Priority.MEDIUM)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            cm.save_context(path)
            cm2 = make_manager()
            cm2.load_context(path)
            assert len(cm2.messages) == 2
            assert cm2.messages[0].content == "alpha"
            assert cm2.messages[1].content == "beta"
        finally:
            os.unlink(path)

    def test_load_restores_priorities(self):
        cm = make_manager()
        cm.add_message("critical msg", role="system", priority=Priority.CRITICAL)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            cm.save_context(path)
            cm2 = make_manager()
            cm2.load_context(path)
            assert cm2.messages[0].priority == Priority.CRITICAL
        finally:
            os.unlink(path)

    def test_save_load_round_trip_stats(self):
        cm = make_manager()
        cm.add_message("hello", priority=Priority.LOW)
        cm.stats["compressions_performed"] = 3
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            cm.save_context(path)
            cm2 = make_manager()
            cm2.load_context(path)
            assert cm2.stats["compressions_performed"] == 3
        finally:
            os.unlink(path)

    def test_saved_file_is_valid_json(self):
        cm = make_manager()
        cm.add_message("json test", priority=Priority.MEDIUM)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            cm.save_context(path)
            with open(path) as fh:
                data = json.load(fh)
            assert "messages" in data
            assert "model" in data
        finally:
            os.unlink(path)


# ===========================================================================
# 6. SemanticCompressor
# ===========================================================================

class TestSemanticCompressor:
    def test_compress_returns_shorter_text(self):
        sc = SemanticCompressor()
        long_text = (
            "The quick brown fox jumps over the lazy dog. "
            "This is a second sentence with no special keywords. "
            "Here is a third sentence. "
            "And a fourth one that adds more words. "
            "The fifth sentence wraps things up with a conclusion."
        )
        compressed = sc.compress(long_text, target_ratio=0.4)
        assert len(compressed.split()) < len(long_text.split())

    def test_compress_empty_string(self):
        sc = SemanticCompressor()
        assert sc.compress("", 0.5) == ""

    def test_compress_single_sentence(self):
        sc = SemanticCompressor()
        result = sc.compress("Hello world.", 0.5)
        assert len(result) > 0

    def test_estimate_savings_keys(self):
        sc = SemanticCompressor()
        info = sc.estimate_savings("This is a test sentence. Another sentence here.", 0.5)
        assert "original_words" in info
        assert "compressed_words" in info
        assert "actual_ratio" in info

    def test_compress_messages_skips_system(self):
        sc = SemanticCompressor()
        messages = [
            {"role": "system", "content": "You are an AI assistant. " * 10},
            {"role": "user", "content": "Tell me about France. " * 10},
        ]
        result = sc.compress_messages(messages, target_ratio=0.3)
        # System message should be unchanged
        assert result[0]["content"] == messages[0]["content"]
        # User message should be shorter
        assert len(result[1]["content"]) < len(messages[1]["content"])


# ===========================================================================
# 7. ContextMonitor
# ===========================================================================

class TestContextMonitor:
    def test_record_stores_snapshot(self):
        mon = ContextMonitor(max_tokens=10000)
        snap = mon.record(5000, message_count=10)
        assert snap.token_count == 5000
        assert snap.message_count == 10
        assert abs(snap.usage_pct - 0.5) < 1e-6

    def test_latest_returns_most_recent(self):
        mon = ContextMonitor(max_tokens=10000)
        mon.record(1000)
        mon.record(2000)
        assert mon.latest().token_count == 2000

    def test_peak_returns_highest(self):
        mon = ContextMonitor(max_tokens=10000)
        mon.record(1000)
        mon.record(5000)
        mon.record(3000)
        assert mon.peak().token_count == 5000

    def test_trend_rising(self):
        mon = ContextMonitor(max_tokens=100000)
        for v in [1000, 2000, 3000, 4000, 5000]:
            mon.record(v)
        assert mon.trend() == "rising"

    def test_trend_falling(self):
        mon = ContextMonitor(max_tokens=100000)
        for v in [5000, 4000, 3000, 2000, 1000]:
            mon.record(v)
        assert mon.trend() == "falling"

    def test_summary_keys(self):
        mon = ContextMonitor(max_tokens=10000)
        mon.record(3000)
        s = mon.summary()
        for k in ("current_tokens", "peak_tokens", "trend", "alert", "compressions_logged"):
            assert k in s

    def test_alert_triggered_above_threshold(self):
        mon = ContextMonitor(max_tokens=10000, alert_threshold=0.8)
        mon.record(9000)  # 90% → above 80% threshold
        assert mon.summary()["alert"] is True

    def test_compression_event_tracked(self):
        mon = ContextMonitor(max_tokens=10000)
        mon.record_compression(8000, 5000)
        assert mon.total_tokens_saved() == 3000
        assert mon.summary()["compressions_logged"] == 1

    def test_print_dashboard_no_exception(self, capsys):
        mon = ContextMonitor(max_tokens=10000)
        mon.record(4000, message_count=20, label="test")
        mon.print_dashboard()
        captured = capsys.readouterr()
        assert "Context Monitor Dashboard" in captured.out

    def test_print_history_no_exception(self, capsys):
        mon = ContextMonitor(max_tokens=10000)
        mon.record(1000)
        mon.print_history()
        captured = capsys.readouterr()
        assert "Tokens" in captured.out


# ===========================================================================
# 8. clear_context
# ===========================================================================

class TestClearContext:
    def test_clear_empties_messages(self):
        cm = make_manager()
        cm.add_message("hello", priority=Priority.LOW)
        cm.add_message("world", priority=Priority.LOW)
        cm.clear_context()
        assert len(cm.messages) == 0
        assert cm.get_current_token_count() == 0


# ===========================================================================
# 9. get_optimized_context
# ===========================================================================

class TestGetOptimizedContext:
    def test_returns_list_of_dicts_for_api(self):
        cm = make_manager()
        cm.add_message("hello", role="user")
        result = cm.get_optimized_context(format_for_api=True)
        assert isinstance(result, list)
        assert "role" in result[0]
        assert "content" in result[0]

    def test_returns_list_of_dicts_raw(self):
        cm = make_manager()
        cm.add_message("hello", role="user")
        result = cm.get_optimized_context(format_for_api=False)
        assert isinstance(result, list)
        # Each item should have priority field (from to_dict)
        assert "priority" in result[0]
