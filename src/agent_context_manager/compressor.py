"""
SemanticCompressor: heuristic-based text compression without heavy ML deps.

Scoring uses sentence position, length, and keyword salience.
"""

import re
from typing import List, Optional, Dict, Tuple


# Keywords that raise a sentence's importance score
_IMPORTANT_KEYWORDS = {
    # Instructional / directive
    "must", "should", "required", "important", "critical", "note", "warning",
    "error", "always", "never", "do not", "make sure", "ensure",
    # Structural
    "first", "second", "third", "finally", "in summary", "conclusion",
    "therefore", "however", "but", "although",
    # Question markers
    "why", "what", "how", "when", "where", "who",
    # Technical
    "api", "function", "class", "method", "return", "parameter", "exception",
}

_FILLER_PATTERNS = [
    r"\bI would like to\b",
    r"\bI want to\b",
    r"\bplease\b",
    r"\bkindly\b",
    r"\bas you can see\b",
    r"\bas I mentioned\b",
    r"\bin other words\b",
    r"\bthat being said\b",
    r"\bneedless to say\b",
    r"\bit is worth noting that\b",
    r"\bit should be noted that\b",
    r"\bfor what it's worth\b",
    r"\bat the end of the day\b",
    r"\bwithout further ado\b",
]

_FILLER_RE = re.compile("|".join(_FILLER_PATTERNS), re.IGNORECASE)


def _split_sentences(text: str) -> List[str]:
    """Split text into sentences, preserving rough order."""
    # Split on sentence-ending punctuation followed by whitespace or end
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p for p in parts if p.strip()]


def _score_sentence(sentence: str, position: int, total: int) -> float:
    """
    Score a sentence for importance.

    Factors:
    - Position: first and last sentences score higher
    - Length: very short (< 5 words) or very long (> 50 words) score lower
    - Keyword presence: important keywords boost score
    - Question/exclamation: slightly higher score
    """
    score = 0.0
    lower = sentence.lower()
    words = sentence.split()
    word_count = len(words)

    # Positional bias: first 20% and last 20% are more important
    relative_pos = position / max(total - 1, 1)
    if relative_pos <= 0.2:
        score += 3.0
    elif relative_pos >= 0.8:
        score += 2.0
    else:
        score += 1.0

    # Length penalty / bonus
    if word_count < 4:
        score -= 0.5  # Very short sentence, probably not useful on its own
    elif 8 <= word_count <= 30:
        score += 1.0  # Sweet spot
    elif word_count > 50:
        score -= 0.5  # Very long sentence, less dense

    # Keyword presence
    for kw in _IMPORTANT_KEYWORDS:
        if kw in lower:
            score += 0.8
            break  # One boost per keyword group

    # Count total keyword hits
    hits = sum(1 for kw in _IMPORTANT_KEYWORDS if kw in lower)
    score += min(hits * 0.3, 1.5)  # Cap at 1.5 extra

    # Ends with question / exclamation
    stripped = sentence.strip()
    if stripped.endswith("?"):
        score += 0.5
    if stripped.endswith("!"):
        score += 0.3

    return score


def _strip_fillers(text: str) -> str:
    """Remove common filler phrases."""
    return _FILLER_RE.sub("", text)


class SemanticCompressor:
    """
    Heuristic sentence-level text compressor.

    No neural models required. Uses:
    1. Filler phrase removal
    2. Sentence scoring (position + length + keywords)
    3. Keeping the top-N% of sentences by score
    """

    def __init__(self, min_compression_ratio: float = 0.3):
        """
        Args:
            min_compression_ratio: Floor for how small the output can be
                relative to input (0.3 = at most 70% reduction).
        """
        self.min_compression_ratio = min_compression_ratio

    def compress(self, text: str, target_ratio: float = 0.5) -> str:
        """
        Compress text to approximately `target_ratio` of its original length.

        Args:
            text: Input text.
            target_ratio: Desired output/input token ratio (0.0–1.0).
                          Clamped to [min_compression_ratio, 1.0].

        Returns:
            Compressed text string.
        """
        if not text or not text.strip():
            return text

        # Clamp ratio
        ratio = max(self.min_compression_ratio, min(target_ratio, 1.0))

        # Step 1: strip filler phrases
        cleaned = _strip_fillers(text)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        # Step 2: split into sentences
        sentences = _split_sentences(cleaned)
        if not sentences:
            return cleaned

        total = len(sentences)

        # If only 1 sentence, just return it (possibly truncated below)
        if total == 1:
            return self._ratio_truncate(sentences[0], ratio)

        # Step 3: score each sentence
        scored: List[Tuple[float, int, str]] = [
            (_score_sentence(s, i, total), i, s)
            for i, s in enumerate(sentences)
        ]

        # Step 4: decide how many sentences to keep
        keep_count = max(1, round(total * ratio))

        # Pick top-scoring sentences, then restore original order
        top = sorted(scored, key=lambda x: -x[0])[:keep_count]
        top_by_order = sorted(top, key=lambda x: x[1])

        result = " ".join(s for _, _, s in top_by_order)
        return result.strip()

    def compress_messages(
        self,
        messages: List[Dict],
        target_ratio: float = 0.5,
        skip_roles: Optional[List[str]] = None,
    ) -> List[Dict]:
        """
        Compress a list of message dicts (role/content pairs).

        Args:
            messages: List of {"role": ..., "content": ...} dicts.
            target_ratio: Per-message compression target.
            skip_roles: Roles to leave untouched (default: ["system"]).

        Returns:
            New list with compressed content.
        """
        skip = set(skip_roles or ["system"])
        result = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role not in skip:
                content = self.compress(content, target_ratio)
            result.append({**msg, "content": content})
        return result

    def estimate_savings(self, text: str, target_ratio: float = 0.5) -> Dict:
        """Return a dict with original/compressed lengths and estimated savings."""
        compressed = self.compress(text, target_ratio)
        orig_len = len(text.split())
        comp_len = len(compressed.split())
        return {
            "original_words": orig_len,
            "compressed_words": comp_len,
            "words_removed": orig_len - comp_len,
            "actual_ratio": comp_len / orig_len if orig_len else 1.0,
            "compressed_text": compressed,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ratio_truncate(self, text: str, ratio: float) -> str:
        """Truncate a single string to ~ratio of its word count."""
        words = text.split()
        keep = max(1, round(len(words) * ratio))
        return " ".join(words[:keep])
