"""
ChromaDB-facing service module.

This module now delegates actual vector search to retrieval_service.py
(which uses collection.query() with embeddings). The original
collection.get()-based functions are kept for backward compatibility
but route through the new semantic path.
"""

import random
from typing import List, Optional

from app.services.retrieval_service import (
    get_collection,
    pick_entry as _pick_entry,
    pick_distractors as _pick_distractors,
    semantic_search as _semantic_search,
)


# --- Backward-compatible legacy functions --------------------------------

def get_distractors(level: str, category: str, correct_answer: str) -> List[str]:
    """
    Legacy entry point. Returns ~3 distractors by default.

    Note: callers that need richer behavior should import pick_distractors
    directly from retrieval_service.
    """
    # We need the correct entry to compare meanings when filtering
    correct = _pick_entry(level, category, top_n=1)
    if not correct:
        return []
    correct_meaning = correct.get("meaning", "")
    distractors = _pick_distractors(
        level,
        category,
        correct_japanese=correct_answer,
        correct_meaning=correct_meaning,
        n=3,
    )
    return distractors


def get_random_entry(level: str, category: str) -> Optional[dict]:
    """
    Legacy entry point: 'random' entry. With semantic search we pick
    from the top-N most relevant results for variety on-topic.
    """
    entry = _pick_entry(level, category, top_n=5)
    if not entry:
        return None
    # Keep the legacy return shape (no document/score fields leaked)
    return {
        "japanese": entry.get("japanese", ""),
        "reading": entry.get("reading", ""),
        "meaning": entry.get("meaning", ""),
        "examples": entry.get("examples", ""),
        "level": entry.get("level", ""),
        "category": entry.get("category", ""),
    }


# --- New semantic API (re-exported for convenience) ----------------------

def semantic_search(level: str, category: str, n: int = 5):
    return _semantic_search(level, category, n=n)


def entry_for_quiz(level: str, category: str):
    """
    Returns (entry, distractors) using semantic retrieval.

    entry: dict (japanese, reading, meaning, examples, level, category)
    distractors: list[str] of plausible wrong Japanese words
    """
    entry = _pick_entry(level, category, top_n=5)
    if not entry:
        return None, []
    distractors = _pick_distractors(
        level=level,
        category=category,
        correct_japanese=entry.get("japanese", ""),
        correct_meaning=entry.get("meaning", ""),
        n=5,
    )
    entry_clean = {
        "japanese": entry.get("japanese", ""),
        "reading": entry.get("reading", ""),
        "meaning": entry.get("meaning", ""),
        "examples": entry.get("examples", ""),
        "level": entry.get("level", ""),
        "category": entry.get("category", ""),
    }
    return entry_clean, distractors
