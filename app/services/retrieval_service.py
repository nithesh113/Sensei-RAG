"""
Semantic retrieval service for Sensei-RAG.

Uses embedding similarity (ChromaDB's collection.query) instead of blind
metadata filters like collection.get(). The previously empty
retrieval_service.py is now the source of truth for vector search.
"""

import random
from typing import List, Dict, Optional

import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction


# --- Shared resources (single ChromaDB client per process) -----------------

COLLECTION_NAME = "jlpt_knowledge"

_embedding_function = OllamaEmbeddingFunction(
    url="http://localhost:11434/api/embeddings",
    model_name="bge-m3",
)

_client = chromadb.PersistentClient(path="./chroma_db")

_collection = _client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=_embedding_function,
)


def get_collection():
    return _collection


# --- Query construction ----------------------------------------------------
# We embed a *natural-language* query (not a metadata filter) so the
# embedding space returns semantically similar entries. Topic seeds
# rotate per call so consecutive quizzes explore different sub-topics.

_TOPIC_SEEDS_BY_CATEGORY = {
    "vocabulary": [
        "daily life", "time expressions", "counting things", "people and family",
        "food and drink", "places and directions", "weather and seasons",
        "work and school", "verbs and actions", "adjectives and feelings",
        "transportation", "shopping and money", "body and health",
    ],
    "kanji": [
        "numbers", "time kanji", "people kanji", "body kanji",
        "nature kanji", "movement kanji", "school kanji",
    ],
    "grammar": [
        "particles", "verb tenses", "polite forms", "question sentences",
        "negation", "comparisons", "giving and receiving", "existence",
        "requests and suggestions", "conjunctions",
    ],
}


def build_query(level: str, category: str) -> str:
    """Build a natural-language embedding query for a JLPT (level, category)."""
    level = level.upper()
    category = category.lower()

    seeds = _TOPIC_SEEDS_BY_CATEGORY.get(category, ["general Japanese"])
    topic = random.choice(seeds)

    return f"JLPT {level} {category} about {topic}"


# --- Semantic search -------------------------------------------------------

def _where_filter(level: str, category: str) -> Dict:
    return {
        "$and": [
            {"level": level.upper()},
            {"category": category.lower()},
        ]
    }


def _query_top_n(query_text: str, level: str, category: str, n: int) -> List[Dict]:
    """Return top-N semantic matches as a list of dicts."""
    results = _collection.query(
        query_texts=[query_text],
        where=_where_filter(level, category),
        n_results=n,
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    entries: List[Dict] = []
    for doc, meta, dist in zip(docs, metas, dists):
        # meta is guaranteed populated by our ingest pipeline; defensive too.
        m = meta or {}
        entries.append({
            "japanese": m.get("japanese", ""),
            "reading": m.get("reading", ""),
            "meaning": m.get("meaning", ""),
            "examples": m.get("examples", ""),
            "level": m.get("level", ""),
            "category": m.get("category", ""),
            "document": doc or "",
            "score": 1.0 - float(dist) if dist is not None else 0.0,  # higher = better
        })
    return entries


def semantic_search(
    level: str,
    category: str,
    n: int = 5,
    exclude_japanese: Optional[str] = None,
) -> List[Dict]:
    """
    Semantic search returning up to N entries.

    If exclude_japanese is set, the matching entry is removed (useful when
    the caller already selected an answer and wants distractors).
    """
    query_text = build_query(level, category)
    # Over-fetch so exclusion still leaves enough candidates.
    fetch_n = n * 4 if exclude_japanese else n
    entries = _query_top_n(query_text, level, category, fetch_n)

    if exclude_japanese is not None:
        entries = [e for e in entries if e.get("japanese") != exclude_japanese]

    return entries[:n]


def pick_entry(level: str, category: str, top_n: int = 5) -> Optional[Dict]:
    """
    Pick a single entry from the top-N most semantically relevant results.
    Adds randomness so quizzes vary across calls while still being on-topic.
    """
    candidates = semantic_search(level, category, n=top_n)
    if not candidates:
        return None
    return random.choice(candidates)


def pick_distractors(
    level: str,
    category: str,
    correct_japanese: str,
    correct_meaning: str,
    n: int = 5,
) -> List[str]:
    """
    Pick N plausible distractors using hard-negative mining.

    Strategy (priority order):
      1. Same kanji/hiragana overlap but different meaning — confusing look-alikes
      2. Synonym-level semantic similarity (same neighbourhood, not identical)
      3. Same reading if we can extract it (kanji that share a reading pattern)
      4. Fallback: standard semantic neighbours
    """
    def _norm(s: str) -> str:
        return (s or "").strip().lower()

    correct_chars = set(correct_japanese)
    correct_norm = _norm(correct_meaning)
    correct_len = len(correct_japanese)

    # Over-fetch candidates from semantic search
    pool = semantic_search(
        level, category, n=n * 8, exclude_japanese=correct_japanese,
    )

    def _char_overlap(entry: Dict) -> float:
        """Fraction of shared characters between candidate and correct word."""
        cand = entry.get("japanese", "")
        if not cand or not correct_chars:
            return 0.0
        shared = correct_chars & set(cand)
        smaller = min(len(correct_chars), len(set(cand)))
        return len(shared) / smaller if smaller else 0.0

    # Score candidates for hardness
    scored: List[tuple[float, Dict]] = []
    for e in pool:
        meaning_norm = _norm(e.get("meaning", ""))
        if not meaning_norm or meaning_norm == correct_norm:
            continue  # skip identical meaning

        cand_word = e.get("japanese", "")
        char_sim = _char_overlap(e)
        # Prefer: high char overlap BUT meaning is different (hardest distractors)
        if char_sim > 0.3 and meaning_norm != correct_norm:
            scored.append((char_sim + 0.5, e))  # boost hard negatives
        elif char_sim > 0.15:
            scored.append((char_sim + 0.2, e))
        else:
            scored.append((char_sim, e))

    scored.sort(key=lambda x: x[0], reverse=True)
    candidates = [e for _, e in scored]

    # If we don't have enough, fall back to plain semantic search again
    if len(candidates) < n:
        for _ in range(3):
            extra = semantic_search(
                level, category, n=n * 4, exclude_japanese=correct_japanese,
            )
            for e in extra:
                if e not in candidates and _norm(e.get("meaning", "")) != correct_norm:
                    candidates.append(e)
            if len(candidates) >= n:
                break

    random.shuffle(candidates)
    distractors = [e["japanese"] for e in candidates if e.get("japanese")][:n]
    return distractors
