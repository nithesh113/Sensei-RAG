"""
Normalize raw JLPT entries into a single schema and re-ingest into ChromaDB.

The raw JSON files from convert_to_json.py have inconsistent fields:
  - reading_1 sometimes contains grammar patterns instead of readings
  - examples sometimes empty for grammar entries
  - meaning for grammar entries contains example sentences, not definitions

This script normalizes each entry into a canonical schema before writing
to ChromaDB. The final document text fed to the embedding model is
designed to capture semantic signal in plain English context.
"""

import json
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction

import os
import sys

# Make sure we run from the project root regardless of where invoked
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "app" / "processed_data"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "jlpt_knowledge"


# --- Normalization helpers -------------------------------------------------

def _clean(s: Optional[str]) -> str:
    if not s:
        return ""
    # Some entries have line-break clutter like "counter for people\n"
    cleaned = re.sub(r"\s+", " ", s.strip())
    return cleaned


def _split_jp_en_examples(raw: str) -> Tuple[str, str]:
    """Split an examples blob into (Japanese example, English example).

    The raw 'examples' field sometimes contains both lines separated by \n,
    sometimes has English on a single line with no JP/EN split. We do a
    best-effort split using character heuristics.
    """
    if not raw or not raw.strip():
        return "", ""

    lines = [l.strip() for l in raw.split("\n") if l.strip()]
    if not lines:
        return "", ""

    # If first line is Japanese (contains kana/kanji) and second is ascii,
    # we have JP/EN.
    jp_chars = re.compile(r"[぀-ゟ゠-ヿ㐀-䶿一-鿿]")
    first_jp = bool(jp_chars.search(lines[0]))

    if len(lines) >= 2 and first_jp:
        return lines[0], " ".join(lines[1:])
    if first_jp:
        return lines[0], ""
    # Fallback: assume ascii-only block is English.
    return "", " ".join(lines)


def normalize_entry(item: Dict) -> Dict:
    """Canonicalize a single JLPT entry."""
    meta = item.get("metadata", {}) or {}
    category = (meta.get("category") or "").lower()
    level = (meta.get("level") or "").upper()

    japanese = _clean(item.get("japanese"))
    reading_1 = _clean(item.get("reading_1"))
    reading_2 = _clean(item.get("reading_2"))
    meaning_raw = _clean(item.get("meaning"))
    examples_raw = _clean(item.get("examples"))

    # Grammar entries have meaning==examples sometimes. Detect & fix.
    if category == "grammar":
        # In grammar entries, meaning_raw often IS the example sentence.
        # reading_1 often contains pattern + translation. We treat
        # reading_2 as the canonical English pattern translation.
        grammar_translation = reading_2 or reading_1
        # If meaning_raw looks like a sentence (JP chars), it's an example.
        jp_chars = re.compile(r"[぀-ゟ゠-ヿ㐀-䶿一-鿿]")
        if jp_chars.search(meaning_raw) and not reading_2:
            # grammar entries lost their translation; the meaning IS the example
            jp_example = meaning_raw
            en_example = ""
        else:
            # Use examples field as primary, fall back to meaning
            jp_example, en_example = _split_jp_en_examples(examples_raw)
            if not jp_example and jp_chars.search(meaning_raw):
                jp_example = meaning_raw

        meaning = grammar_translation  # The English definition is in reading_2
        reading = ""  # Grammar patterns don't have a "reading" per se
        examples_jp, examples_en = jp_example, en_example
        examples = "\n".join(x for x in [examples_jp, examples_en] if x)
    else:
        # Vocabulary / kanji: standard layout
        reading = reading_1
        meaning = meaning_raw
        jp, en = _split_jp_en_examples(examples_raw)
        examples_jp, examples_en = jp, en
        examples = "\n".join(x for x in [examples_jp, examples_en] if x)

    # Word-type tag from reading_2 (e.g. "n", "ctr", "v1")
    word_type = reading_2 if category != "grammar" else ""

    return {
        "japanese": japanese,
        "reading": reading,
        "word_type": word_type,
        "meaning": meaning,
        "examples": examples,
        "level": level,
        "category": category,
    }


# --- Document building -----------------------------------------------------

def build_document(entry: Dict) -> str:
    """Rich natural-language text for the embedding model.

    The richer the doc, the better semantic search quality. We blend
    Japanese + reading + meaning + usage example into one paragraph.
    """
    parts: List[str] = []
    parts.append(f"JLPT {entry['level']} {entry['category']}.")
    parts.append(f"Word: {entry['japanese']}.")
    if entry.get("reading"):
        parts.append(f"Reading: {entry['reading']}.")
    if entry.get("word_type"):
        parts.append(f"Type: {entry['word_type']}.")
    if entry.get("meaning"):
        parts.append(f"Meaning: {entry['meaning']}.")
    if entry.get("examples"):
        # Encode both lines together; the embedding model understands script mix
        parts.append(f"Example: {entry['examples'].replace(chr(10), ' / ')}.")
    return " ".join(parts)


# --- ID generator (stable, idempotent) -------------------------------------

def make_id(entry: Dict, index: int) -> str:
    """Stable ID so re-runs upsert instead of duplicating."""
    base = entry["japanese"].replace("\n", "|")[:32] or "UNKNOWN"
    return f"{entry['level']}_{entry['category']}_{base}_{index:04d}"


# --- Main ingestion -------------------------------------------------------

def main():
    if not DATA_DIR.exists():
        raise SystemExit(f"Data directory not found: {DATA_DIR}")

    # Wipe the collection so we have a clean rebuild with normalized schema
    if CHROMA_DIR.exists():
        # Keep the directory but drop & recreate collection cleanly
        pass

    embedding_function = OllamaEmbeddingFunction(
        url="http://localhost:11434/api/embeddings",
        model_name="bge-m3",
    )
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Drop & recreate for a clean re-ingest (avoids old-shape duplicates).
    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"Deleted existing collection '{COLLECTION_NAME}'")
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
    )

    total = 0
    for level_dir in sorted(DATA_DIR.iterdir()):
        if not level_dir.is_dir():
            continue
        for json_file in sorted(level_dir.glob("*.json")):
            with open(json_file, "r", encoding="utf-8") as f:
                raw_items = json.load(f)

            ids, documents, metadatas = [], [], []
            for idx, item in enumerate(raw_items):
                normalized = normalize_entry(item)
                if not normalized["japanese"]:
                    continue
                doc_text = build_document(normalized)
                ids.append(make_id(normalized, idx))
                documents.append(doc_text)
                metadatas.append({
                    "level": normalized["level"],
                    "category": normalized["category"],
                    "japanese": normalized["japanese"],
                    "reading": normalized["reading"],
                    "word_type": normalized["word_type"],
                    "meaning": normalized["meaning"],
                    "examples": normalized["examples"],
                })

            if not ids:
                continue
            collection.add(ids=ids, documents=documents, metadatas=metadatas)
            total += len(ids)
            print(f"  - {level_dir.name}/{json_file.name}: {len(ids)} entries ingested")

    print(f"\n[OK] Ingestion complete. Total entries: {total}")


if __name__ == "__main__":
    main()
