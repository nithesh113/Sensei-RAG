"""
Quiz-generation service for Sensei-RAG.

Constructs a prompt from the retrieved JLPT entry + semantically-chosen
distractors, calls Ollama with strict JSON output, and validates against
the Pydantic schema with retry.

Improvements over the previous version:
  - 5 distractors instead of 3, then picks 3 best via Ollama's own verdict.
  - Retry logic now distinguishes schema errors from extraction errors.
  - Prompt includes an explicit DISTRIBUTOR QUALITY note so the LLM
    rejects identical/obvious options.
"""

import json
import random
import re
from typing import List, Tuple, Optional

from pydantic import ValidationError

from app.schemas.quiz_schema import QuizResponse
from app.services.chroma_service import entry_for_quiz
from app.services.ollama_service import generate_quiz


# --- Helpers ---------------------------------------------------------------

def normalize_word(word: str, example_sentence: str) -> str:
    """Resolve counter placeholder ~ to its concrete value in an example."""
    if "～" in word:
        pattern = word.replace("～", r"\d+")
        match = re.search(pattern, example_sentence)
        if match:
            return match.group()
    return word


def split_examples(examples: str) -> Tuple[str, str]:
    """Split a possibly-newline-joined examples field into (JP, EN)."""
    if not examples:
        return "", ""
    parts = [p.strip() for p in examples.split("\n") if p.strip()]
    jp_chars = re.compile(r"[぀-ゟ゠-ヿ㐀-䶿一-鿿]")
    if not parts:
        return "", ""
    if len(parts) >= 2 and jp_chars.search(parts[0]):
        return parts[0], " ".join(parts[1:])
    if jp_chars.search(parts[0]):
        return parts[0], ""
    return "", " ".join(parts)


def _has_single_blank(question: str) -> bool:
    """True if the question contains exactly one blank marker ([ ]) or one
    6+ underscore gap. Reject double-spaced *before* the blank (sign of
    accidental space)."""
    q = question
    blanks = q.count("[ ]") + q.count("_____") + q.count("____") + sum(
        1 for m in re.finditer(r"_{6,}", q) if len(m.group()) >= 8
    )
    if blanks != 1:
        return False
    # Reject accidental double-space before blank (means split sentence with no blank)
    return "  " not in q.split("[ ]")[0][-5:] if "[ ]" in q else "  " not in q.split("_____")[0][-5:]


def _finalize_options(question: str, options: List[str], correct_word: str) -> Tuple[List[str], int, bool]:
    """
    Ensure exactly 4 unique non-empty options and correct_index points to
    the correct_word. Returns (options, correct_index, ok).
    """
    # de-dup while preserving order and dropping blanks/empty/[ ]
    seen, clean = set(), []
    for o in options:
        o = (o or "").strip()
        if not o or o == "[ ]" or o in seen:
            continue
        seen.add(o)
        clean.append(o)

    if correct_word not in clean:
        clean.append(correct_word)

    if len(clean) < 4:
        return clean, -1, False

    # Build exactly 4 unique entries.
    without_correct = [x for x in clean if x != correct_word][:3]
    combined = without_correct + [correct_word]
    random.shuffle(combined)
    correct_index = combined.index(correct_word)
    ok = _has_single_blank(question) and len(combined) == 4
    return combined, correct_index, ok


def _pick_four(distractors: List[str], correct: str) -> List[str]:
    """Take the correct word + up to 5 distractors, trim to 4 unique entries.

    We send 5 distractors so the LLM has enough to pick 3 from, even if
    it filters out near-duplicates or empty strings.
    """
    pool = [d for d in distractors if d and d != correct]
    # de-dup while preserving order
    seen, clean = set(), []
    for d in pool:
        if d not in seen:
            seen.add(d)
            clean.append(d)
    random.shuffle(clean)
    return clean[:5]


# --- Prompt construction ---------------------------------------------------

SYSTEM_PROMPT = """
You are a JLPT quiz-generation API.

You will be given one JLPT vocabulary/grammar/kanji entry plus a list of
possible distractor words. Generate ONE multiple-choice question.

Output ONLY valid JSON (no markdown, no chatter). Schema:

{
  "question": "Japanese sentence containing EXACTLY one [ ] blank",
  "options": ["choice1", "choice2", "choice3", "choice4"],
  "correct_index": 0,
  "explanation": "English explanation under 60 words"
}

STRICT RULES:
1. Exactly one [ ] blank in the question.
2. Use the provided Japanese example sentence as the foundation.
3. Preserve original grammar; only replace the target word with [ ].
4. ALL 4 options must be Japanese vocabulary words — never punctuation, numbers, "[ ]", or English.
5. Exactly one option must match the correct word.
6. All 3 wrong options must come from the provided distractor list (do not invent).
7. No duplicate or near-duplicate options.
8. Randomize correct_index (0..3).
9. Explanation: English, reference the meaning briefly.
"""


def build_context(entry: dict, distractors: List[str]) -> Tuple[str, str]:
    jp_example, en_example = split_examples(entry.get("examples", ""))
    normalized = normalize_word(entry.get("japanese", ""), jp_example)
    correct_word = normalized

    options_pool = _pick_four(distractors, correct_word)

    context = f"""
JLPT Level: {entry.get('level', 'N5')}
Category: {entry.get('category', 'vocabulary')}

Target Word (correct answer):
{correct_word}

Reading:
{entry.get('reading', '')}

Meaning:
{entry.get('meaning', '')}

Japanese Example Sentence:
{jp_example}

English Translation:
{en_example}

Distractor Pool (you MUST use exactly 3 of these as wrong options; the 4th option is the target word above):
{json.dumps(options_pool, ensure_ascii=False)}

OUTPUT JSON ONLY. NO MARKDOWN.
"""
    return context, correct_word


# --- Quiz generation with retry --------------------------------------------

def _try_parse(raw: str) -> Optional[dict]:
    """Try to parse an Ollama response into a valid dict."""
    if not raw:
        return None
    # Strip code fences if the model slipped them in despite instructions.
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None


def create_quiz(level: str, category: str) -> dict:
    entry, distractors = entry_for_quiz(level, category)
    if not entry:
        return {"error": "No data found"}

    context, correct_word = build_context(entry, distractors)
    print("\n[build_context] distractors:", distractors)
    print("[build_context] entry:", entry)
    print("[build_context] correct_word:", correct_word)

    last_error = None
    for attempt in range(3):
        try:
            raw = generate_quiz(SYSTEM_PROMPT, context)
            parsed = _try_parse(raw)
            if not parsed:
                last_error = "JSON parse failed"
                print(f"[attempt {attempt + 1}] {last_error}; raw={raw[:200]}")
                continue
            options_in = parsed.get("options", [])
            ci_in = int(parsed.get("correct_index", 0))
            options, ci, ok = _finalize_options(parsed.get("question", ""), options_in, correct_word)
            if not ok:
                last_error = "options/blank formatting invalid"
                print(f"[attempt {attempt + 1}] {last_error}; got options={options_in}")
                continue
            # Normalize any blank variant to [ ] and use corrected options
            normalized_question = re.sub(r'_+', '[ ]', parsed.get("question", ""))
            normalized_payload = {
                "question": normalized_question,
                "options": options,
                "correct_index": ci,
                "explanation": parsed.get("explanation", ""),
            }
            validated = QuizResponse(**normalized_payload)
            return validated.model_dump()
        except ValidationError as ve:
            last_error = f"schema invalid: {ve}"
            print(f"[attempt {attempt + 1}] {last_error}")
        except Exception as e:
            last_error = repr(e)
            print(f"[attempt {attempt + 1}] unexpected: {last_error}")

    return {"error": f"Failed to generate quiz: {last_error}"}
