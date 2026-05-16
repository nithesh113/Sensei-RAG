import json

from app.schemas.quiz_schema import QuizResponse
from app.services.chroma_service import (
    get_random_entry,
    get_distractors
)
from app.services.ollama_service import generate_quiz


import re


def normalize_word(word: str, example_sentence: str):

    if "～" in word:

        pattern = word.replace("～", r"\d+")

        match = re.search(pattern, example_sentence)

        if match:
            return match.group()

    return word


def build_context(data: dict):

    distractors = get_distractors(
        data["level"],
        data["category"],
        data["japanese"]
    )

    distractor_text = "\n".join(distractors)

    example_parts = data["examples"].split("\n")

    jp_example = example_parts[0]

    normalized_word = normalize_word(
            data["japanese"],
            jp_example
        )

    en_example = (
        example_parts[1]
        if len(example_parts) > 1
        else ""
    )

    return f"""
You are a machine-to-machine API for a JLPT Quiz Application.

Your sole purpose is to generate HIGH QUALITY JLPT multiple-choice quizzes.

CRITICAL RULES:
1. Return ONLY raw JSON.
2. Do NOT use markdown.
3. Do NOT add explanations outside JSON.
4. Use the provided Japanese example sentence as the foundation.
5. Preserve the original grammar and sentence structure.
6. Replace ONLY the target vocabulary with [ ].
7. The correct answer MUST be the Japanese Word.
8. Use the provided wrong answers as distractors.
9. Generate EXACTLY 4 options.
10. ALL options must be Japanese vocabulary words.
11. NEVER use [ ] as an answer option.
12. NEVER generate duplicate options.
13. Explanation MUST be in English.

Vocabulary Information:

Japanese Word:
{normalized_word}

Reading:
{data['reading']}

Meaning:
{data['meaning']}

Japanese Example Sentence:
{jp_example}

English Translation:
{en_example}

Wrong Answer Choices:
{distractor_text}

EXPECTED JSON SCHEMA:
{{
  "question": "string",
  "options": ["string", "string", "string", "string"],
  "correct_index": integer,
  "explanation": "string"
}}
"""


def create_quiz(level: str, category: str):

    entry = get_random_entry(level, category)

    print("LEVEL:", level)
    print("CATEGORY:", category)
    print("Retrieved entry from ChromaDB:", entry)

    if not entry:
        return {
            "error": "No data found"
        }

    context = build_context(entry)

    for attempt in range(2):

        try:

            print(f"\nGeneration Attempt: {attempt + 1}")

            raw_response = generate_quiz(context)

            print("\nRaw Ollama Response:")
            print(raw_response)

            parsed = json.loads(raw_response)

            validated = QuizResponse(**parsed)

            print("\nValidated Quiz:")
            print(validated)

            return validated.model_dump()

        except Exception as e:

            print("\nGeneration Error:")
            print(e)

            continue

    return {
        "error": "Failed to generate quiz"
    }