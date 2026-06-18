# Sensei-RAG

RAG-powered JLPT quiz app. Pulls a vocab/kanji/grammar entry from ChromaDB, mines hard-negative distractors, then asks a local LLM to build a 4-option multiple-choice question in Japanese with an English explanation.

## Stack

| Component | Choice | Notes |
|-----------|--------|-------|
| Embeddings | `bge-m3` via Ollama | multilingual, strong for Japanese |
| LLM | `gemma3:4b` via Ollama | tuned with temperature 0.0 + JSON format |
| Vector store | ChromaDB (local) | `./chroma_db/chroma.sqlite3` |
| API | FastAPI + Uvicorn | CORS-enabled for local dev |
| Python | 3.14 | `.venv314` virtualenv |

## Project layout

    app/
      main.py                 # FastAPI app
      api/quiz.py             # /generate-test/{level}/{category}
      prompts/jlpt_prompt.py  # system prompt injected into the LLM
      scripts/
        ingest.py             # legacy: nomic-embed-text (no longer the active path)
        reingest.py           # rebuilds ChromaDB with bge-m3 embeddings
      services/
        chroma_service.py     # ChromaDB collection + query helpers
        ollama_service.py     # thin wrapper around ollama.chat()
        quiz_service.py       # build_context + 3-attempt generation loop
        retrieval_service.py  # semantic search + hard-negative mining
      processed_data/
        N4/ N5/               # vocabulary.json, kanji.json, grammar.json

## First run

1. Start Ollama and make sure the models are available:

    ollama list

   Required models:
   - `bge-m3`
   - `gemma3:4b`

   Pull if needed:

    ollama pull bge-m3 gemma3:4b

2. Create the virtualenv if you haven't already:

    uv venv --python 3.14 .venv314
    .venv314/Scripts/activate

3. Install dependencies:

    uv pip install -r requirements.txt

   The runtime deps live in `pyproject.toml`:

   - fastapi
   - uvicorn
   - chromadb
   - ollama
   - pydantic
   - python-dotenv

4. Rebuild the vector index if you just cloned the repo:

    python app/scripts/reingest.py

## Run the API

    PYTHONPATH=. .venv314/Scripts/python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000

Test:

    curl -s "http://localhost:8000/generate-test/N5/vocabulary" | python -m json.tool

## Quiz pipeline

1. `chroma_service.entry_for_quiz()` picks a random entry for the requested level/category.
2. `retrieval_service.semantic_search()` pulls candidate distractors using bge-m3 embeddings.
3. `retrieval_service.pick_distractors()` applies hard-negative rules:
   - prefer look-alike kanji with different meanings
   - then synonym-level neighbours
   - then same-reading candidates
   - then semantic fallback
4. `quiz_service.build_context()` injects the distractors into the system prompt.
5. `ollama_service.generate_quiz()` asks gemma3:4b for JSON with:
   - one `[ ]` blank
   - exactly 4 unique Japanese options
   - English explanation
6. `quiz_service` retries up to 3 times if the output layout is invalid.

## Memory / VRAM

Tested on a 6 GB VRAM GPU (RTX 3060 Laptop).

- `gemma3:4b` Q4_K_M: ~3.3 GB
- `bge-m3` F16: ~1.2 GB
- Chroma runtime overhead: ~0.5-1 GB

Both models run concurrently on GPU without OOM on that config.

## Notes

- Unused legacy Ollama models (`nomic-embed-text`, `qwen2.5:7b`, `llama3.2:3b`, `mistral:7b`, `gemma3:1b`) have been removed.
- `./chroma_db` is ignored from git; only `app/processed_data` and the source code are versioned.
- Re-ingest after changing the embedding model or processed data:

      python app/scripts/reingest.py
