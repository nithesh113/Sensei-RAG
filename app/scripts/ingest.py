import json
import uuid
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction


embedding_function = OllamaEmbeddingFunction(
    url="http://localhost:11434/api/embeddings",
    model_name="nomic-embed-text"
)

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="jlpt_knowledge",
    embedding_function=embedding_function
)

DATA_DIR = Path("app/processed_data")


for level_dir in DATA_DIR.iterdir():

    if not level_dir.is_dir():
        continue

    for json_file in level_dir.glob("*.json"):

        print(f"\nLoading: {json_file}")

        with open(json_file, "r", encoding="utf-8") as f:
            items = json.load(f)

        print(f"Found {len(items)} items")

        for item in items:

            japanese = item.get("japanese", "")
            reading = item.get("reading_1", "")
            meaning = item.get("meaning", "")
            examples = item.get("examples", "")

            metadata = item.get("metadata", {})

            level = metadata.get("level")
            category = metadata.get("category")

            if not level or not category:
                print(f"Skipping invalid item: {item}")
                continue

            text = f"""
                Japanese: {japanese}
                Reading: {reading}
                Meaning: {meaning}
                Examples: {examples}
                """

            collection.add(
                ids=[str(uuid.uuid4())],
                documents=[text],
                metadatas=[{
                    "level": level.upper(),
                    "category": category.lower(),
                    "japanese": japanese,
                    "reading": reading,
                    "meaning": meaning,
                    "examples": examples
                }]
            )

print("\nIngestion complete")