import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
import random


embedding_function = OllamaEmbeddingFunction(
    url="http://localhost:11434/api/embeddings",
    model_name="nomic-embed-text"
)


client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="jlpt_knowledge",
    embedding_function=embedding_function
)


def get_distractors(level: str, category: str, correct_answer: str):

    results = collection.get(
        where={
            "$and": [
                {"level": level.upper()},
                {"category": category.lower()}
            ]
        }
    )

    all_words = []

    for meta in results["metadatas"]:

        word = meta.get("japanese", "")

        if word and word != correct_answer:
            all_words.append(word)

    random.shuffle(all_words)

    return all_words[:3]


def get_random_entry(level: str, category: str):

    print("LEVEL:", level)
    print("CATEGORY:", category)

    results = collection.get(
        where={
            "$and": [
                {"level": level.upper()},
                {"category": category.lower()}
            ]
        },
        limit=1
    )

    if not results["documents"]:
        return None

    metadata = results["metadatas"][0]

    return {
        "japanese": metadata.get("japanese", ""),
        "reading": metadata.get("reading", ""),
        "meaning": metadata.get("meaning", ""),
        "examples": metadata.get("examples", ""),
        "level": metadata.get("level", ""),
        "category": metadata.get("category", "")
    }