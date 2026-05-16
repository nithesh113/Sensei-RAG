import os
import json
import chromadb
from chromadb.utils import embedding_functions

# Initialize ChromaDB (Persistent storage)
client = chromadb.PersistentClient(path="./sensei_db")

# Use a standard embedding function (runs on CPU)
embedding_fn = embedding_functions.DefaultEmbeddingFunction()

collection = client.get_or_create_collection(
    name="jlpt_knowledge", 
    embedding_function=embedding_fn
)

def load_processed_json_to_db(processed_root="processed_data"):
    for root, dirs, files in os.walk(processed_root):
        for file in files:
            if not file.endswith(".json"):
                continue
            
            file_path = os.path.join(root, file)
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            documents = []
            metadatas = []
            ids = []

            for i, entry in enumerate(data):
                # We combine the Japanese, Reading, and Meaning for the search index
                content = f"Japanese: {entry['japanese']} | Reading: {entry['reading_1']} {entry['reading_2']} | Meaning: {entry['meaning']}"
                
                documents.append(content)
                # Keep the level and category in metadata for filtering
                metadatas.append(entry['metadata'])
                ids.append(f"{entry['metadata']['level']}_{entry['metadata']['category']}_{i}_{file[:3]}")

            # Upsert into ChromaDB
            collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
            print(f"Uploaded {len(documents)} entries from {file} to Vector DB.")

if __name__ == "__main__":
    load_processed_json_to_db()