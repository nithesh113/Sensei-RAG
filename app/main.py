import ollama
import chromadb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import json
import os

# 1. System Optimization
# Keeps ChromaDB on CPU to leave 100% of GPU for Llama
os.environ["ONNXRUNTIME_EXECUTION_PROVIDERS"] = '["CPUExecutionProvider"]'

app = FastAPI(title="Sensei-RAG Backend")

# Enable CORS for Flutter mobile/web connectivity
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Database Connection
db_client = chromadb.PersistentClient(path="./sensei_db")
collection = db_client.get_collection(name="jlpt_knowledge")

@app.get("/generate-test/{level}/{category}")
async def generate_test(level: str, category: str):
    try:
        # 1. Fetch data from ChromaDB
        results = collection.query(
            query_texts=[f"core {category} for {level}"],
            where={"$and": [{"level": level.upper()}, {"category": category.lower()}]},
            n_results=1
        )
        source_data = results['documents'][0][0]

        # 2. Strict One-Shot System Prompt
        system_instruction = (
            "You are a professional JLPT teacher API. "
            "Every response MUST include: "
            "1. A complete Japanese sentence in 'question'. "
            "2. Four unique 'options'. "
            "3. The 'correct_index' (0-3). "
            "4. A detailed 'explanation' in English explaining WHY the answer is correct."
        )

        user_prompt = (
            f"SOURCE DATA: {source_data}\n"
            "INSTRUCTION: Create an N5 Kanji question. "
            "The explanation MUST explain the reading and meaning of the target Kanji. "
            "Output ONLY JSON."
        )

        # 3. Model Generation with low temperature
        response = ollama.generate(
            model='llama3.2:3b',
            system=system_instruction,
            prompt=user_prompt,
            format='json',
            options={
                "temperature": 0.5,  # CRITICAL: 0.0 forces the model to be literal and not "creative"
                "num_ctx": 2048
            }
        )

        # 4. Cleanup and Parse
        # Llama 3.2 3B is much more reliable with temperature 0.0
        return json.loads(response['response'])

    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate valid quiz.")

if __name__ == "__main__":
    import uvicorn
    # Accessible via local IP (192.168.x.x:8000) for your Flutter device
    uvicorn.run(app, host="0.0.0.0", port=8000)