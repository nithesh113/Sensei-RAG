from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.quiz import router as quiz_router


app = FastAPI(title="Sensei-RAG")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(quiz_router)


@app.get("/")
def root():
    return {
        "message": "Welcome to Sensei-RAG! Use the /generate-test/{level}/{category} endpoint to get a JLPT quiz question."
    }