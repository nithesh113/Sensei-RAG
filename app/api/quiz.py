from fastapi import APIRouter

from app.services.quiz_service import create_quiz


router = APIRouter()


@router.get("/generate-test/{level}/{category}")
async def generate_test(level: str, category: str):
    return create_quiz(level, category)