from pydantic import BaseModel, Field
from typing import List


class QuizResponse(BaseModel):
    question: str = Field(..., min_length=1, description="Japanese question with one [ ] blank")
    options: List[str] = Field(..., min_length=2, max_length=6, description="MCQ options (length-validated later)")
    correct_index: int = Field(..., ge=0, le=5, description="Index of the correct option")
    explanation: str = Field(..., min_length=10, description="English explanation")
