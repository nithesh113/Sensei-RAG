from pydantic import BaseModel
from typing import List


class QuizResponse(BaseModel):
    question: str
    options: List[str]
    correct_index: int
    explanation: str