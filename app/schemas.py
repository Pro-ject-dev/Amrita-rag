from pydantic import BaseModel

class ChatRequest(BaseModel):
    question: str
    role: str  # "class_teacher" or "non_class_teacher"

class ChatResponse(BaseModel):
    answer: str
