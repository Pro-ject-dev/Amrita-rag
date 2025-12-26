from fastapi import FastAPI
from app.schemas import ChatRequest, ChatResponse
from app.rag import retrieve_context
from app.llm import get_llm

app = FastAPI(title="Teacher App Chatbot API")

llm = get_llm()

SYSTEM_PROMPT = """
You are a helpful AI assistant for a Teacher Management App.

Rules:
- Answer only using the provided context.
- Do not guess or add new information.
- Keep replies short and clear.
- Follow the user’s role and permissions.
- If access is restricted, politely inform the user.
"""


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    print("Starting chat request processing...")
    context = retrieve_context(request.question)
    print(f"Context retrieved: {len(context)} chars")

    prompt = f"""
{SYSTEM_PROMPT}

User Role: {request.role}

Context:
{context}

Question:
{request.question}

Answer:
"""

    print("Invoking LLM...")
    try:
        answer = llm.invoke(prompt)
        print("LLM response received")
    except Exception as e:
        print(f"Error invoking LLM: {e}")
        raise e
    return ChatResponse(answer=answer.strip())
