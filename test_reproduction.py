import sys
import os

# Add the project root to sys.path
sys.path.append(os.getcwd())

from app.rag import retrieve_context
from app.llm import get_llm

def test_rag_and_llm():
    question = "What is the attendance policy?"
    print(f"Testing with question: {question}")

    try:
        print("Retrieving context...")
        context = retrieve_context(question)
        print(f"Context retrieved: {len(context)} chars")
        print(f"Context preview: {context[:100]}...")
    except Exception as e:
        print(f"Error in retrieve_context: {e}")
        return

    try:
        print("Invoking LLM...")
        llm = get_llm()
        prompt = f"Context: {context}\n\nQuestion: {question}"
        answer = llm.invoke(prompt)
        print("LLM Answer received")
        print(answer)
    except Exception as e:
        print(f"Error in llm.invoke: {e}")

if __name__ == "__main__":
    test_rag_and_llm()
