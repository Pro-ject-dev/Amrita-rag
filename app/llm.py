from langchain_community.llms import Ollama

def get_llm():
    return Ollama(
        model="phi3.5",
        temperature=0.2
    )
