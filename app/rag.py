import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.documents import Document


VECTOR_PATH = "vector_store/faiss_index"
KB_PATH = "knowledge"

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

def load_documents():
    docs = []
    for file in os.listdir(KB_PATH):
        if file.endswith(".txt"):
            with open(os.path.join(KB_PATH, file), "r", encoding="utf-8") as f:
                docs.append(
                    Document(
                        page_content=f.read(),
                        metadata={"source": file}
                    )
                )
    return docs

def create_or_load_faiss():
    if os.path.exists(VECTOR_PATH):
        return FAISS.load_local(
            VECTOR_PATH,
            embedding_model,
            allow_dangerous_deserialization=True
        )

    documents = load_documents()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100
    )
    chunks = splitter.split_documents(documents)

    db = FAISS.from_documents(chunks, embedding_model)
    db.save_local(VECTOR_PATH)
    return db

vector_db = create_or_load_faiss()

def retrieve_context(query: str):
    docs = vector_db.similarity_search(query, k=4)
    return "\n\n".join([doc.page_content for doc in docs])
