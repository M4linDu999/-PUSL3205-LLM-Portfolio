import os
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

DATA_DIR = "data"
DB_DIR = "chroma_db"

def get_db():
    emb = OllamaEmbeddings(model="qwen3-embedding:0.6b")
    return Chroma(persist_directory=DB_DIR, embedding_function=emb)

def ingest_pdf(path, db):
    docs = PyMuPDFLoader(path).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    db.add_documents(chunks)
    return len(chunks)

if __name__ == "__main__":
    db = get_db()
    for f in os.listdir(DATA_DIR):
        if f.lower().endswith(".pdf"):
            n = ingest_pdf(os.path.join(DATA_DIR, f), db)
            print(f"{f}: {n} chunks")
