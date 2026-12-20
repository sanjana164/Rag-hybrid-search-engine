"""
ingest.py  -  Stage 1 of the RAG project

Pipeline:  documents -> chunks -> embeddings -> ChromaDB (saved on disk)
Run once (and again whenever you add or change files in docs/):
    python ingest.py
"""

import glob
import os

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader

load_dotenv()  # reads GOOGLE_API_KEY from your .env file

client = genai.Client()  # picks up GOOGLE_API_KEY automatically
EMBED_MODEL = "gemini-embedding-001"

chroma = chromadb.PersistentClient(path="chroma_db")
collection = chroma.get_or_create_collection(
    name="company_docs",
    metadata={"hnsw:space": "cosine"},  # compare vectors by cosine similarity
)


# ---------- 1. Load documents ----------
def load_documents(folder="docs"):
    docs = []
    for path in glob.glob(f"{folder}/*"):
        name = os.path.basename(path)
        lower = path.lower()
        if lower.endswith(".pdf"):
            reader = PdfReader(path)
            text = "\n".join((page.extract_text() or "") for page in reader.pages)
        elif lower.endswith((".txt", ".md")):
            with open(path, encoding="utf-8") as f:
                text = f.read()
        else:
            continue  # skip unsupported files
        docs.append((name, text))
    return docs


# ---------- 2. Chunking ----------
def chunk_text(text, size=500, overlap=100):
    """Split text into pieces of `size` characters.
    Each chunk repeats the last `overlap` characters of the previous one,
    so a sentence cut at a boundary still appears whole in one chunk."""
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


# ---------- 3. Embeddings ----------
def embed(texts, task_type):
    """Turn texts into vectors (lists of numbers). Done in batches of 50."""
    vectors = []
    for i in range(0, len(texts), 50):
        batch = texts[i:i + 50]
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend(e.values for e in result.embeddings)
    return vectors


# ---------- 4. Store in the vector database ----------
if __name__ == "__main__":
    ids, texts, metadatas = [], [], []

    for name, text in load_documents():
        for i, chunk in enumerate(chunk_text(text)):
            if chunk.strip():
                ids.append(f"{name}-{i}")
                texts.append(chunk)
                metadatas.append({"source": name, "chunk": i})

    if not texts:
        raise SystemExit("No documents found. Put .pdf / .txt / .md files in the docs/ folder.")

    print(f"Created {len(texts)} chunks. Embedding...")
    vectors = embed(texts, task_type="RETRIEVAL_DOCUMENT")

    collection.upsert(ids=ids, documents=texts, embeddings=vectors, metadatas=metadatas)
    print(f"Stored {len(texts)} chunks in ChromaDB. Total in collection: {collection.count()}")