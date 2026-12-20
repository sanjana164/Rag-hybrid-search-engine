"""
app.py  -  Stage 1 of the RAG project

Question -> embed -> retrieve top chunks from ChromaDB -> grounded prompt -> Gemini -> answer + sources
Run with:
    python -m uvicorn app:app --reload
Then open http://127.0.0.1:8000/docs and try the /ask endpoint.
"""

import time

import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()

client = genai.Client()
EMBED_MODEL = "gemini-embedding-001"
LLM_MODELS = ["gemini-3.5-flash-lite", "gemini-3-flash-preview"]  # primary first, then fallback

TOP_K = 3            # how many chunks to retrieve per question
MAX_DISTANCE = 0.6   # if even the best chunk is farther than this, retrieval is too weak

collection = chromadb.PersistentClient(path="chroma_db").get_collection("company_docs")

app = FastAPI(title="Company Docs RAG")


class Question(BaseModel):
    question: str


@app.get("/", include_in_schema=False)
def home():
    return FileResponse("index.html")


# ---------- 1. Embed the question ----------
def embed_query(text):
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    return result.embeddings[0].values


# ---------- 2. Retrieve the closest chunks ----------
def retrieve(question, k=TOP_K):
    results = collection.query(query_embeddings=[embed_query(question)], n_results=k)
    chunks = []
    for chunk_id, text, meta, dist in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append(
            {"id": chunk_id, "source": meta["source"], "distance": round(dist, 3), "text": text}
        )
    return chunks  # sorted closest first


# ---------- 3. Build a grounded prompt ----------
def build_prompt(question, chunks):
    context = "\n\n".join(f"[{c['id']}]\n{c['text']}" for c in chunks)
    return f"""You are a company assistant. Answer the question using ONLY the context below.
If the answer is not in the context, reply exactly: "I don't know based on the provided documents."
Keep the answer short and clear. After each fact, cite the chunk id in square brackets, like [hr_policy.txt-3].

CONTEXT:
{context}

QUESTION: {question}"""


# ---------- 4. Call Gemini with retries and a fallback model ----------
def generate_with_retry(prompt):
    last_err = None
    for model in LLM_MODELS:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.2),
                )
                return response.text
            except Exception as err:
                last_err = err
                print(f"[retry] model={model} attempt={attempt + 1} failed: {err}")
                time.sleep(2 ** attempt)  # wait 1s, then 2s, then 4s
    raise last_err


# ---------- 5. The API endpoint ----------
@app.post("/ask")
def ask(body: Question):
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty.")

    try:
        chunks = retrieve(question)
    except Exception as err:
        raise HTTPException(status_code=503, detail=f"Retrieval failed: {err}")

    # Guard: if nothing relevant was found, don't let the model guess.
    if not chunks or chunks[0]["distance"] > MAX_DISTANCE:
        return {
            "answer": "I don't know based on the provided documents.",
            "sources": chunks,
        }

    try:
        answer = generate_with_retry(build_prompt(question, chunks))
    except Exception as err:
        raise HTTPException(status_code=503, detail=f"Gemini call failed: {err}")

    return {"answer": answer, "sources": chunks}