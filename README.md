# Policy Desk – RAG over Company Documents

An AI-powered Retrieval-Augmented Generation (RAG) application that answers questions from company documents using Google Gemini, ChromaDB, and semantic search. It generates context-based answers with source citations.

## Features

- Supports PDF, TXT, and Markdown documents.
- Splits documents into overlapping text chunks.
- Generates embeddings using Google Gemini.
- Stores embeddings in ChromaDB.
- Retrieves relevant passages using semantic search.
- Generates grounded answers with source citations.
- Includes a relevance check to avoid unsupported answers.
- Provides a simple web interface using FastAPI.

## Tech Stack

- **Language:** Python
- **Backend:** FastAPI
- **LLM & Embeddings:** Google Gemini
- **Vector Database:** ChromaDB
- **PDF Processing:** pypdf
- **Frontend:** HTML, CSS, JavaScript

## Architecture

```text
Documents (PDF/TXT/MD)
        ↓
Document Loading
        ↓
Text Chunking
        ↓
Gemini Embeddings
        ↓
ChromaDB

User Question
        ↓
Query Embedding
        ↓
Semantic Search
        ↓
Top 3 Relevant Chunks
        ↓
Grounded Prompt
        ↓
Gemini LLM
        ↓
Answer with Citations
```

## Installation

```bash
git clone https://github.com/sanjana164/rag-policy-desk.git
cd rag-policy-desk

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
```

Create a `.env` file:

```env
GOOGLE_API_KEY=your_google_api_key
```

## Run the Project

First, ingest the documents:

```bash
python ingest.py
```

Start the FastAPI server:

```bash
python -m uvicorn app:app --reload
```

Open: http://127.0.0.1:8000/

API documentation: http://127.0.0.1:8000/docs

## Future Improvements

- Hybrid Search (BM25 + Vector Search)
- Cross-Encoder Reranking
- Improved document chunking
- Retrieval evaluation
- Docker deployment

## Author

**Sanjana Chavan**

GitHub: https://github.com/sanjana164
