# RAG-based AI Question Answering System

UOL – Artificial Intelligence – Assignment 03. A Flask web app that answers questions from my own
documents using Retrieval-Augmented Generation.

**Stack:** Python/Flask · HTML/CSS/JS · Astra DB Serverless (vector) · `all-MiniLM-L6-v2` (384-d) · Groq `openai/gpt-oss-120b`

## How it works
**Ingestion (`ingest.py`)**: text files → chunks (150 words, 20 overlap) → embeddings → Astra DB (`text`, `source`, `$vector`).

**Question answering**: HTML page → `POST /ask` → question embedding → Astra DB cosine similarity search
(top 3 chunks) → prompt (context + question, "use only the context") → Groq LLM → answer + sources shown on page.

## Setup
1. Python 3.10+. Create a virtual environment (optional) and install:
   `pip install -r requirements.txt`
2. **Astra DB**: create a *Serverless (vector)* database named `rag_assignment`; copy its API Endpoint and
   generate an application token (read/write permission).
3. **Collection**: in Data Explorer create collection `course_docs`, vector enabled, *bring your own embeddings*,
   dimensions **384**, metric **cosine**.
4. **Groq**: create an API key at console.groq.com/keys.
5. Copy `.env.example` to `.env` and fill in the three values. Never commit `.env`.
6. Ingest documents (safe to re-run; old chunks of each file are replaced, so no duplicates):
   `python ingest.py`
7. Start the app: `python app.py` then open http://127.0.0.1:5000

## Project structure
```
app.py            Flask routes (GET /, POST /ask)
ingest.py         Chunk, embed and store documents
rag.py            Retrieval + answer generation
data/             3 sample text files
templates/index.html  Frontend
requirements.txt
.env.example
```

## Design notes
- Same embedding model is used for documents and questions (required for meaningful similarity).
- Chunks with cosine similarity below 0.20 are dropped; if none remain, the app answers that the information
  is missing without calling the LLM. The prompt also tells the model not to guess.
- The frontend inserts the answer with `textContent`, so model output can't inject HTML.
- Empty questions return HTTP 400; Astra/Groq failures return a friendly JSON error.

## Test questions
1. What is the minimum attendance required to sit in the final exam? → 75 percent
2. What is the fine for returning a library book late? → 20 rupees per day
3. When is A star search optimal? → when the heuristic is admissible
4. Unrelated: "Who won the 2018 FIFA World Cup?" → should say the information is not in the documents.
