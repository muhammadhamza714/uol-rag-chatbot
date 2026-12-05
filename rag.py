"""Retrieval + answer generation."""
import os
from pathlib import Path

from dotenv import load_dotenv
from astrapy import DataAPIClient
from fastembed import TextEmbedding
from groq import Groq

load_dotenv()

COLLECTION_NAME = "course_docs"
TOP_K = 3
MIN_SIMILARITY = 0.20
LLM_MODEL = "openai/gpt-oss-120b"
CACHE_DIR = str(Path(__file__).parent / ".model_cache")

_model = None
_collection = None
_groq = None


def _init():
    """Create the heavy clients once, on first use."""
    global _model, _collection, _groq
    if _model is None:
        _model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", cache_dir=CACHE_DIR)
    if _collection is None:
        client = DataAPIClient(os.environ["ASTRA_DB_APPLICATION_TOKEN"])
        db = client.get_database_by_api_endpoint(
            os.environ["ASTRA_DB_API_ENDPOINT"], keyspace=os.getenv("ASTRA_DB_KEYSPACE"))
        _collection = db.get_collection(COLLECTION_NAME)
    if _groq is None:
        _groq = Groq(api_key=os.environ["GROQ_API_KEY"])


def retrieve(question):
    """Embed the question and return the 3 closest chunks from Astra DB."""
    _init()
    question_vector = list(_model.embed([question]))[0].tolist()
    results = _collection.find(
        {},
        sort={"$vector": question_vector},
        limit=TOP_K,
        projection={"text": True, "source": True},
        include_similarity=True,
    )
    return [d for d in results if d.get("$similarity", 0) >= MIN_SIMILARITY]


def build_prompt(question, chunks):
    context = "\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in chunks
    )
    return (
        "Answer the question using ONLY the context below. "
        "If the context does not contain the answer, reply exactly: "
        "\"I don't have that information in the provided documents.\" "
        "Do not use outside knowledge and do not guess.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    )


def answer_question(question):
    """Full RAG flow. Returns {"answer": str, "sources": [filenames]}."""
    chunks = retrieve(question)
    if not chunks:
        return {
            "answer": "I don't have that information in the provided documents.",
            "sources": [],
        }
    _init()
    completion = _groq.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant that answers strictly from the supplied context."},
            {"role": "user", "content": build_prompt(question, chunks)},
        ],
        temperature=0.2,
    )
    answer = (completion.choices[0].message.content or "").strip()
    sources = sorted({c["source"] for c in chunks})
    return {"answer": answer, "sources": sources}
