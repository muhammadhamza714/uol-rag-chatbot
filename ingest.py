"""Load text files from data/, chunk them, embed them and store them in Astra DB."""
import os
from pathlib import Path

from dotenv import load_dotenv
from astrapy import DataAPIClient
from fastembed import TextEmbedding

load_dotenv()

DATA_DIR = Path(__file__).parent / "data"
COLLECTION_NAME = "course_docs"
CHUNK_WORDS = 150
OVERLAP_WORDS = 20


def chunk_text(text, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    """Split text into chunks of `size` words; consecutive chunks share `overlap` words."""
    words = text.split()
    if not words:
        return []
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def get_collection():
    endpoint = os.getenv("ASTRA_DB_API_ENDPOINT")
    token = os.getenv("ASTRA_DB_APPLICATION_TOKEN")
    if not endpoint or not token:
        raise SystemExit("Missing ASTRA_DB_API_ENDPOINT or ASTRA_DB_APPLICATION_TOKEN in .env")
    client = DataAPIClient(token)
    db = client.get_database_by_api_endpoint(endpoint, keyspace=os.getenv("ASTRA_DB_KEYSPACE"))
    return db.get_collection(COLLECTION_NAME)


def main():
    files = sorted(DATA_DIR.glob("*.txt"))
    if not files:
        raise SystemExit(f"No .txt files found in {DATA_DIR}")

    collection = get_collection()
    model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", cache_dir=str(Path(__file__).parent / ".model_cache"))

    total = 0
    for path in files:
        text = path.read_text(encoding="utf-8")
        chunks = chunk_text(text)
        if not chunks:
            continue
        embeddings = list(model.embed(chunks))

        # Avoid duplicates on repeated runs: remove old chunks of this file first.
        collection.delete_many({"source": path.name})

        docs = [
            {"text": chunk, "source": path.name, "$vector": emb.tolist()}
            for chunk, emb in zip(chunks, embeddings)
        ]
        collection.insert_many(docs)
        total += len(docs)
        print(f"{path.name}: stored {len(docs)} chunks")

    print(f"Done. {total} chunks stored in '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    main()
