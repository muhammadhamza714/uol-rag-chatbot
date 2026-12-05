"""Flask routes."""
from flask import Flask, jsonify, render_template, request

import rag

app = Flask(__name__)


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/ask")
def ask():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Question must not be empty."}), 400
    if len(question) > 1000:
        return jsonify({"error": "Question is too long (max 1000 characters)."}), 400
    try:
        return jsonify(rag.answer_question(question))
    except KeyError as e:
        return jsonify({"error": f"Missing environment variable: {e}"}), 500
    except Exception as e:  # Astra / Groq / network errors
        app.logger.exception("RAG error")
        return jsonify({"error": "Could not generate an answer. Check your API keys and connection."}), 502


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
