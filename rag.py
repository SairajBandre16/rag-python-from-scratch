"""Ask questions about a folder of Markdown notes with a local LLM: RAG from scratch.

No framework and no vector database: Ollama for embeddings and answers, NumPy for search.
  python rag.py index docs/                   # chunk, embed and save rag_index.npz
  python rag.py ask "How do I ...?"           # retrieve, answer with citations
Python 3.10+, ollama 0.6+, numpy. Nothing leaves your machine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from ollama import Client, ResponseError

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:1.7b"
INDEX = Path("rag_index.npz")
MAX_WORDS = 150  # chunk size: well under nomic-embed-text's 2,048 token limit
MIN_SCORE = 0.60  # below this nothing is related: skip the LLM (a cheap guard, see post)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(`])")

SYSTEM = """Answer the question using only the numbered sources below.
Cite the sources you used like [1] or [2].
If the sources do not contain the answer, reply exactly: I don't know.
Keep the answer short: one to three sentences."""


# ---------- 1. Load and chunk ----------

def clean(text: str) -> str:
    """Markdown/MDX to plain text that is worth embedding."""
    text = re.sub(r"```.*?```", "", text, flags=re.S)  # code blocks
    text = re.sub(r"<[A-Z][^>]*?/>", "", text, flags=re.S)  # MDX components like <Figure />
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # [text](url) -> text
    text = re.sub(r"^\|[-| :]+\|$", "", text, flags=re.M)  # table separator rows
    text = text.replace("|", " ").replace("**", "").replace("`", "")
    return re.sub(r"[ \t]+", " ", text)


def load_docs(folder: Path) -> list[dict]:
    docs = []
    for path in sorted([*folder.rglob("*.md"), *folder.rglob("*.mdx")]):
        text = path.read_text(encoding="utf-8")
        title = path.stem.replace("-", " ")
        if text.startswith("---"):  # YAML front matter: take the title, drop the rest
            _, front, text = text.split("---", 2)
            if m := re.search(r'^title:\s*"?(.+?)"?\s*$', front, re.M):
                title = m.group(1)
        docs.append({"source": str(path.relative_to(folder)), "title": title, "text": clean(text)})
    return docs


def chunk(doc: dict, max_words: int = MAX_WORDS) -> list[dict]:
    """One chunk per H2/H3 section, long sections packed sentence by sentence."""
    chunks = []
    for section in re.split(r"^(?=#{2,3} )", doc["text"], flags=re.M):
        heading, _, body = section.partition("\n")
        if not heading.startswith("#"):  # the text before the first heading
            heading, body = "Introduction", section
        heading = heading.lstrip("# ").strip()
        current: list[str] = []
        for sentence in SENTENCE_END.split(" ".join(body.split())):
            if current and len(" ".join(current + [sentence]).split()) > max_words:
                chunks.append((heading, " ".join(current)))
                current = []
            current.append(sentence)
        if " ".join(current).strip():
            chunks.append((heading, " ".join(current)))
    return [{"source": doc["source"], "title": doc["title"], "heading": h,
             "text": f"{doc['title']} > {h}: {t}"} for h, t in chunks]


# ---------- 2. Embed and index ----------

def embed(client: Client, texts: list[str], kind: str) -> np.ndarray:
    """nomic-embed-text was trained with these task prefixes: use the same ones on both sides."""
    prefix = {"query": "search_query: ", "document": "search_document: "}[kind]
    vectors = []
    for i in range(0, len(texts), 32):  # batches keep each request small
        batch = [prefix + t for t in texts[i:i + 32]]
        vectors += client.embed(model=EMBED_MODEL, input=batch, truncate=False).embeddings
    return np.array(vectors, dtype=np.float32)  # Ollama returns unit-length vectors


def build_index(client: Client, folder: Path) -> None:
    chunks = [c for doc in load_docs(folder) for c in chunk(doc)]
    if not chunks:
        sys.exit(f"No .md or .mdx files with text in {folder}")
    old = load_index() if INDEX.exists() else None
    known = dict(zip(old["hashes"], old["vectors"], strict=True)) if old else {}
    hashes = [hashlib.sha256(c["text"].encode()).hexdigest() for c in chunks]
    todo = [i for i, h in enumerate(hashes) if h not in known]  # only new or edited chunks
    if todo:
        new = embed(client, [chunks[i]["text"] for i in todo], "document")
        known.update({hashes[i]: v for i, v in zip(todo, new, strict=True)})
    vectors = np.array([known[h] for h in hashes], dtype=np.float32)
    np.savez(INDEX, vectors=vectors, hashes=np.array(hashes),
             chunks=np.array(json.dumps(chunks)), model=np.array(EMBED_MODEL))
    print(f"{len(chunks)} chunks from {len({c['source'] for c in chunks})} files, "
          f"{len(todo)} embedded, {len(chunks) - len(todo)} reused -> {INDEX}")


def load_index() -> dict:
    data = np.load(INDEX)
    if str(data["model"]) != EMBED_MODEL:  # vectors from two models can't be compared
        sys.exit(f"{INDEX} was built with {data['model']}: run the index command again")
    return {"vectors": data["vectors"], "hashes": list(data["hashes"]),
            "chunks": json.loads(str(data["chunks"]))}


# ---------- 3. Retrieve ----------

def search(client: Client, index: dict, question: str, k: int = 8) -> list[tuple[float, dict]]:
    query = embed(client, [question], "query")[0]
    scores = index["vectors"] @ query  # cosine similarity: all vectors are unit length
    top = np.argsort(-scores)[:k]
    return [(float(scores[i]), index["chunks"][i]) for i in top]


# ---------- 4. Generate ----------

def answer(client: Client, question: str, hits: list[tuple[float, dict]]) -> str:
    if not hits or hits[0][0] < MIN_SCORE:
        return "I don't know. (No part of the documents is close enough to the question.)"
    sources = "\n\n".join(f"[{n}] {c['text']}" for n, (_, c) in enumerate(hits, 1))
    response = client.chat(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Sources:\n\n{sources}\n\nQuestion: {question}"},
        ],
        think=False,  # thinking made every answer about 10x slower on a CPU
        keep_alive="10m",
        options={"temperature": 0, "num_ctx": 4096, "num_predict": 300},
    )
    return response.message.content.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("index").add_argument("folder", type=Path)
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, default=8, help="chunks to send to the LLM (default 8)")
    ask.add_argument("--show", action="store_true", help="print the retrieved chunks too")
    parser.add_argument("--host", default=None, help="default: $OLLAMA_HOST or localhost:11434")
    args = parser.parse_args()

    client = Client(host=args.host, timeout=180)  # the client has no timeout by default
    try:
        if args.command == "index":
            build_index(client, args.folder)
            return 0
        if not INDEX.exists():
            sys.exit(f"No {INDEX} here yet: run  python rag.py index <folder>  first")
        hits = search(client, load_index(), args.question, args.k)
        reply = answer(client, args.question, hits)
        print(reply)
        if not re.search(r"\[\d+\]", reply) and "I don't know" not in reply:
            print("(no source cited: check the answer against the sources below)")
        print("\nSources:")
        for n, (score, c) in enumerate(hits, 1):
            print(f"  [{n}] {score:.2f}  {c['source']} > {c['heading']}")
            if args.show:
                print("      " + c["text"][:300])
    except ResponseError as exc:
        if exc.status_code == 404:
            sys.exit(f"Model missing: {exc.error}. Run: ollama pull {EMBED_MODEL} / {CHAT_MODEL}")
        if exc.status_code == 400 and "context" in exc.error:  # Ollama refuses, it doesn't cut
            sys.exit(f"{exc.error}\nUse a smaller -k or raise num_ctx")
        raise
    except ConnectionError:
        sys.exit("Ollama is not running. Start it with: ollama serve")
    return 0


if __name__ == "__main__":
    sys.exit(main())
