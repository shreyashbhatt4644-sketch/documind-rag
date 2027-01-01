"""RAG Document Q&A — retrieval-augmented answering without any API key.

Pipeline: load text/markdown docs -> chunk with overlap -> TF-IDF vectors
(sparse dicts) -> cosine-similarity top-K retrieval -> extractive answer
built only from retrieved chunks, each claim carrying a [source:chunk] citation.

An LLM can be plugged in later, but the default mode is fully offline and
labelled as extractive, so answers can never invent facts outside the docs.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

STOP = set("the a an and or of to in is are was were for on with as by at from this that it be".split())


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t) > 1]


def chunk_text(text, size=500, overlap=80):
    """Split text into overlapping character chunks on sentence-ish boundaries."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(". ", start, end)
            if cut > start + size // 2:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


class TfidfIndex:
    def __init__(self):
        self.chunks = []          # dicts: source, chunk_id, text
        self.vectors = []         # sparse tf-idf dicts, L2-normalised
        self.idf = {}

    def add_document(self, source, text):
        for i, chunk in enumerate(chunk_text(text)):
            self.chunks.append({"source": source, "chunk_id": i, "text": chunk})

    def build(self):
        n = len(self.chunks)
        df = Counter()
        tokenised = []
        for c in self.chunks:
            toks = tokenize(c["text"])
            tokenised.append(toks)
            df.update(set(toks))
        self.idf = {t: math.log((1 + n) / (1 + d)) + 1.0 for t, d in df.items()}
        self.vectors = [self._vectorise(toks) for toks in tokenised]
        return self

    def _vectorise(self, toks):
        if not toks:
            return {}
        tf = Counter(toks)
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 1.0) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query, top_k=3):
        qvec = self._vectorise(tokenize(query))
        scored = []
        for chunk, vec in zip(self.chunks, self.vectors):
            score = sum(qvec.get(t, 0.0) * w for t, w in vec.items())
            if score > 0:
                scored.append({**chunk, "score": round(score, 4)})
        return sorted(scored, key=lambda r: -r["score"])[:top_k]

    def answer(self, query, top_k=3):
        hits = self.search(query, top_k)
        if not hits:
            return {"answer": "No relevant passage found in the indexed documents.",
                    "mode": "extractive-offline", "citations": []}
        # Pick the most query-relevant sentence from each hit chunk.
        qtokens = set(tokenize(query))
        parts, citations = [], []
        for h in hits:
            sentences = re.split(r"(?<=[.!?])\s+", h["text"])
            best = max(sentences, key=lambda s: len(qtokens & set(tokenize(s))))
            cite = f"[{h['source']}:chunk-{h['chunk_id']}]"
            parts.append(f"{best.strip()} {cite}")
            citations.append({"source": h["source"], "chunk_id": h["chunk_id"],
                              "score": h["score"], "text": h["text"]})
        return {"answer": " ".join(parts), "mode": "extractive-offline", "citations": citations}


def load_sample_index(folder="sample_data"):
    index = TfidfIndex()
    for path in sorted(Path(folder).glob("*")):
        if path.suffix.lower() in {".txt", ".md"}:
            index.add_document(path.name, path.read_text(encoding="utf-8"))
    return index.build()


PAGE = """<!doctype html><html><head><meta charset=utf-8><title>RAG Document Q&amp;A</title>
<style>body{font-family:system-ui;max-width:760px;margin:40px auto;padding:0 16px}
input{width:75%;padding:10px}button{padding:10px 16px}.cite{background:#f4f4f5;padding:10px;margin:8px 0;border-radius:8px}</style>
</head><body><h1>RAG Document Q&amp;A</h1>
<p>Offline extractive RAG over the sample documents. Every answer cites its source chunk.</p>
<input id=q placeholder="Ask about the documents..."><button onclick=ask()>Ask</button>
<div id=out></div><script>
async function ask(){const r=await fetch('/api/ask?q='+encodeURIComponent(q.value));
const d=await r.json();out.innerHTML='<p>'+d.answer+'</p>'+d.citations.map(c=>
'<div class=cite><b>'+c.source+' chunk-'+c.chunk_id+'</b> score '+c.score+'<br>'+c.text+'</div>').join('');}
</script></body></html>"""


def serve(port=8001):
    index = load_sample_index()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/api/ask":
                q = parse_qs(parsed.query).get("q", [""])[0]
                body = json.dumps(index.answer(q)).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json")
            else:
                body = PAGE.encode()
                self.send_response(200); self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body))); self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    print(f"Serving {len(index.chunks)} chunks at http://localhost:{port}")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "ask":
        idx = load_sample_index()
        result = idx.answer(" ".join(sys.argv[2:]))
        print(result["answer"])
        for c in result["citations"]:
            print(f"  - {c['source']} chunk-{c['chunk_id']} score={c['score']}")
    else:
        serve()
