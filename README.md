# RAG Document Q&A

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
![Tests](https://img.shields.io/badge/tests-6%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

A retrieval-augmented generation (RAG) pipeline that answers questions from
your own documents **with citations**, running fully offline — no API key
needed. Built by [Shreyash Bhatt](https://github.com/shreyashbhatt4644-sketch),
whose IEEE publication is on RAG-enhanced semantic code retrieval.

## Problem

LLM chatbots answer from memory and can hallucinate. For company policies,
FAQs and manuals, answers must come from the documents — and the reader
should be able to verify exactly which passage produced the answer.

## How it works

```
documents (.txt/.md)
  -> chunking (500 chars, 80-char overlap, sentence-aware cuts)
  -> TF-IDF vectors (sparse dicts, log-TF, smoothed IDF, L2-normalised)
  -> cosine-similarity top-K retrieval
  -> extractive answer: best sentence per chunk + [source:chunk] citation
```

The default answer mode is **extractive and labelled as such**: sentences are
lifted from retrieved chunks, so the system cannot invent facts. An LLM can
be layered on top of the same retrieval step later; retrieval quality is the
part that decides whether RAG works at all.

## Features

- Chunking with overlap so answers spanning chunk boundaries are not lost
- TF-IDF + cosine retrieval implemented from scratch (no ML libraries)
- Every answer sentence carries a `[file:chunk-N]` citation with its score
- Honest "no relevant passage found" instead of a made-up answer
- CLI mode and a small web UI (`/api/ask?q=...` JSON endpoint)

## Run it

```bash
python3 app.py ask "How many days of paid annual leave do employees get?"
# Leave policy: full-time employees receive 18 days of paid annual leave
# and 10 days of sick leave per year. [company_policy.txt:chunk-0] ...
#   - company_policy.txt chunk-0 score=0.4009

python3 app.py            # web UI at http://localhost:8001
```

Drop your own `.txt`/`.md` files into `sample_data/` to index them.
The bundled documents are fictional sample data, labelled as such.

## Tests

```bash
pip install pytest && python3 -m pytest tests -q   # 6 tests
```

Tests cover tokenisation, chunk overlap/coverage, retrieval ranking,
citation correctness (the "18 days" fact), and honest no-answer behaviour.

## Tech stack

Python 3 standard library only · TF-IDF · cosine similarity · `http.server`

## Limitations

- TF-IDF matches keywords, not meaning — synonyms can miss. Dense embeddings
  (e.g. sentence-transformers) are the natural upgrade and slot into the
  same index interface.
- Extractive answers quote documents; they do not summarise across chunks.
- In-memory index; fine for thousands of chunks, not millions.

## Author

Shreyash Bhatt — BTech IT 2026 · Python, SQL, React, LLM/RAG ·
[Portfolio](https://delightful-pasca-c817c2.netlify.app) ·
[LinkedIn](https://www.linkedin.com/in/shreyash-bhatt-60360b368)
