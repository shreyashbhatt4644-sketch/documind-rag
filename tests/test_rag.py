import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import TfidfIndex, chunk_text, load_sample_index, tokenize


def test_tokenize_removes_stopwords():
    assert tokenize("The cat and the dog") == ["cat", "dog"]


def test_chunking_overlaps_and_covers():
    text = ". ".join(f"Sentence number {i} about data" for i in range(60)) + "."
    chunks = chunk_text(text, size=300, overlap=50)
    assert len(chunks) > 3
    assert all(len(c) <= 320 for c in chunks)


def test_empty_document():
    assert chunk_text("   ") == []


def test_retrieval_ranks_relevant_chunk_first():
    idx = TfidfIndex()
    idx.add_document("a.txt", "Python is a programming language used for data analysis.")
    idx.add_document("b.txt", "Cricket is a bat and ball sport played in India.")
    idx.build()
    hits = idx.search("python data programming")
    assert hits and hits[0]["source"] == "a.txt"
    assert hits[0]["score"] > 0


def test_answer_has_citation_and_correct_fact():
    idx = load_sample_index(str(Path(__file__).resolve().parents[1] / "sample_data"))
    result = idx.answer("How many days of paid annual leave do employees get?")
    assert "18 days" in result["answer"]
    assert "[company_policy.txt:chunk-" in result["answer"]
    assert result["mode"] == "extractive-offline"


def test_unknown_question_is_honest():
    idx = load_sample_index(str(Path(__file__).resolve().parents[1] / "sample_data"))
    result = idx.answer("quantum chromodynamics lattice gauge")
    assert result["citations"] == []
