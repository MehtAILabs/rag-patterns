"""The synthetic GreenFields Co-op corpus and the eval questions are well-formed."""

from __future__ import annotations

import re
from collections import Counter

from rag_patterns.config import get_settings

QUESTION_TYPES = {"lookup", "keyword", "multi-hop", "vague", "summary", "unanswerable"}


def test_corpus_size_and_formats(docs):
    assert 40 <= len(docs) <= 60
    files = sorted(p.name for p in get_settings().data_dir.iterdir() if not p.name.startswith((".", "_")))
    assert sum(f.endswith(".csv") for f in files) == 1, "exactly one CSV document"
    assert sum(f.endswith(".md") for f in files) == len(docs) - 1


def test_one_long_document(docs):
    longest = max(docs, key=lambda d: len(d.text.split()))
    assert len(longest.text.split()) >= 5000, longest.id


def test_document_ids_match_filenames_and_are_unique(docs):
    ids = [d.id for d in docs]
    assert len(ids) == len(set(ids))
    names = {p.stem for p in get_settings().data_dir.iterdir() if p.suffix in (".md", ".csv")}
    assert set(ids) == names
    for d in docs:
        assert d.title, f"{d.id} has no title"
        assert len(d.text.split()) > 80, f"{d.id} is suspiciously short"


def test_price_list_rows_are_rendered_as_lines(docs):
    pricing = next(d for d in docs if d.id == "pricing-2026")
    lines = [l for l in pricing.text.splitlines() if l.startswith("- ")]
    assert len(lines) >= 30
    assert any("SV-DRN-01" in l and "member price $6.50" in l for l in lines)


def test_documents_cross_reference_each_other(docs):
    """Multi-hop questions need links between documents: codes and names used in several docs."""
    text = {d.id: d.text for d in docs}
    for term in ["PD-101", "CP-3", "Ridgeback Russet", "Priya Nair", "Zone D"]:
        users = [i for i, t in text.items() if term in t]
        assert len(users) >= 3, f"{term} appears in only {users}"


def test_questions_file(questions, docs):
    assert len(questions) == 30
    ids = [q["id"] for q in questions]
    assert len(set(ids)) == 30
    types = Counter(q["type"] for q in questions)
    assert set(types) == QUESTION_TYPES, types
    assert types["unanswerable"] == 3
    doc_ids = {d.id for d in docs}
    for q in questions:
        assert q["question"].strip() and q["reference_answer"].strip()
        if q["type"] == "unanswerable":
            assert q["answerable"] is False and q["source_doc_ids"] == []
        else:
            assert q["answerable"] is True and q["source_doc_ids"], q["id"]
            assert set(q["source_doc_ids"]) <= doc_ids, q["id"]
        if q["type"] == "multi-hop":
            assert len(q["source_doc_ids"]) >= 2, q["id"]


def test_unanswerable_topics_are_really_absent(docs, questions):
    """The three unanswerable questions must not be answerable from the corpus."""
    corpus = "\n".join(d.text for d in docs).lower()
    for word in ["insurance", "quinoa", "visa", "overseas"]:
        assert word not in corpus, word
    assert not re.search(r"seasonal (farm )?workers?", corpus)


def test_planted_facts_are_where_the_questions_expect(docs, questions):
    """Spot-check that key facts sit in the documents the questions cite (and only there)."""
    text = {d.id: d.text for d in docs}

    def where(term: str) -> set[str]:
        return {i for i, t in text.items() if term in t}

    assert where("E-47") == {"equipment-aquamist-sp200-sprayer"}
    assert where("F-12") == {"equipment-harrowfield-ht450-tractor"}
    assert where("ALARM 3") == {"equipment-rainline-cp3-pivot"}
    assert where("3 out of 9") == {"crop-potatoes"}
    assert "1987" in text["handbook-grower-2026"]
    by_id = {q["id"]: q for q in questions}
    assert "handbook-grower-2026" in by_id["q07"]["source_doc_ids"]
