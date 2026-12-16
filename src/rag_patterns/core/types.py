"""The small set of data types every technique shares.

Keeping one interface (`RAGPipeline`) and one result type (`RAGResult`) is what makes the
techniques swappable: the CLI, the Streamlit app and the evaluation all work with any of them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class Document:
    """One file from `data/`: a Markdown page or the CSV price list."""

    id: str  # file name without extension, e.g. "crop-potatoes"
    title: str
    text: str  # body text (front matter removed; CSV rows rendered as readable lines)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    """A piece of a document that gets embedded and retrieved."""

    id: str  # e.g. "crop-potatoes#c03"
    doc_id: str
    title: str  # title of the parent document
    section: str  # nearest heading above the chunk
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScoredChunk:
    """A chunk together with the score and rank a retriever gave it."""

    chunk: Chunk
    score: float
    rank: int = 0  # 1-based
    source: str = ""  # which retriever produced this score, e.g. "vector", "bm25", "rrf"
    extra: dict[str, Any] = field(default_factory=dict)  # e.g. ranks from each retriever

    def as_row(self, preview_chars: int = 160) -> dict[str, Any]:
        """A flat dict that is easy to show in a table."""
        text = " ".join(self.chunk.text.split())
        row = {
            "rank": self.rank,
            "chunk": self.chunk.id,
            "document": self.chunk.doc_id,
            "score": round(float(self.score), 4),
            "preview": text[:preview_chars] + ("…" if len(text) > preview_chars else ""),
        }
        for key, value in self.extra.items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                row[key] = value
        return row


@dataclass
class TraceStep:
    """One intermediate step, shown to the learner in the app's trace panel.

    `kind` tells the UI how to draw `data`:
      - "ranking":    a list of row dicts (a ranked table)
      - "text":       a string (Markdown)
      - "comparison": {"left_title", "left", "right_title", "right"} where left/right are row lists or strings
      - "graph":      {"dot": "<graphviz source>", "triples": [row dicts]}
      - "json":       any JSON-serialisable value
    """

    name: str
    description: str
    kind: str = "text"
    data: Any = None


@dataclass
class TokenUsage:
    """Token counts and cost for one query (or for indexing)."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    llm_calls: int = 0
    disk_cache_hits: int = 0  # calls answered from the local on-disk cache (no API call made)
    cost_usd: float = 0.0  # estimated as if every call had been sent to the API
    llm_api_seconds: float = 0.0  # how long the API took when the call was really made
    llm_wall_seconds: float = 0.0  # how long we actually waited (near zero on a cache hit)

    def add(self, other: "TokenUsage") -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.cache_read_tokens + self.cache_write_tokens


@dataclass
class RAGResult:
    """Everything a technique returns for one question."""

    technique: str
    question: str
    answer: str | None
    chunks: list[ScoredChunk]  # the final context given to the LLM, best first
    trace: list[TraceStep]
    usage: TokenUsage
    latency_s: float
    error: str | None = None  # set when a step could not run (e.g. no API key)

    def retrieved_doc_ids(self) -> list[str]:
        """Document IDs of the final context, in rank order, without duplicates."""
        seen: list[str] = []
        for sc in self.chunks:
            if sc.chunk.doc_id not in seen:
                seen.append(sc.chunk.doc_id)
        return seen

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class RAGPipeline(Protocol):
    """The one interface every technique implements."""

    name: str

    def index(self, docs: list[Document]) -> None: ...

    def query(self, question: str) -> RAGResult: ...
