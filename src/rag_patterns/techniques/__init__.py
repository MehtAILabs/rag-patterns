"""One module per technique, all implementing the same `RAGPipeline` interface.

`TECHNIQUES` maps a short key (used by the CLI, the app and the eval) to the class.
"""

from __future__ import annotations

from rag_patterns.techniques.agentic import AgenticRAG
from rag_patterns.techniques.base import BasePipeline
from rag_patterns.techniques.contextual import ContextualRAG
from rag_patterns.techniques.corrective import CorrectiveRAG
from rag_patterns.techniques.graph_rag import GraphRAG
from rag_patterns.techniques.hybrid import HybridRAG
from rag_patterns.techniques.hyde import HydeRAG
from rag_patterns.techniques.multi_query import MultiQueryRAG
from rag_patterns.techniques.naive import NaiveRAG
from rag_patterns.techniques.parent_document import ParentDocumentRAG
from rag_patterns.techniques.rerank import RerankRAG
from rag_patterns.techniques.self_rag import SelfRAG

TECHNIQUES: dict[str, type[BasePipeline]] = {
    cls.key: cls
    for cls in [
        NaiveRAG,
        HybridRAG,
        RerankRAG,
        HydeRAG,
        MultiQueryRAG,
        ParentDocumentRAG,
        ContextualRAG,
        CorrectiveRAG,
        SelfRAG,
        GraphRAG,
        AgenticRAG,
    ]
}


def get_technique(key: str) -> type[BasePipeline]:
    try:
        return TECHNIQUES[key]
    except KeyError:
        raise KeyError(f"Unknown technique '{key}'. Choose from: {', '.join(TECHNIQUES)}") from None


__all__ = ["TECHNIQUES", "get_technique", "BasePipeline"]
