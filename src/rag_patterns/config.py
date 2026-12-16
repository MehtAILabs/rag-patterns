"""Project settings, read from environment variables (and an optional `.env` file).

Every setting has a sensible default, so the project works out of the box. The only thing
you must provide yourself is `ANTHROPIC_API_KEY` for the techniques that call an LLM.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]

# Keep library logs quiet so the CLI and app output stay readable.
os.environ.setdefault("LANCE_LOG", "error")
os.environ.setdefault("LANCEDB_LOG", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Values already set in the real environment win over values in .env (override=False).
load_dotenv(REPO_ROOT / ".env", override=False)


# The key is read from ANTHROPIC_API_KEY. Some sandboxed environments
# do not pass that variable on to the commands they run, so RAG_ANTHROPIC_API_KEY is accepted as a fallback.
API_KEY_VARIABLES = ("ANTHROPIC_API_KEY", "RAG_ANTHROPIC_API_KEY")


def get_api_key() -> str | None:
    """The Anthropic API key from the environment (or `.env`), or None. Never logged or stored."""
    for name in API_KEY_VARIABLES:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


@dataclass(frozen=True)
class Settings:
    llm_model: str
    judge_model: str
    llm_effort: str
    llm_base_url: str
    embedding_model: str
    reranker_model: str
    data_dir: Path
    cache_dir: Path
    top_k: int

    @property
    def has_api_key(self) -> bool:
        return get_api_key() is not None


def get_settings() -> Settings:
    cache_dir = Path(os.environ.get("RAG_CACHE_DIR", REPO_ROOT / ".cache"))
    return Settings(
        llm_model=os.environ.get("LLM_MODEL", "claude-haiku-5-5"),
        judge_model=os.environ.get("JUDGE_MODEL", "claude-sonnet-5-5"),
        llm_effort=os.environ.get("LLM_EFFORT", "low"),
        # Deliberately NOT read from ANTHROPIC_BASE_URL: some environments set that variable
        # for their own traffic. Use LLM_BASE_URL
        # if you need a proxy for this project.
        llm_base_url=os.environ.get("LLM_BASE_URL", "https://api.anthropic.com"),
        embedding_model=os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        reranker_model=os.environ.get("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        data_dir=Path(os.environ.get("RAG_DATA_DIR", REPO_ROOT / "data")),
        cache_dir=cache_dir,
        top_k=int(os.environ.get("TOP_K", "5")),
    )
