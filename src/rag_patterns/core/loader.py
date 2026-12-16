"""Load the synthetic corpus from `data/` into `Document` objects.

Markdown files start with a small front-matter block:

    ---
    id: crop-potatoes
    title: Potato Growing Guide
    category: crop-guide
    ---

The CSV price list has no front matter. Each CSV row is rendered as one readable line
("SV-DRN-01: SkyScout D2 drone scouting ... member price $6.50 ...") so that every
chunker and retriever can treat it like ordinary text. A raw CSV line such as
"SV-DRN-01,Service,...,6.50,9.00" loses its column names once it is split into chunks.
"""

from __future__ import annotations

import csv
from pathlib import Path

from rag_patterns.core.types import Document


def parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    """Split a Markdown file into (metadata, body)."""
    if not raw.startswith("---"):
        return {}, raw
    lines = raw.splitlines()
    meta: dict[str, str] = {}
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            body = "\n".join(lines[i + 1 :]).lstrip("\n")
            return meta, body
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return {}, raw  # no closing '---': treat the whole file as body


def _money(value: str) -> str:
    value = (value or "").strip()
    if not value:
        return "not available"
    try:
        return f"${float(value):,.2f}"
    except ValueError:
        return value


def render_price_row(row: dict[str, str]) -> str:
    """Turn one CSV row into a self-contained sentence-like line."""
    line = (
        f"{row.get('item_code', '').strip()}: {row.get('item', '').strip()} "
        f"(category: {row.get('category', '').strip()}; unit: {row.get('unit', '').strip()}) "
        f"— member price {_money(row.get('member_price_usd', ''))}, "
        f"non-member price {_money(row.get('non_member_price_usd', ''))}"
    )
    notes = (row.get("notes") or "").strip()
    if notes:
        line += f"; notes: {notes}"
    return line + "."


def load_csv_document(path: Path) -> Document:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    title = "GreenFields Co-op Price List 2026" if path.stem == "pricing-2026" else path.stem.replace("-", " ").title()
    lines = [f"# {title}", "", "Prices in US dollars. One line per price-list item.", ""]
    lines += [f"- {render_price_row(r)}" for r in rows]
    return Document(
        id=path.stem,
        title=title,
        text="\n".join(lines),
        metadata={"category": "price-list", "format": "csv", "rows": len(rows), "path": str(path)},
    )


def load_markdown_document(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8")
    meta, body = parse_front_matter(raw)
    doc_id = meta.get("id", path.stem)
    title = meta.get("title") or path.stem.replace("-", " ").title()
    meta.update({"format": "markdown", "path": str(path)})
    return Document(id=doc_id, title=title, text=body.strip(), metadata=meta)


def load_corpus(data_dir: Path | str) -> list[Document]:
    """Load every .md and .csv file in `data_dir`, sorted by file name."""
    data_dir = Path(data_dir)
    docs: list[Document] = []
    for path in sorted(data_dir.iterdir()):
        if path.name.startswith(("_", ".")):
            continue
        if path.suffix == ".md":
            docs.append(load_markdown_document(path))
        elif path.suffix == ".csv":
            docs.append(load_csv_document(path))
    return docs
