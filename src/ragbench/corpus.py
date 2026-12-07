"""Loading a corpus folder: documents, gold questions and metadata.

Folder layout (see DESIGN.md):

    <corpus>/
      corpus.yaml       name, description, source
      docs/*.txt        one UTF-8 text file per document; the file stem is the doc_id
      questions.jsonl   one question per line

Gold passages are stored as character spans in a document, so they stay valid
whatever chunker is used. In questions.jsonl a gold passage can be given either
as a quote copied from the document (resolved to a span on load) or as explicit
start/end offsets.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml


class CorpusError(Exception):
    """Raised when a corpus folder is missing pieces or has invalid content."""


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str


@dataclass(frozen=True)
class GoldSpan:
    doc_id: str
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class Question:
    qid: str
    text: str
    gold: tuple[GoldSpan, ...]
    qtype: str = "untagged"


@dataclass
class Corpus:
    name: str
    path: Path
    description: str
    source: str
    documents: dict[str, Document]
    questions: list[Question]
    data_hash: str = field(default="")


def load_corpus(path: str | Path) -> Corpus:
    """Load and validate a corpus folder. All problems found are reported together."""
    root = Path(path)
    if not root.is_dir():
        raise CorpusError(f"Corpus folder not found: {root}")

    meta = _load_meta(root)
    documents = _load_documents(root)
    questions = _load_questions(root, documents)
    return Corpus(
        name=meta.get("name", root.name),
        path=root,
        description=meta.get("description", ""),
        source=meta.get("source", ""),
        documents=documents,
        questions=questions,
        data_hash=_hash_folder(root),
    )


def _load_meta(root: Path) -> dict:
    meta_path = root / "corpus.yaml"
    if not meta_path.is_file():
        return {}
    meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
    if not isinstance(meta, dict):
        raise CorpusError(f"{meta_path} must contain a mapping (name, description, source)")
    return meta


def _load_documents(root: Path) -> dict[str, Document]:
    docs_dir = root / "docs"
    files = sorted(docs_dir.glob("*.txt")) if docs_dir.is_dir() else []
    if not files:
        raise CorpusError(f"No documents found: expected one or more .txt files in {docs_dir}")
    documents: dict[str, Document] = {}
    for f in files:
        try:
            text = f.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise CorpusError(f"{f} is not valid UTF-8 text: {exc}") from exc
        if not text.strip():
            raise CorpusError(f"{f} is empty")
        documents[f.stem] = Document(doc_id=f.stem, text=text)
    return documents


def _load_questions(root: Path, documents: dict[str, Document]) -> list[Question]:
    q_path = root / "questions.jsonl"
    if not q_path.is_file():
        raise CorpusError(f"Question file not found: {q_path}")

    questions: list[Question] = []
    errors: list[str] = []
    seen_ids: set[str] = set()

    for lineno, line in enumerate(q_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{q_path.name} line {lineno}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{where}: not valid JSON ({exc.msg})")
            continue
        try:
            q = _parse_question(row, documents)
        except ValueError as exc:
            errors.append(f"{where}: {exc}")
            continue
        if q.qid in seen_ids:
            errors.append(f"{where}: duplicate question id '{q.qid}'")
            continue
        seen_ids.add(q.qid)
        questions.append(q)

    if errors:
        raise CorpusError("Problems in the question file:\n  - " + "\n  - ".join(errors))
    if not questions:
        raise CorpusError(f"{q_path} contains no questions")
    return questions


def _parse_question(row: object, documents: dict[str, Document]) -> Question:
    if not isinstance(row, dict):
        raise ValueError("each line must be a JSON object")
    for key in ("id", "question", "gold"):
        if key not in row:
            raise ValueError(f"missing required field '{key}'")
    qid, text, gold_rows = str(row["id"]), str(row["question"]).strip(), row["gold"]
    if not text:
        raise ValueError(f"question '{qid}' has empty text")
    if not isinstance(gold_rows, list) or not gold_rows:
        raise ValueError(f"question '{qid}': 'gold' must be a non-empty list")
    gold = tuple(_parse_gold(g, documents, qid) for g in gold_rows)
    return Question(qid=qid, text=text, gold=gold, qtype=str(row.get("type", "untagged")))


def _parse_gold(g: object, documents: dict[str, Document], qid: str) -> GoldSpan:
    if not isinstance(g, dict) or "doc_id" not in g:
        raise ValueError(f"question '{qid}': each gold entry needs a 'doc_id'")
    doc_id = g["doc_id"]
    if doc_id not in documents:
        raise ValueError(f"question '{qid}': unknown doc_id '{doc_id}' (no docs/{doc_id}.txt)")
    text = documents[doc_id].text

    if "quote" in g:
        start, end = find_quote(text, str(g["quote"]), doc_id)
    elif "start" in g and "end" in g:
        start, end = int(g["start"]), int(g["end"])
        if not 0 <= start < end <= len(text):
            raise ValueError(
                f"question '{qid}': span {start}-{end} is outside '{doc_id}' (length {len(text)})"
            )
    else:
        raise ValueError(f"question '{qid}': gold entry needs either 'quote' or 'start' and 'end'")
    return GoldSpan(doc_id=doc_id, start=start, end=end)


def find_quote(text: str, quote: str, doc_id: str = "document") -> tuple[int, int]:
    """Locate a quote in a document and return its (start, end) character span.

    Whitespace differences (line breaks, repeated spaces) are ignored, because text
    converted from PDF often wraps lines differently from the copied quote. The quote
    must occur exactly once, otherwise the gold passage would be ambiguous.
    """
    words = quote.split()
    if not words:
        raise ValueError("quote is empty")
    pattern = re.compile(r"\s+".join(re.escape(w) for w in words))
    matches = list(pattern.finditer(text))
    preview = quote if len(quote) <= 60 else quote[:57] + "..."
    if not matches:
        raise ValueError(f"quote not found in '{doc_id}': \"{preview}\"")
    if len(matches) > 1:
        raise ValueError(
            f"quote occurs {len(matches)} times in '{doc_id}'; make it longer so it is unique: \"{preview}\""
        )
    return matches[0].start(), matches[0].end()


def _hash_folder(root: Path) -> str:
    """Fingerprint of everything that can change results: metadata, documents and questions."""
    h = hashlib.sha256()
    files = [root / "corpus.yaml", root / "questions.jsonl", *sorted((root / "docs").glob("*.txt"))]
    for f in files:
        if f.is_file():
            h.update(f.relative_to(root).as_posix().encode())
            h.update(b"\0")
            h.update(f.read_bytes())
            h.update(b"\0")
    return h.hexdigest()[:12]
