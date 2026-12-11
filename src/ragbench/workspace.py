"""Workspaces: a folder with the bundled sample corpus and configs, ready to run.

    <workspace>/
      corpora/indian_acts/   corpus.yaml, docs/*.txt, questions.jsonl (bundled)
      configs/*.yaml         the bundled configs (corpus: corpora/indian_acts)
      runs/                  stored runs
      cache/                 cached BM25 indexes and embeddings

The bundled files live in src/ragbench/data/. They are copies of corpora/indian_acts
and configs/ in the repository, which stay the source of truth; a test fails if the
copies differ (scripts/sync_package_data.py updates them).
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

DEFAULT_WORKSPACE = Path("ragbench-workspace")
SAMPLE_CORPUS = "indian_acts"


class WorkspaceError(Exception):
    """Raised when a workspace cannot be created. The message is shown to the user."""


def bundled_files() -> dict[str, bytes]:
    """Workspace-relative path -> content of every bundled file."""
    data = resources.files("ragbench").joinpath("data")
    out: dict[str, bytes] = {}

    def walk(node, rel: str) -> None:
        for child in sorted(node.iterdir(), key=lambda c: c.name):
            path = f"{rel}/{child.name}" if rel else child.name
            if child.is_dir():
                walk(child, path)
            elif not child.name.startswith("."):
                out[path] = child.read_bytes()

    corpus = data.joinpath(SAMPLE_CORPUS)
    walk(corpus, f"corpora/{SAMPLE_CORPUS}")
    walk(data.joinpath("configs"), "configs")
    if not any(p.startswith("corpora/") for p in out) or not any(p.startswith("configs/") for p in out):
        raise WorkspaceError("the bundled sample corpus or configs are missing from this ragbench installation")
    return out


@dataclass
class InitResult:
    folder: Path
    created: list[str] = field(default_factory=list)
    overwritten: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)


def init_workspace(folder: Path | str = DEFAULT_WORKSPACE, force: bool = False) -> InitResult:
    """Create (or complete) a workspace. Existing files that differ are only replaced with force."""
    folder = Path(folder)
    if folder.exists() and not folder.is_dir():
        raise WorkspaceError(f"{folder} exists and is not a folder")
    files = bundled_files()
    result = InitResult(folder=folder)
    conflicts = []
    for rel, content in files.items():
        target = folder / rel
        if target.exists():
            if target.is_file() and target.read_bytes() == content:
                result.unchanged.append(rel)
            else:
                conflicts.append(rel)
    if conflicts and not force:
        listed = "\n".join(f"  {folder / c}" for c in conflicts[:10])
        more = f"\n  ... and {len(conflicts) - 10} more" if len(conflicts) > 10 else ""
        raise WorkspaceError(
            f"{len(conflicts)} files in {folder} already exist with different content and were not "
            f"changed:\n{listed}{more}\nUse --force to replace them with the bundled versions, or choose "
            "another folder."
        )
    for rel, content in files.items():
        if rel in result.unchanged:
            continue
        target = folder / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        (result.overwritten if target.exists() else result.created).append(rel)
        target.write_bytes(content)
    for sub in ("runs", "cache"):
        if not (folder / sub).is_dir():
            (folder / sub).mkdir(parents=True)
            result.created.append(sub + "/")
    return result


def is_workspace(folder: Path | str) -> bool:
    folder = Path(folder)
    return (folder / "corpora" / SAMPLE_CORPUS / "questions.jsonl").is_file() and (folder / "configs").is_dir()


@contextmanager
def working_directory(folder: Path) -> Iterator[None]:
    """Run relative paths (configs' corpus, runs/, cache/) against `folder`, then restore."""
    previous = Path.cwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(previous)
