#!/usr/bin/env python3
"""Copy the sample corpus and configs into the package (src/ragbench/data/).

The repository copies are the source of truth:
    corpora/indian_acts/{corpus.yaml, questions.jsonl, docs/*.txt} -> src/ragbench/data/indian_acts/
    configs/*.yaml (except smoke_test.yaml)                        -> src/ragbench/data/configs/
tests/test_workspace.py fails until this script has been run after a change.
"""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src" / "ragbench" / "data"
NOT_BUNDLED = {"smoke_test.yaml"}  # points at tests/fixtures, which a workspace does not have


def expected() -> dict[Path, Path]:
    """package path -> repository path."""
    src = ROOT / "corpora" / "indian_acts"
    out = {DATA / "indian_acts" / n: src / n for n in ("corpus.yaml", "questions.jsonl")}
    out.update({DATA / "indian_acts" / "docs" / f.name: f for f in sorted((src / "docs").glob("*.txt"))})
    out.update({DATA / "configs" / f.name: f for f in sorted((ROOT / "configs").glob("*.yaml")) if f.name not in NOT_BUNDLED})
    return out


def main() -> None:
    want = expected()
    for old in [p for p in DATA.rglob("*") if p.is_file() and p not in want]:
        old.unlink()
        print(f"removed  {old.relative_to(ROOT)}")
    for dst, src in want.items():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or dst.read_bytes() != src.read_bytes():
            shutil.copyfile(src, dst)
            print(f"updated  {dst.relative_to(ROOT)}")
    print(f"{len(want)} bundled files in sync.")


if __name__ == "__main__":
    main()
