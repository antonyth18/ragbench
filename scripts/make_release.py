#!/usr/bin/env python3
"""Build the release: the wheel and dist/ragbench-VERSION.zip.

    python scripts/make_release.py

The zip has one top folder, ragbench-VERSION/, with:
    src/ tests/ configs/ scripts/ study/ (including study/runs/)
    corpora/indian_acts/ without raw/ (the source PDFs)
    README.md CHANGELOG.md DESIGN.md pyproject.toml, LICENSE if there is one
    ragbench-VERSION-py3-none-any.whl

Left out everywhere: version control, virtual environments, caches, run and build
output, editor and OS files, and anything that looks like a secret (.env files,
keys, credentials). The script stops if a file it would include looks like a secret.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import zipfile
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INCLUDE_DIRS = ["src", "tests", "configs", "scripts", "study", "corpora/indian_acts"]
INCLUDE_FILES = ["README.md", "CHANGELOG.md", "DESIGN.md", "pyproject.toml", "LICENSE", "LICENSE.md", "LICENSE.txt"]

# Path parts that are never shipped, wherever they appear.
EXCLUDED_PARTS = {
    ".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "runs", "cache", "build", "dist", ".claude", ".idea", ".vscode",
}
EXCLUDED_NAMES = ["*.pyc", "*.pyo", ".DS_Store", "*.egg-info", "*.swp", "*~"]
# Relative paths (from the repo root) left out on purpose.
EXCLUDED_PATHS = ["corpora/indian_acts/raw"]
# Files that look like secrets: refuse to build rather than ship one.
SECRET_NAMES = [".env", ".env.*", "*.env", "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_ed25519*",
                ".netrc", ".pypirc", "credentials*", "*secret*", "*.token"]


def version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, flags=re.M)
    if not match:
        raise SystemExit("No version in pyproject.toml")
    return match.group(1)


def excluded(rel: Path) -> bool:
    parts = rel.parts
    for i, part in enumerate(parts):
        if part == "runs" and i == 1 and parts[0] == "study":
            continue  # study/runs/ is shipped; any other runs/ folder is not
        if part in EXCLUDED_PARTS or any(fnmatch(part, pattern) for pattern in EXCLUDED_NAMES):
            return True
    rel_posix = rel.as_posix()
    return any(rel_posix == p or rel_posix.startswith(p + "/") for p in EXCLUDED_PATHS)


def looks_secret(rel: Path) -> bool:
    return any(fnmatch(rel.name.lower(), pattern) for pattern in SECRET_NAMES)


def collect() -> list[Path]:
    files: list[Path] = []
    for d in INCLUDE_DIRS:
        base = ROOT / d
        if not base.is_dir():
            raise SystemExit(f"Missing folder: {d}")
        for path in sorted(base.rglob("*")):
            rel = path.relative_to(ROOT)
            if path.is_file() and not excluded(rel):
                files.append(rel)
    for name in INCLUDE_FILES:
        if (ROOT / name).is_file():
            files.append(Path(name))
    secrets = [f for f in files if looks_secret(f)]
    if secrets:
        raise SystemExit("Refusing to build: these files look like secrets:\n  " + "\n  ".join(map(str, secrets)))
    return files


def build_wheel(ver: str) -> Path:
    out = ROOT / "dist"
    for old in out.glob("ragbench-*"):
        old.unlink()
    shutil.rmtree(ROOT / "build", ignore_errors=True)
    subprocess.run([sys.executable, "-m", "build", "--outdir", str(out)], cwd=ROOT, check=True)
    wheel = out / f"ragbench-{ver}-py3-none-any.whl"
    if not wheel.is_file():
        raise SystemExit(f"Wheel not found after the build: {wheel}")
    return wheel


def main() -> int:
    ver = version()
    files = collect()  # check for secrets before building anything
    wheel = build_wheel(ver)
    top = f"ragbench-{ver}"
    zip_path = ROOT / "dist" / f"{top}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in files:
            zf.write(ROOT / rel, f"{top}/{rel.as_posix()}")
        zf.write(wheel, f"{top}/{wheel.name}")
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
    print(f"\n{zip_path.relative_to(ROOT)}: {zip_path.stat().st_size / 1024 / 1024:.2f} MiB, {len(names)} files")
    for name in names:
        print(f"  {name}")
    print(f"\n{wheel.relative_to(ROOT)}: {wheel.stat().st_size / 1024:.0f} KiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
