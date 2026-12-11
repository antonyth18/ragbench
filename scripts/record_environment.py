#!/usr/bin/env python3
"""Record the machine the study ran on: OS, CPU, RAM, Python and package versions.

    python scripts/record_environment.py            # writes study/environment.md
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ["ragbench", "numpy", "pandas", "pydantic", "PyYAML", "rank-bm25", "sentence-transformers",
            "transformers", "torch", "tokenizers", "huggingface-hub", "streamlit", "altair", "matplotlib"]


def _sysctl(key: str) -> str | None:
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def cpu() -> str:
    if sys.platform == "darwin":
        return _sysctl("machdep.cpu.brand_string") or platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def ram_gib() -> str:
    if sys.platform == "darwin":
        b = _sysctl("hw.memsize")
        return f"{int(b) / 1024**3:.0f} GiB" if b else "unknown"
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                return f"{int(line.split()[1]) / 1024**2:.0f} GiB"
    except OSError:
        pass
    return "unknown"


def version(pkg: str) -> str:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "not installed"


def devices() -> str:
    try:
        import torch
    except ImportError:
        return "torch not installed"
    found = ["cpu"]
    if torch.cuda.is_available():
        found.append("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        found.append("mps")
    return ", ".join(found) + " (the study configs use cpu)"


def main() -> None:
    out = ROOT / "study" / "environment.md"
    lines = [
        "# Study environment",
        "",
        f"Recorded {datetime.now(timezone.utc).isoformat(timespec='seconds')} by scripts/record_environment.py.",
        "",
        "| | |",
        "|---|---|",
        f"| OS | {platform.platform()} |",
        f"| CPU | {cpu()} ({os.cpu_count()} logical cores) |",
        f"| RAM | {ram_gib()} |",
        f"| Python | {platform.python_version()} ({platform.python_implementation()}) |",
        f"| torch devices | {devices()} |",
        "",
        "## Packages",
        "",
        "| Package | Version |",
        "|---|---|",
        *[f"| {p} | {version(p)} |" for p in PACKAGES],
        "",
        "Latency figures in the study were measured on this machine, one question at a time, "
        "on the CPU, after one warm-up query.",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
