"""Pipeline configuration: the schema of a config YAML file.

A config fully describes one experiment. Two runs with the same config on the
same corpus data must produce identical metrics (latency excepted).

Only BM25 and fixed-size chunking exist today. New chunkers and retrievers are
added as new members of the `type` Literal, with their own settings.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


class ConfigError(Exception):
    """Raised when a config file is missing or invalid. The message is shown to the user."""


class _Strict(BaseModel):
    # Reject unknown keys so a typo like "overlab" is an error, not silently ignored.
    model_config = ConfigDict(extra="forbid", frozen=True)


class ChunkerConfig(_Strict):
    type: Literal["fixed"] = "fixed"
    size: int = Field(512, gt=0, description="Chunk length in characters.")
    overlap: int = Field(64, ge=0, description="Characters shared by neighbouring chunks.")

    @model_validator(mode="after")
    def _overlap_below_size(self) -> "ChunkerConfig":
        if self.overlap >= self.size:
            raise ValueError(f"overlap ({self.overlap}) must be smaller than size ({self.size})")
        return self


class RetrieverConfig(_Strict):
    type: Literal["bm25"] = "bm25"
    k1: float = Field(1.5, ge=0, description="BM25 term-frequency saturation.")
    b: float = Field(0.75, ge=0, le=1, description="BM25 length normalisation.")


class RelevanceConfig(_Strict):
    min_overlap: float = Field(
        0.5,
        gt=0,
        le=1,
        description=(
            "A chunk counts as relevant to a gold span when their shared characters cover at "
            "least this fraction of the gold span OR of the chunk."
        ),
    )


class RunConfig(_Strict):
    name: str = Field(..., min_length=1, description="Short human-readable label for the run.")
    corpus: str = Field(..., description="Path to the corpus folder, relative to the working directory.")
    chunker: ChunkerConfig = ChunkerConfig()
    retriever: RetrieverConfig = RetrieverConfig()
    relevance: RelevanceConfig = RelevanceConfig()
    k_values: list[int] = Field(default_factory=lambda: [1, 3, 5, 10])
    seed: int = 0

    @field_validator("k_values")
    @classmethod
    def _k_values_valid(cls, v: list[int]) -> list[int]:
        if not v or any(k <= 0 for k in v):
            raise ValueError("k_values must be a non-empty list of positive integers")
        return sorted(set(v))

    @property
    def max_k(self) -> int:
        return max(self.k_values)

    def canonical_json(self) -> str:
        """Stable JSON form: same settings always give the same string."""
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))

    def config_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()[:12]


def load_config(path: str | Path) -> RunConfig:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a mapping of settings at the top level")
    return parse_config(raw, source=str(path))


def parse_config(raw: dict, source: str = "config") -> RunConfig:
    try:
        return RunConfig.model_validate(raw)
    except ValidationError as exc:
        lines = [f"{source} has invalid settings:"]
        for err in exc.errors():
            where = ".".join(str(p) for p in err["loc"]) or "(top level)"
            lines.append(f"  - {where}: {err['msg']}")
        raise ConfigError("\n".join(lines)) from exc
