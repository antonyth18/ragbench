"""Pipeline configuration: the schema of a config YAML file.

A config fully describes one experiment. Two runs with the same config on the
same corpus data must produce identical metrics (latency excepted).

`chunker` and `retriever` are discriminated unions on their `type` key: each
type has its own settings model, and unknown keys are rejected. A new chunker or
retriever is added as a new settings model plus a member of the union.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


class ConfigError(Exception):
    """Raised when a config file is missing or invalid. The message is shown to the user."""


class _Strict(BaseModel):
    # Reject unknown keys so a typo like "overlab" is an error, not silently ignored.
    model_config = ConfigDict(extra="forbid", frozen=True)


# --- chunkers ------------------------------------------------------------------

class FixedChunkerConfig(_Strict):
    type: Literal["fixed"] = "fixed"
    size: int = Field(512, gt=0, description="Chunk length in characters.")
    overlap: int = Field(64, ge=0, description="Characters shared by neighbouring chunks.")

    @model_validator(mode="after")
    def _overlap_below_size(self) -> "FixedChunkerConfig":
        if self.overlap >= self.size:
            raise ValueError(f"overlap ({self.overlap}) must be smaller than size ({self.size})")
        return self


class SentenceChunkerConfig(_Strict):
    type: Literal["sentence"] = "sentence"
    max_size: int = Field(800, gt=0, description="Most characters in a chunk of whole sentences.")
    overlap_sentences: int = Field(0, ge=0, description="Sentences repeated at the start of the next chunk.")


class SectionChunkerConfig(_Strict):
    type: Literal["section"] = "section"
    max_size: int = Field(1500, gt=0, description="Sections longer than this are split at sentence boundaries.")
    include_heading: bool = Field(True, description="Prepend the section heading to the indexed text of later parts.")


ChunkerConfig = Annotated[
    Union[FixedChunkerConfig, SentenceChunkerConfig, SectionChunkerConfig],
    Field(discriminator="type"),
]
CHUNKER_TYPES = ("fixed", "sentence", "section")


# --- retrievers ----------------------------------------------------------------

class BM25Settings(_Strict):
    k1: float = Field(1.5, ge=0, description="BM25 term-frequency saturation.")
    b: float = Field(0.75, ge=0, le=1, description="BM25 length normalisation.")


class DenseSettings(_Strict):
    model: str = Field("sentence-transformers/all-MiniLM-L6-v2", min_length=1, description="Embedding model name.")
    query_prefix: str = Field("", description="Text put before every query (e.g. 'query: ').")
    doc_prefix: str = Field("", description="Text put before every chunk (e.g. 'passage: ').")
    batch_size: int = Field(32, gt=0)
    device: str = Field("cpu", min_length=1)


class BM25Config(BM25Settings):
    type: Literal["bm25"] = "bm25"


class DenseConfig(DenseSettings):
    type: Literal["dense"] = "dense"


class HybridConfig(_Strict):
    type: Literal["hybrid"] = "hybrid"
    bm25: BM25Settings = BM25Settings()
    dense: DenseSettings = DenseSettings()
    fusion: Literal["rrf", "weighted"] = "rrf"
    rrf_k: int = Field(60, gt=0, description="Reciprocal rank fusion constant.")
    dense_weight: float = Field(0.5, ge=0, le=1, description="Weight of the dense score in weighted fusion.")


RetrieverConfig = Annotated[
    Union[BM25Config, DenseConfig, HybridConfig],
    Field(discriminator="type"),
]
RETRIEVER_TYPES = ("bm25", "dense", "hybrid")


class RerankerConfig(_Strict):
    model: str = Field("cross-encoder/ms-marco-MiniLM-L-6-v2", min_length=1, description="Cross-encoder model name.")
    candidates: int = Field(50, gt=0, description="First-stage results passed to the reranker.")
    batch_size: int = Field(32, gt=0)
    device: str = Field("cpu", min_length=1)


def _one_of(types: tuple[str, ...]) -> str:
    return ", ".join(types[:-1]) + " or " + types[-1]


def _check_type(value: object, types: tuple[str, ...]) -> object:
    """Readable errors for a missing or unknown `type`, before pydantic's union matching."""
    if isinstance(value, dict):
        if "type" not in value:
            raise ValueError(f"missing 'type' (one of: {_one_of(types)})")
        if value["type"] not in types:
            raise ValueError(f"unknown type '{value['type']}' (one of: {_one_of(types)})")
    return value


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
    chunker: ChunkerConfig = FixedChunkerConfig()
    retriever: RetrieverConfig = BM25Config()
    reranker: Optional[RerankerConfig] = None
    relevance: RelevanceConfig = RelevanceConfig()
    k_values: list[int] = Field(default_factory=lambda: [1, 3, 5, 10])
    seed: int = 0

    @field_validator("chunker", mode="before")
    @classmethod
    def _chunker_type(cls, v: object) -> object:
        return _check_type(v, CHUNKER_TYPES)

    @field_validator("retriever", mode="before")
    @classmethod
    def _retriever_type(cls, v: object) -> object:
        return _check_type(v, RETRIEVER_TYPES)

    @field_validator("k_values")
    @classmethod
    def _k_values_valid(cls, v: list[int]) -> list[int]:
        if not v or any(k <= 0 for k in v):
            raise ValueError("k_values must be a non-empty list of positive integers")
        return sorted(set(v))

    @model_validator(mode="after")
    def _enough_rerank_candidates(self) -> "RunConfig":
        if self.reranker is not None and self.reranker.candidates < self.max_k:
            raise ValueError(
                f"reranker.candidates ({self.reranker.candidates}) must be at least "
                f"max(k_values) ({self.max_k})"
            )
        return self

    @property
    def max_k(self) -> int:
        return max(self.k_values)

    @property
    def uses_models(self) -> bool:
        """True when the run needs a neural model (embedding retriever or reranker)."""
        return self.retriever.type in ("dense", "hybrid") or self.reranker is not None

    def canonical_json(self) -> str:
        """Stable JSON form: same settings always give the same string.

        An unset reranker is left out, so configs written before rerankers existed
        keep their config hash.
        """
        data = self.model_dump(mode="json")
        if data.get("reranker") is None:
            data.pop("reranker", None)
        return json.dumps(data, sort_keys=True, separators=(",", ":"))

    def config_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()[:12]


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects a key given twice in one mapping (plain YAML keeps the last one silently)."""

    def construct_mapping(self, node, deep=False):
        seen: set = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"'{key}' is given more than once", key_node.start_mark
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def read_yaml(text: str):
    """Parse YAML like yaml.safe_load, but treat a repeated key as an error."""
    return yaml.load(text, Loader=_UniqueKeyLoader)  # noqa: S506 - SafeLoader subclass


def load_config(path: str | Path) -> RunConfig:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        raw = read_yaml(path.read_text(encoding="utf-8"))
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
            loc = list(err["loc"])
            # pydantic puts the union tag in the location ("chunker.fixed.size"); drop it
            if len(loc) > 1 and loc[0] in ("chunker", "retriever") and loc[1] in CHUNKER_TYPES + RETRIEVER_TYPES:
                del loc[1]
            where = ".".join(str(p) for p in loc) or "(top level)"
            lines.append(f"  - {where}: {err['msg']}")
        raise ConfigError("\n".join(lines)) from exc
