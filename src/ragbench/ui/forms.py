"""Config form widgets generated from the pydantic config models, so new settings appear automatically."""

from __future__ import annotations

import typing
from typing import Literal

import streamlit as st
from pydantic import BaseModel

from ragbench.config import (
    BM25Config,
    DenseConfig,
    FixedChunkerConfig,
    HybridConfig,
    RerankerConfig,
    SectionChunkerConfig,
    SentenceChunkerConfig,
)

CHUNKERS: dict[str, type[BaseModel]] = {
    "fixed": FixedChunkerConfig,
    "sentence": SentenceChunkerConfig,
    "section": SectionChunkerConfig,
}
RETRIEVERS: dict[str, type[BaseModel]] = {"bm25": BM25Config, "dense": DenseConfig, "hybrid": HybridConfig}

MODEL_SUGGESTIONS = {
    "embedding": ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"],
    "cross-encoder": ["cross-encoder/ms-marco-MiniLM-L-6-v2"],
}


def model_fields(model: type[BaseModel], key: str, suggestions: list[str] | None = None, container=st) -> dict:
    """One widget per field of `model` (except `type`); returns the entered values.

    Widgets do not enforce the model's limits: the values go through parse_config,
    whose messages are shown next to the form.
    """
    values: dict = {}
    for name, field in model.model_fields.items():
        if name == "type":
            continue
        ann, default, help_ = field.annotation, field.default, field.description
        wkey = f"{key}.{name}"
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            container.markdown(f"**{name}**")
            values[name] = model_fields(ann, wkey, suggestions, container)
        elif typing.get_origin(ann) is Literal:
            options = list(typing.get_args(ann))
            values[name] = container.selectbox(name, options, index=options.index(default), key=wkey, help=help_)
        elif ann is bool:
            values[name] = container.checkbox(name, value=default, key=wkey, help=help_)
        elif ann is int:
            values[name] = int(container.number_input(name, value=default, step=1, key=wkey, help=help_))
        elif ann is float:
            values[name] = float(container.number_input(name, value=float(default), step=0.05, format="%.3f", key=wkey, help=help_))
        elif name == "model" and suggestions:
            options = suggestions if default in suggestions else [default] + suggestions
            values[name] = container.selectbox(
                name, options, index=options.index(default), key=wkey, accept_new_options=True,
                help=(help_ or "") + " Pick a suggestion or type a Hugging Face model name or a local folder.",
            )
        else:
            values[name] = container.text_input(name, value="" if default is None else str(default), key=wkey, help=help_)
    return values


def parse_k_values(text: str) -> tuple[list[int] | None, str | None]:
    try:
        ks = [int(x) for x in text.replace(";", ",").split(",") if x.strip()]
    except ValueError:
        return None, "k values must be whole numbers separated by commas, for example 1, 3, 5, 10"
    if not ks:
        return None, "give at least one k value"
    return ks, None
