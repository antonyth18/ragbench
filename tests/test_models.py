"""The sentence-transformers wrappers, with a stand-in module (no torch, no downloads)."""

import sys
import types

import numpy as np
import pytest

from ragbench import models


class _StandInST:
    created: list = []

    def __init__(self, name, device=None):
        if name == "missing/model":
            raise OSError("404 Client Error: Repository Not Found")
        self.name, self.device = name, device
        self.max_seq_length = 256
        self.calls = []
        _StandInST.created.append(self)

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        if self.name == "nan/model":
            return np.full((len(texts), 3), np.nan)
        return np.ones((len(texts), 3), dtype=np.float64) / np.sqrt(3)


class _StandInCE:
    def __init__(self, name, device=None):
        self.name, self.device = name, device
        self.calls = []

    def predict(self, pairs, **kwargs):
        self.calls.append((list(pairs), kwargs))
        if self.name == "nan/model":
            return np.full((len(pairs), 1), np.nan)
        return np.arange(len(pairs), dtype=np.float64)[:, None]


@pytest.fixture
def stand_in(monkeypatch):
    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = _StandInST
    module.CrossEncoder = _StandInCE
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    models.load_embedder.cache_clear()
    models.load_cross_encoder.cache_clear()
    yield module
    models.load_embedder.cache_clear()
    models.load_cross_encoder.cache_clear()


def test_embedder_passes_exact_arguments(stand_in):
    emb = models.SentenceTransformerEmbedder("some/model", device="cpu")
    out = emb.encode(["a", "b"], batch_size=7)
    assert out.dtype == np.float32 and out.shape == (2, 3)
    assert emb._model.device == "cpu" and emb.max_seq_length == 256
    texts, kwargs = emb._model.calls[0]
    assert texts == ["a", "b"]
    assert kwargs == {
        "batch_size": 7,
        "show_progress_bar": False,
        "convert_to_numpy": True,
        "normalize_embeddings": True,
    }


def test_cross_encoder_passes_exact_arguments(stand_in):
    ce = models.SentenceTransformerCrossEncoder("ce/model", device="cpu")
    out = ce.score("q", ["x", "y", "z"], batch_size=5)
    assert out.shape == (3,) and out.tolist() == [0, 1, 2]
    pairs, kwargs = ce._model.calls[0]
    assert pairs == [("q", "x"), ("q", "y"), ("q", "z")]
    assert kwargs == {"batch_size": 5, "show_progress_bar": False, "convert_to_numpy": True}


def test_loaders_are_cached_per_process(stand_in):
    a = models.load_embedder("some/model", "cpu")
    assert models.load_embedder("some/model", "cpu") is a
    assert models.load_embedder("other/model", "cpu") is not a


def test_load_failure_is_a_plain_model_error(stand_in):
    with pytest.raises(models.ModelError) as exc:
        models.load_embedder("missing/model", "cpu")
    msg = str(exc.value)
    assert "'missing/model'" in msg
    assert "downloads it from Hugging Face" in msg
    assert "model name" in msg and "internet connection" in msg and "local model folder" in msg


def test_missing_library_is_a_model_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # import raises ImportError
    with pytest.raises(models.ModelError, match="sentence-transformers is not installed"):
        models.SentenceTransformerEmbedder("x")


def test_bm25_only_code_does_not_import_torch():
    import subprocess

    code = (
        "import sys, ragbench.cli, ragbench.runner, ragbench.retrievers; "
        "print('torch' in sys.modules, 'sentence_transformers' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False False"


def test_nan_scores_are_a_model_error_not_a_silent_ranking(stand_in):
    # A cross-encoder that returns NaN must stop the run: sorting NaN scores keeps the
    # first-stage order and would make a reranker look like it changed nothing.
    ce = models.SentenceTransformerCrossEncoder("nan/model", device="cpu")
    with pytest.raises(models.ModelError, match="returned 2 non-finite scores"):
        ce.score("q", ["x", "y"])


def test_nan_embeddings_are_a_model_error(stand_in):
    emb = models.SentenceTransformerEmbedder("nan/model", device="cpu")
    with pytest.raises(models.ModelError, match="non-finite embedding values"):
        emb.encode(["a"])


def test_realign_copies_misaligned_weights_and_keeps_values():
    torch = pytest.importorskip("torch")
    layer = torch.nn.Linear(4, 3)
    original = layer.weight.detach().clone()
    backing = torch.zeros(1 + original.numel(), dtype=torch.float32)
    backing[1:] = original.flatten()
    layer.weight.data = backing[1:].view(3, 4)  # starts 4 bytes into its storage
    assert layer.weight.data_ptr() % 64 != 0
    assert models.realign_parameters(layer) == 1
    assert layer.weight.data_ptr() % 64 == 0
    assert torch.equal(layer.weight, original)
    assert models.realign_parameters(layer) == 0


def test_realign_ignores_objects_without_parameters():
    assert models.realign_parameters(object()) == 0
