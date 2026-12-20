"""Ollama registration error semantics."""

from __future__ import annotations

import pytest

from hf2ollama import ollama
from hf2ollama.errors import OllamaCreateError, OllamaNotFoundError
from hf2ollama.state import StateStore

from conftest import make_cfg


def test_failed_create_raises_and_does_not_skip(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path, skip_ollama_create=False)
    state = StateStore.load(tmp_path / ".state.json")

    def boom(*args, **kwargs):
        raise OllamaCreateError("ollama create failed")

    monkeypatch.setattr(ollama, "_run_create", boom)

    with pytest.raises(OllamaCreateError):
        ollama.register_with_ollama(cfg, tmp_path / "m.Modelfile", state)

    assert not state.is_skipped("ollama_create")


def test_missing_ollama_warns_and_skips(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path, skip_ollama_create=False)
    state = StateStore.load(tmp_path / ".state.json")

    def missing(*args, **kwargs):
        raise OllamaNotFoundError("ollama not found")

    monkeypatch.setattr(ollama, "_run_create", missing)

    ollama.register_with_ollama(cfg, tmp_path / "m.Modelfile", state)

    assert state.is_skipped("ollama_create")