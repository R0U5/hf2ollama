"""Probe fallback regression tests (unsupported architectures, temp cleanup)."""

from __future__ import annotations

import pytest

import hf2ollama.probe as probe
from hf2ollama.config import ResolvedInput
from hf2ollama.errors import UnsupportedArchitectureError
from hf2ollama.state import StateStore

from conftest import make_cfg


def _model(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        '{"architectures": ["LlamaForCausalLM"]}', encoding="utf-8"
    )
    return model


def _resolved(model):
    return ResolvedInput(
        kind="local", ref=str(model), revision="(local)",
        local_dir=model, resolved=True,
    )


def test_unsupported_marks_failed_and_cleans_temp(tmp_path, monkeypatch):
    llama = tmp_path / "llama"
    llama.mkdir()
    (llama / "convert_hf_to_gguf.py").write_text("", encoding="utf-8")
    cfg = make_cfg(tmp_path, llama_cpp_dir=llama, modelfile_name="m")
    model = _model(tmp_path)
    state = StateStore.load(tmp_path / ".state.json")

    class Result:
        returncode = 1
        stdout = ""
        stderr = "Model LlamaForCausalLM is not supported\n"

    monkeypatch.setattr(probe.subprocess, "run", lambda *a, **k: Result())

    with pytest.raises(UnsupportedArchitectureError):
        probe._probe_by_execution(cfg, model, state)

    assert state.is_failed("probe")
    assert not (tmp_path / ".m.probe.gguf").exists()


def test_successful_probe_cleans_temp_and_marks_done(tmp_path, monkeypatch):
    llama = tmp_path / "llama"
    llama.mkdir()
    (llama / "convert_hf_to_gguf.py").write_text("", encoding="utf-8")
    cfg = make_cfg(tmp_path, llama_cpp_dir=llama, modelfile_name="m")
    model = _model(tmp_path)
    state = StateStore.load(tmp_path / ".state.json")

    class Result:
        returncode = 0
        stdout = ""
        stderr = ""

    monkeypatch.setattr(probe.subprocess, "run", lambda *a, **k: Result())

    result = probe._probe_by_execution(cfg, model, state)

    assert result.supported is True
    assert state.is_done("probe")
    assert not (tmp_path / ".m.probe.gguf").exists()