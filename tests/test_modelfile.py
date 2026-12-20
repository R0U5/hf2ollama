"""Regression tests for Modelfile naming/content."""

from __future__ import annotations

from pathlib import Path

from hf2ollama.modelfile import generate_modelfile
from hf2ollama.state import StateStore

from conftest import make_cfg


def _resolved(model_dir: Path):
    from hf2ollama.config import ResolvedInput

    return ResolvedInput(
        kind="local",
        ref=str(model_dir),
        revision="(local)",
        local_dir=model_dir,
        resolved=True,
    )


def test_modelfile_name_with_dot_keeps_full_name(tmp_path, model_dir):
    """Qwen2.5-7B-Instruct must not become Qwen2.Modelfile (with_suffix bug)."""
    cfg = make_cfg(tmp_path, modelfile_name="Qwen2.5-7B-Instruct", quant="f16")
    quant_path = tmp_path / "Qwen2.5-7B-Instruct.f16.gguf"
    quant_path.write_text("dummy", encoding="utf-8")
    state = StateStore.load(tmp_path / ".state.json")

    path = generate_modelfile(cfg, _resolved(model_dir), quant_path, state)

    assert path == tmp_path / "Qwen2.5-7B-Instruct.Modelfile"
    assert not (tmp_path / "Qwen2.Modelfile").exists()
    text = path.read_text(encoding="utf-8")
    assert "FROM ./Qwen2.5-7B-Instruct.f16.gguf" in text
    assert "PARAMETER temperature 0.2" in text
    assert "PARAMETER top_p 0.9" in text
    assert "{{ messages }}" in text


def test_modelfile_simple_name(tmp_path, model_dir):
    cfg = make_cfg(tmp_path, modelfile_name="test-model", quant="f16")
    quant_path = tmp_path / "test-model.f16.gguf"
    quant_path.write_text("dummy", encoding="utf-8")
    state = StateStore.load(tmp_path / ".state.json")

    path = generate_modelfile(cfg, _resolved(model_dir), quant_path, state)

    assert path == tmp_path / "test-model.Modelfile"
    assert "FROM ./test-model.f16.gguf" in path.read_text(encoding="utf-8")