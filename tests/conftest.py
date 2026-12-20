"""Shared fixtures for hf2ollama tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hf2ollama.config import Config


@pytest.fixture()
def model_dir(tmp_path: Path) -> Path:
    """A minimal local HF model directory."""
    d = tmp_path / "model"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
    }), encoding="utf-8")
    (d / "tokenizer_config.json").write_text(json.dumps({
        "chat_template": "{{ messages }}",
    }), encoding="utf-8")
    (d / "generation_config.json").write_text(json.dumps({
        "temperature": 0.2,
        "top_p": 0.9,
    }), encoding="utf-8")
    (d / "LICENSE").write_text("MIT\n", encoding="utf-8")
    return d


def make_cfg(output_dir: Path, **overrides) -> Config:
    """Build a Config for tests without touching the network."""
    values = dict(
        input_ref="test/model",
        quant="q4_K_M",
        output_dir=output_dir,
        modelfile_name="test-model",
        ollama_name="test-model",
        skip_ollama_create=True,
        dry_run=False,
        yes=True,
        hf_token=None,
        llama_cpp_dir=None,
        keep_fp16=False,
        state_file=output_dir / ".hf2ollama-state.json",
    )
    values.update(overrides)
    return Config(**values)  # type: ignore[arg-type]