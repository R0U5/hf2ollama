"""Unit tests for architecture probing (hf2ollama.probe).

Covers: allow-list parsing, config.json architecture extraction, the
unsupported-architecture error path (must RAISE, not return supported=False),
and the resume path.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hf2ollama.config import Config, ResolvedInput
from hf2ollama.errors import ConverterError, UnsupportedArchitectureError
from hf2ollama.probe import (
    model_architecture_name,
    parse_supported_models,
    probe_architecture,
)
from hf2ollama.state import StateStore

from conftest import build_model_dir


def make_cfg(tmp_path: Path, llama_cpp_dir: Path | None, **kw) -> Config:
    defaults = dict(
        input_ref="local-model",
        quant="q4_K_M",
        output_dir=tmp_path / "out",
        modelfile_name="test-model",
        ollama_name="test-model",
        skip_ollama_create=True,
        dry_run=False,
        yes=True,
        hf_token=None,
        llama_cpp_dir=llama_cpp_dir,
        keep_fp16=False,
        state_file=tmp_path / "state.json",
    )
    defaults.update(kw)
    return Config(**defaults)


# ---------------------------------------------------------------- parsing

def test_parse_supported_models_extracts_types_and_tokens():
    out = (
        "ModelType.Llama: LlamaForCausalLM, LlamaEmbeddingModel\n"
        "ModelType.Mistral: MistralForCausalLM\n"
    )
    supported = parse_supported_models(out)
    assert "llama" in supported
    assert "llamaforcausallm" in supported
    assert "mistralforcausallm" in supported


def test_parse_supported_models_empty_on_garbage():
    assert parse_supported_models("no model types here") == set()


def test_model_architecture_name_reads_first(tmp_path: Path):
    model_dir = build_model_dir(tmp_path, architectures=("CustomArch", "SecondArch"))
    assert model_architecture_name(model_dir) == "CustomArch"


def test_model_architecture_name_missing_config(tmp_path: Path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert model_architecture_name(empty) is None


# ---------------------------------------------------------------- probe

def test_probe_supported_arch_passes(tmp_path: Path, model_dir: Path, fake_llama_cpp: Path):
    cfg = make_cfg(tmp_path, fake_llama_cpp)
    resolved = ResolvedInput(kind="local", ref="local", local_dir=model_dir, resolved=True)
    state = StateStore.load(cfg.state_file)

    result = probe_architecture(cfg, resolved, state)
    assert result.architecture == "LlamaForCausalLM"
    assert result.supported is True
    assert result.from_allowlist is True
    assert state.is_done("probe")


def test_probe_unsupported_arch_raises(tmp_path: Path, fake_llama_cpp: Path):
    """The bug fix: unsupported arch must RAISE, never return supported=False."""
    model_dir = build_model_dir(tmp_path, architectures=("SomeBrandNewArch2027",))
    cfg = make_cfg(tmp_path, fake_llama_cpp)
    resolved = ResolvedInput(kind="local", ref="local", local_dir=model_dir, resolved=True)
    state = StateStore.load(cfg.state_file)

    with pytest.raises(UnsupportedArchitectureError) as exc_info:
        probe_architecture(cfg, resolved, state)
    assert "SomeBrandNewArch2027" in str(exc_info.value)
    # failure recorded in state for resumability
    assert state.is_failed("probe")


def test_probe_missing_llama_cpp_dir_raises(tmp_path: Path, model_dir: Path):
    cfg = make_cfg(tmp_path, None)
    resolved = ResolvedInput(kind="local", ref="local", local_dir=model_dir, resolved=True)
    state = StateStore.load(cfg.state_file)
    with pytest.raises(ConverterError):
        probe_architecture(cfg, resolved, state)


def test_probe_resume_skips_when_done(tmp_path: Path, model_dir: Path, fake_llama_cpp: Path):
    cfg = make_cfg(tmp_path, fake_llama_cpp)
    resolved = ResolvedInput(kind="local", ref="local", local_dir=model_dir, resolved=True)

    state = StateStore.load(cfg.state_file)
    probe_architecture(cfg, resolved, state)

    # reload: probe already done -> skipped, returns cached architecture
    state2 = StateStore.load(cfg.state_file)
    result = probe_architecture(cfg, resolved, state2)
    assert result.architecture == "LlamaForCausalLM"
    assert state2.is_skipped("probe") or state2.is_done("probe")
