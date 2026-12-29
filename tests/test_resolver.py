"""Unit tests for input classification and local-dir validation (hf2ollama.resolver).

Network is never touched: only the pure classification/validation helpers and
the local resolve path are exercised here.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hf2ollama.config import Config, ResolvedInput
from hf2ollama.errors import ResolveError
from hf2ollama.resolver import (
    looks_like_repo_id,
    resolve_input,
    validate_local_dir,
)
from hf2ollama.state import StateStore

from conftest import build_model_dir


def make_cfg(tmp_path: Path, input_ref: str, **kw) -> Config:
    defaults = dict(
        input_ref=input_ref,
        quant="q4_K_M",
        output_dir=tmp_path / "out",
        modelfile_name="test-model",
        ollama_name="test-model",
        skip_ollama_create=True,
        dry_run=False,
        yes=True,
        hf_token=None,
        llama_cpp_dir=None,
        keep_fp16=False,
        state_file=tmp_path / "state.json",
    )
    defaults.update(kw)
    return Config(**defaults)


# ---------------------------------------------------------------- classification

def test_looks_like_repo_id_positive():
    assert looks_like_repo_id("org/model") is True
    assert looks_like_repo_id("TheBloke/Llama-2-7B-GPTQ") is True


def test_looks_like_repo_id_negative():
    assert looks_like_repo_id("nomodelslash") is False       # no slash
    assert looks_like_repo_id("/abs/path") is False           # absolute
    assert looks_like_repo_id("./relative") is False          # relative
    assert looks_like_repo_id("C:\\some\\path") is False      # windows path


def test_validate_local_dir_ok(tmp_path: Path):
    model_dir = build_model_dir(tmp_path)
    validate_local_dir(model_dir)  # must not raise


def test_validate_local_dir_not_a_dir(tmp_path: Path):
    with pytest.raises(ResolveError):
        validate_local_dir(tmp_path / "missing")


def test_validate_local_dir_no_config(tmp_path: Path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ResolveError) as exc_info:
        validate_local_dir(empty)
    assert "config.json" in str(exc_info.value)


# ---------------------------------------------------------------- local resolve

def test_resolve_local_marks_state(tmp_path: Path):
    model_dir = build_model_dir(tmp_path)
    cfg = make_cfg(tmp_path, str(model_dir))
    state = StateStore.load(cfg.state_file)

    resolved = resolve_input(cfg, state)
    assert resolved.kind == "local"
    assert resolved.resolved is True
    assert resolved.local_dir == model_dir.resolve()
    assert state.is_done("resolve")
    assert state.is_skipped("download")  # local input needs no download
    assert state.data["input"]["kind"] == "local"


def test_resolve_local_missing_dir_raises(tmp_path: Path):
    cfg = make_cfg(tmp_path, str(tmp_path / "nope"))
    state = StateStore.load(cfg.state_file)
    with pytest.raises(ResolveError):
        resolve_input(cfg, state)
