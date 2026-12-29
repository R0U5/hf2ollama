"""Regression tests for the ollama-create failure path (bug fix).

Bug: `ollama create` exiting non-zero raised OllamaNotFoundError, which
register_with_ollama caught and downgraded to a "ollama not found" warning +
state.mark_skipped. A genuinely broken registration was silently swallowed.

Fix: a distinct OllamaCreateError that propagates as a real failure.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hf2ollama import ollama as ollama_mod
from hf2ollama.config import Config, ResolvedInput
from hf2ollama.errors import OllamaCreateError, OllamaNotFoundError
from hf2ollama.state import StateStore


def make_cfg(tmp_path: Path, **kw) -> Config:
    defaults = dict(
        input_ref="org/model",
        quant="q4_K_M",
        output_dir=tmp_path / "out",
        modelfile_name="test-model",
        ollama_name="test-model",
        skip_ollama_create=False,
        dry_run=False,
        yes=True,
        hf_token=None,
        llama_cpp_dir=None,
        keep_fp16=False,
        state_file=tmp_path / "state.json",
    )
    defaults.update(kw)
    return Config(**defaults)


class FakeProc:
    def __init__(self, returncode: int):
        self.returncode = returncode
        self.stdout = iter([])

    def wait(self):
        return self.returncode


def test_create_failure_raises_distinct_error(tmp_path: Path, monkeypatch):
    """Non-zero `ollama create` exit must raise OllamaCreateError, not
    OllamaNotFoundError, and must NOT be swallowed by register_with_ollama."""
    cfg = make_cfg(tmp_path)
    modelfile = tmp_path / "test-model.Modelfile"
    modelfile.write_text("FROM ./x.gguf", encoding="utf-8")

    monkeypatch.setattr(ollama_mod, "find_ollama", lambda: "ollama")
    monkeypatch.setattr(
        ollama_mod.subprocess, "Popen",
        lambda *a, **kw: FakeProc(returncode=1),
    )

    with pytest.raises(OllamaCreateError):
        ollama_mod._run_create(cfg, modelfile)


def test_register_propagates_create_failure(tmp_path: Path, monkeypatch):
    """register_with_ollama must let OllamaCreateError propagate (real failure),
    not mark the step skipped."""
    cfg = make_cfg(tmp_path)
    modelfile = tmp_path / "test-model.Modelfile"
    modelfile.write_text("FROM ./x.gguf", encoding="utf-8")
    state = StateStore.load(cfg.state_file)

    monkeypatch.setattr(ollama_mod, "find_ollama", lambda: "ollama")
    monkeypatch.setattr(
        ollama_mod.subprocess, "Popen",
        lambda *a, **kw: FakeProc(returncode=1),
    )

    with pytest.raises(OllamaCreateError):
        ollama_mod.register_with_ollama(cfg, modelfile, state)

    # step must NOT be marked skipped/done
    assert not state.is_skipped("ollama_create")
    assert not state.is_done("ollama_create")


def test_missing_binary_still_warns_and_skips(tmp_path: Path, monkeypatch):
    """The original behavior (missing ollama -> warning + skipped) is preserved."""
    cfg = make_cfg(tmp_path)
    modelfile = tmp_path / "test-model.Modelfile"
    modelfile.write_text("FROM ./x.gguf", encoding="utf-8")
    state = StateStore.load(cfg.state_file)

    monkeypatch.setattr(ollama_mod, "find_ollama", lambda: None)

    # must NOT raise
    ollama_mod.register_with_ollama(cfg, modelfile, state)
    assert state.is_skipped("ollama_create")


def test_successful_create_marks_done(tmp_path: Path, monkeypatch):
    cfg = make_cfg(tmp_path)
    modelfile = tmp_path / "test-model.Modelfile"
    modelfile.write_text("FROM ./x.gguf", encoding="utf-8")
    state = StateStore.load(cfg.state_file)

    monkeypatch.setattr(ollama_mod, "find_ollama", lambda: "ollama")
    monkeypatch.setattr(
        ollama_mod.subprocess, "Popen",
        lambda *a, **kw: FakeProc(returncode=0),
    )

    ollama_mod.register_with_ollama(cfg, modelfile, state)
    assert state.is_done("ollama_create")
