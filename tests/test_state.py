"""Unit tests for StateStore (hf2ollama.state): resume/skip logic."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hf2ollama.errors import StateError
from hf2ollama.state import StateStore, STEP_KEYS


def test_fresh_store_has_empty_steps(tmp_path: Path):
    s = StateStore.load(tmp_path / "state.json")
    assert s.data["version"] == 1
    for key in STEP_KEYS:
        assert s.step(key) == {}


def test_mark_done_persists(tmp_path: Path):
    path = tmp_path / "state.json"
    s = StateStore.load(path)
    s.mark_done("resolve", revision="deadbeef")
    s.save()

    s2 = StateStore.load(path)
    assert s2.is_done("resolve")
    assert s2.step("resolve")["revision"] == "deadbeef"
    assert "at" in s2.step("resolve")


def test_mark_failed_records_reason(tmp_path: Path):
    s = StateStore.load(tmp_path / "state.json")
    s.mark_failed("probe", reason="arch not supported")
    assert s.is_failed("probe")
    assert s.step("probe")["reason"] == "arch not supported"


def test_mark_skipped(tmp_path: Path):
    s = StateStore.load(tmp_path / "state.json")
    s.mark_skipped("download", reason="local input")
    assert s.is_skipped("download")


def test_should_skip_true_when_done_and_artifacts_exist(tmp_path: Path):
    artifact = tmp_path / "out.gguf"
    artifact.write_bytes(b"x")
    s = StateStore.load(tmp_path / "state.json")
    s.mark_done("quantize", path=str(artifact))
    assert s.should_skip("quantize", [str(artifact)]) is True


def test_should_skip_false_when_artifact_missing(tmp_path: Path):
    missing = tmp_path / "gone.gguf"
    s = StateStore.load(tmp_path / "state.json")
    s.mark_done("quantize", path=str(missing))
    assert s.should_skip("quantize", [str(missing)]) is False
    # and the step is demoted to failed so it re-runs
    assert s.is_failed("quantize")


def test_should_skip_false_when_not_done(tmp_path: Path):
    s = StateStore.load(tmp_path / "state.json")
    assert s.should_skip("quantize", []) is False


def test_load_rejects_wrong_version(tmp_path: Path):
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"version": 99, "steps": {}}), encoding="utf-8")
    with pytest.raises(StateError):
        StateStore.load(path)


def test_load_rejects_garbage(tmp_path: Path):
    path = tmp_path / "state.json"
    path.write_text("not json at all", encoding="utf-8")
    with pytest.raises(StateError):
        StateStore.load(path)


def test_save_is_atomic_and_survives_reload(tmp_path: Path):
    path = tmp_path / "state.json"
    s = StateStore.load(path)
    s.set_input("hf", "org/model", "sha123")
    s.mark_done("resolve", revision="sha123")

    s2 = StateStore.load(path)
    assert s2.data["input"] == {"kind": "hf", "ref": "org/model", "revision": "sha123"}
    # no leftover .tmp files
    assert not list(tmp_path.glob("*.tmp"))
