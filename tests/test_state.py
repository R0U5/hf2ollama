"""State fingerprint / resume regression tests."""

from __future__ import annotations

from hf2ollama.state import StateStore

from conftest import make_cfg


def test_same_fingerprint_keeps_steps(tmp_path):
    cfg = make_cfg(tmp_path)
    state = StateStore.load(tmp_path / ".state.json")
    state.ensure_fingerprint(cfg)
    state.mark_done("resolve", path="model")
    state.mark_done("download", path="cache")

    state.ensure_fingerprint(cfg)

    assert state.is_done("resolve")
    assert state.is_done("download")


def test_changed_input_resets_cache(tmp_path):
    cfg = make_cfg(tmp_path)
    state = StateStore.load(tmp_path / ".state.json")
    state.ensure_fingerprint(cfg)
    state.mark_done("resolve", path="model")
    state.mark_done("download", path="cache")

    state.ensure_fingerprint(make_cfg(tmp_path, input_ref="other/model"))

    assert not state.is_done("resolve")
    assert not state.is_done("download")
    assert state.data["input"] is None
    assert state.data["fingerprint"]["input"] == "other/model"


def test_changed_quant_or_output_resets_cache(tmp_path):
    cfg = make_cfg(tmp_path)
    state = StateStore.load(tmp_path / ".state.json")
    state.ensure_fingerprint(cfg)
    state.mark_done("quantize", path="q.gguf")

    state.ensure_fingerprint(make_cfg(tmp_path, quant="q5_K_M"))
    assert not state.is_done("quantize")

    state.ensure_fingerprint(make_cfg(tmp_path / "other"))
    assert not state.is_done("quantize")


def test_missing_artifact_marks_step_failed(tmp_path):
    cfg = make_cfg(tmp_path)
    state = StateStore.load(tmp_path / ".state.json")
    state.ensure_fingerprint(cfg)
    missing = tmp_path / "gone.gguf"
    state.mark_done("convert_fp16", path=str(missing))

    assert state.should_skip("convert_fp16", [missing]) is False
    assert state.is_failed("convert_fp16")