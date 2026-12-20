"""Regression tests for fp16 cleanup (f16/f32 must not delete the final GGUF)."""

from __future__ import annotations

from hf2ollama.cli import _maybe_delete_fp16

from conftest import make_cfg


def test_deletes_intermediate_when_quant_differs(tmp_path):
    cfg = make_cfg(tmp_path, keep_fp16=False)
    fp16 = tmp_path / "m.fp16.gguf"
    quant = tmp_path / "m.q4_K_M.gguf"
    fp16.write_text("fp16", encoding="utf-8")
    quant.write_text("quant", encoding="utf-8")

    _maybe_delete_fp16(cfg, fp16, quant)

    assert not fp16.exists()
    assert quant.exists()


def test_keeps_fp16_when_it_is_the_final_artifact(tmp_path):
    cfg = make_cfg(tmp_path, keep_fp16=False)
    fp16 = tmp_path / "m.fp16.gguf"
    fp16.write_text("fp16", encoding="utf-8")

    _maybe_delete_fp16(cfg, fp16, fp16)

    assert fp16.exists()


def test_keep_fp16_true_never_deletes(tmp_path):
    cfg = make_cfg(tmp_path, keep_fp16=True)
    fp16 = tmp_path / "m.fp16.gguf"
    quant = tmp_path / "m.q4_K_M.gguf"
    fp16.write_text("fp16", encoding="utf-8")
    quant.write_text("quant", encoding="utf-8")

    _maybe_delete_fp16(cfg, fp16, quant)

    assert fp16.exists()
    assert quant.exists()