"""Unit tests for Modelfile generation (hf2ollama.modelfile).

Covers: template extraction precedence, PARAMETER emission rules, license
handling, provenance header, and the triple-quote escape behavior (which must
NOT inject literal backslashes — the ollama parser does no escape processing).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hf2ollama.config import Config, ResolvedInput
from hf2ollama.errors import ConverterError
from hf2ollama.modelfile import (
    _chat_template,
    _license_block,
    _license,
    _parameters,
    _template_block,
    generate_modelfile,
)
from hf2ollama.state import StateStore

from conftest import build_model_dir

TQ = '"' * 3  # triple double-quote


def make_cfg(tmp_path: Path, **kw) -> Config:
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
        llama_cpp_dir=None,
        keep_fp16=False,
        state_file=tmp_path / "state.json",
    )
    defaults.update(kw)
    return Config(**defaults)


# ---------------------------------------------------------------- template

def test_template_block_clean_passthrough():
    block = _template_block("hello <|user|> world")
    assert block == f"TEMPLATE {TQ}hello <|user|> world{TQ}"
    assert "\\" not in block


def test_template_block_triple_quote_raises():
    """A template containing a triple quote cannot be represented; must fail
    loudly instead of emitting a corrupted Modelfile."""
    with pytest.raises(ConverterError) as exc_info:
        _template_block(f"oops {TQ} here")
    assert "triple-quote" in str(exc_info.value)


def test_chat_template_prefers_jinja_file(tmp_path: Path):
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    (model_dir / "chat_template.jinja").write_text("JINJA TEMPLATE", encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "TOKENIZER TEMPLATE"}), encoding="utf-8")
    assert _chat_template(model_dir) == "JINJA TEMPLATE"


def test_chat_template_falls_back_to_tokenizer_config(tmp_path: Path):
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "FROM TOKENIZER"}), encoding="utf-8")
    assert _chat_template(model_dir) == "FROM TOKENIZER"


def test_chat_template_empty_when_absent(tmp_path: Path):
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    assert _chat_template(model_dir) == ""


# ---------------------------------------------------------------- parameters

def test_parameters_emitted_only_when_explicit(tmp_path: Path):
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    (model_dir / "generation_config.json").write_text(
        json.dumps({"temperature": 0.7, "top_p": 0.9}), encoding="utf-8")
    params = dict(_parameters(model_dir))
    assert params == {"temperature": "0.7", "top_p": "0.9"}
    assert "repeat_penalty" not in params  # not set -> never invented


def test_parameters_none_when_no_config(tmp_path: Path):
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    assert _parameters(model_dir) == []


# ---------------------------------------------------------------- license

def test_license_block_no_backslashes():
    block = _license_block("MIT License")
    assert "\\" not in block
    assert block.startswith(f"LICENSE {TQ}")
    assert "MIT License" in block


def test_license_block_triple_quote_substituted():
    block = _license_block(f"weird {TQ} license")
    assert "\\" not in block
    # the wrapper delimiters remain, but the inner triple quote is replaced
    # with a safe lookalike so the block cannot terminate early
    inner = block[len(f"LICENSE {TQ}"):-len(f"{TQ}\n{TQ}")]
    assert TQ not in inner
    assert "\u201d" in inner


def test_license_reads_from_dir(tmp_path: Path):
    model_dir = build_model_dir(tmp_path)
    text = _license(model_dir)
    assert text is not None and "MIT License" in text


# ---------------------------------------------------------------- full generation

def test_generate_modelfile_end_to_end(tmp_path: Path):
    model_dir = build_model_dir(tmp_path)
    cfg = make_cfg(tmp_path)
    quant_path = tmp_path / "out" / "test-model.q4_k_m.gguf"
    quant_path.parent.mkdir(parents=True)
    quant_path.write_bytes(b"\x00fakegguf")

    state = StateStore.load(cfg.state_file)
    resolved = ResolvedInput(kind="local", ref=str(model_dir), revision="abc123",
                             local_dir=model_dir, resolved=True)

    path = generate_modelfile(cfg, resolved, quant_path, state)
    assert path.exists()
    text = path.read_text(encoding="utf-8")

    # provenance header
    assert "# hf2ollama generated Modelfile" in text
    assert "abc123" in text
    assert "q4_k_m" in text

    # FROM is relative to output dir
    assert "FROM ./test-model.q4_k_m.gguf" in text

    # template present and NOT backslash-mangled
    assert "TEMPLATE" in text
    template_line = [l for l in text.splitlines() if l.startswith("TEMPLATE")][0]
    assert "\\" not in template_line

    # parameters emitted (generation_config sets all three)
    assert "PARAMETER temperature 0.7" in text
    assert "PARAMETER top_p 0.9" in text

    # license included
    assert "LICENSE" in text
    assert "MIT License" in text

    # state recorded done
    assert state.is_done("modelfile")


def test_generate_modelfile_skips_when_state_done(tmp_path: Path):
    model_dir = build_model_dir(tmp_path)
    cfg = make_cfg(tmp_path)
    quant_path = tmp_path / "out" / "test-model.q4_k_m.gguf"
    quant_path.parent.mkdir(parents=True)
    quant_path.write_bytes(b"\x00")

    state = StateStore.load(cfg.state_file)
    resolved = ResolvedInput(kind="local", ref=str(model_dir), revision="r",
                             local_dir=model_dir, resolved=True)

    first = generate_modelfile(cfg, resolved, quant_path, state)
    assert first.exists()

    # Second run: state says done + file exists -> skipped, same path returned
    state2 = StateStore.load(cfg.state_file)
    second = generate_modelfile(cfg, resolved, quant_path, state2)
    assert second == first
    assert state2.is_skipped("modelfile") or state2.is_done("modelfile")
