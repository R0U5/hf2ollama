"""Dry-run and quant-rejection tests (hf2ollama.cli).

Covers: --dry-run prints the plan and executes nothing, unknown quant types
are rejected at config-derivation time, and derive_config normalizes names.
No network, no subprocesses.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rich.console import Console

from hf2ollama import cli
from hf2ollama.errors import ResolveError


def test_dry_run_prints_plan_and_executes_nothing(tmp_path: Path, capsys):
    """--dry-run must not touch the network or run llama.cpp tools."""
    argv = [
        "sshleifer/tiny-gpt2",
        "--quantize", "q4_K_M",
        "--output-dir", str(tmp_path / "out"),
        "--dry-run",
        "--yes",
        "--no-progress",
    ]
    rc = cli.main(argv)
    assert rc == 0
    out = capsys.readouterr().out
    # plan panel mentions the input and quant
    assert "tiny-gpt2" in out or "sshleifer" in out
    # nothing was produced
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").iterdir())


def test_unknown_quant_rejected(tmp_path: Path):
    """main() catches ResolveError, renders an error panel, and returns 1."""
    argv = [
        "org/model",
        "--quantize", "q999_ZZZ",
        "--output-dir", str(tmp_path / "out"),
        "--dry-run",
        "--yes",
    ]
    rc = cli.main(argv)
    assert rc == 1
    assert not (tmp_path / "out").exists()


def test_quant_case_normalization(tmp_path: Path):
    argv = [
        "org/model",
        "--quantize", "Q4_K_M",
        "--output-dir", str(tmp_path / "out"),
        "--dry-run",
        "--yes",
    ]
    rc = cli.main(argv)
    assert rc == 0


def test_derive_config_names(tmp_path: Path):
    parser = cli.build_parser()
    args = parser.parse_args([
        "TheBloke/Some-Model-GGUF",
        "--output-dir", str(tmp_path / "out"),
        "--dry-run", "--yes",
    ])
    cfg = cli.derive_config(args)
    assert cfg.modelfile_name == "Some-Model-GGUF"
    assert cfg.ollama_name == "Some-Model-GGUF"
    assert cfg.quant == "q4_k_m"
    assert cfg.state_file == tmp_path / "out" / ".hf2ollama-state.json"


def test_derive_config_custom_names(tmp_path: Path):
    parser = cli.build_parser()
    args = parser.parse_args([
        "org/model",
        "--modelfile-name", "my-model",
        "--ollama-name", "mymodel",
        "--output-dir", str(tmp_path / "out"),
        "--dry-run", "--yes",
    ])
    cfg = cli.derive_config(args)
    assert cfg.modelfile_name == "my-model"
    assert cfg.ollama_name == "mymodel"


def test_f16_quant_skips_quantize_step(tmp_path: Path):
    """f16/f32 are trivial quants: quant_gguf must equal fp16_gguf."""
    parser = cli.build_parser()
    args = parser.parse_args([
        "org/model",
        "--quantize", "f16",
        "--output-dir", str(tmp_path / "out"),
        "--dry-run", "--yes",
    ])
    cfg = cli.derive_config(args)
    assert cfg.quant_gguf == cfg.fp16_gguf
