"""Quantize child-environment tests (llama.cpp dir must not hide system PATH)."""

from __future__ import annotations

import os

from hf2ollama.pipeline import quantize_env


def test_quantize_env_prepends_ll_dir(tmp_path):
    env = quantize_env(tmp_path)
    assert env is not None
    assert env["PATH"].startswith(str(tmp_path) + os.pathsep)
    assert os.environ["PATH"] in env["PATH"]


def test_quantize_env_none():
    assert quantize_env(None) is None