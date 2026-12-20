"""Converter-interpreter selection and CLI flag tests."""

from __future__ import annotations

import sys

from hf2ollama.cli import derive_config, build_parser
from hf2ollama.config import converter_python

from conftest import make_cfg


def test_converter_python_defaults_to_current_interpreter(tmp_path):
    assert converter_python(make_cfg(tmp_path)) == sys.executable


def test_converter_python_override(tmp_path):
    cfg = make_cfg(tmp_path, convert_python="/opt/python")
    assert converter_python(cfg) == "/opt/python"


def test_cli_convert_python_flag():
    args = build_parser().parse_args(["model", "--convert-python", "/opt/python"])
    cfg = derive_config(args)
    assert cfg.convert_python == "/opt/python"