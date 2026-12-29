"""Shared fixtures for hf2ollama tests.

Provides a copyable, minimal local HF model directory so tests never hit the
network. The fixture directory contains just enough for probe/modelfile tests:
config.json, tokenizer_config.json, generation_config.json, and a LICENSE.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest


MINIMAL_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "torch_dtype": "float32",
}

MINIMAL_TOKENIZER_CONFIG = {
    "chat_template": "{{ bos_token }}{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}{% endfor %}",
    "tokenizer_class": "LlamaTokenizer",
}

MINIMAL_GENERATION_CONFIG = {
    "temperature": 0.7,
    "top_p": 0.9,
    "repeat_penalty": 1.1,
}

MINIMAL_LICENSE = "MIT License\n\nCopyright (c) 2026 Example Corp\n\nPermission is hereby granted, free of charge..."


def build_model_dir(root: Path, *, architectures=("LlamaForCausalLM",),
                      with_license=True, with_template=True,
                      with_generation_config=True) -> Path:
    """Create a minimal HF-shaped model directory under root."""
    model_dir = root / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    config = dict(MINIMAL_CONFIG)
    config["architectures"] = list(architectures)
    (model_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    if with_template:
        (model_dir / "tokenizer_config.json").write_text(
            json.dumps(MINIMAL_TOKENIZER_CONFIG, indent=2), encoding="utf-8")

    if with_generation_config:
        (model_dir / "generation_config.json").write_text(
            json.dumps(MINIMAL_GENERATION_CONFIG, indent=2), encoding="utf-8")

    if with_license:
        (model_dir / "LICENSE").write_text(MINIMAL_LICENSE, encoding="utf-8")

    return model_dir


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    """A minimal local HF model directory (no network needed)."""
    return build_model_dir(tmp_path)


@pytest.fixture
def fake_llama_cpp(tmp_path: Path) -> Path:
    """A fake llama.cpp dir whose convert_hf_to_gguf.py prints a known allowlist.

    The script exits 0 and prints two ModelType lines so probe's allow-list
    parser has something real to parse.
    """
    ll = tmp_path / "llama-cpp"
    ll.mkdir()
    script = ll / "convert_hf_to_gguf.py"
    script.write_text(
        "import sys\n"
        "print('ModelType.Llama: LlamaForCausalLM, LlamaEmbeddingModel')\n"
        "print('ModelType.Mistral: MistralForCausalLM')\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    return ll
