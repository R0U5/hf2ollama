"""Regression test: raw engine output must not be parsed as rich markup.

Bug: _stream_subprocess printed converter lines with console.print(line) --
rich parses [INST], [btn] etc. as markup tags. llama.cpp prints chat-template
fragments containing [INST] during conversion, which raised MarkupError
mid-run, killed the streaming, and left a truncated/empty GGUF behind.
"""

from __future__ import annotations

import io
from pathlib import Path

from rich.console import Console

from hf2ollama.pipeline import _stream_subprocess


def test_stream_survives_markup_lookalikes(tmp_path: Path, monkeypatch):
    """Lines containing rich-tag-lookalikes must print verbatim, not raise."""
    seen: list[str] = []

    class FakeConsole:
        def print(self, text, **kw):
            seen.append((text, kw))

    fake = FakeConsole()
    monkeypatch.setattr("hf2ollama.pipeline.console", fake)

    class FakeProc:
        def __init__(self):
            self.stdout = io.StringIO(
                "llama_model_loader: loading\n"
                "chat_template: [INST] <<SYS>> [/INST]\n"
                "wrote /tmp/out.gguf\n"
            )
            self.returncode = 0

        def wait(self):
            return 0

    monkeypatch.setattr(
        "hf2ollama.pipeline.subprocess.Popen", lambda *a, **k: FakeProc()
    )

    _stream_subprocess(["convert"], tmp_path, "convert_hf_to_gguf.py")

    joined = "".join(t for t, _ in seen)
    assert "[INST]" in joined  # text survived verbatim
    # every engine line printed with markup disabled
    for text, kw in seen:
        assert kw.get("markup") is False
