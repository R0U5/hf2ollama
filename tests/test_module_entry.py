"""Regression: `python -m hf2ollama.cli --version` must actually run main().

Bug #9 (2026-12-28): cli.py had no `if __name__ == "__main__"` guard, so
module invocation defined everything and exited 0 without calling main()
— a silent no-op that made subprocess-driven callers (forge's
PackageAdapter CLI fallback) see success with zero work done.
"""

from __future__ import annotations

import subprocess
import sys


def test_module_invocation_runs_main():
    r = subprocess.run(
        [sys.executable, "-m", "hf2ollama.cli", "--version"],
        capture_output=True, text=True, timeout=60,
    )
    assert r.returncode == 0
    assert "hf2ollama" in (r.stdout + r.stderr)
