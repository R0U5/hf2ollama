"""PyInstaller entry point for hf2ollama.

Kept separate from cli.py so the bundle's console entry always calls the
packaged console script target, even if the CLI changes its __main__ guard.
"""

import sys

from hf2ollama.cli import main


if __name__ == "__main__":
    sys.exit(main())