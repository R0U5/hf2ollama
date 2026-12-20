# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for hf2ollama (onedir). Run from packaging/ via build.ps1.
# Paths derive from SPECPATH (the directory holding this spec), never CWD.

import os

PACKAGING_DIR = os.path.abspath(SPECPATH)
REPO_ROOT = os.path.dirname(PACKAGING_DIR)
ENTRY = os.path.join(PACKAGING_DIR, "_entry.py")
ICON = os.path.join(PACKAGING_DIR, "assets", "hf2ollama.ico")

datas = []
for name in ("README.md", "LICENSE"):
    path = os.path.join(REPO_ROOT, name)
    if os.path.exists(path):
        datas.append((path, "."))

hiddenimports = [
    "huggingface_hub",
    "huggingface_hub.hf_api",
    "huggingface_hub.utils",
    "requests",
    "rich",
    "tqdm",
    "appdirs",
]

a = Analysis(
    [ENTRY],
    pathex=[os.path.join(REPO_ROOT, "src"), REPO_ROOT],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="hf2ollama-app",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    icon=ICON if os.path.exists(ICON) else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="app",
)