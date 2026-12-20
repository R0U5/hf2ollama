# hf2ollama Windows packaging

This directory contains the reusable `oneclick-installer` packaging for
hf2ollama: a per-user, no-elevation Inno Setup installer, a native Go console
launcher, a PyInstaller one-dir bundle, pinned GitHub Actions release CI, and
`build.ps1` / `validate.ps1`.

## Layout

```
packaging/
  project.json              name, version, AppId, icon, accent, runtime paths
  app.spec                  PyInstaller one-dir spec (console app)
  _entry.py                 PyInstaller entry that calls hf2ollama.cli:main
  launcher.go               native console launcher (mutex, logs, --selftest)
  make_assets.py            generates hf2ollama.ico + 164x314/55x55/110x110 wizard PNGs
  build.ps1                 assets -> PyInstaller -> Go launcher -> version.json -> Inno -> validate
  installer.iss             per-user Inno Setup script (PrivilegesRequired=lowest)
  validate.ps1              static acceptance checks; -Installed for a live install
  README.packaging.md       this file
  README.txt                user-facing installer readme (llama.cpp/Ollama requirements)
  assets/                   generated icon/wizard images (regenerate with make_assets.py)
```

## Build

From the repo root (PowerShell):

```
pwsh packaging/build.ps1 -Version 0.1.0
```

`build.ps1`:

1. runs `make_assets.py` (accent + optional icon source),
2. builds the PyInstaller one-dir app to `packaging/dist/app/hf2ollama-app.exe`,
3. builds the Go launcher `packaging/dist/hf2ollama.exe` and runs `--selftest`,
4. writes `packaging/dist/version.json` and copies README/LICENSE/README.txt,
5. compiles `packaging/installer.iss` with Inno Setup 6 to
   `packaging/Output/hf2ollama-Setup-<version>.exe`,
6. runs `validate.ps1` (all checks must pass).

Useful switches: `-SkipPayload`, `-SkipInstaller`, `-SkipValidate`.

## Installer contract

- Per-user install under `%LOCALAPPDATA%\Programs\hf2ollama`; no UAC.
- `UsePreviousAppDir=yes` and the same AppId for in-place upgrades.
- `CloseApplications=yes` / `restartreplace` so upgrades close the app.
- `SetupLogging=yes`, silent `/VERYSILENT` support, no hard-coded silent flag.
- `%LOCALAPPDATA%\hf2ollama\logs` is writable runtime data and is preserved by
  uninstall. The app's own model/output paths are chosen on the command line.
- Uninstall removes program files, Start Menu entry, and the uninstaller; it
  never touches `%LOCALAPPDATA%\hf2ollama`.
- Signing hook is present but disabled by default; releases are unsigned until
  a certificate is configured. SmartScreen users see a warning.

## Assets

Only Evol-Eye and satisfactory-seed-generator ship real icons. hf2ollama gets a
generated blue rounded-square "h" mark and matching wizard images. Replace the
generated icon with a 512px PNG (or an existing `.ico`) and set
`packaging/project.json` `icon_source` to that repo-relative path; `build.ps1`
passes it to `make_assets.py`. The wizard images follow the accent.

## Release

Push a `v*` tag (e.g. `v0.1.1`). `.github/workflows/release.yml` validates the
tag, installs dev dependencies, runs the pytest suite, installs Inno Setup,
builds, writes `SHA256SUMS.txt`, and publishes the installer. All third-party
Actions are pinned to full commit SHAs with `contents: write` only.

## Tests

```
python -m pip install -e ".[dev]"
python -m pytest -q
```

The suite covers modelfile naming, state fingerprinting, probe temp cleanup and
failure marking, fp16 cleanup, converter-interpreter selection, and ollama
create error semantics. It is unit-level; it does not run llama.cpp or a real
Ollama server (not available on the Linux build box). Windows runtime validation
is done by the maintainer on a Windows host/VM.

## Known gaps / notes

- The build box is Linux; Go and Windows Inno Setup are not available there.
  The launcher is built and `--selftest` run on Windows by the maintainer.
- The app does not bundle llama.cpp or Ollama; the installer README explains
  how to supply `--llama-cpp-dir` and what happens when Ollama is missing.
- No clean Windows VM gate yet; host validation plus a documented manual VM
  checklist is the current acceptance.