# hf2ollama Windows validation checklist

This is the manual gate for the packaged build. The Linux build box can produce
the PyInstaller bundle and cross-compile the Go launcher, but it cannot run
Inno Setup or Windows runtime checks. Use a Windows 10/11 x64 host or VM.

## Prerequisites

- Windows 10/11 x64, no admin required for the per-user install.
- Inno Setup 6 (`winget install JRSoftware.InnoSetup`).
- Go 1.22+ and Python 3.11+ on PATH for the build.
- Optional clean VM for the true first-run test; otherwise use a fresh
  `%LOCALAPPDATA%`/`%APPDATA%` profile or a VM.

## Build

From the repo root:

```
pwsh packaging/build.ps1 -Version 0.1.0
```

Expected:

1. assets generated (ICO 16-256, wizard 164x314/55x55/110x110),
2. PyInstaller one-dir app at `packaging/dist/app/hf2ollama-app.exe`,
3. Go launcher `packaging/dist/hf2ollama.exe`, `--selftest` 7/7 exit 0,
4. `packaging/dist/version.json` and docs copied,
5. Inno Setup produces `packaging/Output/hf2ollama-Setup-0.1.0.exe`,
6. `packaging/validate.ps1 -Version 0.1.0` all checks pass.

If any stage fails, stop and fix before installing; do not test a partial build.

## Install (silent)

Use Inno's silent switch:

```
packaging/Output\hf2ollama-Setup-0.1.0.exe /VERYSILENT /LOG="%TEMP%\hf2ollama-install.log"
```

Check:

- exit 0, no UAC prompt,
- `%LOCALAPPDATA%\Programs\hf2ollama\hf2ollama.exe` and
  `app\hf2ollama-app.exe` exist,
- `version.json` says 0.1.0,
- Start Menu shortcut `hf2ollama` exists,
- uninstaller `unins000.exe` exists,
- `%LOCALAPPDATA%\hf2ollama\logs` is writable.

## First run

```
hf2ollama --version
hf2ollama --help
```

Expected: version/help exit 0; the launcher passes args through; launcher log
appears at `%LOCALAPPDATA%\hf2ollama\logs\launcher.log`. A missing llama.cpp
or Ollama install should produce a clear error/warning, not a crash dialog.

## Upgrade

Build `0.1.1`, install it over `0.1.0` with the same silent switches. Check:

- exit 0, no duplicate install, same AppId,
- `version.json`/launcher report 0.1.1,
- app files replaced in place,
- `%LOCALAPPDATA%\hf2ollama\logs` and any user data preserved,
- Start Menu entry still points at the new install.

## Uninstall

```
packaging/Output\unins000.exe /VERYSILENT /LOG="%TEMP%\hf2ollama-uninstall.log"
```

Check:

- exit 0,
- install dir and Start Menu entry removed,
- `%LOCALAPPDATA%\hf2ollama` (logs) preserved by design,
- uninstaller removed with the app.

## Failure paths

- Missing llama.cpp: clear error naming `--llama-cpp-dir`; no partial final GGUF.
- Missing Ollama: GGUF/Modelfile still produced; registration skipped/warned.
- `ollama create` non-zero: command exits 1, but GGUF/Modelfile remain.
- Invalid quant/failed quantize: exits non-zero, no fake success.
- Upgrading over a running app: `CloseApplications`/`restartreplace` closes it.

## Known gaps

- Installer is unsigned until a certificate is configured; SmartScreen may warn.
- Clean-VM first run is the only untested part on this build box; record the
  result here if it differs from the host.