hf2ollama - installer readme
===========================

hf2ollama converts Hugging Face models to GGUF and registers them as Ollama
models. It is a command-line tool; this installer adds the console launcher to
the Start Menu and creates no background service.

Requirements
------------
- Windows 10 or 11 (64-bit)
- Ollama installed and running (https://ollama.com)
- llama.cpp built with convert_hf_to_gguf.py and llama-quantize. hf2ollama
  does not bundle llama.cpp. Pass --llama-cpp-dir <path> when the converter
  and quantize tool are not in the usual location.
- An Hugging Face token for gated/private models (HF_TOKEN or --hf-token).
- If conversion fails because llama.cpp's converter Python lacks torch, pass
  --convert-python <python-with-torch>; hf2ollama otherwise uses its own
  interpreter.
- Windows SmartScreen may warn that an unsigned app downloaded from the
  internet is not commonly known. Choose More info -> Run anyway if you trust
  the release. The release is signed only when a certificate is supplied.

Quick start
-----------
  hf2ollama --version
  hf2ollama --help
  hf2ollama owner/model-name --quant q4_K_M --output-dir C:\models\hf2ollama
  hf2ollama owner/model-name --quant f16 --output-dir C:\models\hf2ollama

The first run downloads the model weights and writes the GGUF to
--output-dir. Use --keep-fp16 to retain the intermediate fp16 GGUF; it is
removed by default when a quantized model is produced.

Ollama
------
After a successful run, hf2ollama registers the model with Ollama using
"ollama create". If Ollama is not installed, the tool still produces the GGUF
and reports that registration was skipped; install Ollama and rerun or use the
Modelfile it reports.

Logs
----
Launcher log: %LOCALAPPDATA%\hf2ollama\logs\launcher.log
Run hf2ollama --help for CLI-specific options. When the launcher cannot start
the app it shows a dialog and writes the detail to the launcher log.

Uninstall
---------
Use Settings -> Apps -> Installed apps -> hf2ollama -> Uninstall. The
installer removes the program files and Start Menu entry. It intentionally
preserves %LOCALAPPDATA%\hf2ollama (logs and any user data); delete that folder
manually if you want a clean removal.

Data locations
--------------
Install: %LOCALAPPDATA%\Programs\hf2ollama (per-user, no admin rights)
Logs:    %LOCALAPPDATA%\hf2ollama\logs
Model/output paths are chosen on the command line, not installed.

License
-------
See LICENSE in the repository.