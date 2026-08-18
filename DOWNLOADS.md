# 📦 Required Assets — Download Guide

This file lists every external binary and model file required by the Accent Normalizer,
along with **official** and **alternative** download links for each one.

---

## 1. FFmpeg (Static Win64 Binary)

> Used by MoviePy for all audio/video demultiplexing and compositing.

| | Link |
|---|---|
| **Official (BtbN — Recommended)** | https://github.com/BtbN/FFmpeg-Builds/releases |
| **Official ffmpeg.org page** | https://ffmpeg.org/download.html#build-windows |
| **Alternative 1 — gyan.dev** | https://www.gyan.dev/ffmpeg/builds/ |
| **Alternative 2 — Chocolatey** | `choco install ffmpeg-full` (CLI, requires Chocolatey) |
| **Alternative 3 — Winget** | `winget install ffmpeg` (built-in Windows package manager) |

### What to download
- From BtbN releases, pick the latest **`ffmpeg-master-latest-win64-gpl.zip`**
- Extract it and add `<extracted_folder>\bin` to your system **PATH**

---

## 2. Faster-Whisper Model Files (CTranslate2 format - base.en)

> ASR engine. The `faster-whisper` Python library downloads these automatically from
> Hugging Face on first run. For offline/firewall-blocked environments, download manually.

| | Link |
|---|---|
| **Official — Hugging Face (auto-download)** | https://huggingface.co/Systran/faster-whisper-base.en |
| **Alternative — HF Mirror** | https://hf-mirror.com/Systran/faster-whisper-base.en |
| **Alternative — Direct download script** | See `scripts/download_models.py` in this repo |

### Files needed (inside the model folder)
```
model.bin
config.json
tokenizer.json
vocabulary.txt
```

Place the folder at `models/faster-whisper-base.en/` or set `WHISPER_MODEL_PATH` env var.

---

## 3. Kokoro TTS Model Files

> Neural TTS engine (ONNX). Two files required.

| File | Size |
|---|---|
| `kokoro-v1.0.onnx` | ~310 MB |
| `voices-v1.0.bin` | ~14 MB |

| | Link |
|---|---|
| **Official — GitHub Releases** | https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0 |
| **Official — PyPI package page** | https://pypi.org/project/kokoro-onnx/ |
| **Alternative 1 — Hugging Face hexgrad** | https://huggingface.co/hexgrad/Kokoro-82M |
| **Alternative 2 — HF ONNX variant** | https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX |

Place both files at `models/kokoro/` or set `KOKORO_MODEL_PATH` / `KOKORO_VOICES_PATH`.

### Optional quantized variants
| File | Size | Note |
|---|---|---|
| `kokoro-v1.0.fp16.onnx` | ~155 MB | Half-precision, faster on modern CPUs |
| `kokoro-v1.0.int8.onnx` | ~80 MB | Smallest; slight quality tradeoff |

---

## 4. eSpeak-NG (Phonemizer Backend for Kokoro TTS)

> Must be installed system-wide (not a Python package).

| | Link |
|---|---|
| **Official — GitHub Releases** | https://github.com/espeak-ng/espeak-ng/releases |
| **Alternative 1 — Winget** | `winget install eSpeak-NG.eSpeak-NG` |
| **Alternative 2 — Chocolatey** | `choco install espeak` |

### What to download (Windows)
- Download the latest **`espeak-ng-XXXX-x64.msi`** from the releases page
- Run it (installs to `C:\Program Files\eSpeak NG\` by default)
- DLL path: `C:\Program Files\eSpeak NG\libespeak-ng.dll`
- Override via `PHONEMIZER_ESPEAK_LIBRARY` env variable or the Streamlit sidebar.

---

## Quick Setup Checklist

```
[ ] 1. Install FFmpeg and add to PATH  →  test: ffmpeg -version
[ ] 2. Install Python packages         →  pip install -r requirements.txt
[ ] 3. Download Kokoro model files into models/kokoro/
           kokoro-v1.0.onnx
           voices-v1.0.bin
[ ] 4. Install eSpeak-NG (system MSI)  →  test: espeak-ng --version
[ ] 5. (Optional) Pre-download Whisper model
           python scripts/download_models.py
```
