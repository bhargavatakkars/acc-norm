# 🎙️ Accent Normalizer

Offline, CPU-only pipeline that converts heavily-accented English speech in a video
to clear, human-sounding audio — without a GPU, without cloud APIs, and without
leaking any data off-device.

**Architecture:** Faster-Whisper ASR → Streamlit HITL validation → Kokoro-ONNX TTS  
**Target hardware:** Intel i5, 16 GB RAM (no dedicated GPU required)

---

## How it works

```
VIDEO ──► Audio Extraction (MoviePy)
              ▼
          Faster-Whisper ASR (INT8, CPU, Silero VAD)
              ▼
          Streamlit UI ──► Human edits transcription chunk-by-chunk
              ▼
          Kokoro-ONNX TTS (82M params, ONNX Runtime)
              ▼
          Phase Vocoder / Silence Padding (temporal alignment)
              ▼
          Video Compositing (MoviePy → libx264 / AAC)
              ▼
          OUTPUT.MP4
```

---

## Prerequisites

### 1 — Install FFmpeg

| Source | Link |
|--------|------|
| BtbN (recommended) | https://github.com/BtbN/FFmpeg-Builds/releases |
| gyan.dev | https://www.gyan.dev/ffmpeg/builds/ |
| Chocolatey | `choco install ffmpeg-full` |
| Winget | `winget install ffmpeg` |

Download `ffmpeg-master-latest-win64-gpl.zip`, extract, and add the `bin\` folder to your `PATH`.

```
# Verify
ffmpeg -version
```

### 2 — Install eSpeak-NG (required by Kokoro TTS)

| Source | Link |
|--------|------|
| GitHub Releases (official) | https://github.com/espeak-ng/espeak-ng/releases |
| Winget | `winget install eSpeak-NG.eSpeak-NG` |
| Chocolatey | `choco install espeak` |

Download and run the latest `espeak-ng-XXXX-x64.msi` installer.

```
# Verify
espeak-ng --version
```

### 3 — Install Python packages

```bash
pip install -r requirements.txt
```

> **Important:** `moviepy==1.0.3` is pinned intentionally. Newer versions removed
> `moviepy.editor` and break audio compositing.

### 4 — Download Kokoro TTS model files

Place both files in `models/kokoro/`:

| File | Size | Official Link | Alternative |
|------|------|---------------|-------------|
| `kokoro-v1.0.onnx` | ~310 MB | [GitHub Releases](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0) | [HF ONNX](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX) |
| `voices-v1.0.bin` | ~14 MB | [GitHub Releases](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0) | [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) |

### 5 — Configure (optional)

```bash
cp .env.example .env
# Edit .env to override paths or tuning parameters
```

### 6 — (Optional) Pre-download Whisper model

```bash
python scripts/download_models.py
```

This also verifies that eSpeak-NG and Kokoro files are in place.

---

## Run

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

---

## Project structure

```
acc-norm/
├── app.py                 ← Streamlit UI (main entry point)
├── audio_extractor.py     ← Stage 1: video → 16 kHz WAV
├── transcriber.py         ← Stage 2: Faster-Whisper ASR + VAD chunking
├── synthesizer.py         ← Stage 4: Kokoro TTS + temporal alignment
├── compositor.py          ← Stage 5: video compositing
├── config.py              ← Centralised configuration (reads .env)
├── requirements.txt
├── .env.example
├── DOWNLOADS.md           ← Detailed download guide with alternatives
├── models/
│   └── kokoro/
│       ├── kokoro-v1.0.onnx     ← download manually
│       └── voices-v1.0.bin      ← download manually
└── scripts/
    └── download_models.py  ← dependency checker / Whisper downloader
```

---

## Key design decisions

| Decision | Reason |
|----------|--------|
| `moviepy==1.0.3` pinned | v2.x removed `moviepy.editor`; breaks all audio compositing |
| INT8 quantisation (Whisper) | 4× speed-up on CPU; uses AVX2 instructions natively in CTranslate2 |
| Sequential model loading | Only one heavy model in RAM at a time — stays within 16 GB budget |
| Phase Vocoder (librosa) | Pitch-preserving time-stretch so the synthesised voice sounds natural |
| Silence padding for slow speakers | Avoids `rate < 0.75` stretches that sound lethargic |
| CompositeAudioClip (MoviePy) | Prevents audio detachment bug in `set_audio()` |
| H.264 + AAC output | Universal playback; `ultrafast` preset minimises CPU load |

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'moviepy.editor'`**  
→ You have moviepy v2.x installed. Run: `pip install "moviepy==1.0.3"`

**`FileNotFoundError: libespeak-ng.dll`**  
→ Install eSpeak-NG and set `PHONEMIZER_ESPEAK_LIBRARY` in `.env`.

**`FileNotFoundError: kokoro-v1.0.onnx`**  
→ Download from https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0

**Slow transcription**  
→ Reduce `WHISPER_MODEL_SIZE` to `tiny.en` in `.env`.

**OOM / system freezing**  
→ Reduce `CPU_THREADS` to 2 and try `tiny.en`.