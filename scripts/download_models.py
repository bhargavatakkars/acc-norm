"""
scripts/download_models.py -- Offline model pre-fetcher.

Downloads the Faster-Whisper (base.en) model files from Hugging Face into
'models/faster-whisper-base.en/' so the app can run fully offline afterwards.

Usage:
    python scripts/download_models.py

The Kokoro ONNX files must be downloaded manually from GitHub releases
(see DOWNLOADS.md) because they are binary assets, not HF model repos.

Python compatibility: 3.6+
"""

import subprocess
import sys
from pathlib import Path

# Allow running from the scripts/ subdirectory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import cfg  # noqa: E402


def download_whisper_model():
    """Download the Faster-Whisper base.en model to the local models directory."""
    from faster_whisper import download_model

    dest = Path("models") / ("faster-whisper-" + cfg.whisper_model_size)
    dest.mkdir(parents=True, exist_ok=True)
    print("[*] Downloading '{}' -> {} ...".format(cfg.whisper_model_size, dest.resolve()))
    model_dir = download_model(cfg.whisper_model_size, output_dir=str(dest))
    print("[OK] Model saved to: {}".format(model_dir))
    print()
    print(
        "Tip: Set WHISPER_MODEL_PATH in your .env to the above path so the app\n"
        "     uses the local copy instead of downloading again."
    )


def check_kokoro():
    """Verify that Kokoro model files exist at the configured paths."""
    onnx = Path(cfg.kokoro_model_path)
    voices = Path(cfg.kokoro_voices_path)
    missing = []
    if not onnx.exists():
        missing.append(str(onnx))
    if not voices.exists():
        missing.append(str(voices))

    if missing:
        print("[!] Kokoro model files NOT found:")
        for m in missing:
            print("    {}".format(m))
        print()
        print("    Download them from:")
        print("    https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0")
        print()
        print("    Alternative (Hugging Face):")
        print("    https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX")
    else:
        print("[OK] Kokoro ONNX model: {}".format(onnx))
        print("[OK] Kokoro voices:     {}".format(voices))


def check_espeak():
    """Verify eSpeak-NG is available."""
    try:
        result = subprocess.run(
            ["espeak-ng", "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=5,
        )
        output = (result.stdout or result.stderr or b"").decode("utf-8", errors="replace").strip()
        print("[OK] eSpeak-NG found: {}".format(output))
    except (FileNotFoundError, subprocess.TimeoutExpired):
        print("[!] eSpeak-NG NOT found on PATH.")
        print("    Download: https://github.com/espeak-ng/espeak-ng/releases")
        print("    Windows:  winget install eSpeak-NG.eSpeak-NG")


if __name__ == "__main__":
    print("=" * 60)
    print("  Accent Normalizer -- Model / Dependency Checker")
    print("=" * 60)
    print()

    check_espeak()
    print()
    check_kokoro()
    print()

    answer = input("Download Faster-Whisper model now? [y/N] ").strip().lower()
    if answer == "y":
        download_whisper_model()
    else:
        print("Skipped. The app will auto-download on first run if PATH is available.")
