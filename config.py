"""
config.py — Central configuration loader for the Accent Normalizer.

Reads from .env (or environment variables) and exposes a single `cfg` object
used by every other module.

Python compatibility: 3.6+
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


def _env_int(key: str, default: int) -> int:
    try:
        return int(_env(key, str(default)))
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(_env(key, str(default)))
    except ValueError:
        return default


class Config(object):
    """Central configuration — reads from environment / .env file."""

    def __init__(self):
        # ── Whisper ASR ──────────────────────────────────────────────────────
        self.whisper_model_size = _env("WHISPER_MODEL_SIZE", "base.en")
        self.whisper_model_path = _env("WHISPER_MODEL_PATH", "")

        # ── Kokoro TTS ───────────────────────────────────────────────────────
        self.kokoro_model_path = _env("KOKORO_MODEL_PATH", "models/kokoro/kokoro-v1.0.onnx")
        self.kokoro_voices_path = _env("KOKORO_VOICES_PATH", "models/kokoro/voices-v1.0.bin")
        self.kokoro_voice = _env("KOKORO_VOICE", "am_adam")

        # ── eSpeak-NG ────────────────────────────────────────────────────────
        self.espeak_library = _env(
            "PHONEMIZER_ESPEAK_LIBRARY",
            r"C:\Program Files\eSpeak NG\libespeak-ng.dll",
        )

        # ── Hardware ─────────────────────────────────────────────────────────
        self.cpu_threads = _env_int("CPU_THREADS", 4)

        # ── Pipeline ─────────────────────────────────────────────────────────
        self.target_chunk_duration = _env_float("TARGET_CHUNK_DURATION", 6.0)
        self.vad_min_silence_ms = _env_int("VAD_MIN_SILENCE_MS", 500)
        self.slow_speaker_threshold = _env_float("SLOW_SPEAKER_THRESHOLD", 0.75)
        self.crossfade_ms = _env_int("CROSSFADE_MS", 15)

        # ── Paths ────────────────────────────────────────────────────────────
        self.temp_dir = Path(_env("TEMP_DIR", ".temp"))
        self.output_dir = Path(_env("OUTPUT_DIR", "output"))

    def ensure_dirs(self):
        """Create working directories if they do not exist."""
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def whisper_model_id(self):
        """Return either the local path (if set) or the HF model size string."""
        return self.whisper_model_path if self.whisper_model_path else self.whisper_model_size


cfg = Config()
cfg.ensure_dirs()
