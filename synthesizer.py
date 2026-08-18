"""
synthesizer.py — Stage 4: High-fidelity neural TTS via Kokoro-ONNX.

Responsibilities:
  1. Set the PHONEMIZER_ESPEAK_LIBRARY env variable so Kokoro can find eSpeak-NG
     offline (no runtime downloads).
  2. Iterate over validated text chunks and synthesise each one to a numpy array.
  3. Apply temporal alignment (Phase Vocoder or silence padding) so the synthesised
     audio fits the original video timing.
  4. Concatenate all aligned chunks with a short crossfade and export a final WAV.

Memory management:
  - The Kokoro model is loaded inside `synthesize_chunks()` and explicitly
    deleted afterwards to free RAM before video compositing.

Python compatibility: 3.6+  (requires Python 3.8+ at runtime due to kokoro-onnx)
"""

import gc
import logging
import os
from pathlib import Path

import librosa
import numpy as np
from pydub import AudioSegment

from config import cfg

logger = logging.getLogger(__name__)

# Sample rate produced by Kokoro (fixed by the model)
KOKORO_SR = 24000


def _configure_espeak():
    """Point the phonemizer library at the offline eSpeak-NG shared library."""
    if cfg.espeak_library:
        os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = cfg.espeak_library
        logger.debug("PHONEMIZER_ESPEAK_LIBRARY = %s", cfg.espeak_library)


def _load_kokoro():
    """
    Import and instantiate the Kokoro model.
    The import is deferred until here so that the eSpeak env-var is set first.
    """
    from kokoro_onnx import Kokoro

    model_path = Path(cfg.kokoro_model_path)
    voices_path = Path(cfg.kokoro_voices_path)

    if not model_path.exists():
        raise FileNotFoundError(
            "Kokoro ONNX model not found at '{}'.\n"
            "Download kokoro-v1.0.onnx from:\n"
            "  https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0\n"
            "and place it in the 'models/kokoro/' directory.".format(model_path)
        )
    if not voices_path.exists():
        raise FileNotFoundError(
            "Kokoro voices file not found at '{}'.\n"
            "Download voices-v1.0.bin from the same release page.".format(voices_path)
        )

    logger.info("Loading Kokoro model from '%s' ...", model_path)
    return Kokoro(str(model_path), str(voices_path))


# ── Temporal alignment helpers ────────────────────────────────────────────────

def _time_stretch(audio, target_duration):
    """
    Stretch *audio* to exactly *target_duration* seconds using the Phase Vocoder.
    rate = synthesised_duration / target_duration (librosa convention).
    """
    synth_duration = len(audio) / KOKORO_SR
    rate = synth_duration / target_duration
    rate = max(rate, 0.1)   # safety clamp
    logger.debug(
        "Phase-vocoder stretch: synth=%.2fs  target=%.2fs  rate=%.3f",
        synth_duration, target_duration, rate,
    )
    stretched = librosa.effects.time_stretch(audio.astype(np.float32), rate=rate)
    return stretched


def _align_to_duration(audio, target_duration):
    """
    Align synthesised *audio* to *target_duration*.

    Strategy (dual-threshold, section 9.2 of the architecture document):
      - synth >= target  -> compress with Phase Vocoder
      - ratio >= threshold -> stretch with Phase Vocoder
      - ratio < threshold  -> natural pace + silence padding (slow-speaker path)
    """
    synth_duration = len(audio) / KOKORO_SR
    ratio = synth_duration / target_duration

    if ratio >= 1.0:
        logger.debug("Compressing chunk (ratio=%.2f)", ratio)
        return _time_stretch(audio, target_duration)

    if ratio >= cfg.slow_speaker_threshold:
        logger.debug("Stretching chunk (ratio=%.2f)", ratio)
        return _time_stretch(audio, target_duration)

    # Slow-speaker path: keep natural pace, pad remainder with silence
    logger.debug(
        "Slow speaker (ratio=%.2f < %.2f): padding with silence.",
        ratio, cfg.slow_speaker_threshold,
    )
    stretched_target = synth_duration / cfg.slow_speaker_threshold
    stretched = _time_stretch(audio, stretched_target)

    pad_samples = max(0, int(target_duration * KOKORO_SR) - len(stretched))
    padded = np.concatenate([stretched, np.zeros(pad_samples, dtype=np.float32)])
    return padded


def _numpy_to_audiosegment(audio):
    """Convert a float32 numpy array at KOKORO_SR to a pydub AudioSegment."""
    audio_int32 = np.clip(audio, -1.0, 1.0)
    audio_int32 = (audio_int32 * (2 ** 31)).astype(np.int32)
    return AudioSegment(
        audio_int32.tobytes(),
        frame_rate=KOKORO_SR,
        sample_width=4,   # 32-bit = 4 bytes
        channels=1,
    )


# ── Public API ────────────────────────────────────────────────────────────────

def synthesize_chunks(chunks, output_wav_path, voice=None, progress_callback=None):
    """
    Synthesise every chunk in *chunks* with Kokoro, apply temporal alignment,
    concatenate with crossfade, and write the master WAV to *output_wav_path*.

    Args:
        chunks: list of dicts with keys 'text', 'start', 'end', 'index'.
        output_wav_path: destination WAV path (str or Path).
        voice: Kokoro voice profile (defaults to cfg.kokoro_voice).
        progress_callback: optional callable(current, total) for UI progress.

    Returns:
        Resolved output Path.
    """
    _configure_espeak()
    kokoro = _load_kokoro()
    voice = voice or cfg.kokoro_voice
    output_wav_path = Path(output_wav_path)
    total = len(chunks)

    final_audio = AudioSegment.empty()

    for i, chunk in enumerate(chunks):
        text = chunk["text"].strip()
        if not text:
            logger.warning("Chunk %d has empty text, skipping.", i)
            continue

        target_duration = chunk["end"] - chunk["start"]
        logger.info(
            "[%d/%d] Synthesising chunk %d (%.2fs): '%s...'",
            i + 1, total, chunk["index"], target_duration, text[:60],
        )

        # ── TTS Synthesis ────────────────────────────────────────────────────
        try:
            samples, sample_rate = kokoro.create(
                text,
                voice=voice,
                speed=1.0,
                lang="en-us",
            )
        except Exception as exc:
            logger.error("TTS failed for chunk %d: %s", chunk["index"], exc)
            samples = np.zeros(int(target_duration * KOKORO_SR), dtype=np.float32)
            sample_rate = KOKORO_SR

        samples = np.asarray(samples, dtype=np.float32)
        if sample_rate != KOKORO_SR:
            samples = librosa.resample(samples, orig_sr=sample_rate, target_sr=KOKORO_SR)

        # ── Temporal alignment ───────────────────────────────────────────────
        aligned = _align_to_duration(samples, target_duration)

        # ── Append with crossfade ────────────────────────────────────────────
        segment = _numpy_to_audiosegment(aligned)
        if len(final_audio) == 0:
            final_audio = segment
        else:
            final_audio = final_audio.append(segment, crossfade=cfg.crossfade_ms)

        if progress_callback:
            progress_callback(i + 1, total)

    # ── Export master WAV ────────────────────────────────────────────────────
    final_audio.export(str(output_wav_path), format="wav")
    logger.info("Master TTS audio written to '%s'", output_wav_path)

    # ── Purge TTS model ──────────────────────────────────────────────────────
    del kokoro
    gc.collect()
    logger.info("TTS model unloaded from memory.")

    return output_wav_path


# ── CLI helper ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if len(sys.argv) < 3:
        print("Usage: python synthesizer.py <chunks.json> <output.wav>")
        sys.exit(1)

    with open(sys.argv[1], encoding="utf-8") as f:
        raw_chunks = json.load(f)

    synthesize_chunks(raw_chunks, sys.argv[2])
