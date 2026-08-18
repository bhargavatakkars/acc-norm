"""
transcriber.py — Stage 2: Asynchronous Speech-to-Text + VAD-aware chunking.

Loads Faster-Whisper with INT8 quantisation, transcribes the audio with the
built-in Silero VAD filter enabled, and groups the raw segments into chunks
that are approximately `cfg.target_chunk_duration` seconds long, always
splitting on a silence boundary.

Memory management:
  - The WhisperModel is created inside `transcribe()` and immediately deleted
    after use so that RAM is freed before the TTS stage loads.

Python compatibility: 3.6+  (requires Python 3.9+ at runtime due to faster-whisper)
"""

import gc
import logging
from pathlib import Path

from faster_whisper import WhisperModel

from config import cfg

logger = logging.getLogger(__name__)


class Chunk(object):
    """A semantically complete audio-text chunk."""

    def __init__(self, index, start, end, text):
        self.index = index
        self.start = start    # seconds
        self.end = end        # seconds
        self.text = text

    @property
    def duration(self):
        return self.end - self.start

    def to_dict(self):
        return {
            "index": self.index,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "text": self.text,
        }

    def __repr__(self):
        return "Chunk(index={}, start={:.2f}, end={:.2f}, text='{}')".format(
            self.index, self.start, self.end, self.text[:40]
        )


def transcribe(audio_path):
    """
    Transcribe *audio_path* and return a list of semantically grouped Chunks.

    The model is loaded, used, and **garbage-collected** within this function
    to keep peak RAM below the 16 GB budget.

    Returns:
        List of Chunk objects.
    """
    audio_path = Path(audio_path)
    logger.info("Loading Faster-Whisper model '%s' ...", cfg.whisper_model_id)

    model = WhisperModel(
        cfg.whisper_model_id,
        device="cpu",
        compute_type="int8",
        cpu_threads=cfg.cpu_threads,
    )

    logger.info("Transcribing '%s' with VAD filter ...", audio_path)
    raw_segments, info = model.transcribe(
        str(audio_path),
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=cfg.vad_min_silence_ms),
        language="en",
        beam_size=5,
        best_of=5,
    )

    logger.info(
        "Detected language '%s' (probability %.2f)",
        info.language,
        info.language_probability,
    )

    # Materialise the lazy generator into a list while the model is alive
    segments = list(raw_segments)
    logger.info("Raw segments: %d", len(segments))

    # ── Purge the ASR model from RAM ─────────────────────────────────────────
    del model
    gc.collect()
    logger.info("ASR model unloaded from memory.")

    # ── Group segments into target-duration chunks ────────────────────────────
    chunks = _group_into_chunks(segments)
    logger.info("Produced %d semantic chunks.", len(chunks))
    return chunks


def _group_into_chunks(segments):
    """
    Accumulate raw Faster-Whisper segments into Chunks of approximately
    `cfg.target_chunk_duration` seconds. A new chunk is started whenever
    the accumulated duration exceeds the target AND the current segment
    represents a natural silence boundary.
    """
    target = cfg.target_chunk_duration
    chunks = []
    current_texts = []
    current_start = 0.0
    current_end = 0.0
    current_duration = 0.0
    chunk_idx = 0

    def flush(idx):
        text = " ".join(current_texts).strip()
        if text:
            chunks.append(Chunk(index=idx, start=current_start, end=current_end, text=text))

    for i, seg in enumerate(segments):
        seg_duration = seg.end - seg.start
        seg_text = seg.text.strip()

        if not seg_text:
            continue

        # Initialise a new chunk
        if not current_texts:
            current_start = seg.start

        current_texts.append(seg_text)
        current_end = seg.end
        current_duration += seg_duration

        # Decide whether to cut here
        is_last = i == len(segments) - 1
        next_seg = segments[i + 1] if not is_last else None
        has_silence_after = is_last or (next_seg is not None and next_seg.start > seg.end + 0.1)

        if current_duration >= target and has_silence_after:
            flush(chunk_idx)
            chunk_idx += 1
            current_texts = []
            current_duration = 0.0

    # Flush any remaining text
    if current_texts:
        flush(chunk_idx)

    return chunks


# ── CLI helper ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if len(sys.argv) < 2:
        print("Usage: python transcriber.py <audio.wav>")
        sys.exit(1)

    result = transcribe(sys.argv[1])
    print(json.dumps([c.to_dict() for c in result], indent=2, ensure_ascii=False))
