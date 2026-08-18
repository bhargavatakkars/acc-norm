"""
audio_extractor.py — Stage 1: Media demultiplexing.

Extracts the audio track from a video file and exports it as a
16 kHz, 16-bit, mono WAV file optimised for Whisper ASR.

Uses moviepy==1.0.3 (the stable release with moviepy.editor namespace).

Python compatibility: 3.6+
"""

import logging
from pathlib import Path

from moviepy.editor import VideoFileClip

from config import cfg

logger = logging.getLogger(__name__)


def extract_audio(video_path, output_audio_path):
    """
    Demultiplex *video_path* and write a 16 kHz / 16-bit mono WAV to
    *output_audio_path*.

    Returns the resolved output path.
    """
    video_path = Path(video_path)
    output_audio_path = Path(output_audio_path)

    logger.info("Extracting audio from '%s' -> '%s'", video_path, output_audio_path)

    video_clip = VideoFileClip(str(video_path))
    audio_clip = video_clip.audio

    if audio_clip is None:
        video_clip.close()
        raise ValueError("Video file '{}' contains no audio track.".format(video_path))

    audio_clip.write_audiofile(
        str(output_audio_path),
        fps=16000,         # Whisper's native sample rate
        nbytes=2,          # 16-bit PCM
        codec="pcm_s16le",
        logger=None,       # suppress moviepy progress bars
    )

    audio_clip.close()
    video_clip.close()

    logger.info("Audio extraction complete: %s", output_audio_path)
    return output_audio_path


def get_video_duration(video_path):
    """Return the total duration (seconds) of a video without keeping it open."""
    video_path = Path(video_path)
    clip = VideoFileClip(str(video_path))
    duration = clip.duration
    clip.close()
    return duration


# ── CLI helper ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python audio_extractor.py <input_video> <output_wav>")
        sys.exit(1)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    extract_audio(sys.argv[1], sys.argv[2])
