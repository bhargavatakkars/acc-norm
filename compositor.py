"""
compositor.py — Stage 5: Final video compositing.

Replaces the original audio track in the source video with the master TTS
WAV and encodes the result to H.264/AAC MP4 for maximum compatibility.

Uses moviepy==1.0.3 with CompositeAudioClip to avoid the set_audio() detachment
bug documented in section 10.2 of the architecture paper.

Python compatibility: 3.6+
"""

import logging
from pathlib import Path

from moviepy.editor import AudioFileClip, CompositeAudioClip, VideoFileClip

from config import cfg

logger = logging.getLogger(__name__)


def composite_video(original_video_path, tts_audio_path, output_video_path,
                    progress_callback=None):
    """
    Multiplex *tts_audio_path* into *original_video_path* and write the result
    to *output_video_path*.

    Args:
        original_video_path: source video file (str or Path).
        tts_audio_path: master WAV produced by synthesizer.synthesize_chunks().
        output_video_path: destination MP4 path (str or Path).
        progress_callback: optional callable for UI progress updates.

    Returns:
        Resolved output Path.
    """
    original_video_path = Path(original_video_path)
    tts_audio_path = Path(tts_audio_path)
    output_video_path = Path(output_video_path)

    logger.info(
        "Compositing '%s' + '%s' -> '%s'",
        original_video_path, tts_audio_path, output_video_path,
    )

    video_clip = VideoFileClip(str(original_video_path))
    new_audio_clip = AudioFileClip(str(tts_audio_path))

    # CompositeAudioClip wrapping avoids the set_audio() object-reference bug
    composite_audio = CompositeAudioClip([new_audio_clip])
    final_video = video_clip.set_audio(composite_audio)

    logger.info("Encoding output video (libx264 / aac, preset=ultrafast) ...")
    final_video.write_videofile(
        str(output_video_path),
        codec="libx264",
        audio_codec="aac",
        fps=video_clip.fps,
        threads=cfg.cpu_threads,
        preset="ultrafast",
        logger=None,
    )

    new_audio_clip.close()
    video_clip.close()

    logger.info("Video compositing complete: '%s'", output_video_path)
    return output_video_path


# ── CLI helper ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if len(sys.argv) < 4:
        print("Usage: python compositor.py <input_video> <tts_audio.wav> <output.mp4>")
        sys.exit(1)

    composite_video(sys.argv[1], sys.argv[2], sys.argv[3])
