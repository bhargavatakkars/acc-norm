"""
app.py -- Streamlit HITL Accent Normalizer UI.

Pipeline state machine (Streamlit session_state driven):
  STAGE_UPLOAD      -> user uploads a video
  STAGE_TRANSCRIBE  -> ASR + chunking (one-time, cached in session_state)
  STAGE_VALIDATE    -> user edits transcription in st.data_editor
  STAGE_SYNTHESIZE  -> TTS + temporal alignment + compositing
  STAGE_DONE        -> download the finished video

Run with:
    streamlit run app.py

Python compatibility: code syntax is 3.6+, but Streamlit itself requires 3.8+.
See PYTHON_COMPAT.md for how to get Python 3.10 without admin rights.
"""

import gc
import logging
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import streamlit as st

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Accent Normalizer",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from config import cfg  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(module)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Stage constants
# ─────────────────────────────────────────────────────────────────────────────
STAGE_UPLOAD = "upload"
STAGE_TRANSCRIBE = "transcribe"
STAGE_VALIDATE = "validate"
STAGE_SYNTHESIZE = "synthesize"
STAGE_DONE = "done"

# ─────────────────────────────────────────────────────────────────────────────
# Session state initialisation
# ─────────────────────────────────────────────────────────────────────────────

def _init_state() -> None:
    defaults = {
        "stage": STAGE_UPLOAD,
        "session_id": str(uuid.uuid4())[:8],
        "video_path": None,         # Path to the saved upload
        "audio_path": None,         # 16 kHz WAV extracted from video
        "chunks": [],               # List[dict] from transcriber
        "edited_chunks": [],        # User-edited version of chunks
        "tts_audio_path": None,     # Master TTS WAV
        "output_video_path": None,  # Final composited MP4
        "transcription_done": False,
        "synthesis_done": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _work_dir() -> Path:
    """Persistent working directory for this session."""
    d = cfg.temp_dir / st.session_state["session_id"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save_upload(uploaded_file) -> Path:
    dest = _work_dir() / uploaded_file.name
    with open(dest, "wb") as f:
        f.write(uploaded_file.read())
    return dest


def _chunks_to_df(chunks: List[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Segment": c["index"] + 1,
                "Start (s)": round(c["start"], 2),
                "End (s)": round(c["end"], 2),
                "Duration (s)": round(c["end"] - c["start"], 2),
                "Transcribed Text": c["text"],
            }
            for c in chunks
        ]
    )


def _df_to_chunks(df: pd.DataFrame, original_chunks: List[dict]) -> List[dict]:
    """Merge edited DataFrame rows back into the chunk dicts."""
    updated = []
    for i, (_, row) in enumerate(df.iterrows()):
        base = original_chunks[i].copy()
        base["text"] = str(row["Transcribed Text"]).strip()
        updated.append(base)
    return updated


def _extract_chunk_audio(audio_path: Path, start: float, end: float) -> bytes:
    """
    Cut a slice [start, end] from the WAV and return raw WAV bytes for st.audio.
    Uses pydub to avoid loading the full librosa stack here.
    """
    from pydub import AudioSegment  # noqa: PLC0415

    audio = AudioSegment.from_wav(str(audio_path))
    chunk = audio[int(start * 1000): int(end * 1000)]
    buf = chunk.export(format="wav")
    return buf.read()


# ─────────────────────────────────────────────────────────────────────────────
# CSS / Styling
# ─────────────────────────────────────────────────────────────────────────────

CUSTOM_CSS = """
<style>
/* ── Google Font ────────────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Dark gradient background ────────────────────────────────────────────── */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #141427 50%, #0f0c29 100%);
    color: #e2e8f0;
}

/* ── Sidebar ─────────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.04);
    border-right: 1px solid rgba(255,255,255,0.08);
}

/* ── Cards ───────────────────────────────────────────────────────────────── */
.card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
    backdrop-filter: blur(12px);
}

/* ── Stage badge ─────────────────────────────────────────────────────────── */
.stage-badge {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.stage-upload   { background: rgba(99,102,241,0.25); color: #a5b4fc; border: 1px solid #6366f1; }
.stage-transcribe { background: rgba(245,158,11,0.20); color: #fcd34d; border: 1px solid #f59e0b; }
.stage-validate { background: rgba(16,185,129,0.20); color: #6ee7b7; border: 1px solid #10b981; }
.stage-synthesize { background: rgba(239,68,68,0.20); color: #fca5a5; border: 1px solid #ef4444; }
.stage-done     { background: rgba(34,197,94,0.25); color: #86efac; border: 1px solid #22c55e; }

/* ── Accent gradient title ───────────────────────────────────────────────── */
.gradient-title {
    background: linear-gradient(90deg, #818cf8, #c084fc, #fb7185);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 2.4rem;
    font-weight: 700;
    margin: 0;
}

/* ── Chunk preview row ───────────────────────────────────────────────────── */
.chunk-row {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.6rem;
}

/* ── Data editor dark override ───────────────────────────────────────────── */
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}

/* ── Progress steps ──────────────────────────────────────────────────────── */
.step-indicator {
    display: flex;
    gap: 8px;
    align-items: center;
    margin-bottom: 1rem;
}
.step-dot {
    width: 10px; height: 10px;
    border-radius: 50%;
    background: rgba(255,255,255,0.15);
}
.step-dot.active  { background: #818cf8; }
.step-dot.done    { background: #22c55e; }

/* ── Buttons ─────────────────────────────────────────────────────────────── */
[data-testid="baseButton-primary"] {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em !important;
    transition: opacity 0.2s ease !important;
}
[data-testid="baseButton-primary"]:hover {
    opacity: 0.88 !important;
}

/* ── Metric cards ────────────────────────────────────────────────────────── */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.05);
    border-radius: 12px;
    padding: 0.8rem 1rem;
    border: 1px solid rgba(255,255,255,0.08);
}

/* ── Audio player ────────────────────────────────────────────────────────── */
audio {
    width: 100%;
    border-radius: 8px;
}

/* ── File uploader ───────────────────────────────────────────────────────── */
[data-testid="stFileUploader"] {
    border-radius: 14px;
    border: 2px dashed rgba(129,140,248,0.4) !important;
    background: rgba(129,140,248,0.05) !important;
    transition: border-color 0.2s ease;
}
[data-testid="stFileUploader"]:hover {
    border-color: rgba(129,140,248,0.8) !important;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — configuration panel
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    # eSpeak path override
    espeak_path = st.text_input(
        "eSpeak-NG Library Path",
        value=cfg.espeak_library,
        help="Full path to libespeak-ng.dll (Windows) or libespeak-ng.so (Linux)",
    )
    if espeak_path != cfg.espeak_library:
        cfg.espeak_library = espeak_path

    # Whisper model size
    whisper_model = st.selectbox(
        "Whisper Model",
        options=["tiny.en", "base.en", "small.en", "medium.en"],
        index=["tiny.en", "base.en", "small.en", "medium.en"].index(
            cfg.whisper_model_size
        ),
        help="Larger = more accurate, slower. base.en recommended for i5.",
    )
    cfg.whisper_model_size = whisper_model

    # TTS voice
    voice_options = [
        "am_adam", "am_michael", "af_sarah", "af_sky",
        "bf_emma", "bf_isabella", "bm_george", "bm_lewis",
    ]
    kokoro_voice = st.selectbox(
        "TTS Voice",
        options=voice_options,
        index=voice_options.index(cfg.kokoro_voice) if cfg.kokoro_voice in voice_options else 0,
        help="am_ = American male, af_ = American female, bf_ = British female, bm_ = British male",
    )
    cfg.kokoro_voice = kokoro_voice

    # Thread count
    cpu_threads = st.slider(
        "CPU Threads",
        min_value=1,
        max_value=16,
        value=cfg.cpu_threads,
        help="Set to your physical core count for best results.",
    )
    cfg.cpu_threads = cpu_threads

    # Slow-speaker threshold
    threshold = st.slider(
        "Slow-Speaker Threshold",
        min_value=0.40,
        max_value=0.95,
        value=cfg.slow_speaker_threshold,
        step=0.05,
        help="If synthesised/original duration < this value, padding is used instead of extreme stretching.",
    )
    cfg.slow_speaker_threshold = threshold

    st.markdown("---")
    st.markdown("### 🔗 Quick Links")
    st.markdown(
        "- [FFmpeg Builds](https://github.com/BtbN/FFmpeg-Builds/releases)\n"
        "- [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper)\n"
        "- [Kokoro-ONNX](https://github.com/thewh1teagle/kokoro-onnx/releases)\n"
        "- [eSpeak-NG](https://github.com/espeak-ng/espeak-ng/releases)"
    )

    if st.button("🔄 Reset Session", use_container_width=True):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────

st.markdown('<p class="gradient-title">🎙️ Accent Normalizer</p>', unsafe_allow_html=True)
st.markdown(
    "Offline, CPU-only pipeline · Faster-Whisper ASR → Human Validation → Kokoro TTS",
    unsafe_allow_html=False,
)

# ── Stage progress indicator ──────────────────────────────────────────────────
STAGES = [STAGE_UPLOAD, STAGE_TRANSCRIBE, STAGE_VALIDATE, STAGE_SYNTHESIZE, STAGE_DONE]
STAGE_LABELS = ["Upload", "Transcribe", "Validate", "Synthesize", "Done"]
current_stage = st.session_state["stage"]
current_idx = STAGES.index(current_stage)

cols = st.columns(len(STAGES))
for i, (col, label) in enumerate(zip(cols, STAGE_LABELS)):
    if i < current_idx:
        col.markdown(f"✅ **{label}**")
    elif i == current_idx:
        col.markdown(f"🔵 **{label}**")
    else:
        col.markdown(f"⚪ {label}")

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# STAGE 1 — Upload
# ─────────────────────────────────────────────────────────────────────────────

if st.session_state["stage"] == STAGE_UPLOAD:
    st.markdown("### 📁 Upload your video")
    st.markdown(
        "Upload an MP4, MKV, MOV, or AVI file with accented English speech. "
        "The audio will be extracted and transcribed locally — nothing leaves your machine."
    )

    uploaded = st.file_uploader(
        "Drop video here",
        type=["mp4", "mkv", "mov", "avi", "webm"],
        label_visibility="collapsed",
    )

    if uploaded:
        st.video(uploaded)
        col1, col2 = st.columns([3, 1])
        with col2:
            if st.button("▶ Start Processing", type="primary", use_container_width=True):
                video_path = _save_upload(uploaded)
                st.session_state["video_path"] = str(video_path)
                st.session_state["stage"] = STAGE_TRANSCRIBE
                st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# STAGE 2 — Transcribe
# ─────────────────────────────────────────────────────────────────────────────

elif st.session_state["stage"] == STAGE_TRANSCRIBE:
    st.markdown("### 🧠 Transcribing …")
    st.info(
        "The Faster-Whisper ASR model is running on your CPU. "
        "This may take 1–3× the video duration. Please wait."
    )

    if not st.session_state["transcription_done"]:
        video_path = Path(st.session_state["video_path"])
        audio_path = _work_dir() / "extracted_audio.wav"

        progress_bar = st.progress(0, text="Extracting audio track …")

        # Stage 2a — extract audio
        with st.spinner("Extracting audio …"):
            from audio_extractor import extract_audio  # noqa: PLC0415
            extract_audio(video_path, audio_path)
        st.session_state["audio_path"] = str(audio_path)
        progress_bar.progress(30, text="Audio extracted. Loading ASR model …")

        # Stage 2b — transcribe
        with st.spinner("Transcribing with Faster-Whisper (INT8, CPU) …"):
            from transcriber import transcribe  # noqa: PLC0415
            chunks = transcribe(audio_path)
        st.session_state["chunks"] = [c.to_dict() for c in chunks]
        st.session_state["edited_chunks"] = [c.to_dict() for c in chunks]
        st.session_state["transcription_done"] = True
        progress_bar.progress(100, text="Transcription complete!")
        time.sleep(0.5)

    st.session_state["stage"] = STAGE_VALIDATE
    st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# STAGE 3 — Validate / Edit
# ─────────────────────────────────────────────────────────────────────────────

elif st.session_state["stage"] == STAGE_VALIDATE:
    st.markdown("### ✏️ Review & Edit Transcription")
    st.markdown(
        "Listen to each audio clip and correct any ASR errors in the **Transcribed Text** "
        "column. The edited text will be spoken by the TTS engine."
    )

    chunks = st.session_state["chunks"]
    audio_path = Path(st.session_state["audio_path"])

    if not chunks:
        st.error("No speech segments were detected. Please try a different video.")
        if st.button("← Back to Upload"):
            st.session_state["stage"] = STAGE_UPLOAD
            st.rerun()
        st.stop()

    # ── Metrics row ──────────────────────────────────────────────────────────
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Chunks", len(chunks))
    total_words = sum(len(c["text"].split()) for c in chunks)
    m2.metric("Total Words", total_words)
    total_dur = chunks[-1]["end"] if chunks else 0
    m3.metric("Audio Duration", f"{total_dur:.1f}s")

    st.markdown("---")

    # ── Editable table ────────────────────────────────────────────────────────
    df = _chunks_to_df(chunks)

    edited_df = st.data_editor(
        df,
        use_container_width=True,
        num_rows="fixed",
        column_config={
            "Segment":      st.column_config.NumberColumn("Seg #", disabled=True, width="small"),
            "Start (s)":    st.column_config.NumberColumn("Start", disabled=True, width="small"),
            "End (s)":      st.column_config.NumberColumn("End", disabled=True, width="small"),
            "Duration (s)": st.column_config.NumberColumn("Dur.", disabled=True, width="small"),
            "Transcribed Text": st.column_config.TextColumn(
                "Transcribed Text (edit me)",
                width="large",
                help="Correct any ASR errors here.",
            ),
        },
        hide_index=True,
        key="transcription_editor",
    )

    # ── Per-chunk audio preview ───────────────────────────────────────────────
    st.markdown("#### 🔊 Listen to Individual Chunks")
    st.caption("Click a segment to hear its isolated audio and verify the transcription.")

    chunk_idx = st.selectbox(
        "Select chunk to preview",
        options=list(range(len(chunks))),
        format_func=lambda i: f"Chunk {i+1}:  {chunks[i]['text'][:60]}…",
    )

    if chunk_idx is not None:
        c = chunks[chunk_idx]
        try:
            audio_bytes = _extract_chunk_audio(audio_path, c["start"], c["end"])
            st.audio(audio_bytes, format="audio/wav")
            st.caption(
                f"**Segment {chunk_idx+1}** · {c['start']:.2f}s → {c['end']:.2f}s "
                f"· {c['end']-c['start']:.2f}s duration"
            )
        except Exception as e:
            st.warning(f"Could not preview chunk {chunk_idx+1}: {e}")

    st.markdown("---")

    # ── Action buttons ────────────────────────────────────────────────────────
    col_back, col_synth = st.columns([1, 3])

    with col_back:
        if st.button("← Re-upload Video"):
            st.session_state["stage"] = STAGE_UPLOAD
            st.session_state["transcription_done"] = False
            st.rerun()

    with col_synth:
        if st.button("🔊 Synthesize with Kokoro TTS →", type="primary", use_container_width=True):
            # Persist edited chunks
            updated = _df_to_chunks(edited_df, chunks)
            st.session_state["edited_chunks"] = updated
            st.session_state["stage"] = STAGE_SYNTHESIZE
            st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# STAGE 4 — Synthesize + composite
# ─────────────────────────────────────────────────────────────────────────────

elif st.session_state["stage"] == STAGE_SYNTHESIZE:
    st.markdown("### 🎤 Synthesizing TTS Audio …")
    st.info(
        "Kokoro-ONNX is generating high-fidelity speech for each validated chunk. "
        "The model runs entirely on CPU. This is the most time-intensive stage."
    )

    if not st.session_state["synthesis_done"]:
        edited_chunks = st.session_state["edited_chunks"]
        video_path = Path(st.session_state["video_path"])
        tts_wav = _work_dir() / "tts_master.wav"
        output_mp4 = cfg.output_dir / f"normalized_{video_path.stem}_{st.session_state['session_id']}.mp4"

        progress_bar = st.progress(0, text="Initialising TTS …")
        status_text = st.empty()

        def _tts_progress(current, total):
            pct = int(current / total * 70)
            progress_bar.progress(pct, text=f"Synthesising chunk {current}/{total} …")
            status_text.caption(f"Chunk {current} of {total} complete.")

        # ── TTS synthesis ─────────────────────────────────────────────────────
        with st.spinner("Running Kokoro TTS …"):
            from synthesizer import synthesize_chunks  # noqa: PLC0415
            synthesize_chunks(
                edited_chunks,
                tts_wav,
                voice=cfg.kokoro_voice,
                progress_callback=_tts_progress,
            )
        st.session_state["tts_audio_path"] = str(tts_wav)
        progress_bar.progress(75, text="TTS complete. Compositing video …")

        # ── Video compositing ─────────────────────────────────────────────────
        with st.spinner("Multiplexing audio into video (H.264/AAC) …"):
            from compositor import composite_video  # noqa: PLC0415
            composite_video(video_path, tts_wav, output_mp4)
        st.session_state["output_video_path"] = str(output_mp4)
        st.session_state["synthesis_done"] = True

        progress_bar.progress(100, text="✅ Done!")
        time.sleep(0.3)

    st.session_state["stage"] = STAGE_DONE
    st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# STAGE 5 — Done
# ─────────────────────────────────────────────────────────────────────────────

elif st.session_state["stage"] == STAGE_DONE:
    st.balloons()
    st.success("✅ Accent normalization complete!")

    output_path = Path(st.session_state["output_video_path"])

    st.markdown("### 📽️ Preview Output Video")
    if output_path.exists():
        st.video(str(output_path))
    else:
        st.error("Output video file not found. Something went wrong during compositing.")

    st.markdown("---")

    # ── Download button ───────────────────────────────────────────────────────
    if output_path.exists():
        with open(output_path, "rb") as f:
            video_bytes = f.read()
        st.download_button(
            label="⬇️ Download Normalized Video",
            data=video_bytes,
            file_name=output_path.name,
            mime="video/mp4",
            type="primary",
            use_container_width=True,
        )

    # ── Summary stats ─────────────────────────────────────────────────────────
    st.markdown("### 📊 Processing Summary")
    chunks = st.session_state["edited_chunks"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Chunks Processed", len(chunks))
    total_words = sum(len(c["text"].split()) for c in chunks)
    m2.metric("Words Synthesised", total_words)
    total_dur = chunks[-1]["end"] if chunks else 0
    m3.metric("Video Duration", f"{total_dur:.1f}s")
    m4.metric("TTS Voice", cfg.kokoro_voice)

    st.markdown("---")

    if st.button("🔄 Process Another Video", type="primary", use_container_width=True):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()
