import hashlib
import os
from pathlib import Path

try:
    from hf_token import token as FILE_HF_TOKEN
except ImportError:
    FILE_HF_TOKEN = None

# ============================================================
# CONFIGURATION
# ============================================================
TRANSCRIPT_PATH = Path("reference_transcript.txt")
CACHE_PATH = Path("transcript_cache.json")
TARGET_TEXT_PATH = Path("sample.txt")

# Accepts audio files (.mp3, .wav, .m4a, .flac) or video files (.mp4, .mkv, .avi, .mov, .webm).
AUDIO_PATH = Path(
    r"C:\Users\BHARAT\Desktop\experiment media temp\podcast.mp4"
)
OUTPUT_PATH = Path(r"C:\Users\BHARAT\Desktop\experiment media temp\generated.wav")
# Target time window (in seconds) from the original media timeline.
# Extracted with optional padding BEFORE Demucs so short windows run quickly.
START_SECONDS = 10
END_SECONDS = START_SECONDS + 30  # None = until the end of the track
WINDOW_PADDING_SECONDS = 3.0

# Speaker selection
# None = automatically use the first detected speaker.
# Otherwise enter an exact ID printed by the script, e.g. "SPEAKER_01".
SELECTED_SPEAKER = "speaker_00".strip().upper()

# Limit reference speech to 6 seconds (sweet spot for F5-TTS / IndicF5 alignment).
SPEAKER_DURATION_SECONDS = 6.0
MIN_SINGLE_SEGMENT_SECONDS = 4.0
REFERENCE_TARGET_RMS = 0.1


# Audio track selection (1-based index: 1 = first audio track, 2 = second audio track, etc.)
AUDIO_TRACK = 1
EXTRACTED_AUDIO_DIR = Path("extracted_audio")
PROCESSED_REFERENCE_PATH = Path("processed_reference.wav")
SELECTED_SPEAKER_PATH = Path("selected_speaker.wav")

# Models
WHISPER_MODEL = "large-v3-turbo"
WHISPER_LANGUAGE = None  # None = auto-detect ("en" or "hi"), or set "en" / "hi" explicitly
INDICF5_MODEL = "ai4bharat/IndicF5"
DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"

# Transliteration mode: "simple" (g2p_en + aksharamukha) or "llm" (Ollama gemma4:e4b with simple fallback)
TRANSLITERATION_MODE = "simple"

# Hugging Face token:
# Set HF_TOKEN in environment or define `token` in hf_token.py.
HF_TOKEN = os.getenv("HF_TOKEN") or FILE_HF_TOKEN

# Demucs
DEMUCS_MODEL = "htdemucs"
DEMUCS_DEVICE = "cpu"
DEMUCS_OUTPUT_DIR = Path("demucs_output")


# Diarization runs on CPU to avoid competing with IndicF5 for your 6 GB GPU.
DIARIZATION_DEVICE = "cpu"

# Text chunking
# IndicF5 can be less reliable on very long inputs. This is a character
# limit, not a word limit. Chunks are split at sentence boundaries first.
MAX_CHUNK_CHARS = 250
CHUNK_PAUSE_SECONDS = 0.30

# Output & synthesis stability
OUTPUT_SAMPLE_RATE = 24000
FORCE_TRANSCRIBE = False
DISABLE_CUDNN_ON_ERROR = True
CPU_FALLBACK_ON_CUDA_ERROR = True


def get_file_hash(file_path, extra_salt=""):
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    if extra_salt:
        sha.update(extra_salt.encode("utf-8"))
    return sha.hexdigest()
