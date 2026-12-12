"""All settings for app.py live here. app.py does NOT use config.py: the older modules
(audio_extraction.py, synthesis.py, ...) that say `import config` receive this file instead.
Edit values, then restart the app."""

import hashlib
import os
from pathlib import Path

try:
    from hf_token import token as FILE_HF_TOKEN
except ImportError:
    FILE_HF_TOKEN = None

# ============================================================
# App / server
# ============================================================
SERVER_NAME = "127.0.0.1"    # open the app at http://127.0.0.1:7860 (mic needs localhost/HTTPS)
SERVER_PORT = 7860
MAX_UPLOAD_SIZE = "2gb"
ALLOW_RECORDING = True
SETTINGS_FILE = Path("app_settings.json")   # values saved from the Settings tab
RUN_DIR = Path("app_runs").resolve()   # previews, reference clip and generated audio

# ============================================================
# Time window selected from the uploaded / recorded file
# ============================================================
MAX_CLIP_SECONDS = 120       # hard cap on the selected window
MIN_CLIP_SECONDS = 3
DEFAULT_CLIP_SECONDS = 30
AUDIO_TRACK = 1              # 1-based audio track
WINDOW_PADDING_SECONDS = 3.0 # extra audio around the window so Demucs has context
START_SECONDS = 0            # set by the app at run time
END_SECONDS = None           # set by the app at run time

# ============================================================
# Documents (PDF / DOCX / EPUB) and text to speak
# ============================================================
MAX_DOC_PAGES = 30           # most pages read in one go (OCR is slow)
OCR_WORKERS = 0              # pages OCR'd in parallel (0 = auto); same text, faster
MAX_SCAN_PAGES = 300         # most pages checked by "Find chapters" on scanned PDFs
VIRTUAL_PAGE_CHARS = 2500    # DOCX/EPUB have no fixed pages: this many characters = 1 "page"
DEFAULT_READING_METHOD = "auto"   # "auto" (OCR for Hindi/scanned/garbled) | "ocr" | "text"
OCR_LANG = "hin+eng"         # Tesseract languages
OCR_DPI = 200
TESSERACT_CMD = None         # e.g. r"C:\Program Files\Tesseract-OCR\tesseract.exe"
MAX_TTS_CHARS = 20000        # refuse longer text so a whole book is not sent by accident
DEFAULT_AUTO_CONVERT = True  # English / Hinglish -> Devanagari automatically
DEFAULT_TEXT_LANGUAGE = "auto"    # "auto" | "english" | "hinglish"

# ============================================================
# Audio preparation options (defaults for the checkboxes)
# ============================================================
DEFAULT_REMOVE_MUSIC = True  # Demucs
DEFAULT_DENOISE = False      # DeepFilterNet
DEMUCS_MODEL = "htdemucs"
DEMUCS_DEVICE = "auto"       # "auto" = GPU if available, else CPU
DEMUCS_JOBS = 0              # CPU threads for music removal (0 = auto, up to 4); same result
DEMUCS_OUTPUT_DIR = Path("demucs_output")
EXTRACTED_AUDIO_DIR = Path("extracted_audio")
PROCESSED_REFERENCE_PATH = RUN_DIR / "processed_window.wav"   # set by the app

# ============================================================
# Speakers / reference clip
# ============================================================
DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"
DIARIZATION_DEVICE = "cpu"
SPEAKER_PREVIEW_SECONDS = 30
MIN_REF_SECONDS = 2
MAX_REF_SECONDS = 12
DEFAULT_REF_SECONDS = 6
DEFAULT_REF_START = 0        # seconds into the selected speaker's speech
REFERENCE_TARGET_RMS = 0.1

# ============================================================
# Models and transcription
# ============================================================
WHISPER_MODEL = "large-v3-turbo"
WHISPER_LANGUAGE = None      # None = auto-detect; the UI can override
WHISPER_DEVICE = "cpu"       # "cpu" | "cuda" | "auto"
WHISPER_COMPUTE = "int8"     # int8 on CPU; float16 on a GPU
WHISPER_THREADS = 0          # 0 = auto
KEEP_MODELS_LOADED = True    # keep Whisper in memory between runs (faster)
INDICF5_MODEL = "ai4bharat/IndicF5"
TRANSLITERATION_MODE = "simple"   # "simple" or "llm" (Ollama)
HF_TOKEN = os.getenv("HF_TOKEN") or FILE_HF_TOKEN

# ============================================================
# Voice engines
# ============================================================
DEFAULT_TTS_ENGINE = "indicf5"    # "indicf5" | "xtts" | "kokoro"
KOKORO_VOICE = "hf_alpha"         # Hindi female; see tts_engines.KOKORO_VOICES
XTTS_LANGUAGE = "hi"
XTTS_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
XTTS_ACCEPT_LICENSE = True         # XTTS is non-commercial (CPML): set True after reading it
TTS_DEVICE = "auto"               # Kokoro / XTTS: "auto" | "cpu" | "cuda"

# ============================================================
# Saved files
# ============================================================
OUTPUT_DIR = Path("outputs")      # every generated speech is kept here
OUTPUT_FORMAT = "wav"             # "wav" | "mp3" | "both"
VOICES_DIR = Path("voices")       # saved reference voices
FIXES_FILE = Path("word_fixes.txt")   # your spelling / pronunciation fixes

# ============================================================
# Synthesis
# ============================================================
MAX_CHUNK_CHARS = 250
CHUNK_PAUSE_SECONDS = 0.30
OUTPUT_SAMPLE_RATE = 24000
OUTPUT_PATH = RUN_DIR / "generated.wav"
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


def __getattr__(name):
    raise AttributeError(
        f"app_config.py has no setting named {name!r}. An older module asked for it; "
        f"copy it from config.py into app_config.py.")
