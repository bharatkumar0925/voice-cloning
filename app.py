"""Gradio UI for the voice pipeline. All settings live in app_config.py (and the Settings
tab); config.py is not used.

Put app.py, app_config.py and the helper modules next to your other files; run: python app.py"""

import sys

import app_config as config

# Older modules do `import config`; give them app_config instead.
sys.modules["config"] = config

import gc
import inspect
import json
import re
import shutil
import subprocess
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf
import torch

import tts_engines
from progress_utils import Tracker, synthesize_chunks

RUN_DIR = config.RUN_DIR
RUN_DIR.mkdir(exist_ok=True)

# All heavy steps share one queue: they use shared files, config values and the GPU.
QUEUE = {"concurrency_id": "pipeline", "concurrency_limit": 1}

# ---------------- settings (Settings tab; saved to app_settings.json) ----------------
# (config name, label, kind, extra)  kind: int / float (extra = min, max), choice, text
SETTINGS = [
    ("MAX_CHUNK_CHARS", "Text chunk size (characters)", "int", (50, 2000)),
    ("CHUNK_PAUSE_SECONDS", "Pause between chunks (s)", "float", (0, 3)),
    ("MAX_TTS_CHARS", "Longest text allowed (characters)", "int", (200, 200000)),
    ("MAX_CLIP_SECONDS", "Longest audio window (s)", "int", (10, 900)),
    ("MAX_REF_SECONDS", "Longest reference clip (s)", "int", (3, 30)),
    ("WINDOW_PADDING_SECONDS", "Padding for music removal (s)", "float", (0, 15)),
    ("MAX_DOC_PAGES", "Pages read at once", "int", (1, 300)),
    ("OCR_LANG", "OCR languages", "text", None),
    ("OCR_DPI", "OCR quality (DPI)", "int", (100, 400)),
    ("OCR_WORKERS", "OCR pages in parallel (0 = auto)", "int", (0, 16)),
    ("WHISPER_MODEL", "Transcription model", "text", None),
    ("WHISPER_LANGUAGE", "Reference language", "choice", ["auto", "hi", "en"]),
    ("TRANSLITERATION_MODE", "Transliteration", "choice", ["simple", "llm"]),
    ("WHISPER_DEVICE", "Transcription on", "choice", ["cpu", "auto", "cuda"]),
    ("DEMUCS_DEVICE", "Music removal on", "choice", ["auto", "cpu", "cuda"]),
    ("DEMUCS_JOBS", "Music removal threads (0 = auto)", "int", (0, 16)),
    ("DIARIZATION_DEVICE", "Speaker detection on", "choice", ["cpu", "auto", "cuda"]),
    ("DEFAULT_TTS_ENGINE", "Default voice engine", "choice", list(tts_engines.ENGINES)),
    ("KOKORO_VOICE", "Kokoro voice", "choice", tts_engines.KOKORO_VOICES),
    ("XTTS_LANGUAGE", "XTTS language", "choice", tts_engines.XTTS_LANGUAGES),
    ("TTS_DEVICE", "Kokoro / XTTS run on", "choice", ["auto", "cpu", "cuda"]),
    ("OUTPUT_FORMAT", "Save speech as", "choice", ["wav", "mp3", "both"]),
]
DEFAULTS = {spec[0]: getattr(config, spec[0]) for spec in SETTINGS}


def to_ui(key, value):
    return "auto" if key == "WHISPER_LANGUAGE" and value is None else value


def coerce(spec, raw):
    key, label, kind, extra = spec
    if kind in ("int", "float"):
        if raw is None:
            raise gr.Error(f"{label}: enter a number.")
        value = int(raw) if kind == "int" else float(raw)
        if not extra[0] <= value <= extra[1]:
            raise gr.Error(f"{label}: use a value from {extra[0]} to {extra[1]}.")
        return value
    if kind == "choice":
        return None if key == "WHISPER_LANGUAGE" and raw == "auto" else raw
    text = (raw or "").strip()
    if not text:
        raise gr.Error(f"{label}: cannot be empty.")
    return text


def apply_settings(values):
    if values.get("DIARIZATION_DEVICE", config.DIARIZATION_DEVICE) != config.DIARIZATION_DEVICE:
        load_diarizer.cache_clear()
    for key, value in values.items():
        setattr(config, key, value)


def load_saved_settings():
    try:
        saved = json.loads(config.SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    good = {}
    for spec in SETTINGS:
        if spec[0] in saved:
            try:
                good[spec[0]] = coerce(spec, to_ui(spec[0], saved[spec[0]]))
            except gr.Error:
                pass
    apply_settings(good)


# ---------------- helpers ----------------
def need_ffmpeg():
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise gr.Error("ffmpeg / ffprobe not found on PATH.")


def media_duration(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True,
    )
    try:
        return float(result.stdout.strip())
    except ValueError:
        raise gr.Error("Could not read this file. Is it a valid audio/video file?")


def check_window(path, start, length, track):
    """Server-side validation, so the cap holds even if the UI is bypassed."""
    if not path:
        raise gr.Error("Upload an audio or video file first.")
    if start is None or length is None or track is None:
        raise gr.Error("Fill in start time, duration and audio track.")
    total = media_duration(path)
    start, length = float(start), float(length)
    if start < 0 or start >= total:
        raise gr.Error(f"Start must be between 0 and {total:.1f}s.")
    if length > config.MAX_CLIP_SECONDS:
        gr.Warning(f"Duration limited to {config.MAX_CLIP_SECONDS}s.")
        length = config.MAX_CLIP_SECONDS
    length = min(length, total - start)
    if length < 1:
        raise gr.Error("Selected window is shorter than 1 second.")
    return start, start + length, int(track)


FIXES = []


def parse_fixes(text):
    pairs = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        word, replacement = (part.strip() for part in line.split("=", 1))
        if word:
            pairs.append((re.compile(r"(?<!\w)" + re.escape(word) + r"(?!\w)", re.I),
                          replacement))
    return pairs


def apply_fixes(text):
    for pattern, replacement in FIXES:
        text = pattern.sub(lambda match, r=replacement: r, text)
    return text


def set_fixes(text):
    global FIXES
    FIXES = parse_fixes(text)
    try:
        config.FIXES_FILE.write_text(text or "", encoding="utf-8")
    except OSError:
        pass


def load_fixes():
    global FIXES
    try:
        text = config.FIXES_FILE.read_text(encoding="utf-8")
    except OSError:
        text = ""
    FIXES = parse_fixes(text)
    return text


def convert_text(text, lang_hint="auto"):
    """English / Hinglish -> Devanagari. Hindi text and digits are left as they are."""
    from transliteration import text_to_devanagari

    try:
        return text_to_devanagari(apply_fixes(text), engine=config.TRANSLITERATION_MODE,
                                  lang=lang_hint)
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"Text conversion failed: {exc}")


@lru_cache(maxsize=1)
def load_diarizer():
    from pyannote.audio import Pipeline

    if not config.HF_TOKEN:
        raise gr.Error("HF_TOKEN is missing (environment variable or hf_token.py).")
    pipeline = Pipeline.from_pretrained(config.DIARIZATION_MODEL, token=config.HF_TOKEN)
    if pipeline is None:
        raise gr.Error("Could not load the pyannote diarization model.")
    pipeline.to(torch.device(tts_engines.resolve_device(config.DIARIZATION_DEVICE)))
    return pipeline


@lru_cache(maxsize=1)
def load_denoiser():
    try:
        from df.enhance import init_df
    except Exception as exc:
        raise gr.Error(f"DeepFilterNet is not usable ({exc}). "
                       "Install it with: pip install deepfilternet")
    model, df_state, _ = init_df()
    return model, df_state


def denoise_file(path):
    """Reduce noise with DeepFilterNet (works at 48 kHz, mono)."""
    model, df_state = load_denoiser()      # gives a clear error if not installed
    from df.enhance import enhance
    import torchaudio.functional as AF

    target_sr = df_state.sr()
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(np.ascontiguousarray(audio.mean(axis=1)))[None]
    if sr != target_sr:
        wav = AF.resample(wav, sr, target_sr)
    clean = enhance(model, df_state, wav)
    out = RUN_DIR / "denoised_window.wav"
    sf.write(out, clean.squeeze(0).cpu().numpy(), target_sr, subtype="PCM_16")
    return out


def usable_turns(state, speaker):
    turns = state["speakers"][speaker]
    return [(s, e) for s, e in turns if e - s >= 0.4] or turns


def speech_length(turns):
    return sum(e - s for s, e in turns) + 0.15 * max(0, len(turns) - 1)


def join_turns(audio, sr, turns, max_seconds):
    """Concatenate turns (with short pauses) up to max_seconds of speech."""
    pause = np.zeros(int(0.15 * sr), dtype=np.float32)
    pieces, remaining = [], int(max_seconds * sr)
    for start, end in turns:
        if remaining <= 0:
            break
        part = audio[int(start * sr):int(end * sr)][:remaining]
        if len(part) == 0:
            continue
        if pieces:
            pieces.append(pause)
        pieces.append(part)
        remaining -= len(part)
    if not pieces:
        raise gr.Error("No usable audio for this speaker.")
    return np.concatenate(pieces)


# ---------------- step callbacks ----------------
def on_upload(path):
    if not path:
        return gr.update(value=0, maximum=1), "No file yet."
    need_ffmpeg()
    total = media_duration(path)
    info = f"Length {int(total // 60)}m {int(total % 60):02d}s · pick up to {config.MAX_CLIP_SECONDS}s"
    return gr.update(value=0, maximum=max(1, int(total) - 1)), info


def preview_window(path, start, length, track):
    need_ffmpeg()
    start, end, track = check_window(path, start, length, track)
    out = RUN_DIR / "window_preview.wav"
    result = subprocess.run(
        ["ffmpeg", "-y", "-ss", str(start), "-i", str(path), "-t", str(end - start),
         "-map", f"0:a:{track - 1}", "-vn", "-acodec", "pcm_s16le", str(out)],
        capture_output=True, text=True, errors="replace",
    )
    if result.returncode != 0:
        raise gr.Error(f"Could not read audio track {track}.")
    return str(out)


def prepare_audio(path, start, length, track, remove_music, denoise,
                  progress=gr.Progress()):
    """Extract the window, optionally remove music / noise. Returns a file to listen to."""
    from audio_extraction import (extract_audio_segment, extract_audio_track,
                                  separate_vocals)

    need_ffmpeg()
    start, end, track = check_window(path, start, length, track)
    config.START_SECONDS, config.END_SECONDS = start, end
    config.PROCESSED_REFERENCE_PATH = RUN_DIR / "processed_window.wav"
    bar = Tracker("Preparing audio", progress)
    try:
        bar.update(0.02, "extracting")
        padded, trim_meta = extract_audio_track(Path(path), track_number=track)
        if remove_music:
            bar.update(0.1, "removing music")
            padded = separate_vocals(
                padded, lambda f, eta: bar.update(0.1 + 0.7 * f, "removing music", eta))
        bar.update(0.82, "trimming")
        processed = extract_audio_segment(padded, trim_meta)
        if denoise:
            bar.update(0.85, "reducing noise")
            processed = denoise_file(processed)
        bar.update(1.0, "done")
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"Processing failed: {exc}")
    return str(processed), str(processed)


def run_diarization(prepared_path, progress=gr.Progress()):
    if not prepared_path:
        raise gr.Error("Prepare the audio first.")
    processed = prepared_path
    bar = Tracker("Finding speakers", progress)
    ranges = {"segmentation": (0.05, 0.45), "embeddings": (0.45, 0.95)}
    last = [0.05]

    def hook(step_name, step_artifact, file=None, total=None, completed=None):
        if step_name in ranges and total:
            low, high = ranges[step_name]
            last[0] = low + (high - low) * completed / total
        bar.update(last[0], step_name.replace("_", " "))

    try:
        bar.update(0.02, "loading")
        audio, sr = sf.read(processed, dtype="float32", always_2d=True)
        waveform = torch.from_numpy(np.ascontiguousarray(audio.T))
        pipeline = load_diarizer()
        data = {"waveform": waveform, "sample_rate": sr}
        try:
            output = pipeline(data, hook=hook)
        except TypeError:                  # a pyannote version without hook support
            output = pipeline(data)
        bar.update(1.0, "done")
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"Speaker detection failed: {exc}")

    annotation = getattr(output, "speaker_diarization", output)
    speakers = {}
    for turn, _, label in annotation.itertracks(yield_label=True):
        if turn.end > turn.start:
            speakers.setdefault(str(label), []).append(
                (max(0.0, float(turn.start)), float(turn.end)))
    if not speakers:
        raise gr.Error("No speakers detected in this window.")

    choices, rows = [], []
    for name in sorted(speakers):
        speakers[name].sort()
        total = sum(e - s for s, e in speakers[name])
        choices.append((f"{name} ({total:.1f}s)", name))
        rows.append([name, round(total, 1), len(speakers[name])])

    state = {"audio": str(processed), "speakers": speakers}
    first = max(speakers, key=lambda n: sum(e - s for s, e in speakers[n]))
    return state, rows, gr.update(choices=choices, value=first)


def play_speaker(state, speaker):
    if not state or speaker not in state["speakers"]:
        return None
    audio, sr = sf.read(state["audio"], dtype="float32", always_2d=True)
    clip = join_turns(audio.mean(axis=1), sr, state["speakers"][speaker],
                      config.SPEAKER_PREVIEW_SECONDS)
    out = RUN_DIR / f"preview_{speaker}.wav"
    sf.write(out, clip, sr, subtype="PCM_16")
    return str(out)


def reference_controls(state, speaker):
    """Resize the start/length sliders to the selected speaker's speech length."""
    if not state or speaker not in state["speakers"]:
        return gr.update(), gr.update()
    total = speech_length(usable_turns(state, speaker))
    start_max = max(0.0, round(total - config.MIN_REF_SECONDS, 1))
    dur_max = max(config.MIN_REF_SECONDS, min(config.MAX_REF_SECONDS, round(total, 1)))
    return (
        gr.update(maximum=start_max, value=min(config.DEFAULT_REF_START, start_max),
                  label=f"Start in speech (of {total:.1f}s)"),
        gr.update(maximum=dur_max, value=min(config.DEFAULT_REF_SECONDS, dur_max)),
    )


def make_reference(state, speaker, ref_start, seconds):
    from audio_extraction import prepare_reference_audio

    if not state or speaker not in state["speakers"]:
        raise gr.Error("Find speakers and pick one first.")
    seconds = min(float(seconds), config.MAX_REF_SECONDS)
    audio, sr = sf.read(state["audio"], dtype="float32", always_2d=True)
    turns = usable_turns(state, speaker)
    speech = join_turns(audio.mean(axis=1), sr, turns, 1e9)  # the speaker's full speech

    begin = int(max(0.0, float(ref_start)) * sr)
    if begin >= len(speech):
        raise gr.Error(f"Start is past this speaker's {len(speech) / sr:.1f}s of speech.")
    part = speech[begin:begin + int(seconds * sr)]
    clip = prepare_reference_audio(part, sr)
    out = RUN_DIR / "selected_speaker.wav"
    sf.write(out, clip, sr, subtype="PCM_16")
    if len(part) / sr < seconds - 0.5:
        gr.Info(f"Only {len(part) / sr:.1f}s of speech was left after the start point.")
    return str(out), str(out), ""


def transcribe(ref_path, progress=gr.Progress()):
    from diarization import transcribe_audio

    if not ref_path:
        raise gr.Error("Create the reference first.")
    config.WHISPER_LANGUAGE = config.WHISPER_LANGUAGE or None
    bar = Tracker("Transcribing", progress)
    try:
        raw = transcribe_audio(ref_path, bar.update)
        bar.update(0.99, "converting to Devanagari")
        return convert_text(raw, "auto")
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"Transcription failed: {exc}")
    finally:
        gc.collect()


def prepare_spoken(text, auto_convert, lang_hint, engine, kokoro_voice, xtts_language):
    """Spelling fixes, then Devanagari conversion when this voice reads Hindi."""
    if not auto_convert:
        return apply_fixes(text)
    if not tts_engines.wants_devanagari(engine, kokoro_voice, xtts_language):
        gr.Info("This voice reads Latin text, so Devanagari conversion was skipped.")
        return apply_fixes(text)
    return convert_text(text, lang_hint)


def save_outputs(wav_path, engine):
    """Keep every result in the outputs folder (WAV, MP3 or both)."""
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    stem = f"{datetime.now():%Y%m%d_%H%M%S}_{engine}"
    files = []
    if config.OUTPUT_FORMAT in ("wav", "both"):
        dest = config.OUTPUT_DIR / f"{stem}.wav"
        shutil.copy(wav_path, dest)
        files.append(str(dest))
    if config.OUTPUT_FORMAT in ("mp3", "both"):
        need_ffmpeg()
        dest = config.OUTPUT_DIR / f"{stem}.mp3"
        done = subprocess.run(["ffmpeg", "-y", "-i", str(wav_path), "-codec:a", "libmp3lame",
                               "-q:a", "2", str(dest)], capture_output=True)
        if done.returncode != 0:
            raise gr.Error("Could not make the MP3.")
        files.append(str(dest))
    return files


def generate(ref_path, ref_text, target_text, consent, auto_convert, lang_hint, engine,
             kokoro_voice, xtts_language, progress=gr.Progress()):
    kind = tts_engines.ENGINES[engine]
    if kind.needs_reference:
        if not consent:
            raise gr.Error("Tick the permission box first.")
        if not ref_path:
            raise gr.Error("Make or load a reference first.")
        if kind.needs_reference_text and not (ref_text or "").strip():
            raise gr.Error("The reference text is empty. Transcribe the reference first.")
    spoken = (target_text or "").strip()
    if not spoken:
        raise gr.Error("Enter the text to speak.")
    bar = Tracker("Generating speech", progress)
    bar.update(0.0, "preparing text")
    spoken = prepare_spoken(spoken, auto_convert, lang_hint, engine, kokoro_voice,
                            xtts_language)
    if len(spoken) > config.MAX_TTS_CHARS:
        raise gr.Error(f"Text is {len(spoken)} characters; the limit is "
                       f"{config.MAX_TTS_CHARS}. Shorten it or change the limit in Settings.")
    try:
        tts_engines.release_others(engine)
        bar.update(0.0, "loading voice model")
        clone = tts_engines.make_clone_fn(engine, kokoro_voice=kokoro_voice,
                                          xtts_language=xtts_language)
        synthesize_chunks(clone, Path(ref_path) if ref_path else None,
                          (ref_text or "").strip(), spoken, config.OUTPUT_PATH,
                          config.MAX_CHUNK_CHARS, config.CHUNK_PAUSE_SECONDS, bar.update)
        files = save_outputs(config.OUTPUT_PATH, engine)
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"Synthesis failed: {exc}")
    return files[0], spoken, files


def engine_options(engine):
    return (gr.update(visible=engine == "kokoro"), gr.update(visible=engine == "xtts"))


# ---------------- saved voices ----------------
def voice_names():
    folder = config.VOICES_DIR
    if not folder.exists():
        return []
    return sorted(p.name for p in folder.iterdir() if (p / "reference.wav").exists())


def list_voices():
    return gr.update(choices=voice_names())


def save_voice(name, ref_path, ref_text):
    name = re.sub(r"[^\w\- ]", "", name or "", flags=re.UNICODE).strip()[:40]
    if not name:
        raise gr.Error("Type a name for the voice.")
    if not ref_path:
        raise gr.Error("Make a reference first.")
    folder = config.VOICES_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(ref_path, folder / "reference.wav")
    (folder / "text.txt").write_text((ref_text or "").strip(), encoding="utf-8")
    gr.Info(f"Saved voice '{name}'.")
    return gr.update(choices=voice_names(), value=name)


def load_voice(name):
    folder = config.VOICES_DIR / Path(name or "").name
    if not name or not (folder / "reference.wav").exists():
        raise gr.Error("Pick a saved voice.")
    text_file = folder / "text.txt"
    text = text_file.read_text(encoding="utf-8").strip() if text_file.exists() else ""
    path = str(folder / "reference.wav")
    return path, path, text


# ---------------- run everything ----------------
def skip_step(kind, engine, media_path, ref_state):
    """Steps that are not needed: no cloning engine, or a saved voice is already loaded."""
    kind_info = tts_engines.ENGINES[engine]
    if not kind_info.needs_reference:
        return True
    have_voice_only = (not media_path) and bool(ref_state)
    if kind == "reftext":
        return (not kind_info.needs_reference_text) or have_voice_only
    return have_voice_only


def precheck_all(path, target_text, consent, ref_state, engine):
    """Fail fast before the long one-click run starts."""
    if tts_engines.ENGINES[engine].needs_reference:
        if not path and not ref_state:
            raise gr.Error("Add audio (Voice tab) or load a saved voice.")
        if not consent:
            raise gr.Error("Tick the permission box first.")
    if not (target_text or "").strip():
        raise gr.Error("Add the text to speak (Text tab).")
    return "Starting…"


def maybe_clear(media_path, ref_state, engine):
    if skip_step("audio", engine, media_path, ref_state):
        return tuple(gr.update() for _ in range(10))
    return (None, None, None, None, gr.update(choices=[], value=None), None,
            None, None, "", None)


def with_status(fn, label, n_out, kind=None):
    """Wrap a step: also report a status line, and skip it when it is not needed.
    The last three inputs are always (media, ref_state, engine)."""
    takes_progress = "progress" in inspect.signature(fn).parameters

    def wrapper(*args, progress=gr.Progress()):
        *args, media_path, ref_state, engine = args
        if kind and skip_step(kind, engine, media_path, ref_state):
            return (*[gr.update() for _ in range(n_out)], f"{label} (skipped)")
        result = fn(*args, progress=progress) if takes_progress else fn(*args)
        return (*result, label) if isinstance(result, tuple) else (result, label)

    return wrapper


READING_METHODS = [("Auto (OCR if Hindi / scanned)", "auto"), ("Always OCR", "ocr"),
                   ("Text only", "text")]


def _chapter_update(info):
    choices = section_choices_for(info)
    first = [choices[0][1]] if choices else []        # first chapter ready to extract
    return choices, gr.update(choices=choices, value=first, visible=bool(choices))


def section_choices_for(info):
    from document_reader import section_choices

    return section_choices(info)


def on_doc_upload(path):
    """Outputs: info, chapters, first page, last page, mode, pages row, find, all, text."""
    keep = gr.update()
    hide = gr.update(visible=False)
    if not path:
        return ("", gr.update(choices=[], value=[], visible=False), keep, keep, keep, keep,
                hide, hide, keep)
    if Path(path).suffix.lower() == ".txt":
        text = Path(path).read_text(encoding="utf-8-sig", errors="replace").strip()
        return (f"Text file loaded ({len(text)} characters).", keep, keep, keep, keep, keep,
                keep, keep, text)
    from document_reader import DocumentError, describe, inspect_document

    try:
        info = inspect_document(path, config.VIRTUAL_PAGE_CHARS)
    except DocumentError as exc:
        raise gr.Error(str(exc))
    choices, dropdown = _chapter_update(info)
    by_chapter = bool(choices)
    return (describe(info), dropdown,
            gr.update(value=1, maximum=info.n_pages),
            gr.update(value=min(info.n_pages, config.MAX_DOC_PAGES), maximum=info.n_pages),
            gr.update(value="Chapters" if by_chapter else "Pages"),
            gr.update(visible=not by_chapter),
            gr.update(visible=info.kind == "pdf" and not by_chapter),
            gr.update(visible=by_chapter),
            keep)


def find_chapters(path, progress=gr.Progress()):
    """Scanned / Hindi PDFs: OCR the top of every page and look for chapter headings."""
    from document_reader import (DocumentError, describe, inspect_document,
                                 scan_chapters)

    if not path:
        raise gr.Error("Upload a PDF first.")
    bar = Tracker("Finding chapters", progress)
    try:
        info = scan_chapters(inspect_document(path, config.VIRTUAL_PAGE_CHARS),
                             ocr_lang=config.OCR_LANG, tesseract_cmd=config.TESSERACT_CMD,
                             workers=config.OCR_WORKERS, max_pages=config.MAX_SCAN_PAGES,
                             progress=bar)
    except DocumentError as exc:
        raise gr.Error(str(exc))
    _, dropdown = _chapter_update(info)
    return (describe(info), dropdown, gr.update(value="Chapters"),
            gr.update(visible=False), gr.update(visible=False), gr.update(visible=True))


def select_all_chapters(path):
    from document_reader import inspect_document

    info = inspect_document(path, config.VIRTUAL_PAGE_CHARS)
    return gr.update(value=list(range(len(info.sections))))


def switch_mode(mode):
    return gr.update(visible=mode == "Pages"), gr.update(visible=mode == "Chapters")


def extract_document(path, mode, selected, first, last, method, auto_convert, lang_hint,
                     engine, kokoro_voice, xtts_language, progress=gr.Progress()):
    from document_reader import (DocumentError, clamp_range, extract_text,
                                 inspect_document)

    if not path or Path(path).suffix.lower() == ".txt":
        raise gr.Error("Upload a PDF, DOCX or EPUB first.")
    bar = Tracker("Reading document", progress)
    try:
        info = inspect_document(path, config.VIRTUAL_PAGE_CHARS)
        common = dict(method=method, ocr_lang=config.OCR_LANG, dpi=config.OCR_DPI,
                      tesseract_cmd=config.TESSERACT_CMD, max_pages=config.MAX_DOC_PAGES,
                      progress=bar, workers=config.OCR_WORKERS)
        if mode == "Chapters":
            if not selected:
                raise gr.Error("Pick at least one chapter.")
            text, notes = extract_text(info, sections=[info.sections[i] for i in selected],
                                       **common)
        else:
            first, last, range_notes = clamp_range(first, last, info.n_pages,
                                                   config.MAX_DOC_PAGES)
            text, notes = extract_text(info, first=first, last=last, **common)
            notes = range_notes + notes
    except DocumentError as exc:
        raise gr.Error(str(exc))
    if not text.strip():
        raise gr.Error("No text found. For scanned or Hindi pages choose 'Always OCR'.")
    for note in notes:
        gr.Warning(note)
    bar.update(0.95, "preparing text")
    text = prepare_spoken(text, auto_convert, lang_hint, engine, kokoro_voice, xtts_language)
    if len(text) > config.MAX_TTS_CHARS:
        gr.Warning(f"Text is {len(text)} characters (limit {config.MAX_TTS_CHARS}). "
                   "Pick fewer pages before generating.")
    return text


# ---------------- settings callbacks ----------------
def slider_updates(length_value, ref_value):
    return (
        gr.update(maximum=config.MAX_CLIP_SECONDS,
                  value=min(length_value, config.MAX_CLIP_SECONDS),
                  label=f"Length (max {config.MAX_CLIP_SECONDS}s)"),
        gr.update(maximum=config.MAX_REF_SECONDS,
                  value=min(ref_value, config.MAX_REF_SECONDS)),
        gr.update(label=f"Last page (max {config.MAX_DOC_PAGES} at a time)"),
    )


ENGINE_KEYS = ("DEFAULT_TTS_ENGINE", "KOKORO_VOICE", "XTTS_LANGUAGE")


def engine_updates(before):
    """Move the engine controls only when their saved default actually changed."""
    return [gr.update(value=getattr(config, key)) if getattr(config, key) != before[key]
            else gr.update() for key in ENGINE_KEYS]


def save_settings(*args):
    values, length_value, ref_value = args[:-2], args[-2], args[-1]
    chosen = {spec[0]: coerce(spec, raw) for spec, raw in zip(SETTINGS, values)}
    before = {key: getattr(config, key) for key in ENGINE_KEYS}
    apply_settings(chosen)
    try:
        config.SETTINGS_FILE.write_text(json.dumps(chosen, indent=2), encoding="utf-8")
        msg = "Saved."
    except OSError as exc:
        msg = f"Applied, but could not save the file ({exc})."
    return (msg, *slider_updates(length_value, ref_value), *engine_updates(before))


def reset_settings(length_value, ref_value):
    before = {key: getattr(config, key) for key in ENGINE_KEYS}
    apply_settings(dict(DEFAULTS))
    config.SETTINGS_FILE.unlink(missing_ok=True)
    return ([to_ui(spec[0], DEFAULTS[spec[0]]) for spec in SETTINGS]
            + ["Back to defaults."] + list(slider_updates(length_value, ref_value))
            + engine_updates(before))


load_saved_settings()


# ---------------- UI ----------------
with gr.Blocks(title="Voice Cloning Studio") as demo:
    prep_state = gr.State(None)
    diar_state = gr.State(None)
    ref_state = gr.State(None)

    gr.Markdown("# Voice Cloning Studio")

    with gr.Tabs():
        # ------------------------------------------------------------ Voice
        with gr.Tab("Voice"):
            gr.Markdown("### 1 · Audio")
            with gr.Row():
                media = gr.File(label="Upload audio / video", type="filepath",
                                file_types=["audio", "video", ".mkv"])
                if config.ALLOW_RECORDING:
                    recorder = gr.Audio(sources=["microphone"], type="filepath",
                                        label="Or record")
            file_info = gr.Markdown("No file yet.")
            with gr.Row():
                start = gr.Slider(0, 1, value=0, step=1, label="Start (s)")
                length = gr.Slider(config.MIN_CLIP_SECONDS, config.MAX_CLIP_SECONDS,
                                   value=config.DEFAULT_CLIP_SECONDS, step=1,
                                   label=f"Length (max {config.MAX_CLIP_SECONDS}s)")
                track = gr.Number(value=config.AUDIO_TRACK, precision=0, minimum=1,
                                  label="Audio track")
            preview_btn = gr.Button("Play window")
            window_audio = gr.Audio(label="Window", type="filepath", interactive=False)

            gr.Markdown("### 2 · Clean")
            with gr.Row():
                remove_music = gr.Checkbox(value=config.DEFAULT_REMOVE_MUSIC,
                                           label="Remove music")
                denoise = gr.Checkbox(value=config.DEFAULT_DENOISE, label="Reduce noise")
            prep_btn = gr.Button("Prepare audio", variant="primary")
            prep_audio = gr.Audio(label="Cleaned audio", type="filepath", interactive=False)

            gr.Markdown("### 3 · Speaker")
            diar_btn = gr.Button("Find speakers", variant="primary")
            speaker = gr.Radio(choices=[], label="Speaker (plays when picked)",
                               interactive=True)
            speaker_audio = gr.Audio(label="Speaker voice", type="filepath",
                                     interactive=False, autoplay=True)
            with gr.Accordion("Details", open=False):
                table = gr.Dataframe(headers=["Speaker", "Seconds", "Turns"],
                                     interactive=False)

            gr.Markdown("### 4 · Reference")
            with gr.Row():
                ref_start = gr.Slider(0, 10, value=config.DEFAULT_REF_START, step=0.5,
                                      label="Start in speech (s)")
                ref_seconds = gr.Slider(config.MIN_REF_SECONDS, config.MAX_REF_SECONDS,
                                        step=0.5, value=config.DEFAULT_REF_SECONDS,
                                        label="Length (s)")
            ref_btn = gr.Button("Make reference", variant="primary")
            ref_audio = gr.Audio(label="Reference", type="filepath", interactive=False)
            text_btn = gr.Button("Transcribe reference")
            ref_text = gr.Textbox(label="Reference text (edit if wrong)", lines=3)
            with gr.Accordion("Saved voices", open=False):
                with gr.Row():
                    voice_pick = gr.Dropdown(choices=voice_names(), label="Saved voice")
                    voice_load_btn = gr.Button("Load")
                with gr.Row():
                    voice_name = gr.Textbox(label="Name", placeholder="e.g. Rahul")
                    voice_save_btn = gr.Button("Save current")

        # ------------------------------------------------------------ Text
        with gr.Tab("Text"):
            gr.Markdown("### Document")
            doc_file = gr.File(label="PDF · DOCX · EPUB · TXT", type="filepath",
                               file_types=[".pdf", ".docx", ".epub", ".txt"])
            doc_info = gr.Markdown("")
            with gr.Row():
                doc_mode = gr.Radio(["Pages", "Chapters"], value="Pages", label="Pick by")
                doc_method = gr.Dropdown(READING_METHODS, value=config.DEFAULT_READING_METHOD,
                                         label="Reading")
            with gr.Row(visible=True) as pages_row:
                doc_first = gr.Number(value=1, precision=0, minimum=1, label="First page")
                doc_last = gr.Number(value=5, precision=0, minimum=1,
                                     label=f"Last page (max {config.MAX_DOC_PAGES} at a time)")
            doc_sections = gr.Dropdown(choices=[], value=[], multiselect=True, visible=False,
                                       filterable=False, label="Chapters (click to choose)")
            with gr.Row():
                scan_btn = gr.Button("Find chapters (scan pages)", visible=False)
                all_btn = gr.Button("Select all chapters", visible=False)
            doc_btn = gr.Button("Extract text", variant="primary")

            gr.Markdown("### Text to speak")
            target = gr.Textbox(label="Text", lines=10, max_lines=24,
                                placeholder="Type or paste here, or extract from a document")
            with gr.Row():
                lang_hint = gr.Dropdown(["auto", "english", "hinglish"],
                                        value=config.DEFAULT_TEXT_LANGUAGE,
                                        label="Text language")
                convert_btn = gr.Button("Preview Devanagari")
            with gr.Accordion("Spelling fixes", open=False):
                fixes = gr.Textbox(value=load_fixes(), lines=4, show_label=False,
                                   placeholder="one per line:  Rahul=राहुल")

        # ------------------------------------------------------------ Generate
        with gr.Tab("Generate"):
            engine = gr.Radio(tts_engines.CHOICES, value=config.DEFAULT_TTS_ENGINE,
                              label="Voice engine")
            with gr.Row():
                kokoro_voice = gr.Dropdown(
                    tts_engines.KOKORO_VOICES, value=config.KOKORO_VOICE,
                    label="Kokoro voice", visible=config.DEFAULT_TTS_ENGINE == "kokoro")
                xtts_lang = gr.Dropdown(
                    tts_engines.XTTS_LANGUAGES, value=config.XTTS_LANGUAGE,
                    label="XTTS language", visible=config.DEFAULT_TTS_ENGINE == "xtts")
            auto_convert = gr.Checkbox(value=config.DEFAULT_AUTO_CONVERT,
                                       label="Convert text to Devanagari")
            consent = gr.Checkbox(label="I have permission to clone this voice")
            with gr.Row():
                run_btn = gr.Button("Run everything", variant="primary")
                gen_btn = gr.Button("Generate only")
            status = gr.Textbox(label="Status", interactive=False, lines=1)
            result_audio = gr.Audio(label="Result", type="filepath", interactive=False)
            result_files = gr.File(label="Saved files", file_count="multiple",
                                   interactive=False)
            with gr.Accordion("Text sent to the model", open=False):
                spoken_text = gr.Textbox(show_label=False, lines=3, interactive=False)

        # ------------------------------------------------------------ Settings
        with gr.Tab("Settings"):
            setting_boxes = []
            for index in range(0, len(SETTINGS), 3):
                with gr.Row():
                    for key, label, kind, extra in SETTINGS[index:index + 3]:
                        value = to_ui(key, getattr(config, key))
                        if kind in ("int", "float"):
                            box = gr.Number(value=value, label=label, minimum=extra[0],
                                            maximum=extra[1],
                                            precision=0 if kind == "int" else None)
                        elif kind == "choice":
                            box = gr.Dropdown(extra, value=value, label=label)
                        else:
                            box = gr.Textbox(value=value, label=label)
                        setting_boxes.append(box)
            with gr.Row():
                save_btn = gr.Button("Save", variant="primary")
                reset_btn = gr.Button("Reset")
            settings_msg = gr.Markdown("")

    # ---- clear old results when an earlier step changes, so nothing goes stale ----
    prep_outputs = [prep_state, prep_audio, diar_state, table, speaker, speaker_audio,
                    ref_state, ref_audio, ref_text, result_audio]
    diar_outputs = prep_outputs[2:]
    ref_outputs = [ref_state, ref_audio, ref_text, result_audio]

    def clear_prep():
        return (None, None, None, None, gr.update(choices=[], value=None), None,
                None, None, "", None)

    # `.input` fires only for user edits, so values set by the app (after speaker
    # detection, or during "Run everything") never clear results by accident.
    clear_window = dict(fn=lambda: (None,) + clear_prep(), outputs=[window_audio] + prep_outputs)
    media.change(**clear_window)
    for control in (start, length, track):
        control.input(**clear_window)
    for option in (remove_music, denoise):
        option.input(clear_prep, outputs=prep_outputs)

    def clear_ref():
        return None, None, "", None

    speaker.input(clear_ref, outputs=ref_outputs).then(
        play_speaker, [diar_state, speaker], speaker_audio, **QUEUE).then(
        reference_controls, [diar_state, speaker], [ref_start, ref_seconds])
    for slider in (ref_start, ref_seconds):
        slider.input(clear_ref, outputs=ref_outputs)
    if config.ALLOW_RECORDING:
        recorder.stop_recording(lambda path: path, recorder, media)

    # ---- Voice tab ----
    media.change(on_upload, media, [start, file_info])
    preview_btn.click(preview_window, [media, start, length, track], window_audio, **QUEUE)
    prep_args = [media, start, length, track, remove_music, denoise]
    prep_btn.click(clear_prep, outputs=prep_outputs).then(
        prepare_audio, prep_args, [prep_state, prep_audio], **QUEUE)
    diar_btn.click(lambda: clear_prep()[2:], outputs=diar_outputs).then(
        run_diarization, prep_state, [diar_state, table, speaker], **QUEUE).success(
        play_speaker, [diar_state, speaker], speaker_audio, **QUEUE).success(
        reference_controls, [diar_state, speaker], [ref_start, ref_seconds])
    ref_args = [diar_state, speaker, ref_start, ref_seconds]
    ref_btn.click(make_reference, ref_args, [ref_state, ref_audio, ref_text], **QUEUE)
    text_btn.click(transcribe, ref_state, ref_text, **QUEUE)
    voice_load_btn.click(load_voice, voice_pick, [ref_state, ref_audio, ref_text])
    voice_save_btn.click(save_voice, [voice_name, ref_state, ref_text], voice_pick)
    demo.load(list_voices, None, voice_pick)

    # ---- Text tab ----
    doc_file.change(on_doc_upload, doc_file,
                    [doc_info, doc_sections, doc_first, doc_last, doc_mode, pages_row,
                     scan_btn, all_btn, target])
    doc_mode.input(switch_mode, doc_mode, [pages_row, doc_sections])
    scan_btn.click(find_chapters, doc_file,
                   [doc_info, doc_sections, doc_mode, pages_row, scan_btn, all_btn], **QUEUE)
    all_btn.click(select_all_chapters, doc_file, doc_sections)
    voice_opts = [engine, kokoro_voice, xtts_lang]
    doc_btn.click(extract_document,
                  [doc_file, doc_mode, doc_sections, doc_first, doc_last, doc_method,
                   auto_convert, lang_hint] + voice_opts, target, **QUEUE)
    convert_btn.click(convert_text, [target, lang_hint], target, **QUEUE)
    fixes.input(set_fixes, fixes, None)

    # ---- Generate tab ----
    engine.input(engine_options, engine, [kokoro_voice, xtts_lang])
    gen_args = [ref_state, ref_text, target, consent, auto_convert, lang_hint] + voice_opts
    gen_btn.click(generate, gen_args, [result_audio, spoken_text, result_files], **QUEUE)
    # One click: every step with the current settings, each only if the previous one
    # succeeded. Steps that are not needed (Kokoro has no reference; a loaded saved voice
    # is already prepared) are skipped. Status (with % and time left) shows on this tab.
    extra = [media, ref_state, engine]
    run_btn.click(precheck_all, [media, target, consent, ref_state, engine], status).success(
        maybe_clear, extra, prep_outputs).success(
        with_status(prepare_audio, "1/6 audio ready", 2, "audio"), prep_args + extra,
        [prep_state, prep_audio, status], **QUEUE).success(
        with_status(run_diarization, "2/6 speakers found", 3, "audio"), [prep_state] + extra,
        [diar_state, table, speaker, status], **QUEUE).success(
        with_status(reference_controls, "3/6 speaker chosen", 2, "audio"),
        [diar_state, speaker] + extra, [ref_start, ref_seconds, status]).success(
        with_status(make_reference, "4/6 reference ready", 3, "audio"), ref_args + extra,
        [ref_state, ref_audio, ref_text, status], **QUEUE).success(
        with_status(transcribe, "5/6 reference text ready", 1, "reftext"),
        [ref_state] + extra, [ref_text, status], **QUEUE).success(
        with_status(generate, "Done ✓", 3), gen_args + extra,
        [result_audio, spoken_text, result_files, status], **QUEUE)

    # ---- Settings tab ----
    slider_outputs = [length, ref_seconds, doc_last]
    engine_outputs = [engine, kokoro_voice, xtts_lang]
    save_btn.click(save_settings, setting_boxes + [length, ref_seconds],
                   [settings_msg] + slider_outputs + engine_outputs)
    reset_btn.click(reset_settings, [length, ref_seconds],
                    setting_boxes + [settings_msg] + slider_outputs + engine_outputs)


if __name__ == "__main__":
    demo.queue().launch(server_name=config.SERVER_NAME, server_port=config.SERVER_PORT,
                        max_file_size=config.MAX_UPLOAD_SIZE)
