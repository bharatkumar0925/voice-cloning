import gc
import json
import os

import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from pyannote.audio import Pipeline

import config
from audio_extraction import prepare_reference_audio
from transliteration import english_to_phonetic_devanagari


def diarize_and_extract_speaker(audio_path):
    if not config.HF_TOKEN:
        raise RuntimeError(
            "HF_TOKEN is missing. Set HF_TOKEN in your environment "
            "or define `token` in hf_token.py."
        )

    print("\nLoading pyannote speaker diarization...")
    pipeline = Pipeline.from_pretrained(
        config.DIARIZATION_MODEL,
        token=config.HF_TOKEN,
    )
    if pipeline is None:
        raise RuntimeError("Could not load the pyannote diarization model.")

    pipeline.to(torch.device(config.DIARIZATION_DEVICE))
    print("Running speaker diarization...")

    audio, sr = sf.read(audio_path, dtype="float32")

    if audio.ndim == 1:
        audio_ch = audio[np.newaxis, :]
    else:
        audio_ch = audio.T

    waveform = torch.from_numpy(
        np.ascontiguousarray(audio_ch)
    ).float()

    output = pipeline({
        "waveform": waveform,
        "sample_rate": sr,
    })
    diarization = getattr(output, "speaker_diarization", output)

    turns = []
    speaker_totals = {}

    for turn, speaker in diarization:
        start = max(0.0, float(turn.start))
        end = max(start, float(turn.end))
        if end <= start:
            continue
        turns.append((start, end, str(speaker)))
        speaker_totals[str(speaker)] = (
            speaker_totals.get(str(speaker), 0.0) + (end - start)
        )

    del pipeline
    gc.collect()

    if not turns:
        raise RuntimeError("pyannote did not detect any speaker segments.")

    turns.sort(key=lambda item: item[0])

    print("\nDetected speakers")
    print("-" * 50)
    for speaker, seconds in sorted(
        speaker_totals.items(), key=lambda item: item[0]
    ):
        print(f"{speaker}: approximately {seconds:.2f} seconds")

    available_speakers = list(speaker_totals.keys())

    if config.SELECTED_SPEAKER is None:
        selected_speaker = turns[0][2]
        print(f"\nNo speaker selected. Using first detected speaker: {selected_speaker}")
    else:
        selected_speaker = config.SELECTED_SPEAKER
        if selected_speaker not in available_speakers:
            raise ValueError(
                f"{selected_speaker} was not detected. Available IDs: "
                f"{', '.join(available_speakers)}"
            )

    mono = np.mean(audio, axis=1) if audio.ndim == 2 else audio
    max_frames = len(mono)
    max_duration = (
        6.0 if config.SPEAKER_DURATION_SECONDS is None
        else float(config.SPEAKER_DURATION_SECONDS)
    )
    if max_duration <= 0:
        raise ValueError("SPEAKER_DURATION_SECONDS must be greater than zero.")

    speaker_turns = [
        (start, end)
        for start, end, speaker in turns
        if speaker == selected_speaker and (end - start) >= 0.4
    ]
    if not speaker_turns:
        raise RuntimeError(f"No usable turns found for {selected_speaker}.")

    longest_turn = max(speaker_turns, key=lambda t: t[1] - t[0])
    longest_dur = longest_turn[1] - longest_turn[0]

    selected_parts = []
    selected_speech_seconds = 0.0

    if longest_dur >= min(config.MIN_SINGLE_SEGMENT_SECONDS, max_duration):
        start, end = longest_turn
        take_dur = min(end - start, max_duration)
        start_frame = max(0, int(start * sr))
        end_frame = min(max_frames, int((start + take_dur) * sr))
        part = mono[start_frame:end_frame]
        if len(part) > 0:
            selected_parts.append(part)
            selected_speech_seconds = len(part) / sr
    else:
        remaining_speech = max_duration
        for start, end in speaker_turns:
            if remaining_speech <= 0:
                break
            segment_duration = min(end - start, remaining_speech)
            start_frame = max(0, int(start * sr))
            end_frame = min(max_frames, int((start + segment_duration) * sr))
            part = mono[start_frame:end_frame]
            if len(part) == 0:
                continue
            selected_parts.append(part)
            actual_duration = len(part) / sr
            selected_speech_seconds += actual_duration
            remaining_speech -= actual_duration

    if not selected_parts:
        raise RuntimeError(f"No usable audio found for {selected_speaker}.")

    pause = np.zeros(int(0.15 * sr), dtype=np.float32)
    pieces = []
    for index, part in enumerate(selected_parts):
        if index:
            pieces.append(pause)
        pieces.append(part)

    raw_speaker_audio = np.concatenate(pieces)
    speaker_audio = prepare_reference_audio(
        raw_speaker_audio,
        sr=sr,
        target_rms=config.REFERENCE_TARGET_RMS,
    )

    speaker_audio_path = config.SELECTED_SPEAKER_PATH
    sf.write(speaker_audio_path, speaker_audio, sr, subtype="PCM_16")

    print(f"\nSelected speaker: {selected_speaker}")
    print(f"Raw selected speech duration: {selected_speech_seconds:.2f}s")
    print(f"Final normalized reference duration: {len(speaker_audio) / sr:.2f}s")
    print(f"Saved speaker reference: {speaker_audio_path}")

    return speaker_audio_path


_WHISPER = {}


def _get_whisper():
    """Load Whisper once and keep it (loading is the slow part); optional settings
    WHISPER_DEVICE / WHISPER_COMPUTE / WHISPER_THREADS fall back to the old behaviour."""
    device = getattr(config, "WHISPER_DEVICE", "cpu")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    compute = getattr(config, "WHISPER_COMPUTE", "int8")
    threads = int(getattr(config, "WHISPER_THREADS", 0) or 0) or max(4, (os.cpu_count() or 4) // 2)
    key = (config.WHISPER_MODEL, device, compute, threads)
    if key not in _WHISPER:
        _WHISPER.clear()
        gc.collect()
        _WHISPER[key] = WhisperModel(config.WHISPER_MODEL, device=device,
                                     compute_type=compute, cpu_threads=threads)
    return _WHISPER[key]


def transcribe_audio(audio_path, progress=None):
    """progress(fraction, note) is optional."""
    print("\nLoading Faster-Whisper...")
    if progress:
        progress(0.02, "loading model")
    whisper = _get_whisper()

    print("Transcribing selected speaker audio...")
    segments, info = whisper.transcribe(
        str(audio_path),
        language=config.WHISPER_LANGUAGE,
        task="transcribe",
        beam_size=5,
        vad_filter=True,
    )

    pieces = []
    for segment in segments:
        pieces.append(segment.text.strip())
        if progress and info.duration:
            progress(min(0.98, segment.end / info.duration), "listening")
    transcript = " ".join(pieces).strip()

    del whisper
    if not getattr(config, "KEEP_MODELS_LOADED", True):
        _WHISPER.clear()
    gc.collect()

    if not transcript:
        raise ValueError("Whisper returned an empty transcript.")

    print("Detected reference language:", info.language)
    return transcript


def get_reference_transcript(audio_path):
    mode = (config.TRANSLITERATION_MODE or "simple").strip().lower()
    audio_hash = config.get_file_hash(
        audio_path,
        extra_salt=f"|lang={config.WHISPER_LANGUAGE}|xlit_mode={mode}",
    )

    if (
        not config.FORCE_TRANSCRIBE
        and config.TRANSCRIPT_PATH.exists()
        and config.CACHE_PATH.exists()
    ):
        try:
            cache = json.loads(config.CACHE_PATH.read_text(encoding="utf-8"))
            if cache.get("audio_hash") == audio_hash:
                transcript = config.TRANSCRIPT_PATH.read_text(
                    encoding="utf-8"
                ).strip()
                if transcript:
                    print("\nUsing cached reference transcription:")
                    print(transcript)
                    return transcript
        except (json.JSONDecodeError, OSError):
            print("Invalid transcript cache. Re-transcribing.")

    raw_transcript = transcribe_audio(audio_path)
    print("\nRaw reference transcript:")
    print(raw_transcript)

    phonetic_transcript = english_to_phonetic_devanagari(
        raw_transcript,
        mode=mode,
    )

    print(f"\nPhonetic Devanagari reference transcript (mode='{mode}'):")
    print("-" * 60)
    print(phonetic_transcript)
    print("-" * 60)

    config.TRANSCRIPT_PATH.write_text(phonetic_transcript + "\n", encoding="utf-8")
    config.CACHE_PATH.write_text(
        json.dumps(
            {
                "audio_hash": audio_hash,
                "xlit_mode": mode,
                "raw_transcript": raw_transcript,
                "phonetic_transcript": phonetic_transcript,
            },
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )
    return phonetic_transcript
