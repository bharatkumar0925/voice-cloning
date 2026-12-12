import gc
import hashlib
import json
from pathlib import Path

from faster_whisper import WhisperModel


def get_file_hash(file_path: Path, extra_salt: str = "") -> str:
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    if extra_salt:
        sha.update(extra_salt.encode("utf-8"))
    return sha.hexdigest()


def transcribe_audio(
    audio_path: Path,
    model_name: str = "large-v3",
    language: str = "hi",
    device: str = "cpu",
    compute_type: str = "int8",
    beam_size: int = 5,
    vad_filter: bool = True,
) -> str:
    print("\nLoading Faster-Whisper...")
    whisper = WhisperModel(
        model_name,
        device=device,
        compute_type=compute_type,
    )

    print("Transcribing selected speaker audio...")
    segments, info = whisper.transcribe(
        str(audio_path),
        language=language,
        task="transcribe",
        beam_size=beam_size,
        vad_filter=vad_filter,
    )

    transcript = " ".join(
        segment.text.strip() for segment in segments
    ).strip()

    del whisper
    gc.collect()

    if not transcript:
        raise ValueError("Whisper returned an empty transcript.")

    print("Detected language:", info.language)
    return transcript


def get_reference_transcript(
    audio_path: Path,
    transcript_path: Path = Path("reference_transcript.txt"),
    cache_path: Path = Path("transcript_cache.json"),
    force_transcribe: bool = False,
    model_name: str = "large-v3",
    language: str = "hi",
    device: str = "cpu",
    compute_type: str = "int8",
    beam_size: int = 5,
    vad_filter: bool = True,
) -> str:
    audio_hash = get_file_hash(audio_path)

    if (
        not force_transcribe
        and transcript_path.exists()
        and cache_path.exists()
    ):
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            if cache.get("audio_hash") == audio_hash:
                transcript = transcript_path.read_text(
                    encoding="utf-8"
                ).strip()
                if transcript:
                    print("\nUsing cached reference transcription.")
                    print(transcript)
                    return transcript
        except (json.JSONDecodeError, OSError):
            print("Invalid transcript cache. Re-transcribing.")

    transcript = transcribe_audio(
        audio_path=audio_path,
        model_name=model_name,
        language=language,
        device=device,
        compute_type=compute_type,
        beam_size=beam_size,
        vad_filter=vad_filter,
    )

    print("\nReference transcript")
    print("-" * 60)
    print(transcript)
    print("-" * 60)

    transcript_path.write_text(transcript + "\n", encoding="utf-8")
    cache_path.write_text(
        json.dumps({"audio_hash": audio_hash}, indent=4),
        encoding="utf-8",
    )
    return transcript
