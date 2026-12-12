import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import soundfile as sf

import config


def extract_audio_track(media_path, track_number=config.AUDIO_TRACK):
    if track_number < 1:
        raise ValueError("AUDIO_TRACK must be a 1-based positive integer (default is 1).")

    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg was not found on PATH. Install ffmpeg and add it to your system PATH "
            "to extract audio from video/media files."
        )

    start = float(config.START_SECONDS)
    if start < 0:
        raise ValueError("START_SECONDS cannot be negative.")

    end = None if config.END_SECONDS is None else float(config.END_SECONDS)
    if end is not None and end <= start:
        raise ValueError("END_SECONDS must be greater than START_SECONDS.")

    pad = max(0.0, float(config.WINDOW_PADDING_SECONDS))
    padded_start = max(0.0, start - pad)
    padded_end = None if end is None else (end + pad)

    inner_start = start - padded_start
    inner_duration = None if end is None else (end - start)

    track_index = track_number - 1
    window_tag = f"track={track_number}|start={start}|end={end}|pad={pad}"
    cache_key = config.get_file_hash(media_path, extra_salt=f"|{window_tag}")

    config.EXTRACTED_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    safe_end_label = "end" if end is None else f"{end:g}"
    expected_path = (
        config.EXTRACTED_AUDIO_DIR
        / f"{media_path.stem}_t{track_number}_{start:g}-{safe_end_label}_p{pad:g}.wav"
    )
    hash_path = expected_path.with_suffix(".sha256")
    meta_path = expected_path.with_suffix(".json")

    trim_meta = {
        "inner_start": inner_start,
        "inner_duration": inner_duration,
    }

    if (
        expected_path.exists()
        and hash_path.exists()
        and meta_path.exists()
        and hash_path.read_text(encoding="utf-8").strip() == cache_key
    ):
        print("Using cached padded audio window:", expected_path)
        return expected_path, trim_meta

    print(
        f"\nExtracting audio track {track_number} window "
        f"[{padded_start:.2f}s to "
        f"{'end' if padded_end is None else f'{padded_end:.2f}s'}] "
        f"from: {media_path}"
    )

    command = ["ffmpeg", "-y"]
    if padded_start > 0:
        command.extend(["-ss", f"{padded_start:.6f}"])
    command.extend(["-i", str(media_path)])
    if padded_end is not None:
        command.extend(["-t", f"{padded_end - padded_start:.6f}"])

    command.extend([
        "-map", f"0:a:{track_index}",
        "-vn",
        "-acodec", "pcm_s16le",
        str(expected_path),
    ])

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Failed to extract audio track {track_number} (stream 0:a:{track_index}) "
            f"from '{media_path}'. Verify that the file has at least {track_number} "
            f"audio track(s).\nffmpeg stderr:\n{result.stderr.strip()}"
        )

    if not expected_path.exists() or expected_path.stat().st_size == 0:
        raise RuntimeError(f"Extracted audio file is empty: {expected_path}")

    hash_path.write_text(cache_key, encoding="utf-8")
    meta_path.write_text(json.dumps(trim_meta, indent=2), encoding="utf-8")
    print("Padded audio window extracted:", expected_path)
    return expected_path, trim_meta


_TQDM = re.compile(r"(\d{1,3})%\|[^|]*\|\s*[\d.]+/[\d.]+\s*\[([\d:]+)<([\d:?]+)")


def _to_seconds(text):
    if "?" in text:
        return None
    seconds = 0
    for part in text.split(":"):
        seconds = seconds * 60 + int(part)
    return seconds


def run_with_progress(command, on_progress=None):
    """Like subprocess.run(check=True); reads tqdm progress from stderr (fraction, eta_s)."""
    process = subprocess.Popen(command, stderr=subprocess.PIPE, bufsize=0)
    tail = ""
    while True:
        data = process.stderr.read(4096)
        if not data:
            break
        text = data.decode("utf-8", "replace")
        try:
            sys.stderr.write(text)
            sys.stderr.flush()
        except Exception:
            pass
        tail = (tail + text)[-4000:]
        found = _TQDM.findall(tail[-400:]) if on_progress else None
        if found:
            percent, _, remaining = found[-1]
            on_progress(min(int(percent), 100) / 100, _to_seconds(remaining))
    code = process.wait()
    if code:
        raise subprocess.CalledProcessError(code, command, stderr=tail)


def _resolve_device(name):
    if (name or "cpu").lower() != "auto":
        return name
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _demucs_jobs():
    wanted = int(getattr(config, "DEMUCS_JOBS", 0) or 0)
    return wanted if wanted > 0 else max(1, min(4, (os.cpu_count() or 2) // 2))


def separate_vocals(audio_path, progress=None):
    print("\nStarting Demucs separation...")
    config.DEMUCS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    source_hash = config.get_file_hash(audio_path)
    expected_path = (
        config.DEMUCS_OUTPUT_DIR / config.DEMUCS_MODEL / audio_path.stem / "vocals.wav"
    )
    hash_path = expected_path.parent / "source.sha256"

    if expected_path.exists() and hash_path.exists():
        if hash_path.read_text(encoding="utf-8").strip() == source_hash:
            print("Using cached Demucs vocals:", expected_path)
            return expected_path

    device = _resolve_device(config.DEMUCS_DEVICE)
    command = [
        sys.executable, "-m", "demucs",
        "--two-stems", "vocals",
        "-n", config.DEMUCS_MODEL,
        "--device", device,
        "-o", str(config.DEMUCS_OUTPUT_DIR),
    ]
    # On CPU, -j runs the audio segments in parallel threads: same result, much faster.
    jobs = _demucs_jobs() if device == "cpu" else 0
    if jobs > 1:
        command += ["-j", str(jobs)]
    command.append(str(audio_path))
    print(f"Demucs: device={device}" + (f", jobs={jobs}" if jobs > 1 else ""))
    run_with_progress(command, progress)

    if not expected_path.exists():
        matches = list(
            (config.DEMUCS_OUTPUT_DIR / config.DEMUCS_MODEL).glob("**/vocals.wav")
        )
        if not matches:
            raise FileNotFoundError(
                "Demucs finished, but vocals.wav could not be located."
            )
        expected_path = max(matches, key=lambda p: p.stat().st_mtime)

    hash_path = expected_path.parent / "source.sha256"
    hash_path.write_text(source_hash, encoding="utf-8")

    print("Vocal separation completed:", expected_path)
    return expected_path


def extract_audio_segment(vocals_path, trim_meta):
    print("\nTrimming to exact target time window...")
    audio, sr = sf.read(vocals_path, dtype="float32")
    total_samples = len(audio) if audio.ndim == 1 else audio.shape[0]
    clip_duration = total_samples / sr

    inner_start = float(trim_meta["inner_start"])
    inner_duration = trim_meta["inner_duration"]

    start_idx = max(0, int(round(inner_start * sr)))
    if start_idx >= total_samples:
        raise ValueError(
            f"START_SECONDS ({config.START_SECONDS}s) exceeds media duration."
        )

    if inner_duration is None:
        end_idx = total_samples
    else:
        end_idx = min(
            total_samples,
            int(round((inner_start + float(inner_duration)) * sr)),
        )

    if end_idx <= start_idx:
        raise ValueError("Trimmed audio segment is empty.")

    selected = audio[start_idx:end_idx]
    output_path = config.PROCESSED_REFERENCE_PATH
    sf.write(output_path, selected, sr, subtype="PCM_16")

    actual_start = start_idx / sr
    actual_end = end_idx / sr
    print(f"Padded vocal clip duration: {clip_duration:.2f}s")
    print(f"Trimmed slice inside clip: {actual_start:.2f}s to {actual_end:.2f}s")
    print(f"Final target duration: {actual_end - actual_start:.2f}s")
    return output_path


def inspect_audio(audio_path):
    audio, sr = sf.read(audio_path, dtype="float32")
    print("\nAudio information")
    print("-" * 50)
    print("Sample rate:", sr)
    print("Duration:", round(len(audio) / sr, 2), "seconds")
    print("Shape:", audio.shape)
    print("Peak amplitude:", float(np.max(np.abs(audio))))
    print("RMS amplitude:", float(np.sqrt(np.mean(audio ** 2))))
    print("Channels:", "Stereo" if audio.ndim == 2 else "Mono")


def prepare_reference_audio(
    audio: np.ndarray,
    sr: int,
    target_rms: float = config.REFERENCE_TARGET_RMS,
) -> np.ndarray:
    """Trim leading/trailing near-silence and normalize RMS to target_rms."""
    peak = float(np.max(np.abs(audio)))
    if peak > 1e-6:
        threshold = 0.015 * peak
        non_silent = np.where(np.abs(audio) > threshold)[0]
        if len(non_silent) > 0:
            pad = int(0.05 * sr)
            start = max(0, int(non_silent[0]) - pad)
            end = min(len(audio), int(non_silent[-1]) + pad)
            audio = audio[start:end]

    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms > 1e-6:
        audio = audio * (target_rms / rms)

    max_val = float(np.max(np.abs(audio)))
    if max_val > 0.99:
        audio = audio * (0.99 / max_val)

    return audio.astype(np.float32)
