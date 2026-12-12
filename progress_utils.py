"""Progress text with percentage and time left, plus chunked speech generation."""

import re
import time

import numpy as np
import soundfile as sf


def fmt_time(seconds):
    s = int(round(seconds))
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"


class Tracker:
    """Turns (fraction, note) into 'Label · note · 37% · ~1m 20s left' for gr.Progress."""

    def __init__(self, label, progress):
        self.label, self.progress, self.start = label, progress, time.time()

    def update(self, fraction, note="", eta=None):
        fraction = max(0.0, min(1.0, float(fraction)))
        if eta is None and fraction >= 0.03:
            eta = (time.time() - self.start) * (1 - fraction) / fraction
        parts = [self.label] + ([note] if note else []) + [f"{int(fraction * 100)}%"]
        if eta is not None and fraction < 1:
            parts.append(f"~{fmt_time(eta)} left")
        self.progress(fraction, desc=" · ".join(parts))

    def __call__(self, fraction, desc=""):      # lets it stand in for gr.Progress
        self.update(fraction, desc)


def split_text(text, max_chars):
    """Cut text into chunks of at most max_chars, at sentence ends where possible."""
    chunks, current = [], ""

    def push(piece):
        nonlocal current
        if current and len(current) + 1 + len(piece) <= max_chars:
            current += " " + piece
        else:
            if current:
                chunks.append(current)
            current = piece

    for sentence in re.split(r"(?<=[।.!?])\s+|\n+", text):
        sentence = sentence.strip()
        while len(sentence) > max_chars:                 # one very long sentence
            window = sentence[:max_chars]
            cut = max(window.rfind(c) for c in (",", ";", ":", " "))
            cut = cut + 1 if cut > max_chars * 0.4 else max_chars
            push(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if sentence:
            push(sentence)
    if current:
        chunks.append(current)
    return chunks


def synthesize_chunks(clone_voice, ref_path, ref_text, text, out_path, max_chars,
                      pause_seconds, update):
    """Run clone_voice chunk by chunk and join the audio. update(fraction, note, eta=None)."""
    chunks = split_text(text, max_chars)
    if not chunks:
        raise ValueError("There is no text to speak.")
    total, done, pieces, rate = sum(len(c) for c in chunks), 0, [], None
    for number, chunk in enumerate(chunks, 1):
        update(done / total, f"chunk {number}/{len(chunks)}")
        out_path.unlink(missing_ok=True)
        clone_voice(audio_path=ref_path, reference_text=ref_text, target_text=chunk)
        if not out_path.exists():
            raise RuntimeError("clone_voice did not write its output file.")
        audio, rate = sf.read(out_path, dtype="float32")
        pieces.append(audio.mean(axis=1) if audio.ndim > 1 else audio)
        done += len(chunk)
        update(done / total, f"chunk {number}/{len(chunks)} done")
    gap = np.zeros(int(pause_seconds * rate), dtype=np.float32)
    joined = []
    for index, piece in enumerate(pieces):
        if index:
            joined.append(gap)
        joined.append(piece)
    sf.write(out_path, np.concatenate(joined), rate, subtype="PCM_16")
    return len(chunks)
