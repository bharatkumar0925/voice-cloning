import os
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

import gc
import re

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModel

import config


def split_long_unit(text, max_chars):
    """Split an overlong sentence at clause punctuation, then word boundaries."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text]

    clauses = re.split(r"(?<=[,،;:])\s*", text)
    if len(clauses) == 1:
        clauses = re.split(r"\s+", text)

    result = []
    current = ""

    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue

        if len(clause) > max_chars:
            if current:
                result.append(current)
                current = ""
            words = clause.split()
            for word in words:
                if not current:
                    current = word
                elif len(current) + 1 + len(word) <= max_chars:
                    current += " " + word
                else:
                    result.append(current)
                    current = word
            continue

        if not current:
            current = clause
        elif len(current) + 1 + len(clause) <= max_chars:
            current += " " + clause
        else:
            result.append(current)
            current = clause

    if current:
        result.append(current)

    return result


def chunk_text(text, max_chars=config.MAX_CHUNK_CHARS):
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        raise ValueError(f"{config.TARGET_TEXT_PATH} is empty.")

    sentences = re.split(r"(?<=[।!?])\s+|\n+", text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    current = ""

    for sentence in sentences:
        units = split_long_unit(sentence, max_chars)

        for unit in units:
            if not current:
                current = unit
            elif len(current) + 1 + len(unit) <= max_chars:
                current += " " + unit
            else:
                chunks.append(current.strip())
                current = unit

    if current:
        chunks.append(current.strip())

    return chunks


def normalize_generated_audio(generated_audio):
    if isinstance(generated_audio, dict):
        for key in ("audio", "waveform", "wav"):
            if key in generated_audio:
                generated_audio = generated_audio[key]
                break
    elif isinstance(generated_audio, (tuple, list)) and len(generated_audio) > 0:
        first = generated_audio[0]
        if isinstance(first, (torch.Tensor, np.ndarray)):
            generated_audio = first

    if isinstance(generated_audio, torch.Tensor):
        generated_audio = generated_audio.detach().float().cpu().numpy()

    generated_audio = np.asarray(generated_audio).squeeze()

    if generated_audio.size == 0:
        raise ValueError("Model returned an empty audio array (0 samples).")

    if generated_audio.ndim != 1:
        raise ValueError(
            f"Unexpected generated audio shape: {generated_audio.shape}"
        )

    generated_audio = generated_audio.astype(np.float32)

    if not np.isfinite(generated_audio).all():
        raise ValueError("Generated audio contains invalid values.")

    peak = float(np.max(np.abs(generated_audio)))
    if peak < 1e-5:
        raise ValueError("Generated audio is almost silent.")

    if peak > 1.0:
        generated_audio = generated_audio / peak

    return generated_audio


def _load_indic_f5_model(device: str):
    model = AutoModel.from_pretrained(
        config.INDICF5_MODEL,
        trust_remote_code=True,
    )
    return model.to(device).eval()


def _release_model(model) -> None:
    if model is not None:
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def clone_voice(audio_path, reference_text, target_text):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nLoading {config.INDICF5_MODEL} on {device}...")

    model = _load_indic_f5_model(device)

    chunks = chunk_text(target_text)
    print(f"\nTarget text length: {len(target_text)} characters")
    print(f"Number of chunks: {len(chunks)}")

    for index, chunk in enumerate(chunks, start=1):
        print(f"Chunk {index}/{len(chunks)}: {len(chunk)} characters")

    audio_chunks = []
    ref_audio_str = str(audio_path)
    ref_text_str = reference_text.strip()
    if ref_text_str and ref_text_str[-1] not in "।!?.,":
        ref_text_str += "।"

    for index, chunk in enumerate(chunks, start=1):
        print(f"\nGenerating chunk {index}/{len(chunks)}...")
        print(chunk)

        try:
            with torch.inference_mode():
                generated = model(
                    chunk,
                    ref_audio_path=ref_audio_str,
                    ref_text=ref_text_str,
                )
        except RuntimeError as exc:
            err_msg = str(exc)
            is_cudnn_issue = (
                "cudnn" in err_msg.lower()
                or "127" in err_msg
                or "cublas" in err_msg.lower()
                or "cuda" in err_msg.lower()
            )
            if device == "cuda" and is_cudnn_issue and config.DISABLE_CUDNN_ON_ERROR:
                print(
                    f"\nCUDA/cuDNN runtime issue detected ({err_msg}). "
                    "Disabling cuDNN and retrying chunk..."
                )
                torch.backends.cudnn.enabled = False
                _release_model(model)
                model = _load_indic_f5_model(device)
                try:
                    with torch.inference_mode():
                        generated = model(
                            chunk,
                            ref_audio_path=ref_audio_str,
                            ref_text=ref_text_str,
                        )
                except RuntimeError as retry_exc:
                    if not config.CPU_FALLBACK_ON_CUDA_ERROR:
                        raise
                    print(
                        f"\nRetry on CUDA failed ({retry_exc}). "
                        "Falling back to CPU for synthesis..."
                    )
                    _release_model(model)
                    device = "cpu"
                    model = _load_indic_f5_model(device)
                    with torch.inference_mode():
                        generated = model(
                            chunk,
                            ref_audio_path=ref_audio_str,
                            ref_text=ref_text_str,
                        )
            else:
                raise

        normalized = normalize_generated_audio(generated)
        audio_chunks.append(normalized)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pause = np.zeros(
        int(config.CHUNK_PAUSE_SECONDS * config.OUTPUT_SAMPLE_RATE),
        dtype=np.float32,
    )

    output_parts = []
    for index, chunk_audio in enumerate(audio_chunks):
        if index:
            output_parts.append(pause)
        output_parts.append(chunk_audio)

    final_audio = np.concatenate(output_parts)
    duration = len(final_audio) / config.OUTPUT_SAMPLE_RATE

    config.OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        str(config.OUTPUT_PATH),
        final_audio,
        config.OUTPUT_SAMPLE_RATE,
        subtype="PCM_16",
    )

    print(f"\nGenerated duration: {duration:.2f} seconds")
    print("Generated audio saved:", config.OUTPUT_PATH)

    _release_model(model)
