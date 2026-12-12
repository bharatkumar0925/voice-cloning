"""Voice engines the app can use.

Each engine gives the app a function  clone(audio_path, reference_text, target_text)  that
writes config.OUTPUT_PATH (the same contract as synthesis.clone_voice), so the app can call
it once per text chunk and show progress.

  indicf5  your existing synthesis.clone_voice (clones a voice, needs reference + its text)
  xtts     Coqui XTTS v2 (clones a voice from the reference audio, no text needed)
  kokoro   Kokoro-82M (fast, preset voices, no cloning)

Models load lazily and only one engine stays in memory.
"""

import gc
import os
from dataclasses import dataclass

import numpy as np
import soundfile as sf

import config


@dataclass(frozen=True)
class Engine:
    key: str
    label: str
    needs_reference: bool        # clones a voice from the reference clip
    needs_reference_text: bool   # also needs the transcript of that clip
    install: str


ENGINES = {
    "indicf5": Engine("indicf5", "IndicF5 (clone a voice)", True, True, ""),
    "xtts": Engine("xtts", "XTTS v2 (clone a voice)", True, False,
                   "pip install coqui-tts"),
    "kokoro": Engine("kokoro", "Kokoro (preset voices)", False, False,
                     "pip install kokoro   (Hindi also needs espeak-ng installed)"),
}
CHOICES = [(e.label, e.key) for e in ENGINES.values()]

KOKORO_VOICES = [
    ("Hindi female · hf_alpha", "hf_alpha"), ("Hindi female · hf_beta", "hf_beta"),
    ("Hindi male · hm_omega", "hm_omega"), ("Hindi male · hm_psi", "hm_psi"),
    ("English US female · af_heart", "af_heart"), ("English US female · af_bella", "af_bella"),
    ("English US male · am_adam", "am_adam"),
    ("English UK female · bf_emma", "bf_emma"), ("English UK male · bm_george", "bm_george"),
]
XTTS_LANGUAGES = ["hi", "en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs",
                  "ar", "zh-cn", "ja", "hu", "ko"]

_CACHE = {}   # loaded models, keyed by engine


def resolve_device(name):
    if (name or "cpu").lower() != "auto":
        return name
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def wants_devanagari(engine, kokoro_voice, xtts_language):
    """Does this engine read Hindi (Devanagari) text? Latin-script voices should not get it."""
    if engine == "kokoro":
        return str(kokoro_voice).startswith("h")
    if engine == "xtts":
        return xtts_language == "hi"
    return True


def release_others(keep):
    """Free the memory of every engine except `keep` (matters on a small GPU)."""
    dropped = [k for k in _CACHE if not k.startswith(keep)]
    for key in dropped:
        del _CACHE[key]
    if dropped:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def make_clone_fn(engine, *, kokoro_voice="hf_alpha", xtts_language="hi"):
    if engine == "indicf5":
        from synthesis import clone_voice

        return clone_voice
    if engine == "kokoro":
        return _kokoro_fn(kokoro_voice)
    if engine == "xtts":
        return _xtts_fn(xtts_language)
    raise ValueError(f"Unknown voice engine: {engine}")


# ---------------------------------------------------------------- Kokoro
def _kokoro_fn(voice):
    try:
        from kokoro import KPipeline
    except ImportError:
        raise RuntimeError(f"Kokoro is not installed. Run: {ENGINES['kokoro'].install}")
    code = voice[0]                      # h = Hindi, a = US English, b = UK English
    key = f"kokoro:{code}"
    if key not in _CACHE:
        try:
            device = resolve_device(config.TTS_DEVICE)
            _CACHE[key] = KPipeline(lang_code=code, device=device)
        except Exception as exc:
            raise RuntimeError(f"Could not start Kokoro ({exc}). For Hindi, install "
                               "espeak-ng and make sure it is on PATH.")
    pipeline = _CACHE[key]

    def clone(audio_path, reference_text, target_text):
        pieces = []
        for result in pipeline(target_text, voice=voice, speed=1.0):
            audio = result[2]            # (graphemes, phonemes, audio)
            if audio is not None:
                pieces.append(audio.detach().cpu().numpy())
        if not pieces:
            raise RuntimeError("Kokoro produced no audio for this text.")
        sf.write(config.OUTPUT_PATH, np.concatenate(pieces), 24000, subtype="PCM_16")

    return clone


# ---------------------------------------------------------------- XTTS v2
def _allowlist_xtts_globals():
    try:
        import torch
        from TTS.tts.configs.xtts_config import XttsConfig

        safe_globals = [XttsConfig]
        for mod_path, attr in [
            ("TTS.tts.models.xtts", "XttsAudioConfig"),
            ("TTS.tts.models.xtts", "XttsArgs"),
            ("TTS.config.shared_configs", "BaseDatasetConfig"),
        ]:
            try:
                mod = __import__(mod_path, fromlist=[attr])
                safe_globals.append(getattr(mod, attr))
            except Exception:
                pass
        torch.serialization.add_safe_globals(safe_globals)
    except Exception:
        pass


def _xtts_model():
    if "xtts" not in _CACHE:
        if not getattr(config, "XTTS_ACCEPT_LICENSE", False):
            raise RuntimeError(
                "XTTS v2 is released under the Coqui Public Model License (non-commercial). "
                "Read it at https://coqui.ai/cpml, then set XTTS_ACCEPT_LICENSE = True "
                "in app_config.py to use it.")
        try:
            os.environ["COQUI_TOS_AGREED"] = "1"
            _allowlist_xtts_globals()
            from TTS.api import TTS
        except ImportError:
            raise RuntimeError(f"XTTS is not installed. Run: {ENGINES['xtts'].install}")
        tts = TTS(config.XTTS_MODEL, progress_bar=False)
        tts.to(resolve_device(config.TTS_DEVICE))
        _CACHE["xtts"] = tts.synthesizer.tts_model
    return _CACHE["xtts"]


def _xtts_fn(language):
    model = _xtts_model()
    latents = {}

    def clone(audio_path, reference_text, target_text):
        # The voice is analysed once per reference, then reused for every chunk.
        key = str(audio_path)
        if key not in latents:
            latents.clear()
            latents[key] = model.get_conditioning_latents(audio_path=[key])
        gpt_cond_latent, speaker_embedding = latents[key]
        out = model.inference(target_text, language, gpt_cond_latent, speaker_embedding)
        wav = np.asarray(out["wav"], dtype=np.float32)
        sf.write(config.OUTPUT_PATH, wav, 24000, subtype="PCM_16")

    return clone
