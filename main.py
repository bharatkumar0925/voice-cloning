import config
from audio_extraction import (
    extract_audio_segment,
    extract_audio_track,
    inspect_audio,
    separate_vocals,
)
from diarization import (
    diarize_and_extract_speaker,
    get_reference_transcript,
)
from synthesis import clone_voice


def main():
    if not config.AUDIO_PATH.exists():
        raise FileNotFoundError(config.AUDIO_PATH)

    if not config.TARGET_TEXT_PATH.exists():
        raise FileNotFoundError(config.TARGET_TEXT_PATH)

    target_text = config.TARGET_TEXT_PATH.read_text(
        encoding="utf-8"
    ).strip()

    if not target_text:
        raise ValueError(f"{config.TARGET_TEXT_PATH} is empty.")

    # 0. Extract chosen audio track + padded time window before Demucs.
    padded_audio, trim_meta = extract_audio_track(
        config.AUDIO_PATH,
        track_number=config.AUDIO_TRACK,
    )

    # 1. Remove music/background accompaniment on just the padded window.
    vocals_path = separate_vocals(padded_audio)

    # 2. Trim the separated vocals to the exact [START_SECONDS, END_SECONDS] range.
    processed_audio = extract_audio_segment(vocals_path, trim_meta)
    inspect_audio(processed_audio)

    # 3. Identify speakers and extract the chosen speaker only.
    speaker_audio = diarize_and_extract_speaker(processed_audio)
    inspect_audio(speaker_audio)

    # 4. Transcribe the selected speaker audio and convert ref_text using TRANSLITERATION_MODE.
    reference_text = get_reference_transcript(speaker_audio)

    print("\nTarget text loaded from:", config.TARGET_TEXT_PATH)
    print("Target characters:", len(target_text))

    # 5. Generate target speech in manageable chunks.
    clone_voice(
        audio_path=speaker_audio,
        reference_text=reference_text,
        target_text=target_text,
    )


if __name__ == "__main__":
    main()
