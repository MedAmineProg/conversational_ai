"""STT-noise augmentation: round-trip the gold set through TTS -> (phone-like
perturbation) -> Whisper to create realistically-noisy variants.

    python -m evaluation.augment_stt

The classifier's real input is Whisper output, not clean text. A plain
pyttsx3 -> Whisper round-trip is too clean (Whisper transcribes synthetic
speech almost perfectly), so we degrade the audio first — band-limit to a phone
band (300-3400 Hz) and overlay white noise — to induce the kind of ASR errors
real calls produce, while keeping the noise moderate so the intent-bearing
words usually survive. (This approximates ASR-style variation, NOT true
phone-line noise.) Output is cached (gitignored) and consumed by
train_intent_model.py --augment. Each original produces at most one variant;
the clean originals stay in training too, anchoring the labels.
"""

import argparse
import io
import json
import logging
import os

logging.basicConfig(level=logging.WARNING)
logging.getLogger("server").setLevel(logging.ERROR)  # quiet the STT/TTS chatter

OUT_PATH = os.path.join("evaluation", "datasets", "cache", "stt_augmented.jsonl")


def perturb(wav_bytes: bytes, noise_gain_db: float) -> bytes:
    """Phone-band-limit + overlay white noise at (signal_dBFS + noise_gain_db)."""
    from pydub import AudioSegment
    from pydub.generators import WhiteNoise

    seg = AudioSegment.from_file(io.BytesIO(wav_bytes))
    seg = seg.high_pass_filter(300).low_pass_filter(3400)
    noise = WhiteNoise().to_audio_segment(duration=len(seg)).apply_gain(seg.dBFS + noise_gain_db)
    seg = seg.overlay(noise)
    out = io.BytesIO()
    seg.export(out, format="wav")
    return out.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise-gain", type=float, default=0.0,
                    help="white-noise level relative to signal dBFS (0 = equal; higher = noisier/more destructive)")
    ap.add_argument("--out", default=OUT_PATH)
    args = ap.parse_args()

    import asyncio
    from evaluation import data
    from server.audio_processing.stt import load_model, transcribe_audio_bytes
    from server.audio_processing.tts import PyTTSX3Engine, TTSConfig, TTSProvider

    load_model()
    tts = PyTTSX3Engine(TTSConfig(provider=TTSProvider.PYTTSX3))
    rows = data.load_indomain(include_edge_cases=False)
    print(f"Augmenting {len(rows)} utterances (noise_gain={args.noise_gain}dB)...")

    async def variant(text):
        audio = perturb(tts.text_to_speech_bytes(text), args.noise_gain)
        return (await transcribe_audio_bytes(audio)).strip()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    kept = same = empty = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            try:
                noisy = asyncio.run(variant(r["text"]))
            except Exception as e:
                noisy = ""
                logging.warning(f"augment failed for {r['text']!r}: {e}")
            if not noisy:
                empty += 1
                continue
            if noisy.lower().strip(".,!?") == r["text"].lower().strip(".,!?"):
                same += 1  # transcribed cleanly; still keep (harmless reinforcement)
            f.write(json.dumps(
                {"text": noisy, "intent": r["intent"], "orig_text": r["text"], "orig_index": i},
                ensure_ascii=False) + "\n")
            kept += 1
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(rows)}  (kept={kept}, unchanged={same}, empty={empty})")

    print(f"\nWrote {kept} variants to {args.out} "
          f"({kept - same} genuinely noisy, {same} unchanged, {empty} dropped-empty).")


if __name__ == "__main__":
    main()
