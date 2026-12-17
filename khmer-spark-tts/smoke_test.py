"""Generate one sentence in text-only and voice-clone mode and report durations.

Usage: PYTHONPATH=vendor:src .venv/bin/python smoke_test.py [reference.wav] [out_dir]
"""
import sys
import time
from pathlib import Path

import soundfile as sf

from tts_engine import SAMPLE_RATE, KhmerTTS

TEXT = "គម្រោង វារី អគ្គិសនី ស្ទឹង អាតៃ មាន កម្លាំង មួយ រយ ម្ភៃ មេហ្កា វ៉ាត់"
ref = sys.argv[1] if len(sys.argv) > 1 else None
out = Path(sys.argv[2] if len(sys.argv) > 2 else ".")
out.mkdir(parents=True, exist_ok=True)

t = time.perf_counter()
tts = KhmerTTS()
print(f"loaded on {tts.device} in {time.perf_counter() - t:.1f}s")

for mode, reference in [("text_only", None), ("clone", ref)]:
    if mode == "clone" and not reference:
        continue
    t = time.perf_counter()
    wav = tts.synthesize(TEXT, reference)
    elapsed = time.perf_counter() - t
    path = out / f"smoke_{mode}.wav"
    sf.write(path, wav, SAMPLE_RATE)
    print(f"{mode}: {len(wav) / SAMPLE_RATE:.2f}s audio in {elapsed:.1f}s, peak {abs(wav).max():.2f} -> {path}")
