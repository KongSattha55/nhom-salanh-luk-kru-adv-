"""Khmer Spark-TTS inference.

The fine-tuned LLM (SingSing55/Khmer-Spark-TTS) predicts BiCodec tokens; the
frozen BiCodec codec + wav2vec2 from SparkAudio/Spark-TTS-0.5B turn reference
audio into global (speaker) tokens and decode tokens back into a waveform.
"""

import os
import re
import threading
import unicodedata
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from sparktts.models.audio_tokenizer import BiCodecTokenizer

ROOT = Path(__file__).resolve().parent.parent
LLM_DIR = Path(os.environ.get("KHMER_LLM_DIR", ROOT / "models"))
CODEC_DIR = Path(os.environ.get("SPARK_CODEC_DIR", ROOT / "models" / "spark-base"))

SAMPLE_RATE = 16000
# Training clips were capped at 12 s (~50 semantic tokens per second).
MAX_CHARS_PER_CHUNK = 120
# Sampling settings used for the model's own benchmark (training_config.json).
GEN_DEFAULTS = dict(temperature=0.7, top_k=50, top_p=0.95, max_new_tokens=1024)


def pick_device() -> torch.device:
    name = os.environ.get("TTS_DEVICE")
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Apple's MPS is not picked automatically: BiCodec decoding fails on it ("Output channels > 65536")
    # for all but very short clips, and PYTORCH_ENABLE_MPS_FALLBACK does not cover that error.
    return torch.device("cpu")


def _cluster_cut(text: str, limit: int) -> int:
    """Largest cut <= limit that does not split a Khmer cluster (vowel signs, coeng + subscript)."""
    cut = limit
    while cut > 1 and (unicodedata.category(text[cut])[0] == "M" or text[cut - 1] == "្"):
        cut -= 1
    return cut


def split_text(text: str, limit: int = MAX_CHARS_PER_CHUNK) -> list[str]:
    """Split on Khmer/Latin sentence punctuation, then pack into chunks <= limit."""
    text = re.sub(r"\s+", " ", text).strip()
    # Khmer ។ ៕ always end a sentence; Latin ?!. only before a space, so "1.5" stays whole.
    sentences = [s.strip() for s in re.split(r"(?<=[។៕])\s*|(?<=[?!.])\s+", text) if s.strip()]
    chunks, current = [], ""
    for sentence in sentences:
        # A single over-long sentence is split on spaces (or zero-width spaces), else at a cluster boundary.
        while len(sentence) > limit:
            cut = max(sentence.rfind(" ", 0, limit), sentence.rfind("​", 0, limit))
            cut = cut if cut > 0 else _cluster_cut(sentence, limit)
            head, sentence = sentence[:cut].strip(" ​"), sentence[cut:].strip(" ​")
            if current:
                chunks.append(current)
                current = ""
            chunks.append(head)
        if current and len(current) + 1 + len(sentence) > limit:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


class KhmerTTS:
    def __init__(self, device: torch.device | None = None):
        self.device = device or pick_device()
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(LLM_DIR)
        self.model = AutoModelForCausalLM.from_pretrained(LLM_DIR, torch_dtype=dtype).to(self.device).eval()
        self.codec = BiCodecTokenizer(CODEC_DIR, device=self.device)
        self.lock = threading.Lock()

    def speaker_tokens(self, wav_path: str) -> torch.Tensor:
        """Global (speaker) token ids for a reference clip, shape (1, 32)."""
        global_ids, _ = self.codec.tokenize(wav_path)
        return global_ids.squeeze(0)

    def _generate_chunk(self, text: str, global_ids: torch.Tensor | None, gen: dict):
        prompt = f"<|task_tts|><|start_content|>{text}<|end_content|><|start_global_token|>"
        if global_ids is not None:
            prompt += "".join(f"<|bicodec_global_{i}|>" for i in global_ids.flatten().tolist())
            prompt += "<|end_global_token|><|start_semantic_token|>"

        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.device)
        out = self.model.generate(
            **inputs,
            do_sample=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            **gen,
        )
        decoded = self.tokenizer.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=False)

        semantic = [int(t) for t in re.findall(r"bicodec_semantic_(\d+)", decoded)]
        if not semantic:
            raise RuntimeError("model produced no semantic tokens")
        if global_ids is None:
            found = [int(t) for t in re.findall(r"bicodec_global_(\d+)", decoded)][:32]
            if len(found) != 32:
                raise RuntimeError(f"model produced {len(found)} global tokens, expected 32")
            global_ids = torch.tensor([found])

        wav = self.codec.detokenize(
            global_ids.long().to(self.device),
            torch.tensor([semantic]).long().to(self.device),
        )
        return wav, global_ids

    @torch.inference_mode()
    def synthesize(self, text: str, reference_wav: str | None = None, **gen) -> np.ndarray:
        gen = {**GEN_DEFAULTS, **{k: v for k, v in gen.items() if v is not None}}
        chunks = split_text(text)
        if not chunks:
            raise ValueError("text is empty")

        with self.lock:
            global_ids = self.speaker_tokens(reference_wav) if reference_wav else None
            pieces = []
            for chunk in chunks:
                # Without a reference, the first chunk's generated voice is reused
                # so a long text keeps one speaker.
                wav, global_ids = self._generate_chunk(chunk, global_ids, gen)
                pieces.append(wav)
                pieces.append(np.zeros(int(0.15 * SAMPLE_RATE), dtype=np.float32))
        return np.concatenate(pieces[:-1]).astype(np.float32)
