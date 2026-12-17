# Khmer Spark-TTS web app

A FastAPI server and web page that run [SingSing55/Khmer-Spark-TTS](https://huggingface.co/SingSing55/Khmer-Spark-TTS),
a Spark-TTS 0.5B model fine-tuned on Khmer. The fine-tuned LLM predicts BiCodec tokens. The frozen BiCodec codec
and wav2vec2 from [SparkAudio/Spark-TTS-0.5B](https://huggingface.co/SparkAudio/Spark-TTS-0.5B) encode the
reference voice and decode the tokens into audio.

```
models/                 Khmer LLM + tokenizer (SingSing55/Khmer-Spark-TTS)
models/spark-base/      config.yaml, BiCodec/, wav2vec2-large-xlsr-53/ (SparkAudio/Spark-TTS-0.5B)
src/tts_engine.py       prompt building, generation, decoding, long-text chunking
src/app.py              FastAPI: GET / (web page), GET /health, POST /tts
src/index.html          web page
vendor/sparktts/        Spark-TTS inference code, pinned commit in VENDORED_FROM
download_models.py      resumable download of the weights (~4 GB)
smoke_test.py           one sentence in both modes, writes WAVs
```

## Run on a Mac (Apple Silicon) or any machine without Docker

```bash
brew install ffmpeg                    # to accept M4A/WebM reference clips (without Homebrew, install ffmpeg another way)
uv venv --python 3.12 .venv            # skip if .venv already exists
uv pip install --python .venv/bin/python torch==2.5.1 -r requirements.txt
.venv/bin/python download_models.py
PYTHONPATH=vendor:src .venv/bin/uvicorn app:app --app-dir src --port 8000
```

Then open http://localhost:8000. The device is CUDA if available, otherwise CPU. Set `TTS_DEVICE` to override it.

Macs run on CPU. The Apple GPU (`TTS_DEVICE=mps`) fails while decoding audio (`Output channels > 65536 not
supported at the MPS device`) for all but very short clips, even with `PYTORCH_ENABLE_MPS_FALLBACK=1`.

## Run with Docker (CPU only)

The image runs on CPU and needs no GPU. Tested on an Apple M4 Mac (arm64) with Docker Desktop. amd64 is untested.

The weights are not copied into the image. They are mounted read-only from `./models`, so download them
on the host once, using the Python setup above (`.venv/bin/python download_models.py`). Then:

```bash
docker compose up -d --build     # build and start
docker compose ps                # wait for "healthy"
docker compose logs -f           # follow the logs
docker compose down              # stop
```

Then open http://localhost:8000. Stop any native server on port 8000 first.

Measured on an M4 with 10 CPUs and 8.2 GB given to Docker:

- Memory: 1.6 GiB idle, up to 5.5 GiB while generating a 23 s clip. Give Docker at least 8 GB.
- Speed: **slow**. 8.5–11 s of computing per second of audio, so a two-sentence text takes 1–1.5 minutes.
  The native Mac setup took about 2 s per second of audio. The likely reason is that native PyTorch uses
  Apple's Accelerate library, which the Linux container does not have. Changing the thread count did not help.

## API

`POST /tts` (multipart form)

| field | required | notes |
|---|---|---|
| `text` | yes | Khmer text, up to 1000 characters. Split into chunks of about 120 characters at `។` and similar punctuation |
| `reference` | no | 3–10 s audio clip whose voice is copied. Without it, the model generates a voice |
| `temperature`, `top_p`, `top_k` | no | defaults 0.7 / 0.95 / 50, as in the model's benchmark. `temperature` > 0, `top_p` 0 to 1, `top_k` 0 (off) or more; other values get a 400 |

The response is a 16 kHz WAV, with `X-Audio-Seconds` and `X-Generation-Seconds` headers.

```bash
curl -F text="សួស្តី" -F reference=@voice.wav http://localhost:8000/tts -o out.wav
```

## Licence

The model is CC BY-NC-SA 4.0 (inherited from Spark-TTS), so it is for non-commercial use only.
Do not use the reference-voice mode to imitate a real person without their consent.
