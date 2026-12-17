# Project tracking

## Task: Docker deployment verification and end-to-end testing (2026-12-16)

**Status: PASS.** Real Khmer speech was generated inside the container, through the API and the web page.
Main limitation: speech generation in Docker is slow.

Test machine: Apple M4 (4 performance + 6 efficiency cores), Docker Engine 29.2.1, linux/arm64,
10 CPUs and 7.65 GiB visible to containers.

### Files

| File | Change |
|---|---|
| `Dockerfile` | CUDA amd64 base replaced by `python:3.12-slim`; CPU builds of torch 2.5.1; offline and CPU environment variables |
| `docker-compose.yml` | NVIDIA GPU reservation removed; restart policy and health check added |
| `README.md` | Docker section rewritten |
| `TRACKING.md` | New (the project had no tracking file or Word document) |

Application code was not changed for this task.

### Commands

```bash
docker compose build
docker compose up -d
docker compose ps
docker compose logs -t
docker stats --no-stream joy-khmer-tts-1
docker compose run --rm --no-deps -v <scripts>:/bench:ro khmer-tts python /bench/bench.py   # thread timing
curl -F "text=<sample.txt" -o sample.wav http://127.0.0.1:8000/tts
ffprobe / ffmpeg volumedetect / afinfo on the returned WAV
```

### Results (measured)

Sample text: `សួស្តីអ្នកទាំងអស់គ្នា។ ថ្ងៃនេះខ្ញុំនឹងបង្ហាញពីប្រព័ន្ធបម្លែងអត្ថបទទៅជាសំឡេងភាសាខ្មែរ។`

| Run | HTTP | Audio | Generation | RTF (generation ÷ audio) | CPU while generating (average / peak) | Memory peak |
|---|---|---|---|---|---|---|
| API 1 | 200 | 7.76 s | 84.4 s | 10.9 | 468% / 807% | 4.15 GiB |
| API 2 | 200 | 7.40 s | 62.8 s | 8.5 | 480% / 784% | 4.34 GiB |
| Web page | played to the end | 7.48 s | 63.5 s | 8.5 | not sampled | not sampled |

CPU is in Docker units: 1000% would be all 10 CPUs.

Audio: WAV, 16-bit PCM, 16 kHz, mono, peak about -5 dB, mean about -23 dB.

| Item | Value |
|---|---|
| Image size | 1.77 GB on disk (`docker images`), 402 MB compressed content (`docker image inspect`) |
| `compose up` to healthy | 5.5 s (image already built, model files likely cached by the OS) |
| Model loading | 3.3 s (from the container log) |
| Memory idle | 1.62 GiB |
| PyTorch | 2.5.1, CUDA not available, 10 threads, no NVIDIA packages |
| Model volume | read-only; nothing downloaded at start |

Other checks against the same image: short words, two sentences, voice cloning from WAV and from M4A,
a 23.4 s clip from long text (203 s to generate, memory peak 5.52 GiB), `temperature=0` rejected with 400,
no restarts and no out-of-memory kill.

Thread count, same sentence and seed (6.18 s of audio): 10 threads 65.8 s, 6 threads 62.6 s,
4 threads 73.8 s, 2 threads 97.8 s. Decoding was about 2 s of each, so the language model is the slow part.

### Problems and solutions

| Problem | Cause | Solution |
|---|---|---|
| Old image needed an NVIDIA GPU | CUDA base image and GPU reservation | CPU-only image and compose file |
| Slow generation in Docker (about 4–5 times the native time) | Likely: container PyTorch uses OpenBLAS, native uses Apple Accelerate | Not solved; recorded as a limitation |

Startup log warnings, both harmless here: `torch.nn.utils.weight_norm is deprecated`, and
`Missing tensor: mel_transformer.spectrogram.window` / `mel_scale.fb` (audio is produced normally,
and the native run prints the same lines).

### Remaining limitations

- Slow: about 1 to 1.5 minutes for the two-sentence sample.
- Long text (estimate, not measured): four sentences took 203 s, so a full 1000-character request would
  likely take 10 to 12 minutes. Keep demo texts to one or two sentences.
- Model weights must be downloaded on the host first, which needs Python with `huggingface_hub`.
- amd64 has not been built or tested.
- Nobody who reads Khmer has checked the audio in this record.
- Voice cloning was tested with generated clips only, not a real recording.

### Classroom demo tips

- Send one request before presenting. The first API request after start was slower (RTF 10.9, then 8.5).
- Generate one text at a time. The server handles one generation at once, so a second request waits (from the code).
- Keep Docker Desktop open. Stop the app with `docker compose down`.

### Recommended next task

Make CPU generation in the container faster. First experiment: load the language model in `bfloat16`
(the Docker VM reports `bf16` support). This is untested and needs a comparison of speed and audio quality.
