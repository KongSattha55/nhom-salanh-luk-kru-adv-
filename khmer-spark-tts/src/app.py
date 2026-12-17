import io
import math
import shutil
import subprocess
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response

from tts_engine import SAMPLE_RATE, KhmerTTS

MAX_TEXT_CHARS = 1000
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
INDEX_HTML = Path(__file__).with_name("index.html")

engine: KhmerTTS | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global engine
    engine = KhmerTTS()
    yield


app = FastAPI(title="Khmer Spark-TTS", lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(INDEX_HTML)


@app.get("/health")
def health():
    return {"ready": engine is not None, "device": str(engine.device) if engine else None}


def _to_wav(src: Path) -> Path:
    """Make sure the reference clip is readable by soundfile, converting with ffmpeg if needed."""
    try:
        sf.info(src)
        return src
    except Exception:
        pass
    if not shutil.which("ffmpeg"):
        raise HTTPException(400, "Unsupported audio format. Upload WAV, FLAC or OGG.")
    dst = src.with_suffix(".converted.wav")
    result = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", str(SAMPLE_RATE), str(dst)],
        capture_output=True,
    )
    if result.returncode != 0:
        raise HTTPException(400, "Could not decode the reference audio.")
    return dst


@app.post("/tts")
async def tts(
    text: str = Form(...),
    reference: UploadFile | None = File(None),
    temperature: float | None = Form(None),
    top_p: float | None = Form(None),
    top_k: int | None = Form(None),
):
    # Browsers send each textarea line break as CRLF; count it as one character, as the page does.
    text = text.replace("\r\n", "\n").strip()
    if not text:
        raise HTTPException(400, "Text is empty.")
    if len(text) > MAX_TEXT_CHARS:
        raise HTTPException(400, f"Text is longer than {MAX_TEXT_CHARS} characters.")
    if temperature is not None and not (math.isfinite(temperature) and temperature > 0):
        raise HTTPException(400, "temperature must be greater than 0.")
    if top_p is not None and not 0 <= top_p <= 1:
        raise HTTPException(400, "top_p must be between 0 and 1.")
    if top_k is not None and top_k < 0:
        raise HTTPException(400, "top_k must be 0 or more.")

    with tempfile.TemporaryDirectory() as tmp:
        ref_path = None
        if reference is not None and reference.filename:
            data = await reference.read()
            if len(data) > MAX_UPLOAD_BYTES:
                raise HTTPException(400, "Reference audio is larger than 10 MB.")
            ref_path = Path(tmp) / f"ref{Path(reference.filename).suffix or '.wav'}"
            ref_path.write_bytes(data)
            ref_path = str(_to_wav(ref_path))

        started = time.perf_counter()
        try:
            wav = await run_in_threadpool(
                engine.synthesize, text, ref_path, temperature=temperature, top_p=top_p, top_k=top_k
            )
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(500, f"Generation failed: {exc}") from exc
        elapsed = time.perf_counter() - started

    buf = io.BytesIO()
    sf.write(buf, wav, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    duration = len(wav) / SAMPLE_RATE
    return Response(
        buf.getvalue(),
        media_type="audio/wav",
        headers={
            "X-Audio-Seconds": f"{duration:.2f}",
            "X-Generation-Seconds": f"{elapsed:.2f}",
            "Access-Control-Expose-Headers": "X-Audio-Seconds, X-Generation-Seconds",
        },
    )
