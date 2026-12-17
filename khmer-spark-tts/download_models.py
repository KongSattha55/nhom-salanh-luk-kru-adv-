"""Download the Khmer LLM weights and the frozen BiCodec codec (~4 GB), retrying on network drops."""
import os
import time

# The 10 s default read timeout keeps failing on slow connections; must be set before importing huggingface_hub.
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

from huggingface_hub import hf_hub_download, snapshot_download

# Each job is paired with the files that must exist once it has worked.
JOBS = [
    (
        lambda: hf_hub_download("SingSing55/Khmer-Spark-TTS", "model.safetensors", local_dir="models"),
        ["models/model.safetensors"],
    ),
    (
        lambda: snapshot_download(
            "SingSing55/Khmer-Spark-TTS", local_dir="models", allow_patterns=["*.json", "*.txt", "*.jinja", "benchmark/*"]
        ),
        [
            "models/config.json",
            "models/generation_config.json",
            "models/tokenizer.json",
            "models/tokenizer_config.json",
            "models/special_tokens_map.json",
            "models/added_tokens.json",
        ],
    ),
    (
        lambda: snapshot_download(
            "SparkAudio/Spark-TTS-0.5B",
            local_dir="models/spark-base",
            allow_patterns=["config.yaml", "BiCodec/*", "wav2vec2-large-xlsr-53/*"],
        ),
        [
            "models/spark-base/config.yaml",
            "models/spark-base/BiCodec/config.yaml",
            "models/spark-base/BiCodec/model.safetensors",
            "models/spark-base/wav2vec2-large-xlsr-53/config.json",
            "models/spark-base/wav2vec2-large-xlsr-53/preprocessor_config.json",
            "models/spark-base/wav2vec2-large-xlsr-53/pytorch_model.bin",
        ],
    ),
]

for job, required in JOBS:
    for attempt in range(1, 101):
        try:
            job()
            # snapshot_download returns the local folder without an error when the Hub is unreachable.
            missing = [f for f in required if not os.path.isfile(f)]
            if not missing:
                break
            print(f"attempt {attempt} incomplete, missing {', '.join(missing)}; retrying", flush=True)
        except Exception as exc:  # partial files are resumed on the next attempt
            print(f"attempt {attempt} failed: {type(exc).__name__}; retrying", flush=True)
        time.sleep(5)
    else:
        raise SystemExit("download failed")
print("ALL_DONE")
