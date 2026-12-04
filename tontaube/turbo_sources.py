"""Where `--model turbo` gets its files (no imports from the rest of the server: tontaube.config calls this at import).

GPU: the Turbo package (adapter/, sampler.json, the int4 adapter) from the Hugging Face repo TontaubeAI/TontaubeV1.1-Turbo
at the pinned revision, without its cpu/ folder; the CB0 model comes from the usual model download of the server.
CPU: turbo/cpu/weights.py (the cpu/ folder of the same repo, Flash's decoder).
STREAM_MODEL_PATH names a local copy instead and nothing is downloaded.
"""
from __future__ import annotations

REPO = "TontaubeAI/TontaubeV1.1-Turbo"
REVISION = "v1.4.0"        # the tag the 1.4.0 release creates on the repo; same pin as turbo/cpu/weights.py


def gpu_package_path() -> str:
    """The local folder of the Turbo package for the GPU engine (downloaded once into the Hugging Face cache)."""
    from huggingface_hub import snapshot_download

    from tontaube.logging_utils import get_logger

    get_logger("config").info("TTS_MODEL=turbo: Turbo package %s@%s (set STREAM_MODEL_PATH to use a local copy)", REPO, REVISION)
    return snapshot_download(REPO, revision=REVISION, ignore_patterns=["cpu/*", "cpu/**"])
