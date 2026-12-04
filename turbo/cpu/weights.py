"""Where Turbo's CPU engine gets its files.

Turbo's own CPU files are the `cpu/` folder of the Hugging Face repo TontaubeAI/TontaubeV1.1-Turbo at a pinned revision:
cb0.bin, adapter/*.bin, voices/<Name>.voice.bin (+ voices/manifest.json) and export.json (every file with its size and
SHA-256). STREAM_MODEL_PATH (or weights=) names a local copy instead: the repo's folder, or its cpu/ folder; nothing is
downloaded then. The decoder is Flash's (web/vv.bin of TontaubeAI/TontaubeV1.1-Flash at its pinned revision, through
flash.common.stream.release()): FLASH_MODEL_PATH (or flash_weights=) names a local copy of that repo.
"""
import json
import os
from pathlib import Path

REPO, REVISION = "TontaubeAI/TontaubeV1.1-Turbo", "v1.1.0"      # the CPU weights on Hugging Face
PATH_ENV = "STREAM_MODEL_PATH"
DEFAULT_VOICE = "Marcus"          # the engine's first voice when the caller names none (else the first of the longest ones)


class Weights:
    """The CPU files of one Turbo release, local or in the Hugging Face cache. Files come on first use (voices one by one)."""

    def __init__(self, weights=None, flash_weights=None):
        weights = weights or os.environ.get(PATH_ENV) or None
        self.local = None
        if weights is not None:
            root = Path(weights).expanduser()
            self.local = root / "cpu" if (root / "cpu").is_dir() else root
            if not (self.local / "cb0.bin").exists():
                raise FileNotFoundError(f"{self.local / 'cb0.bin'} not found: {PATH_ENV} / weights= is a local copy of {REPO} (its folder or its cpu/ folder)")
        self.flash_weights = flash_weights or os.environ.get("FLASH_MODEL_PATH") or None
        self._manifest = None

    def get(self, name: str) -> Path:
        """The local path of cpu/<name> (downloaded once into the Hugging Face cache when there is no local copy)."""
        if self.local is not None:
            p = self.local / name
            if not p.exists():
                raise FileNotFoundError(f"{p} not found")
            return p
        from huggingface_hub import hf_hub_download, try_to_load_from_cache
        if not isinstance(try_to_load_from_cache(REPO, "config.json", revision=REVISION), str):
            hf_hub_download(REPO, "config.json", revision=REVISION)     # once per cache: the Hub counts downloads by this file
        return Path(hf_hub_download(REPO, f"cpu/{name}", revision=REVISION))

    def files(self) -> list:
        """The files the engine needs: cb0.bin and the adapter folder's, from export.json (voices come one by one)."""
        listing = json.loads(self.get("export.json").read_text())["files"]
        return sorted(n for n in listing if n == "cb0.bin" or n.startswith("adapter/"))

    def cb0_and_adapter(self) -> tuple:
        """(cb0.bin, adapter folder) as local paths."""
        paths = {n: self.get(n) for n in self.files()}
        return paths["cb0.bin"], paths["adapter/trunk.bin"].parent

    def decoder(self) -> Path:
        """Flash's decoder, web/vv.bin of TontaubeAI/TontaubeV1.1-Flash."""
        from flash.common.stream import release
        _, get = release(self.flash_weights)
        return Path(get("web/vv.bin"))

    def upsampler(self) -> Path:
        """Flash's upsampler (AP-BWE), web/bwe.bin of TontaubeAI/TontaubeV1.1-Flash."""
        from flash.common.stream import release
        _, get = release(self.flash_weights)
        return Path(get("web/bwe.bin"))

    def manifest(self) -> dict:
        """voices/manifest.json: {"voices": {name: {file, language, style, code_frames}}, ...}."""
        if self._manifest is None:
            self._manifest = json.loads(self.get("voices/manifest.json").read_text())
        return self._manifest

    def voice_names(self) -> list:
        return sorted(self.manifest()["voices"])

    def voice_path(self, name: str) -> Path:
        """The .voice.bin of a preset voice (the name as in the manifest, any case)."""
        voices = self.manifest()["voices"]
        key = next((k for k in voices if k.lower() == name.lower()), None)
        if key is None:
            raise KeyError(f"no preset voice {name!r}; the presets: {', '.join(sorted(voices))}")
        return self.get(f"voices/{voices[key]['file']}")

    def default_voice(self) -> Path:
        """The engine's first voice: DEFAULT_VOICE, if it has the full prompt length, else the first voice of the longest prompt (the engine
        is sized for its first voice's prompt and takes no longer one later)."""
        voices = self.manifest()["voices"]
        longest = max(v["code_frames"] for v in voices.values())
        pick = next((k for k in voices if k.lower() == DEFAULT_VOICE.lower() and voices[k]["code_frames"] == longest), None)
        pick = pick or next(k for k in sorted(voices) if voices[k]["code_frames"] == longest)
        return self.voice_path(pick)
