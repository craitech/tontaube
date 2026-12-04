"""Tontaube inference server: text-to-speech models behind an HTTP API (`tontaube serve`).

The API client for tontaube.ai is the separate package `tontaube-client`
(`pip install tontaube-client`, `import tontaube_client`). Until version 0.2 the PyPI
name `tontaube` was that client.
"""

_CLIENT_NAMES = frozenset({
    "Client", "AsyncClient", "Speaker", "Voice", "Controls", "ContextSlice", "Silence", "Prefix",
    "Word", "Character", "Timestamps", "GenerateRequest", "StreamRequest", "GenerateResponse",
    "APIError", "OutdatedSDKError", "build_headers", "DEFAULT_BASE_URL", "DEFAULT_TIMEOUT",
})


def __getattr__(name: str):
    if name in _CLIENT_NAMES:
        raise ImportError(
            f"tontaube.{name} belongs to the Tontaube API client, which is now the package "
            "'tontaube-client' (pip install tontaube-client; import tontaube_client). "
            "'tontaube' from version 1 on is the inference server. "
            "To keep the old client as it was: pip install 'tontaube<1'."
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
