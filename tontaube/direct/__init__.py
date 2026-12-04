"""The streaming model: CB0 codes and CB0 hidden states -> VibeVoice latents, one code frame at a time.

It keeps the CB0 model and replaces the acoustic chain (CB1-CB3, the DualCodec decode, the VibeVoice re-encode and
its adapter): per 80 ms code frame one trunk token, the acoustic codes CB1..CB7 from small per-level rows, and on
3 of 5 frames one VibeVoice latent from a flow head, which the stock VibeVoice decoder turns into audio. Nothing
waits for the end of a segment, so the first audio needs a handful of CB0 tokens.

  package   the model package on disk (config, weights, latent normalisation, sampler)
  model     the network on the lite kernels: paged KV pools, three CUDA graphs per batch size
  engine    worker thread: voice-prompt prefix cache, stream slots, batched steps
  tap       the CB0 engine's hidden states per decoded token
  stream    the request pipeline (TTSEngine.generate_streaming with model=STREAM_MODEL_NAME)
  framing   frame grids and the sampler's noise

GPU only (lite backend, CUDA); the CB0 model must run in this process, since its hidden states are an input.
"""
from __future__ import annotations

import dataclasses
import time
from pathlib import Path

from tontaube.logging_utils import get_logger

logger = get_logger("stream-model")


def load_engine(config):
    """The streaming model's engine for a ServerConfig (STREAM_MODEL_PATH), graphs captured."""
    import torch

    from tontaube.direct.engine import DirectEngine
    from tontaube.direct.model import DirectModel
    from tontaube.direct.package import read_package
    from tontaube.lite.plans import parse_plan

    if config.backend != "lite" or not torch.cuda.is_available():
        raise RuntimeError("the streaming model (STREAM_MODEL_PATH) needs the lite backend on a CUDA GPU")
    started = time.time()
    package = read_package(config.stream_model_path)
    flow_steps = getattr(config, "stream_model_flow_steps", None)     # STREAM_MODEL_FLOW_STEPS (unset: sampler.json)
    if flow_steps:
        package = dataclasses.replace(package, sampler=dataclasses.replace(package.sampler, steps=int(flow_steps)))
    quant, prequant = config.stream_model_quant, None
    if Path(quant).expanduser().is_file():       # pre-quantized linear layers (tontaube/lite/weights.save_linears)
        from tontaube.lite.weights import load_linears

        prequant, meta = load_linears(Path(quant).expanduser(), torch.device("cuda"))
        quant = meta.get("plan", "bf16")
    max_streams = config.stream_model_max_streams or config.max_inflight_requests
    batch = max(1, min(config.stream_model_batch, max_streams))
    prompt_frames = int(config.stream_model_prompt_seconds * 12.5) // 5 * 5
    with torch.inference_mode():
        model = DirectModel(
            package.tensors(), package.config, package.sampler, max_streams=max_streams, max_batch=batch,
            max_prompt_frames=prompt_frames, plan=parse_plan(quant), prequant=prequant,
        )
        model.capture_graphs(list(range(1, batch + 1)))
    logger.info(
        "Streaming model: %s (%s); GPU weights %.0f MiB, state %.0f MiB for %d streams, sampler %s x %d, %.1fs",
        package.path.name, quant, model.weight_bytes() / 2**20, model.state_bytes() / 2**20, max_streams,
        package.sampler.solver, package.sampler.steps, time.time() - started,
    )
    return DirectEngine(model, package.norm, max_voices=getattr(config, "stream_model_max_voices", 32),
                        high_priority=getattr(config, "stream_model_high_priority", False))


def load_decoder(vv_tokenizer, slots: int, high_priority: bool = False):
    """STREAM_MODEL_GRAPH_DECODE: the VibeVoice decoder as CUDA graphs for the streaming model's requests
    (high_priority: on a high-priority CUDA stream, STREAM_MODEL_HIGH_PRIORITY)."""
    from tontaube.direct.vv_decode import GraphDecoder

    started = time.time()
    decoder = GraphDecoder(vv_tokenizer, slots, high_priority=high_priority)
    logger.info("Streaming model decodes with CUDA graphs (%s latents per call), state %.1f MiB for %d streams, %.1fs",
                "/".join(str(n) for n in decoder.chunks), decoder.state_bytes() / 2**20, slots, time.time() - started)
    return decoder
