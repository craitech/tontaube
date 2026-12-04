"""Asynchronous continuous-batching engine around one LiteCodebookModel.

`LiteEngine.generate()` mirrors the part of vLLM's AsyncLLMEngine.generate()
that tontaube.inference uses: it takes a TokensPrompt, SamplingParams, a request
id and a priority (lower runs first) and yields a final output object with
`.outputs[0].token_ids` (stop tokens included, like vLLM).

Each engine owns a worker thread with its own CUDA stream. Requests are
admitted in (priority, arrival) order when a batch slot and enough KV blocks
for prompt + max_tokens are free; prefill runs per request, decode steps run
batched through the model's captured CUDA graphs.
"""
from __future__ import annotations

import asyncio
import heapq
import itertools
import math
import threading
import time
from pathlib import Path

import torch

from tontaube.lite.gpu.model import BLOCK_SIZE, LiteCodebookModel
from tontaube.lite.requests import Completion, Output, Request
from tontaube.lite.weights import LazyWeights, load_bundle
from tontaube.lite.plans import parse_plan
from tontaube.lite.sampling import SamplingParams, SeqSampling, sample, update_counts
from tontaube.logging_utils import get_logger

logger = get_logger("lite")


class LiteEngine:
    def __init__(self, model: LiteCodebookModel, name: str):
        self.model = model
        self.name = name
        self.max_batch = model.max_batch
        self._g2l = {g: i for i, g in enumerate(model.local_ids.tolist())}
        self._l2g = model.local_ids.tolist()
        self._l2g_dev = model.local_ids.to(model.device)
        self._batch_key: tuple = ()
        self._free_blocks = list(range(model.n_blocks))
        self._pending: list[tuple[int, int, Request]] = []
        self._active: list[Request] = []
        self._arrival = itertools.count()
        self._cond = threading.Condition()
        self._running = True
        self._fatal: BaseException | None = None
        self._stream = torch.cuda.Stream(device=model.device)
        self.prompt_graphs = None                 # enable_prompt_graphs()
        self.sampled_steps = None                 # enable_sampled_steps()
        self._composed: list[Request] = []        # the rows whose sampling state the sampled-step buffers hold
        self.step_ahead = False                   # enable_sampled_steps(step_ahead=True)
        self._ahead: _Launched | None = None      # a sampled step queued before the previous one was read back
        self._tok_host: list[torch.Tensor] = []
        self._tok_flip = 0
        self._table_host = torch.full((self.max_batch, model.blocks_per_seq),
                                      model.scratch_block, dtype=torch.int32)
        self._thread = threading.Thread(target=self._run, name=f"lite-{name}", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ public API
    def enable_sampled_steps(self, step_ahead: bool = False):
        """Run sampling inside the decode graphs (tontaube/lite/gpu/sampled.py); the tokens of a request stay the same.

        step_ahead (STREAM_MODEL_STEP_AHEAD): the next step of a batch is queued on the device before the current
        one is read back, so the device does not wait for the host between tokens (the graph advances the batch
        state itself). A request whose step ends it has had one step too many queued; its result is dropped. The
        tokens and states handed out stay the same."""
        from tontaube.lite.gpu.sampled import SampledSteps

        self.sampled_steps = SampledSteps(self.model)
        self.step_ahead = bool(step_ahead)
        if not self._tok_host:
            self._tok_host = [torch.zeros(self.max_batch, dtype=torch.long).pin_memory() for _ in range(2)]
        return self.sampled_steps

    def enable_prompt_graphs(self, max_prefix: int = 128, flash: bool = False, buckets: tuple[int, ...] | None = None,
                             rule: bool = False, max_cached: int = 32):
        """Prefill requests that pass prefix_len with a cached prefix and CUDA graphs (tontaube/lite/gpu/prompt.py;
        flash: their attention as variable-length flash attention; buckets: the graphs' prompt lengths; rule: measure
        now what each bucket costs as a graph and as a plain prefill, and give each prompt the cheapest; max_cached:
        prefix blocks kept, least recently used dropped first). Call it while the engine is idle."""
        from tontaube.lite.gpu.prompt import BUCKETS, PromptGraphs

        self.prompt_graphs = PromptGraphs(self.model, max_prefix=max_prefix, flash=flash, buckets=buckets or BUCKETS,
                                          max_cached=max_cached)
        if rule:
            self.prompt_graphs.calibrate(list(range(self.model.n_blocks)))
        return self.prompt_graphs

    async def generate(self, prompt, sampling_params: SamplingParams, request_id: str,
                       priority: int = 0, tap=None, prefix_len: int = 0):
        """tap (optional, not part of the vLLM interface): an object that receives the model's final-normed
        hidden states while the request decodes, on the worker thread:
          tap.prefill(states, token)  states [tap.n_tail, H] of the prompt's last tap.n_tail tokens (None for
                                      n_tail 0) and the first generated token
          tap.step(state, token)      state [H] of the previously generated token and the next token
        The states are device tensors owned by the tap; their work has run when the call is made.
        prefix_len (with a tap, after enable_prompt_graphs()): the prompt's first prefix_len tokens are a block
        shared by many requests (a voice prompt); its KV is cached and the rest of the prompt runs as a CUDA graph
        (tontaube/lite/gpu/prompt.py)."""
        ids = list(prompt["prompt_token_ids"] if isinstance(prompt, dict) else prompt)
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        req = Request(request_id, ids, sampling_params, int(priority), loop, fut, tap=tap,
                      prefix_len=int(prefix_len))
        self._validate(req)

        def _on_done(f: asyncio.Future):
            if f.cancelled():
                req.aborted = True
                with self._cond:
                    self._cond.notify()

        fut.add_done_callback(_on_done)
        with self._cond:
            if self._fatal is not None:
                raise RuntimeError(f"{self.name} engine stopped") from self._fatal
            req.arrival = next(self._arrival)
            heapq.heappush(self._pending, (req.priority, req.arrival, req))
            self._cond.notify()
        token_ids, reason = await fut
        yield Output(request_id, [Completion(token_ids, reason)])

    def shutdown(self):
        with self._cond:
            self._running = False
            self._cond.notify()
        self._thread.join(timeout=10)

    # --------------------------------------------------------------- helpers
    def _validate(self, req: Request):
        max_len = self.model.max_len
        if req.n_prompt == 0:
            raise ValueError("empty prompt")
        if req.n_prompt >= max_len:
            raise ValueError(
                f"prompt of {req.n_prompt} tokens exceeds the {self.name} context "
                f"limit of {max_len} tokens"
            )
        requested = req.params.max_tokens if req.params.max_tokens is not None else max_len
        req.max_tokens = max(1, min(int(requested), max_len - req.n_prompt))
        needed = math.ceil((req.n_prompt + req.max_tokens) / BLOCK_SIZE)
        if needed > self.model.n_blocks:
            raise ValueError(f"request needs {needed} KV blocks, pool has {self.model.n_blocks}")

    def _resolve(self, req: Request, token_ids=None, exc: BaseException | None = None,
                 reason: str = "stop"):
        def _set():
            if req.future.done():
                return
            if exc is not None:
                req.future.set_exception(exc)
            else:
                req.future.set_result((token_ids, reason))

        try:
            req.loop.call_soon_threadsafe(_set)
        except RuntimeError:  # event loop closed
            pass

    def _release(self, req: Request):
        self._free_blocks.extend(req.blocks)
        req.blocks = []

    def _admit(self) -> list[Request]:
        """Pop admissible requests (called with the condition held)."""
        admitted = []
        while self._pending and len(self._active) + len(admitted) < self.max_batch:
            _, _, req = self._pending[0]
            if req.aborted:
                heapq.heappop(self._pending)
                continue
            needed = math.ceil((req.n_prompt + req.max_tokens) / BLOCK_SIZE)
            if needed > len(self._free_blocks):
                break
            heapq.heappop(self._pending)
            req.blocks = [self._free_blocks.pop() for _ in range(needed)]
            admitted.append(req)
        return admitted

    def _finish_if_done(self, req: Request, gid: int) -> bool:
        if gid in req.sampling.stop_global and len(req.out) >= req.params.min_tokens:
            self._release(req)
            self._resolve(req, list(req.out), reason="stop")
            return True
        if len(req.out) >= req.max_tokens:
            self._release(req)
            self._resolve(req, list(req.out), reason="length")
            return True
        return False

    # ------------------------------------------------------------ main loop
    def _run(self):
        try:
            self._loop()
            exc: BaseException = RuntimeError(f"{self.name} engine was shut down")
        except BaseException as err:  # never leave callers waiting forever
            logger.exception("%s engine worker stopped", self.name)
            exc = err
        with self._cond:
            self._fatal = exc
            failed = [r for _, _, r in self._pending] + self._active
            self._pending, self._active = [], []
        for req in failed:
            self._resolve(req, exc=exc)

    def _loop(self):
        torch.cuda.set_device(self.model.device)
        with torch.cuda.stream(self._stream), torch.inference_mode():
            while True:
                with self._cond:
                    while self._running and not self._pending and not self._active:
                        self._cond.wait()
                    if not self._running:
                        break
                    admitted = self._admit()
                for req in admitted:
                    self._prefill(req)
                self._active = [r for r in self._active if not self._drop_if_aborted(r)]
                if self._active:
                    try:
                        self._decode_step()
                    except Exception as exc:  # pragma: no cover - surfaced to callers
                        logger.exception("%s decode step failed", self.name)
                        for req in self._active:
                            self._release(req)
                            self._resolve(req, exc=exc)
                        self._active = []
                        self._ahead = None
                elif not admitted:
                    # Nothing runnable (e.g. waiting for KV blocks): block until notified.
                    with self._cond:
                        if self._running and not self._active:
                            self._cond.wait(timeout=0.05)

    def _drop_if_aborted(self, req: Request) -> bool:
        if req.aborted:
            self._release(req)
            return True
        return False

    def _prefill(self, req: Request):
        try:
            req.sampling = SeqSampling(
                req.params, self.model.n_local, self._g2l,
                self.model.eos_id, self.model.device,
            )
            tail = None
            if req.tap is None:
                logits = self.model.prefill(req.prompt, req.blocks)
            else:
                if self.prompt_graphs is not None and req.prefix_len > 0:
                    logits, hidden = self.prompt_graphs.prefill(req.prompt, req.blocks, req.prefix_len)
                else:
                    logits, hidden = self.model.prefill(req.prompt, req.blocks, return_hidden=True)
                n_tail = min(int(req.tap.n_tail), hidden.shape[0])
                tail = hidden[hidden.shape[0] - n_tail:].clone() if n_tail else None
            tok = sample(logits[None].clone(), [req.sampling], [0])
            update_counts([req.sampling], tok)
            gid = self._l2g[int(tok[0])]
            if req.tap is not None:
                req.tap.prefill(tail, gid)
        except Exception as exc:
            logger.exception("%s prefill failed", self.name)
            self._release(req)
            self._resolve(req, exc=exc)
            return
        req.out.append(gid)
        if not self._finish_if_done(req, gid):
            self._active.append(req)

    def _compose(self, active: list[Request]) -> None:
        """Load the device-side state for a new batch composition."""
        ids, pos, rows, lens = [], [], [], []
        for i, req in enumerate(active):
            t = req.n_prompt + len(req.out) - 1  # sequence index of the fed token
            ids.append(req.out[-1])
            pos.append(t)
            rows.append(req.blocks[t // BLOCK_SIZE] * BLOCK_SIZE + t % BLOCK_SIZE)
            lens.append(t + 1)
            nb = len(req.blocks)
            self._table_host[i, :nb] = torch.tensor(req.blocks, dtype=torch.int32)
            self._table_host[i, nb:] = self.model.scratch_block
        self.model.set_batch(ids, pos, self._table_host[: len(active)], lens, rows)
        self._batch_key = tuple(r.arrival for r in active)
        if self.sampled_steps is not None:
            self.sampled_steps.save([r.sampling for r in self._composed])
            self._composed = []
            if self.sampled_steps.has(self.model._g) and not all(self._greedy_only(r) for r in active):
                self.sampled_steps.load([r.sampling for r in active], [len(r.out) for r in active])
                self._composed = list(active)

    @staticmethod
    def _greedy_only(req: Request) -> bool:
        """Greedy without biases, penalties, reachable stop tokens or a tap."""
        s = req.sampling
        return s.greedy and s.bias is None and s.counts is None and s.stop_local is None and req.tap is None

    def _decode_step(self):
        ahead = self._ahead
        if ahead is not None and (ahead.key != tuple(r.arrival for r in self._active) or not self.step_ahead):
            # The batch changed after its next step was queued: that step's rows that are still running take its
            # result before the new composition is loaded (their next input is its token).
            self._ahead = None
            self._take(ahead)
            if not self._active:
                return
        active = self._active
        if tuple(r.arrival for r in active) != self._batch_key:
            self._compose(active)
        still = []
        if all(self._greedy_only(r) for r in active):
            # No sampling state and nothing can stop early: run a chunk of
            # steps on the device with a single synchronization.
            k = min(self.model.GREEDY_CHUNK, min(r.max_tokens - len(r.out) for r in active))
            for req, toks in zip(active, self.model.greedy_steps(k).tolist()):
                req.out.extend(toks)
                if not self._finish_if_done(req, toks[-1]):
                    still.append(req)
        elif self._composed and self.step_ahead:
            # As below, with the next step queued before this one is read back.
            launched, self._ahead = self._ahead, None
            if launched is None:
                launched = self._launch_sampled(active)
            if all(len(r.out) + 1 < r.max_tokens for r in active):
                self._ahead = self._launch_sampled(active)
            self._take(launched)
            return
        elif self._composed:
            # Sampling inside the step's graph: one replay and one read-back per token.
            toks, states = self.sampled_steps.step([r.sampling for r in active])
            hidden = states.clone() if any(r.tap is not None for r in active) else None
            for i, (req, lid) in enumerate(zip(active, toks.tolist())):
                gid = self._l2g[lid]
                if req.tap is not None:
                    req.tap.step(hidden[i], gid)
                req.out.append(gid)
                if not self._finish_if_done(req, gid):
                    still.append(req)
        else:
            logits = self.model.step_logits()
            # Taps: copy the step's states before sampling reads its token back, which waits for them too.
            hidden = self.model.step_hidden().clone() if any(r.tap is not None for r in active) else None
            seqs = [r.sampling for r in active]
            toks = sample(logits.clone(), seqs, [len(r.out) for r in active])
            update_counts(seqs, toks)
            self.model.advance(self._l2g_dev[toks])
            for i, (req, lid) in enumerate(zip(active, toks.tolist())):
                gid = self._l2g[lid]
                if req.tap is not None:
                    req.tap.step(hidden[i], gid)
                req.out.append(gid)
                if not self._finish_if_done(req, gid):
                    still.append(req)
        self._active = still

    def _launch_sampled(self, active: list[Request]) -> "_Launched":
        """Queue one sampled step; its tokens go to host memory and its states to a tensor of their own before
        anything else is queued, so the next step can follow at once."""
        toks, states = self.sampled_steps.step([r.sampling for r in active])
        hidden = states.clone() if any(r.tap is not None for r in active) else None
        host = self._tok_host[self._tok_flip][: len(active)]
        self._tok_flip ^= 1
        host.copy_(toks, non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        return _Launched(tuple(r.arrival for r in active), list(active), host, hidden, done)

    def _take(self, launched: "_Launched") -> None:
        """Wait for a launched step and hand out its tokens and states to its rows that are still running."""
        launched.done.synchronize()
        running = set(self._active)
        ended = set()
        for i, (req, lid) in enumerate(zip(launched.rows, launched.tokens.tolist())):
            if req not in running:
                continue                                  # ended or dropped after this step was queued
            gid = self._l2g[lid]
            if req.tap is not None:
                req.tap.step(launched.hidden[i], gid)
            req.out.append(gid)
            if self._finish_if_done(req, gid):
                ended.add(req)
        if ended:
            self._active = [r for r in self._active if r not in ended]


class _Launched:
    """A sampled decode step on the device: batch key, rows, host tokens (filled once `done` has passed), states."""

    __slots__ = ("key", "rows", "tokens", "hidden", "done")

    def __init__(self, key, rows, tokens, hidden, done):
        self.key, self.rows, self.tokens, self.hidden, self.done = key, rows, tokens, hidden, done


def graph_batch_sizes(max_batch: int) -> list[int]:
    sizes = [s for s in range(1, min(max_batch, 8) + 1)]
    sizes += [s for s in (12, 16, 24, 32, 48, 64) if s < max_batch]
    if max_batch not in sizes:
        sizes.append(max_batch)
    return sizes


def build_gpu_engines(config, model_paths: list[str], plans, bundle: Path,
                      text_rows: list[list[int]] | None = None) -> list["LiteEngine"]:
    """The four codebook engines on the GPU (plans=None: load the pre-quantized bundle)."""
    from tontaube.lite.quant import (TransientDense, dense_prefill_codebooks, transient_dtype, transient_prefill_codebooks,
                                transient_transposed)

    dense_cbs = dense_prefill_codebooks(len(model_paths))
    transient_cbs = transient_prefill_codebooks(len(model_paths))
    engines = []
    for cb, path in enumerate(model_paths):
        t0 = time.time()
        prequant = None
        if plans is None:
            prequant, plan = load_bundle(bundle, cb, path, torch.device("cuda"))
            plan = parse_plan(plan)
        else:
            plan = plans[cb]
        model = LiteCodebookModel(
            path,
            target_codebook=cb,
            plan=plan,
            prequant=prequant,
            max_len=config.max_model_len_per_cb[cb],
            max_batch=config.max_num_seqs_per_cb[cb],
            kv_tokens=config.lite_kv_tokens_per_cb[cb],
            weights=LazyWeights(Path(path) / "model.safetensors"),
            text_rows=text_rows[cb] if text_rows else None,
        )
        # LITE_DENSE_PREFILL: before the capture, so that graphs of many-row calls read the copy as well
        dense = sum(q.keep_dense(model.dtype) for q in model.linears().values()) if cb in dense_cbs else 0
        dense_rows = sorted({q.dense_from for q in model.linears().values() if q.dense_copy is not None})
        transient = ""
        if cb in transient_cbs:      # LITE_DENSE_PREFILL=transient: also before the capture (the graphs use it)
            # the decoder layers only: the head runs on one row per prompt (and on the decode batch)
            layers = [q for name, q in model.linears().items() if name.startswith("layers.")]
            scratch = TransientDense(layers, transient_dtype(model.device), model.device, transient_transposed())
            for q in layers:
                q.use_transient(scratch, model.dtype)
            rows = sorted({q.dense_from for q in layers if q.transient is not None})
            if rows:
                model.transient = scratch
                transient = (f"; many-row calls unpack into a {str(scratch.dtype).replace('torch.', '')} scratch"
                             f"{' (transposed)' if scratch.transposed else ''} of "
                             f"{scratch.nbytes() / 2**20:.0f} MiB (LITE_DENSE_PREFILL=transient), used from "
                             f"{'/'.join(map(str, rows))} rows on (measured)")
        model.capture_graphs(graph_batch_sizes(model.max_batch))
        sizes = model.weight_bytes()
        logger.info(
            "CB%d lite model: %s; GPU weights %.0f MiB (linear %.0f, head %.0f, "
            "audio embeddings %.0f), KV pool %.0f MiB for %d tokens, "
            "text embeddings %.0f MiB in host memory, %.1fs%s",
            cb, plan.describe(),
            (sizes["linear"] + sizes["head"] + sizes["embed_gpu"] + sizes["norms"]) / 2**20,
            sizes["linear"] / 2**20, sizes["head"] / 2**20, sizes["embed_gpu"] / 2**20,
            sizes["kv_pool"] / 2**20, model.n_blocks * 64,
            sizes["embed_cpu"] / 2**20, time.time() - t0,
            (f"; bf16 copy of the quantized layers for prefill (LITE_DENSE_PREFILL) {dense / 2**20:.0f} MiB, used "
             f"from {'/'.join(map(str, dense_rows))} rows on (measured)" if dense else "") + transient,
        )
        engines.append(LiteEngine(model, f"cb{cb}"))
    return engines
