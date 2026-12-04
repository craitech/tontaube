"""Prefill with a cached prompt prefix, as CUDA graphs.

A plain prefill (LiteCodebookModel.prefill) launches about 400 kernels from Python for any prompt length; on a
large GPU that launch time is nearly all of its cost. For requests that are waited for token by token (the
streaming model's CB0 calls), this module runs the prompt in two parts:

  * the prefix, a block that many requests share (the voice prompt, which comes first in the sequence): its KV is
    kept per distinct block and copied into the request's rows. A token's key and value depend on the tokens before
    it only, so the block's KV is the same in every prompt. Prompts are laid out so that the last token's position
    equals its index, which shifts the block's positions by a different amount per prompt; the stored keys are
    rotated by the difference (RoPE is a rotation by position, so a shift is one more rotation).
  * the rest (text, context audio), padded to a bucket length, through one captured graph per bucket: the layers
    with a masked attention over [prefix | rest] rows of the KV pool.

The masked attention with grouped KV heads has no fused kernel in scaled_dot_product_attention (it runs the math
path: about twenty fp32 kernels per layer). flash=True (STREAM_MODEL_PROMPT_FLASH) runs it as flash attention over
variable-length sequences instead: the real tokens are one sequence (bottom-right causal over [prefix | rest]), the
padding tokens a second one over padding keys, so every output row is written and no mask is needed.

calibrate() (STREAM_MODEL_PROMPT_RULE) measures what a prompt costs here as each bucket's graph and as a plain
prefill; a prompt then takes the cheapest: on a GPU where the prefill is bound by arithmetic a bucket's padding can
cost more than the graph saves.

The first prompt with a new prefix runs as a plain prefill and stores the block.
"""
from __future__ import annotations

import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

from tontaube.lite.gpu.model import BLOCK_SIZE, LiteCodebookModel
from tontaube.model.positions import front_prompt_positions

BUCKETS = (64, 128, 192, 256, 320, 384, 448, 512, 640, 768, 896, 1024)
_FAR = 1 << 40                    # sequence index of a padding key: after every query


class PromptGraphs:
    def __init__(self, model: LiteCodebookModel, max_prefix: int = 128, buckets: tuple[int, ...] = BUCKETS,
                 max_cached: int = 32, flash: bool = False):
        self.m = model
        self.flash = flash
        self.max_prefix = max_prefix
        self.buckets = tuple(b for b in sorted(buckets) if b + max_prefix <= model.max_len) or (min(buckets),)
        self.max_cached = max_cached
        self._cache: OrderedDict[tuple[int, ...], tuple[torch.Tensor, int]] = OrderedDict()
        self.hits = self.misses = 0
        cfg, dev = model.cfg, model.device
        top = self.buckets[-1]
        self._x_host = torch.zeros(top, cfg.hidden, dtype=model.dtype).pin_memory()
        self._ctl_host = torch.zeros(self._ctl_size(top), dtype=torch.long).pin_memory()
        self._x = {b: torch.zeros(b, cfg.hidden, device=dev, dtype=model.dtype) for b in self.buckets}
        self._ctl = {b: torch.zeros(self._ctl_size(b), device=dev, dtype=torch.long) for b in self.buckets}
        # flash: cumulative sequence lengths of the queries [0, t, b] and of the keys [0, n, prefix + b]
        self._cu_host = torch.zeros(6, dtype=torch.int32).pin_memory()
        self._cu = {b: torch.zeros(6, device=dev, dtype=torch.int32) for b in self.buckets}
        self._out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._choice: list[int] | None = None      # calibrate(): bucket (0 = plain prefill) by tokens after the block
        self.measured: dict = {}
        self.plain = 0                             # prompts the rule sent to the plain prefill
        self._capture()

    def _ctl_size(self, b: int) -> int:
        return 4 * b + 2 * (self.max_prefix + b) + 1

    def _fields(self, b: int, ctl: torch.Tensor):
        """(positions, pool rows, sequence indices, GPU embedding ids or -1) of the b tokens; (pool rows, sequence
        indices) of the keys; index of the last real token."""
        k = self.max_prefix + b
        at = [0, b, 2 * b, 3 * b, 4 * b, 4 * b + k, 4 * b + 2 * k, 4 * b + 2 * k + 1]
        return tuple(ctl[at[i]:at[i + 1]] for i in range(7))

    def _body(self, b: int):
        m, cfg = self.m, self.m.cfg
        pos, rows, q_index, gpu_ids, keys, k_index, last = self._fields(b, self._ctl[b])
        on_gpu = gpu_ids >= 0
        audio = m._embed_gpu_rows(torch.where(on_gpu, gpu_ids, cfg.gpu_vocab_start))
        x = torch.where(on_gpu[:, None], audio, self._x[b])
        if self.flash:
            cu, n_keys, scale = self._cu[b], self.max_prefix + b, cfg.head_dim ** -0.5

            def attend(q, li):
                k = m.kv[li, 0].view(-1, cfg.n_kv_heads, cfg.head_dim).index_select(0, keys)
                v = m.kv[li, 1].view(-1, cfg.n_kv_heads, cfg.head_dim).index_select(0, keys)
                return torch.ops.aten._flash_attention_forward(
                    q, k, v, cu[:3], cu[3:], b, n_keys, 0.0, True, False, scale=scale)[0]

            h, _ = m._layers(x, pos, rows, attend)
            return h, m.head_logits(h.index_select(0, last))[0]
        mask = k_index[None, :] <= q_index[:, None]

        def attend(q, li):
            k = m.kv[li, 0].view(-1, cfg.n_kv_heads, cfg.head_dim).index_select(0, keys)
            v = m.kv[li, 1].view(-1, cfg.n_kv_heads, cfg.head_dim).index_select(0, keys)
            return F.scaled_dot_product_attention(
                q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
                attn_mask=mask, enable_gqa=True,
            )[0].transpose(0, 1)

        h, _ = m._layers(x, pos, rows, attend)
        return h, m.head_logits(h.index_select(0, last))[0]

    def _pad_ctl(self, b: int, host: torch.Tensor):
        """A control vector whose b tokens are all padding (they read key 0 and write the scratch block)."""
        pos, rows, q_index, gpu_ids, keys, k_index, last = self._fields(b, host)
        scratch = self.m.scratch_block * BLOCK_SIZE
        pos.zero_(), q_index.zero_(), last.zero_()
        rows.copy_(scratch + torch.arange(b) % BLOCK_SIZE)
        gpu_ids.fill_(self.m.cfg.gpu_vocab_start)
        keys.fill_(scratch)
        k_index.fill_(_FAR)
        k_index[0] = 0

    def _capture(self):
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(device=self.m.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode(), torch.cuda.stream(stream):
            for b in reversed(self.buckets):
                host = self._ctl_host[:self._ctl_size(b)]
                self._pad_ctl(b, host)
                self._ctl[b].copy_(host)
                self._cu[b].copy_(torch.tensor([0, 1, b, 0, 1, b], dtype=torch.int32))
                for _ in range(2):
                    self._body(b)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool, stream=stream, capture_error_mode="thread_local"):
                    self._out[b] = self._body(b)
                self._graphs[b] = graph
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize(self.m.device)

    def _rotated(self, kv: torch.Tensor, shift: int) -> torch.Tensor:
        """The block's keys moved by `shift` positions (values unchanged): [L, 2, P, heads, D]."""
        if shift == 0:
            return kv
        half = self.m.cfg.head_dim // 2
        angle = shift * self.m.inv_freq.double()
        c, s = torch.cos(angle).float(), torch.sin(angle).float()
        k1, k2 = kv[:, 0, ..., :half].float(), kv[:, 0, ..., half:].float()
        keys = torch.cat([k1 * c - k2 * s, k2 * c + k1 * s], -1).to(kv.dtype)
        return torch.stack([keys, kv[:, 1]], 1)

    @torch.inference_mode()
    def prefill(self, ids: list[int], block_ids: list[int], prefix_len: int):
        """Same result as model.prefill(ids, block_ids, return_hidden=True) for the tokens after the prefix:
        (last-token logits, final-normed states [len(ids) - prefix_len, H]). Both are overwritten by the next call."""
        m, cfg = self.m, self.m.cfg
        n, p = len(ids), prefix_len
        t = n - p
        bucket = next((b for b in self.buckets if b >= t), None)
        if not 0 < p <= self.max_prefix or t <= 0 or bucket is None:
            logits, hidden = m.prefill(ids, block_ids, return_hidden=True)
            return logits, hidden[p:]
        raw, gap = front_prompt_positions(ids, cfg.layout)
        shift = (n - 1 - gap) - raw[-1]
        rows = [block_ids[i // BLOCK_SIZE] * BLOCK_SIZE + i % BLOCK_SIZE for i in range(n)]
        key = tuple(ids[:p])
        hit = self._cache.get(key)
        pool = m.kv.view(cfg.n_layers, 2, -1, cfg.n_kv_heads, cfg.head_dim)
        if hit is None:
            self.misses += 1
            logits, hidden = m.prefill(ids, block_ids, return_hidden=True)
            block = pool.index_select(2, torch.tensor(rows[:p], device=m.device)).clone()
            self._cache[key] = (block, shift)
            while len(self._cache) > self.max_cached:
                self._cache.popitem(last=False)
            return logits, hidden[p:]
        self.hits += 1
        self._cache.move_to_end(key)
        if self._choice is not None and t < len(self._choice):
            if self._choice[t] == 0:
                self.plain += 1
                logits, hidden = m.prefill(ids, block_ids, return_hidden=True)
                return logits, hidden[p:]
            bucket = self._choice[t]
        block, stored = hit
        pool.index_copy_(2, torch.tensor(rows[:p], device=m.device), self._rotated(block, shift - stored))

        host = self._ctl_host[:self._ctl_size(bucket)]
        self._pad_ctl(bucket, host)
        pos, row, q_index, gpu_ids, keys, k_index, last = self._fields(bucket, host)
        tail = torch.tensor(ids[p:], dtype=torch.long)
        pos[:t] = torch.tensor(raw[p:], dtype=torch.long) + shift
        row[:t] = torch.tensor(rows[p:], dtype=torch.long)
        q_index[:t] = torch.arange(p, n)
        is_text = tail < cfg.gpu_vocab_start
        gpu_ids[:t] = torch.where(is_text, -1, tail)
        keys[:n] = torch.tensor(rows, dtype=torch.long)
        k_index[:n] = torch.arange(n)
        last[0] = t - 1
        x = self._x_host[:bucket]
        x.zero_()
        if bool(is_text.any()):
            x[:t][is_text] = m.text_embedding_rows(tail[is_text]).to(x.dtype)
        self._x[bucket].copy_(x, non_blocking=True)
        self._ctl[bucket].copy_(host, non_blocking=True)
        if self.flash:
            self._cu_host.copy_(torch.tensor([0, t, bucket, 0, n, p + bucket], dtype=torch.int32))
            self._cu[bucket].copy_(self._cu_host, non_blocking=True)
        self._graphs[bucket].replay()
        hidden, logits = self._out[bucket]
        return logits, hidden[:t]

    @torch.inference_mode()
    def calibrate(self, block_ids: list[int], voice: int = 96, reps: int = 5) -> dict:
        """Measure, on this GPU and host, a prompt that fills each bucket as the bucket's graph and as a plain
        prefill (synthetic: `voice` audio tokens as the cached block, then text and PAD), wall time until the GPU
        is done; from then on a prompt of t tokens after its block takes the cheapest of the graphs of the buckets
        >= t and the plain prefill (interpolated between the measured lengths). Needs an idle model: block_ids
        are written."""
        m, cfg = self.m, self.m.cfg
        dc = cfg.layout.dc_base_id
        lay = cfg.layout
        special = {lay.pad_token_id, lay.text_marker_id, lay.audio_marker_id, lay.eos_id}
        if m.text_index is not None:
            text = (m.text_index >= 0).nonzero().flatten()[-4096:].tolist()
        else:
            text = list(range(cfg.gpu_vocab_start // 2, cfg.gpu_vocab_start))
        text = [i for i in text if i not in special]
        voice_ids = [dc + (37 * i) % 16384 for i in range(min(voice, self.max_prefix))]
        p = len(voice_ids)

        def timed(fn):
            out = []
            for i in range(reps + 1):
                torch.cuda.synchronize(m.device)
                t0 = time.perf_counter()
                fn()
                torch.cuda.synchronize(m.device)
                out.append(1e3 * (time.perf_counter() - t0))
            return float(np.median(out[1:]))

        graph_ms, plain_ms = {}, {}
        saved = self._choice
        self._choice = None
        for b in self.buckets:
            ids = voice_ids + [text[i % len(text)] for i in range(b - 1)] + [cfg.layout.pad_token_id]
            if len(ids) >= m.max_len or -(-len(ids) // BLOCK_SIZE) > len(block_ids):
                continue
            self.prefill(ids, block_ids, p)                       # the block is stored (first call), then warm
            graph_ms[b] = timed(lambda: self.prefill(ids, block_ids, p))
            plain_ms[b] = timed(lambda: m.prefill(ids, block_ids, return_hidden=True))
        self._cache.pop(tuple(voice_ids), None)
        self.hits = self.misses = 0
        self._choice = saved
        if not graph_ms:
            return {}
        lengths = sorted(plain_ms)
        choice = [0] * (max(graph_ms) + 1)
        for t in range(1, len(choice)):
            graphs = [(graph_ms[b], b) for b in graph_ms if b >= t]
            plain = float(np.interp(t, lengths, [plain_ms[b] for b in lengths]))
            best = min(graphs) if graphs else (float("inf"), 0)
            choice[t] = 0 if plain < best[0] else best[1]
        self._choice = choice
        self.measured = {"graph_ms": graph_ms, "plain_ms": plain_ms}
        return self.measured

    def describe_rule(self) -> str:
        """The calibrated rule as ranges of tokens after the block: 'plain' or the bucket used."""
        if self._choice is None:
            return "no rule"
        parts, start = [], 1
        for t in range(2, len(self._choice) + 1):
            if t == len(self._choice) or self._choice[t] != self._choice[start]:
                c = self._choice[start]
                parts.append(f"{start}-{t - 1}: {'plain' if c == 0 else c}")
                start = t
        return ", ".join(parts)
