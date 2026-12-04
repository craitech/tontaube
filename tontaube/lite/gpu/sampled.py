"""A decode step together with its sampling, as one CUDA graph per batch size.

LiteEngine's ordinary step replays the model's graph and then samples on the host side: about forty small kernels
launched from Python and several waits for the device per token (the logit bias, the frequency counts, top-k and
top-p with a sort, the race against exponential noise, the state advance). On a large GPU that is more than half
of a CB0 step. Here the same operations, in the same order and on the same values as tontaube.lite.sampling.sample, are
part of the captured graph; the host draws the noise rows (from the requests' own generators, as before), replays,
and reads the tokens back once. A request samples the same tokens either way.

Per-row sampling state (bias, stop mask, counts, temperature, top-k, top-p) lives in static buffers that the engine
loads when the batch composition changes and saves back (the counts) before the next change.
"""
from __future__ import annotations

import torch

from tontaube.lite.gpu.model import LiteCodebookModel
from tontaube.lite.sampling import SeqSampling


class SampledSteps:
    def __init__(self, model: LiteCodebookModel):
        self.m = model
        mb, v, dev = model.max_batch, model.n_local, model.device
        self.bias = torch.zeros(mb, v, device=dev)
        self.stop = torch.zeros(mb, v, device=dev, dtype=torch.bool)
        self.counts = torch.zeros(mb, v, device=dev)
        self.noise = torch.ones(mb, v, device=dev)
        self.penalty = torch.zeros(mb, device=dev)
        self.temperature = torch.ones(mb, device=dev)
        self.top_p = torch.ones(mb, device=dev)
        self.kth = torch.zeros(mb, device=dev, dtype=torch.long)       # index of the k-th largest in ascending order
        self.greedy = torch.ones(mb, device=dev, dtype=torch.bool)
        self.min_left = torch.zeros(mb, device=dev, dtype=torch.long)  # steps for which stop tokens stay masked
        self.tokens = torch.zeros(mb, device=dev, dtype=torch.long)    # the step's local token ids
        self._one = torch.ones(mb, 1, device=dev)
        self._graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        self._capture(sorted(model._graphs, reverse=True))

    def has(self, g: int) -> bool:
        return g in self._graphs

    def _step(self, g: int) -> torch.Tensor:
        m = self.m
        logits = m._decode(*m._state(g))
        hidden = m._hidden
        logits = logits + self.bias[:g]
        logits = logits.masked_fill(self.stop[:g] & (self.min_left[:g] > 0)[:, None], float("-inf"))
        logits = logits - self.penalty[:g, None] * self.counts[:g]
        greedy_tokens = logits.argmax(dim=-1)
        logits = logits / self.temperature[:g, None]
        ordered, index = logits.sort(dim=-1, descending=False)
        ordered = ordered.masked_fill(ordered < ordered.gather(1, self.kth[:g, None]), float("-inf"))
        mass = ordered.softmax(dim=-1).cumsum(dim=-1)
        drop = mass <= 1 - self.top_p[:g, None]
        drop[:, -1] = False
        ordered = ordered.masked_fill(drop, float("-inf"))
        probs = ordered.scatter(dim=-1, index=index, src=ordered).softmax(dim=-1, dtype=torch.float32)
        tokens = torch.where(self.greedy[:g], greedy_tokens, probs.div(self.noise[:g]).argmax(dim=-1))
        self.counts[:g].scatter_add_(1, tokens[:, None], self._one[:g])
        self.min_left[:g].sub_(1).clamp_(min=0)
        self.tokens[:g].copy_(tokens)
        m._advance(g, m._local_ids_dev[tokens])
        return hidden

    def _capture(self, sizes: list[int]):
        m = self.m
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(device=m.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode(), torch.cuda.stream(stream):
            for g in sizes:
                m._reset_padding(0, g)
                for _ in range(2):
                    self._step(g)
                m._reset_padding(0, g)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool, stream=stream, capture_error_mode="thread_local"):
                    hidden = self._step(g)
                self._graphs[g] = (graph, hidden)
            self.counts.zero_()
        torch.cuda.current_stream().wait_stream(stream)
        m._reset_padding(0, m.max_batch)

    # ------------------------------------------------------------ engine side
    @torch.inference_mode()
    def load(self, seqs: list[SeqSampling], n_generated: list[int]):
        """Rows 0..len(seqs) take these sequences' sampling state (a new batch composition)."""
        v = self.m.n_local
        for i, s in enumerate(seqs):
            if s.bias is not None:
                self.bias[i].copy_(s.bias)
            else:
                self.bias[i].zero_()
            self.stop[i].zero_()
            if s.stop_local is not None:
                self.stop[i, s.stop_local] = True
            if s.counts is not None:
                self.counts[i].copy_(s.counts)
            else:
                self.counts[i].zero_()
        n = len(seqs)
        host = torch.tensor([
            [s.params.frequency_penalty if s.counts is not None else 0.0 for s in seqs],
            [1.0 if s.greedy else s.params.temperature for s in seqs],
            [float(s.params.top_p) if s.params.top_p is not None else 1.0 for s in seqs],
            [float(v - s.top_k()) for s in seqs],
            [1.0 if s.greedy else 0.0 for s in seqs],
            [float(max(0, s.params.min_tokens - done)) for s, done in zip(seqs, n_generated)],
        ], dtype=torch.float64).to(self.m.device)
        self.penalty[:n].copy_(host[0])
        self.temperature[:n].copy_(host[1])
        self.top_p[:n].copy_(host[2])
        self.kth[:n].copy_(host[3])
        self.greedy[:n].copy_(host[4] > 0)
        self.min_left[:n].copy_(host[5])

    @torch.inference_mode()
    def save(self, seqs: list[SeqSampling]):
        """Give the rows' counts back to their sequences (before the composition changes)."""
        for i, s in enumerate(seqs):
            if s.counts is not None:
                s.counts.copy_(self.counts[i])

    @torch.inference_mode()
    def step(self, seqs: list[SeqSampling]) -> tuple[torch.Tensor, torch.Tensor]:
        """One step for the loaded rows: (local token ids [B], final-normed states [B, H] of the fed tokens); both
        are views that the next step overwrites."""
        b = len(seqs)
        for i, s in enumerate(seqs):
            if not s.greedy:
                if s.generator is not None:
                    self.noise[i].exponential_(generator=s.generator)
                else:
                    self.noise[i].exponential_()
        graph, hidden = self._graphs[self.m._g]
        graph.replay()
        return self.tokens[:b], hidden[:b]
