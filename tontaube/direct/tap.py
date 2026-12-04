"""The CB0 model's hidden states as it decodes (the streaming model's second input).

The streaming model reads, for every CB0 code, the CB0 model's final-norm hidden state at the token that carries
that code. The engine computes that state one step after it sampled the code, when it feeds it back. A StateTap
rides on one engine request (LiteEngine.generate(tap=...)) and pairs every token with its state; a SegmentCapture
holds the taps of one text segment's attempts.
"""
from __future__ import annotations

import time

import torch


class StateTap:
    """Tokens and states of one CB0 call.

    tail: the prompt's trailing tokens that already belong to the segment (the forced first silence code); their
    states come from the prefill. on_frame(token, state), if given, is called on the engine's worker thread as soon
    as a token's state is known; state is a device tensor [H].
    """

    def __init__(self, tail: list[int] = (), on_frame=None):
        self.tail = list(tail)
        self.n_tail = len(self.tail)
        self.on_frame = on_frame
        self.tokens: list[int] = []
        self.states: list[torch.Tensor] = []
        self._pending: int | None = None

    def _add(self, token: int, state: torch.Tensor):
        self.tokens.append(token)
        self.states.append(state)
        if self.on_frame is not None:
            self.on_frame(token, state)

    def prefill(self, states: torch.Tensor | None, token: int):
        for i, tail_token in enumerate(self.tail):
            self._add(tail_token, states[i])
        self._pending = token

    def step(self, state: torch.Tensor, token: int):
        self._add(self._pending, state)
        self._pending = token


class SegmentCapture:
    """The CB0 states of one text segment, over its attempts.

    _generate_semantic_segment asks for a tap per engine call (tap) and reports each attempt's codes (attempt);
    states(codes) then gives the states of the attempt it kept, one per code (None where the engine computed none:
    the last code of a call that ran into its token limit). on_frame: called for every (token, state) of every
    call as it is decoded (a live feed; only safe when the segment has a single attempt).
    """

    def __init__(self, first_code_id: int, n_codes: int, on_frame=None):
        self.first, self.n, self.on_frame = first_code_id, n_codes, on_frame
        self._tap: StateTap | None = None
        self.called_at: float | None = None       # time.time() of the segment's first engine call
        self._by_codes: dict[tuple[int, ...], list[torch.Tensor]] = {}

    def tap(self, tail: list[int]) -> StateTap:
        if self.called_at is None:
            self.called_at = time.time()
        self._tap = StateTap(tail, self.on_frame)
        return self._tap

    def attempt(self, global_codes: list[int]):
        if self._tap is None:
            return
        states = [s for t, s in zip(self._tap.tokens, self._tap.states) if self.first <= t < self.first + self.n]
        self._by_codes[tuple(global_codes)] = states

    def states(self, global_codes: list[int]) -> list[torch.Tensor | None]:
        found = self._by_codes.get(tuple(global_codes))
        if found is None:
            raise LookupError("no CB0 states were recorded for the segment's codes")
        return [found[i] if i < len(found) else None for i in range(len(global_codes))]
