"""The streaming model on the lite kernels: one trunk token per code frame, graph-captured.

Per code frame s (80 ms) the model reads the CB0 code of that frame and the CB0 model's final-norm hidden state at
the token carrying it, and runs

  trunk   one token through 16 Qwen3-kind layers (prefix = the voice prompt, then a window of the last 192 frames)
  frame   for frame s - 1: the acoustic codes CB1..CB7 (one small KV-cached row of layers per level), the
          condition row, and the flow head's condition
  flow    on 3 of 5 frames: one VibeVoice latent, by the flow head's sampling loop; it is fed back into the next
          trunk token

Each part is one CUDA graph per batch size, built from the kernels of tontaube/lite/gpu (quantizable linear layers,
flash-decoding attention over a paged KV pool, fused norms). A graph step reads everything that changes between
steps from static device buffers: a control table written by the host (one copy per step), the CB0 state, and the
per-stream state pools, addressed by the stream's slot. Streams therefore advance independently and can share a
batch in any composition.

KV layout of a slot: the trunk's logical sequence is [prefix | ring of `window` frames]; frame s is written at
ring index s % window, which keeps exactly the frames s - window + 1 .. s visible. The level rows are rings alone.
Keys are stored rotated (RoPE), so their order in the ring does not matter.

Numerics follow the bf16 autocast run the model was evaluated in: bf16 linears and residuals, norms in fp32,
condition sums and the sampler state in fp32.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from tontaube.direct import framing
from tontaube.direct.kernels import flow_step, ln_modulate
from tontaube.lite.config import QuantPlan
from tontaube.lite.gpu.kernels import DecodeAttention, add_rmsnorm, qk_norm_rope_store, silu_mul
from tontaube.lite.quant import QLinear
from tontaube.lite.weights import LayerWeights

BLOCK_SIZE = 64
N_LEVELS = 7                      # CB1 .. CB7
# Rows of the control table (int64 [N_CTRL, max_batch]); one host -> device copy per step.
(C_SLOT, C_CB0, C_PRESENT, C_T_POS, C_T_ROW, C_T_LEN, C_EQ, C_PAD, C_FB,
 C_R_POS, C_R_ROW, C_R_LEN, C_FRAME, C_PHASE) = range(14)
N_CTRL = 14
# Per-slot code-sum state (fp32 [n_slots, N_SUMS, 1024]): the previous frame's sums through CB2, through CB3,
# the sum through CB3 two frames back, and the previous frame's sums through CB4 .. CB7.
N_SUMS = 7
HOST_RING, NOISE_RING = 32, 4     # host buffers per kind; see DirectModel._alloc_state


@dataclass(frozen=True)
class DirectConfig:
    """Shape of the network (the `model` section of the package's config.json)."""

    d: int
    n_layers: int
    n_heads: int
    n_kv: int
    head_dim: int
    ffn: int
    rope_theta: float
    eps: float
    window: int
    audio_head_hidden: int
    side_dim: int
    head_cond_dim: int
    head_width: int
    head_blocks: int
    head_ffn: int
    cb2_depth: int
    cb3_depth: int
    cond_depth: int
    pad_row: int

    REQUIRED = dict(one_token=True, lag=1, cb2_stage=True, cb3_level=True, cb45_levels=2, cb67_levels=2,
                    head_prev_codes=2, head_cb1=True, prompt_cb1=True, prompt_cb0=True, prompt_onetok=False,
                    a_sees_b=False, res_levels=0)

    @classmethod
    def from_dict(cls, cfg: dict) -> "DirectConfig":
        for key, value in cls.REQUIRED.items():
            if cfg.get(key, value) != value:
                raise ValueError(f"unsupported streaming model: {key} = {cfg.get(key)!r}, this server needs {value!r}")
        return cls(
            d=cfg["d"], n_layers=cfg["n_layers"], n_heads=cfg["n_heads"], n_kv=cfg["n_kv"], head_dim=cfg["head_dim"],
            ffn=cfg["ffn"], rope_theta=float(cfg["rope_theta"]), eps=float(cfg["eps"]), window=cfg["window"],
            audio_head_hidden=cfg["audio_head_hidden"], side_dim=cfg["side_dim"], head_cond_dim=cfg["head_cond_dim"],
            head_width=cfg["head_width"], head_blocks=cfg["head_blocks"], head_ffn=cfg["head_ffn"],
            cb2_depth=len(cfg["cb2_layers"]), cb3_depth=len(cfg["cb3_layers"]), cond_depth=cfg["cond_depth"],
            pad_row=cfg["pad_row"],
        )


@dataclass(frozen=True)
class Sampler:
    """The flow head's sampler (the package's sampler.json). solver: "sde" (stochastic Euler) or "euler"."""

    steps: int = 24
    solver: str = "sde"
    noise_scale: float = 0.8
    churn: float = 1.0
    renoise: float = 0.6

    @property
    def fresh_noise(self) -> bool:
        return self.solver == "sde" and self.churn > 0


class _Stack:
    """Decoder layers over a paged KV pool [n_layers, 2, n_blocks, BLOCK_SIZE, n_kv, head_dim]."""

    def __init__(self, cfg: DirectConfig, layers: list[LayerWeights], norm: torch.Tensor, kv: torch.Tensor,
                 layer0: int, inv_freq: torch.Tensor):
        self.cfg, self.layers, self.norm, self.kv, self.layer0, self.inv_freq = cfg, layers, norm, kv, layer0, inv_freq

    def run(self, x: torch.Tensor, pos: torch.Tensor, rows: torch.Tensor, attend):
        """x [T, d] new tokens at positions pos, written to pool rows `rows`. Returns (normed, raw) outputs."""
        cfg = self.cfg
        T = x.shape[0]
        nq, nkv, hd = cfg.n_heads, cfg.n_kv, cfg.head_dim
        h, residual = add_rmsnorm(x, None, self.layers[0].in_norm, cfg.eps)
        for li, L in enumerate(self.layers):
            kv = self.kv[self.layer0 + li]
            q = qk_norm_rope_store(L.qkv(h), L.q_norm, L.k_norm, pos, self.inv_freq, kv[0], kv[1], rows,
                                   nq, nkv, hd, cfg.eps, 0, 1 << 30)
            a = attend(q, kv).reshape(T, nq * hd)
            h, residual = add_rmsnorm(L.o(a), residual, L.post_norm, cfg.eps)
            m = L.down(silu_mul(L.gate_up(h)))
            nxt = self.layers[li + 1].in_norm if li + 1 < len(self.layers) else self.norm
            h, residual = add_rmsnorm(m, residual, nxt, cfg.eps)
        return h, residual

    def decode(self, x, pos, rows, attn: DecodeAttention, table, lens):
        return self.run(x, pos, rows, lambda q, kv: attn(q, kv[0], kv[1], table, lens))

    def prefill(self, x, pos, rows):
        """A causal block of tokens (the voice-prompt prefix)."""
        nkv, hd = self.cfg.n_kv, self.cfg.head_dim

        def attend(q, kv):
            k = kv[0].view(-1, nkv, hd).index_select(0, rows)
            v = kv[1].view(-1, nkv, hd).index_select(0, rows)
            return F.scaled_dot_product_attention(
                q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
                is_causal=True, enable_gqa=True,
            )[0].transpose(0, 1)

        return self.run(x, pos, rows, attend)


class _Head:
    """Linear -> Mish -> Linear over a level's 4096 codes."""

    def __init__(self, fc1: QLinear, fc2: QLinear):
        self.fc1, self.fc2 = fc1, fc2

    def pick(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.mish(self.fc1(x))).float().argmax(-1)


@dataclass
class _Level:
    """One code level's row: its layers, head, input maps and its share of the flow head's condition."""

    stack: _Stack
    head: _Head
    r_cur: QLinear
    r_prev: QLinear
    g_norm: torch.Tensor
    head_g: QLinear
    head_s: QLinear
    table: torch.Tensor           # the level's DualCodec codebook vectors [4096, 1024] fp32
    running_sum: bool = False


class DirectModel:
    """Weights, state pools and the three captured step graphs. Not thread safe: one worker drives it."""

    def __init__(self, tensors: dict[str, torch.Tensor], cfg: DirectConfig, sampler: Sampler,
                 max_streams: int, max_batch: int = 1, max_prompt_frames: int = 125,
                 device: str | torch.device = "cuda", dtype: torch.dtype = torch.bfloat16,
                 plan: QuantPlan | None = None, prequant: dict[str, QLinear] | None = None):
        self.cfg, self.sampler = cfg, sampler
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.dtype = dtype
        self.max_streams, self.max_batch, self.max_prompt_frames = max_streams, max(1, max_batch), max_prompt_frames
        self.n_slots = max_streams + 1                       # + one scratch slot (prefix builds, graph capture)
        self.scratch_slot = max_streams
        self.max_prefix = 2 * max_prompt_frames + 1
        self.plan, self.prequant = plan or QuantPlan(), prequant
        dev, W = self.device, cfg.window
        self.inv_freq = 1.0 / (cfg.rope_theta ** (
            torch.arange(0, cfg.head_dim, 2, dtype=torch.float32, device=dev) / cfg.head_dim))
        # KV pools: every slot owns a fixed, contiguous run of blocks.
        self.bps_t = math.ceil((self.max_prefix + W) / BLOCK_SIZE)
        self.bps_r = math.ceil(W / BLOCK_SIZE)
        n_row_layers = cfg.cb2_depth + cfg.cb3_depth + 4 + cfg.cond_depth
        shape = (BLOCK_SIZE, cfg.n_kv, cfg.head_dim)
        self.kv_t = torch.zeros((cfg.n_layers, 2, self.n_slots * self.bps_t) + shape, device=dev, dtype=dtype)
        self.kv_r = torch.zeros((n_row_layers, 2, self.n_slots * self.bps_r) + shape, device=dev, dtype=dtype)
        self.attn_t = DecodeAttention(self.max_batch, cfg.n_heads, cfg.n_kv, cfg.head_dim,
                                      self.bps_t * BLOCK_SIZE, BLOCK_SIZE, dev)
        self.attn_r = DecodeAttention(self.max_batch, cfg.n_heads, cfg.n_kv, cfg.head_dim,
                                      self.bps_r * BLOCK_SIZE, BLOCK_SIZE, dev)
        self._load(tensors)
        self._alloc_state()
        self._graphs: dict[int, tuple] = {}

    # ------------------------------------------------------------------ weights
    def _linear(self, w: dict, name: str, keys: list[str], bias: str | None = None) -> QLinear:
        if self.prequant and name in self.prequant:
            for key in keys + ([bias] if bias else []):
                w.pop(key, None)
            return self.prequant[name]
        weight = torch.cat([w.pop(k) for k in keys], 0)
        b = w.pop(bias) if bias else None
        return QLinear.from_weight(weight.to(self.device), b, self.plan.spec(name), self.device, self.dtype)

    def _layers(self, w: dict, name: str, prefix: str, n: int) -> list[LayerWeights]:
        dev, dt = self.device, self.dtype
        layers = []
        for i in range(n):
            p = f"{prefix}{i}."
            layers.append(LayerWeights(
                in_norm=w.pop(p + "input_layernorm.weight").to(dev, dt),
                post_norm=w.pop(p + "post_attention_layernorm.weight").to(dev, dt),
                q_norm=w.pop(p + "self_attn.q_norm.weight").to(dev, dt),
                k_norm=w.pop(p + "self_attn.k_norm.weight").to(dev, dt),
                qkv=self._linear(w, f"{name}.layers.{i}.qkv", [p + f"self_attn.{x}_proj.weight" for x in "qkv"]),
                o=self._linear(w, f"{name}.layers.{i}.o", [p + "self_attn.o_proj.weight"]),
                gate_up=self._linear(w, f"{name}.layers.{i}.gate_up",
                                     [p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"]),
                down=self._linear(w, f"{name}.layers.{i}.down", [p + "mlp.down_proj.weight"]),
            ))
        return layers

    def _head(self, w: dict, name: str, prefix: str) -> _Head:
        return _Head(self._linear(w, f"{name}.fc1", [prefix + "fc1.weight"], prefix + "fc1.bias"),
                     self._linear(w, f"{name}.fc2", [prefix + "fc2.weight"], prefix + "fc2.bias"))

    def _load(self, w: dict):
        cfg, dev, dt = self.cfg, self.device, self.dtype
        w = dict(w)
        norm = lambda key: w.pop(key).to(dev, dt)                               # noqa: E731
        lin = lambda name, key, bias=None: self._linear(w, name, [key], bias)   # noqa: E731
        self.trunk = _Stack(cfg, self._layers(w, "trunk", "layers.", cfg.n_layers), norm("final_norm.weight"),
                            self.kv_t, 0, self.inv_freq)
        self.cb1_head = self._head(w, "cb1_head", "audio_head.")
        # frame inputs: the 8-d codebook vectors go through their maps once, as tables
        centroids, cb1_vecs = w.pop("centroids").to(dev, dt), w.pop("cb1_vecs").to(dev, dt)
        self.cb0_table = F.linear(centroids, w.pop("cb0_proj.weight").to(dev, dt))        # [16384, d]
        self.cb1_table = F.linear(cb1_vecs, w.pop("cb1_proj.weight").to(dev, dt))         # [4096, d]
        self.c1_table = F.linear(cb1_vecs, w.pop("head_c1.weight").to(dev, dt))           # [4096, cond]
        self.pad_emb = w.pop("text_emb.weight")[cfg.pad_row].to(dev, dt)
        self.absent = w.pop("absent").to(dev, dt)
        self.side_proj = lin("side_proj", "side_proj.weight")
        self.fb_proj = lin("fb_proj", "fb_proj.weight")
        self.cond_in = lin("cond_in", "cond_in.weight")
        self.readout_norm = norm("readout_norm.weight")
        self.phase_emb = w.pop("phase_emb.weight").to(dev, torch.float32)
        tables = w.pop("cb2.ac_tables").to(dev, torch.float32)                             # CB1..CB3 vectors
        self.levels: list[_Level] = []
        layer0 = 0

        def level(name, prefix, depth, norm_key, head_prefix, table, running_sum=False):
            nonlocal layer0
            stack = _Stack(cfg, self._layers(w, name, prefix + "blocks.", depth), norm(prefix + norm_key),
                           self.kv_r, layer0, self.inv_freq)
            layer0 += depth
            self.levels.append(_Level(
                stack, self._head(w, f"{name}.head", prefix + head_prefix),
                lin(f"{name}.r_cur", prefix + "r_cur.weight"), lin(f"{name}.r_prev", prefix + "r_prev.weight"),
                norm(prefix + "g_norm.weight"), lin(f"{name}.head_g", prefix + "head_g.weight"),
                lin(f"{name}.head_s", prefix + "head_s.weight"), table, running_sum,
            ))

        level("cb2", "cb2.", cfg.cb2_depth, "cb2_norm.weight", "cb2_head.", tables[1])
        level("cb3", "cb3.", cfg.cb3_depth, "cb3_norm.weight", "cb3_head.", tables[2])
        for i in range(4):
            level(f"cb{4 + i}", f"cb45.{i}.", 1, "norm.weight", "head.",
                  w.pop(f"cb45.{i}.table").to(dev, torch.float32), running_sum=i >= 2)
        self.cb1_vectors = tables[0]
        self.head_prev = [lin(f"head_prev.{i}", f"head_prev.{i}.weight") for i in range(2)]
        self.cond_stack = _Stack(cfg, self._layers(w, "cond_row", "cond_row.blocks.", cfg.cond_depth),
                                 norm("cond_row.out_norm.weight"), self.kv_r, layer0, self.inv_freq)
        self.cond_in_norm = norm("cond_row.in_norm.weight")
        self.cond_in_proj = lin("cond_row.in_proj", "cond_row.in_proj.weight")
        self.cond_out_proj = lin("cond_row.out_proj", "cond_row.out_proj.weight")
        self.frame_emb = w.pop("cond_row.frame_emb.weight").to(dev, dt)
        # flow head
        fl = lambda name: lin(f"flow.{name}", f"head.{name}.weight", f"head.{name}.bias")   # noqa: E731
        self.fl_in, self.fl_cond, self.fl_out, self.fl_final_ada = fl("in_proj"), fl("cond_proj"), fl("out"), fl("final_ada")
        self.fl_blocks = [(fl(f"blocks.{i}.ada"), fl(f"blocks.{i}.fc1"), fl(f"blocks.{i}.fc2"))
                          for i in range(cfg.head_blocks)]
        t0, t2 = fl("t_mlp.0"), fl("t_mlp.2")
        tau = torch.arange(self.sampler.steps, device=dev, dtype=torch.float32) / self.sampler.steps
        half = 128
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=dev, dtype=torch.float32) / half)
        ang = tau[:, None] * 1000.0 * freqs
        self.fl_time = t2(F.silu(t0(torch.cat([ang.cos(), ang.sin()], -1).to(dt))))        # [steps, width]
        if w:
            raise ValueError(f"unexpected tensors in the streaming model package: {sorted(w)[:5]}")
        self.prequant = None

    def linears(self) -> dict[str, QLinear]:
        """Every quantizable linear layer by its plan name (trunk.layers.{i}.qkv, cb2.head.fc1, flow.blocks.0.fc1, ...)."""
        out: dict[str, QLinear] = {}

        def stack(name, st):
            for i, L in enumerate(st.layers):
                for part in ("qkv", "o", "gate_up", "down"):
                    out[f"{name}.layers.{i}.{part}"] = getattr(L, part)

        stack("trunk", self.trunk)
        out["cb1_head.fc1"], out["cb1_head.fc2"] = self.cb1_head.fc1, self.cb1_head.fc2
        for name in ("side_proj", "fb_proj", "cond_in"):
            out[name] = getattr(self, name)
        for i, lv in enumerate(self.levels):
            name = f"cb{2 + i}"
            stack(name, lv.stack)
            out[f"{name}.head.fc1"], out[f"{name}.head.fc2"] = lv.head.fc1, lv.head.fc2
            for part in ("r_cur", "r_prev", "head_g", "head_s"):
                out[f"{name}.{part}"] = getattr(lv, part)
        for i, q in enumerate(self.head_prev):
            out[f"head_prev.{i}"] = q
        stack("cond_row", self.cond_stack)
        out["cond_row.in_proj"], out["cond_row.out_proj"] = self.cond_in_proj, self.cond_out_proj
        out["flow.in_proj"], out["flow.cond_proj"], out["flow.out"] = self.fl_in, self.fl_cond, self.fl_out
        out["flow.final_ada"] = self.fl_final_ada
        for i, (ada, fc1, fc2) in enumerate(self.fl_blocks):
            out[f"flow.blocks.{i}.ada"], out[f"flow.blocks.{i}.fc1"], out[f"flow.blocks.{i}.fc2"] = ada, fc1, fc2
        return out

    def weight_bytes(self) -> int:
        tables = [self.cb0_table, self.cb1_table, self.c1_table, self.cb1_vectors] + [lv.table for lv in self.levels]
        return sum(q.nbytes() for q in self.linears().values()) + sum(t.numel() * t.element_size() for t in tables)

    def state_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.kv_t, self.kv_r, self._sums, self._eq, self._last))

    # ------------------------------------------------------------------ state
    def _alloc_state(self):
        cfg, dev, mb, ns = self.cfg, self.device, self.max_batch, self.n_slots
        self._ctrl = torch.zeros((N_CTRL, mb), device=dev, dtype=torch.long)
        # The host fills these and copies them without waiting for the device, so a buffer must not be rewritten
        # before its copy ran: step() takes them in turn and synchronizes before a ring wraps around.
        self._ctrl_host = torch.zeros((HOST_RING, N_CTRL, mb), dtype=torch.long)
        self._side = torch.zeros((mb, cfg.side_dim), device=dev, dtype=self.dtype)
        self._noise = torch.zeros((self.sampler.steps, mb, framing.LATENT_DIM), device=dev, dtype=torch.float32)
        self._noise_host = torch.zeros((NOISE_RING, self.sampler.steps, mb, framing.LATENT_DIM), dtype=torch.float32)
        self._ring = self._noise_ring = self._unsynced = self._unsynced_noise = 0
        self._held: list[torch.Tensor] = []      # side states whose copies may not have run yet
        if dev.type == "cuda":
            self._ctrl_host, self._noise_host = self._ctrl_host.pin_memory(), self._noise_host.pin_memory()
        self._ctrl_np = self._ctrl_host.numpy()              # the host writes single fields through numpy
        # per-slot state
        self._sums = torch.zeros((ns, N_SUMS, 1024), device=dev, dtype=torch.float32)
        self._eq = torch.zeros((ns, cfg.d), device=dev, dtype=self.dtype)       # CB1 input of the next trunk token
        self._last = torch.zeros((ns, framing.LATENT_DIM), device=dev, dtype=torch.float32)   # last sampled latent
        # hand-over between the step parts and to the host
        self._h_raw = torch.zeros((mb, cfg.d), device=dev, dtype=self.dtype)
        self._h_norm = torch.zeros((mb, cfg.d), device=dev, dtype=self.dtype)
        self._cond = torch.zeros((mb, cfg.head_cond_dim), device=dev, dtype=torch.float32)
        self._picks = torch.zeros((mb, N_LEVELS), device=dev, dtype=torch.long)
        self._lat = torch.zeros((mb, framing.LATENT_DIM), device=dev, dtype=torch.float32)
        self._arange_t = torch.arange(self.bps_t, device=dev)
        self._arange_r = torch.arange(self.bps_r, device=dev)

    def _mask(self, row: int, g: int) -> torch.Tensor:
        return (self._ctrl[row, :g] != 0).to(self.dtype)[:, None]

    def _trunk_step(self, g: int):
        """One trunk token per row: the frame's CB0 code and state, the fed-back latent, the previous frame's CB1."""
        c = self._ctrl
        slot = c[C_SLOT, :g]
        e = self.cb0_table[c[C_CB0, :g]] + self.side_proj(self._side[:g])
        e = torch.where(c[C_PRESENT, :g, None] != 0, e, self.absent)
        e = e + self.fb_proj(self._last.index_select(0, slot).to(self.dtype)) * self._mask(C_FB, g)
        e = e + self._eq.index_select(0, slot) * self._mask(C_EQ, g) + self.pad_emb * self._mask(C_PAD, g)
        table = (slot[:, None] * self.bps_t + self._arange_t).to(torch.int32)
        h_norm, h_raw = self.trunk.decode(e, c[C_T_POS, :g], c[C_T_ROW, :g], self.attn_t, table,
                                          c[C_T_LEN, :g].to(torch.int32))
        self._h_norm[:g].copy_(h_norm)
        self._h_raw[:g].copy_(h_raw)

    def _frame_step(self, g: int):
        """The previous frame's codes CB1..CB7 from the trunk state, then the flow head's condition."""
        cfg, c, dt = self.cfg, self._ctrl, self.dtype
        slot = c[C_SLOT, :g]
        pos, rows = c[C_R_POS, :g], c[C_R_ROW, :g]
        lens = c[C_R_LEN, :g].to(torch.int32)
        table = (slot[:, None] * self.bps_r + self._arange_r).to(torch.int32)
        sums = self._sums.index_select(0, slot)                                  # [g, N_SUMS, 1024] fp32
        h_norm, h_raw = self._h_norm[:g], self._h_raw[:g]
        pick = self.cb1_head.pick(h_norm)
        picks = [pick]
        e_prev = self.cb1_vectors[pick]                                          # this frame's code vector, fp32
        total = e_prev                                                           # running sum over the levels
        x_in = h_norm
        new_sums, cond_terms, ext = [], [], None
        for i, lv in enumerate(self.levels):
            cur = total if lv.running_sum else e_prev
            x = x_in + lv.r_cur(cur.to(dt)) + lv.r_prev(sums[:, i if i < 2 else i + 1].to(dt))
            g_norm, g_raw = lv.stack.decode(x, pos, rows, self.attn_r, table, lens)
            pick = lv.head.pick(g_norm)
            picks.append(pick)
            e_prev = lv.table[pick]
            total = total + e_prev
            new_sums.append(total)
            term = lv.head_g(add_rmsnorm(g_raw, None, lv.g_norm, cfg.eps)[0]) + lv.head_s(total.to(dt))
            if i < 2:
                cond_terms.append(term)                                          # CB2 and CB3: own condition terms
            else:
                ext = term if ext is None else ext + term                        # CB4..CB7: summed first
            x_in = g_norm
        prev = self.head_prev[0](sums[:, 1].to(dt)) + self.head_prev[1](sums[:, 2].to(dt)) + ext
        base = add_rmsnorm(self.cond_in(h_raw), None, self.readout_norm, cfg.eps)[0]
        terms = [base, self.c1_table[picks[0]], cond_terms[0], cond_terms[1], prev]
        fm = torch.stack(terms).float().sum(0)                                   # the frame's condition, fp32
        xr = self.cond_in_proj(add_rmsnorm(fm.to(dt), None, self.cond_in_norm, cfg.eps)[0]) + self.frame_emb[c[C_FRAME, :g]]
        z_norm, _ = self.cond_stack.decode(xr, pos, rows, self.attn_r, table, lens)
        cond = fm + self.phase_emb[c[C_PHASE, :g]] + self.cond_out_proj(z_norm).float()
        self._cond[:g].copy_(cond)
        self._picks[:g].copy_(torch.stack(picks, 1))
        self._sums.index_copy_(0, slot, torch.stack([new_sums[0], new_sums[1], sums[:, 1]] + new_sums[2:], 1))
        self._eq.index_copy_(0, slot, self.cb1_table[picks[0]])

    def _flow_step(self, g: int):
        """One latent per row from its condition: the sampler loop of the flow head."""
        sm, dt = self.sampler, self.dtype
        n, W = sm.steps, self.cfg.head_width
        cp = self.fl_cond(self._cond[:g].to(dt))
        cs = F.silu(cp[None] + self.fl_time[:, None]).reshape(n * g, W)          # every step's condition at once
        mods = [ada(cs) for ada, _, _ in self.fl_blocks]
        final = self.fl_final_ada(cs)
        x = self._noise[0, :g] * sm.noise_scale
        xa = x.to(dt)
        fresh = sm.churn * sm.renoise
        keep = math.sqrt(max(0.0, 1.0 - sm.churn ** 2))
        for i in range(n):
            rows = slice(i * g, (i + 1) * g)
            h = self.fl_in(xa)
            for (_, fc1, fc2), mod in zip(self.fl_blocks, mods):
                m = mod[rows]
                h = torch.addcmul(h, m[:, 2 * W:], fc2(F.silu(fc1(ln_modulate(h, m)))))
            v = self.fl_out(ln_modulate(h, final[rows]))
            if sm.solver == "euler":
                x = x + v.float() / n
                xa = x.to(dt)
            elif i < n - 1 and sm.churn > 0:
                x, xa = flow_step(x, v, self._noise[i + 1, :g], i / n, (i + 1) / n, keep, fresh, dt)
            else:
                x, xa = flow_step(x, v, None, i / n, (i + 1) / n, 1.0, 0.0, dt)
        self._lat[:g].copy_(x)
        self._last.index_copy_(0, self._ctrl[C_SLOT, :g], x)

    # ------------------------------------------------------------------ graphs
    def capture_graphs(self, batch_sizes: list[int] | None = None):
        """Capture the trunk, frame and flow graphs per batch size (shared memory pool); rows use the scratch slot."""
        sizes = sorted(set(batch_sizes or [1]), reverse=True)
        if max(sizes) > self.max_batch:
            raise ValueError(f"graph batch size {max(sizes)} exceeds max_batch {self.max_batch}")
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode(), torch.cuda.stream(stream):
            for b in sizes:
                self._scratch_ctrl(b)
                for _ in range(2):                           # warm the Triton JIT up outside the capture
                    self._trunk_step(b), self._frame_step(b), self._flow_step(b)
                graphs = []
                for part in (self._trunk_step, self._frame_step, self._flow_step):
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=pool, stream=stream, capture_error_mode="thread_local"):
                        part(b)
                    graphs.append(graph)
                self._graphs[b] = tuple(graphs)
        torch.cuda.current_stream().wait_stream(stream)
        self.reset_slot(self.scratch_slot)

    def _scratch_ctrl(self, g: int):
        """A valid control table for capture and warm-up: every row on the scratch slot."""
        ctrl = self._ctrl_np[self._ring]
        ctrl[:] = 0
        ctrl[C_SLOT, :g] = self.scratch_slot
        ctrl[C_PRESENT, :g] = 1
        ctrl[C_T_ROW, :g] = self.scratch_slot * self.bps_t * BLOCK_SIZE
        ctrl[C_R_ROW, :g] = self.scratch_slot * self.bps_r * BLOCK_SIZE
        ctrl[C_T_LEN, :g] = 1
        ctrl[C_R_LEN, :g] = 1
        self._ctrl.copy_(self._ctrl_host[self._ring])

    def graph_batch_size(self, b: int) -> int:
        for size in sorted(self._graphs):
            if size >= b:
                return size
        return b

    # ------------------------------------------------------------------ host API (one worker thread)
    @torch.inference_mode()
    def reset_slot(self, slot: int):
        self._sums[slot].zero_()
        self._eq[slot].zero_()
        self._last[slot].zero_()

    def _rows_t(self, slot: int) -> int:
        return slot * self.bps_t * BLOCK_SIZE

    @torch.inference_mode()
    def build_prefix(self, codes: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        """The trunk KV of a voice prompt: codes [P, 2] (CB0, CB1 of the prompt audio), latents [Pl, 64] normalised
        VibeVoice latents of the same audio. Returns [n_layers, 2, 2 P + 1, n_kv, head_dim], to pass to open_slot."""
        cfg, dev, dt = self.cfg, self.device, self.dtype
        P = codes.shape[0]
        if not 0 < P <= self.max_prompt_frames:
            raise ValueError(f"voice prompt of {P} code frames; this server takes 1..{self.max_prompt_frames}")
        codes = codes.to(dev)
        e0 = self.cb0_table[codes[:, 0]]
        u = torch.arange(latents.shape[0], device=dev)
        at = (5 * (u + 1) + 2) // 3 + 1                      # the frame that is fed latent u
        ok = at < P
        fb = self.fb_proj(latents.to(dev, dt))
        e0 = e0.index_add(0, at[ok], fb[ok])
        x = torch.cat([e0, self.cb1_table[codes[:, 1]], self.pad_emb[None]], 0)
        block = torch.arange(1, P + 1, device=dev)
        pos = torch.cat([block, block, torch.tensor([P], device=dev)])
        n = 2 * P + 1
        base = self._rows_t(self.scratch_slot)
        rows = base + torch.arange(n, device=dev)
        self.trunk.prefill(x, pos, rows)
        flat = self.kv_t.view(cfg.n_layers, 2, -1, cfg.n_kv, cfg.head_dim)
        return flat[:, :, base:base + n].clone()

    @torch.inference_mode()
    def open_slot(self, slot: int, prefix: torch.Tensor):
        """Start a stream in `slot` on a voice prompt's prefix KV."""
        cfg = self.cfg
        n = prefix.shape[2]
        base = self._rows_t(slot)
        self.kv_t.view(cfg.n_layers, 2, -1, cfg.n_kv, cfg.head_dim)[:, :, base:base + n] = prefix
        self.reset_slot(slot)

    def synchronized(self):
        """Tell the model the device has caught up with every step() so far (the caller read a result back)."""
        self._unsynced = self._unsynced_noise = 0
        self._held.clear()

    def control(self, row: int, slot: int, s: int, prompt_frames: int, code: int | None):
        """Fill control row `row` for frame s of the stream in `slot` (code None = an absent frame).
        Returns the latent frame read at this step, or None."""
        W, ctrl = self.cfg.window, self._ctrl_np[self._ring]
        prefix = 2 * prompt_frames + 1
        m = s - 1
        t = framing.readout_latent(s)
        ctrl[C_SLOT, row] = slot
        ctrl[C_CB0, row] = code or 0
        ctrl[C_PRESENT, row] = code is not None
        ctrl[C_T_POS, row] = prompt_frames + 1 + s
        ctrl[C_T_ROW, row] = self._rows_t(slot) + prefix + s % W
        ctrl[C_T_LEN, row] = prefix + min(s + 1, W)
        ctrl[C_EQ, row] = s >= 2
        ctrl[C_PAD, row] = s == 1
        ctrl[C_FB, row] = s >= 1 and framing.readout_latent(s - 1) is not None
        ctrl[C_R_POS, row] = prompt_frames + max(m, 0)
        ctrl[C_R_ROW, row] = slot * self.bps_r * BLOCK_SIZE + max(m, 0) % W
        ctrl[C_R_LEN, row] = min(max(m, 0) + 1, W)
        ctrl[C_FRAME, row] = max(m, 0) % 5
        ctrl[C_PHASE, row] = (t or 0) % 3
        return t

    @torch.inference_mode()
    def step(self, n: int, frame: bool, flow: bool, side: list[torch.Tensor | None],
             noise: list[torch.Tensor] | None = None):
        """Advance the n rows set by control(): the trunk, then the frame part (rows past their first frame), then
        the flow head (rows whose frame ends a latent). All rows of a call take the same parts. side[i]: row i's CB0
        state [side_dim] or None (absent frame); noise[i]: NoiseSource.block of row i's latent. Nothing is
        synchronized here; the latents are in self._lat[:n] once the device has run the step."""
        g = self.graph_batch_size(n)
        if g > n:                                            # pad to a captured size with rows on the scratch slot
            pad = self._ctrl_np[self._ring]
            pad[:, n:g] = 0
            pad[C_SLOT, n:g] = self.scratch_slot
            pad[C_T_ROW, n:g] = self._rows_t(self.scratch_slot)
            pad[C_R_ROW, n:g] = self.scratch_slot * self.bps_r * BLOCK_SIZE
            pad[C_T_LEN, n:g] = 1
            pad[C_R_LEN, n:g] = 1
        self._unsynced += 1
        self._unsynced_noise += flow
        if self._unsynced >= HOST_RING - 1 or self._unsynced_noise >= NOISE_RING:   # control() wrote one ahead
            torch.cuda.current_stream(self.device).synchronize()
            self.synchronized()
        self._ctrl.copy_(self._ctrl_host[self._ring], non_blocking=True)
        self._ring = (self._ring + 1) % HOST_RING
        for i, state in enumerate(side):
            if state is not None:
                self._side[i].copy_(state)
                # The state may come from another CUDA stream (the CB0 engine's): its memory must not go back to
                # that stream's allocator, and be rewritten there, before this stream has run the copy.
                self._held.append(state)
        if flow:
            host = self._noise_host[self._noise_ring]
            for i in range(n):
                host[:, i] = noise[i]
            self._noise.copy_(host, non_blocking=True)
            self._noise_ring = (self._noise_ring + 1) % NOISE_RING
        graphs = self._graphs.get(g)
        parts = (self._trunk_step, self._frame_step, self._flow_step)
        for k, wanted in enumerate((True, frame, flow)):
            if not wanted:
                continue
            if graphs is not None:
                graphs[k].replay()
            else:
                parts[k](g)
