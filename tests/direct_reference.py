"""Plain-PyTorch reference of the streaming model (the implementation its weights were evaluated with), for tests.

tontaube/direct runs the same network on the lite kernels and CUDA graphs; tests/test_direct_model.py checks it against
this module on a tiny random model. Per code frame s the model reads the CB0 code of that frame and the CB0 model's
final-norm hidden state at the token carrying it, runs one trunk token, picks the acoustic codes CB1..CB7 of frame
s - 1 (greedy; each level a KV-cached row of its own) and, on every frame that ends a VibeVoice latent frame, samples
that latent with the flow head; each sampled latent is fed back into the next trunk token.

Stream(model, seeds, prompt=..., **sampler).push(cb0, mask, side) -> the latent completed at that step or None.
The codebook size of the levels is taken from the tables (4096 in the released model).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================================ framing / noise
def readout_pos(t):
    """Code frame whose trunk state produces latent frame t: ceil(5 (t + 1) / 3)."""
    if isinstance(t, torch.Tensor):
        return torch.div(5 * (t + 1) + 2, 3, rounding_mode="floor")
    return (5 * (t + 1) + 2) // 3


def feed_pos(t):
    """Code frame that receives the fed-back latent x_{t-1} (t >= 1)."""
    return readout_pos(t - 1) + 1


def n_code_positions(n_lat: int) -> int:
    """Code frames needed to produce n_lat latent frames."""
    return readout_pos(n_lat - 1) + 1


_M = 0xFFFFFFFF


def _pcg(x: torch.Tensor) -> torch.Tensor:
    x = (x * 747796405 + 2891336453) & _M
    w = (((x >> ((x >> 28) + 4)) ^ x) * 277803737) & _M
    return ((w >> 22) ^ w) & _M


def frame_noise(seed: torch.Tensor, t_abs: torch.Tensor, dim: int = 64) -> torch.Tensor:
    """Standard normal start noise [*, dim] float32, a pure function of (seed, absolute latent frame, dimension)."""
    seed = seed.long()[..., None]
    t = t_abs.long()[..., None]
    d = torch.arange(dim, device=seed.device, dtype=torch.long)
    base = _pcg(_pcg(_pcg(seed & _M) ^ ((seed >> 32) & _M)) ^ _pcg(t & _M))
    u1 = (_pcg(base ^ _pcg(2 * d + 1)).double() + 0.5) / 4294967296.0
    u2 = (_pcg(base ^ _pcg(2 * d + 2 + 1000003)).double() + 0.5) / 4294967296.0
    return (torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(2 * torch.pi * u2)).float()


def code_gumbel(seed: torch.Tensor, j_abs: torch.Tensor, n: int = 4096) -> torch.Tensor:
    """Gumbel noise [B, n] for a code pick with temperature > 0 (unused by the default greedy picks)."""
    seed = seed.long()[:, None]
    j = j_abs.long()[:, None]
    k = torch.arange(n, device=seed.device, dtype=torch.long)
    base = _pcg(_pcg(_pcg(seed & _M) ^ ((seed >> 32) & _M)) ^ _pcg((j & _M) ^ 0x5bd1e995))
    u = (_pcg(base ^ _pcg(k + 7919)).double() + 0.5) / 4294967296.0
    return (-torch.log(-torch.log(u))).float()


# Gumbel streams of the levels (only with temperature > 0): CB1 seed, CB2 seed + 104729, CB3 + 130363, CB4..CB7 below
CB2_SEED, CB3_SEED, CB47_SEED = 104729, 130363, (157721, 183473, 209353, 235289)


def pick_code(logits, seed, j_abs, temp=0.0, topk=0):
    """Greedy (temp 0, the default) or sampled from softmax(logits / temp) with the deterministic Gumbel stream."""
    lg = logits.float()
    if topk and topk < lg.shape[-1]:
        kth = lg.topk(topk, -1).values[..., -1:]
        lg = lg.masked_fill(lg < kth, float("-inf"))
    if temp <= 0:
        return lg.argmax(-1)
    return (lg / temp + code_gumbel(seed, j_abs)).argmax(-1)


# ============================================================================================ layers (Qwen3 kind)
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dt)


def rope_cos_sin(pos, head_dim, theta):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=pos.device, dtype=torch.float32) / head_dim))
    f = pos.float()[..., None] * inv
    e = torch.cat([f, f], -1)
    return e.cos(), e.sin()


def _rot_half(x):
    a, b = x.chunk(2, -1)
    return torch.cat([-b, a], -1)


def apply_rope(x, cos, sin):
    cos = cos[:, None].to(x.dtype)
    sin = sin[:, None].to(x.dtype)
    return x * cos + _rot_half(x) * sin


class Attention(nn.Module):
    def __init__(self, d, n_heads, n_kv, head_dim, eps):
        super().__init__()
        self.nh, self.nkv, self.hd = n_heads, n_kv, head_dim
        self.q_proj = nn.Linear(d, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(d, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, d, bias=False)
        self.q_norm = RMSNorm(head_dim, eps)
        self.k_norm = RMSNorm(head_dim, eps)

    def qkv(self, x, cos, sin):
        B, S, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, S, self.nh, self.hd)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, S, self.nkv, self.hd)).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.nkv, self.hd).transpose(1, 2)
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v


class MLP(nn.Module):
    def __init__(self, d, ffn):
        super().__init__()
        self.gate_proj = nn.Linear(d, ffn, bias=False)
        self.up_proj = nn.Linear(d, ffn, bias=False)
        self.down_proj = nn.Linear(ffn, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, d, n_heads, n_kv, head_dim, ffn, eps):
        super().__init__()
        self.self_attn = Attention(d, n_heads, n_kv, head_dim, eps)
        self.mlp = MLP(d, ffn)
        self.input_layernorm = RMSNorm(d, eps)
        self.post_attention_layernorm = RMSNorm(d, eps)


def _autocast_dtype():
    return torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else None


def _attend(q, ks, vs, mask):
    """q [B, H, s, D] over key / value chunks ks, vs (lists of [B, G, L_i, D]); mask [B, 1, s, sum L_i] bool."""
    B, H, s, D = q.shape
    G = ks[0].shape[1]
    R = H // G
    if len(ks) == 1:
        k, v = ks[0].repeat_interleave(R, 1), vs[0].repeat_interleave(R, 1)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    qf = q.reshape(B, G, R * s, D) * (D ** -0.5)
    sc = torch.cat([torch.matmul(qf, k.to(q.dtype).transpose(-1, -2)) for k in ks], -1).float()
    sc = sc.reshape(B, G, R, s, -1).masked_fill(~mask.reshape(B, 1, 1, s, -1), float("-inf"))
    p = sc.softmax(-1).to(q.dtype).reshape(B, G, R * s, -1)
    o, off = 0, 0
    for k, v in zip(ks, vs):
        n = k.shape[2]
        o = o + torch.matmul(p[..., off:off + n], v.to(q.dtype))
        off += n
    return o.reshape(B, H, s, D)


def layer_step(layer, x, cos, sin, kparts, vparts, mask):
    """One decoder layer over new tokens x against stored key / value chunks. Returns (x, k_new, v_new)."""
    att = layer.self_attn
    h = layer.input_layernorm(x)
    q, k, v = att.qkv(h, cos, sin)
    dt = _autocast_dtype()
    if dt is not None:
        q, k, v = q.to(dt), k.to(dt), v.to(dt)
    o = _attend(q, list(kparts) + [k], list(vparts) + [v], mask)
    B, H, s, D = o.shape
    x = x + att.o_proj(o.transpose(1, 2).reshape(B, s, H * D))
    return x + layer.mlp(layer.post_attention_layernorm(x)), k, v


class AudioHead(nn.Module):
    def __init__(self, d, hidden, n_out):
        super().__init__()
        self.fc1 = nn.Linear(d, hidden)
        self.fc2 = nn.Linear(hidden, n_out)

    def forward(self, x):
        return self.fc2(F.mish(self.fc1(x)))


# ============================================================================================ per-frame rows
class _Row(nn.Module):
    """A KV-cached per-frame row (CB2 stage, CB3 level, CB4..CB7 levels, condition row): one token per code frame,
    causal, the last window - 1 keys kept, the CB1 row's RoPE positions."""

    def start(self):
        return {"k": [None] * len(self.blocks), "v": [None] * len(self.blocks)}

    def _run_step(self, st, x, pos):
        dt = _autocast_dtype()
        if dt is not None:
            x = x.to(dt)
        cos, sin = rope_cos_sin(pos, self.head_dim, self.theta)
        B = x.shape[0]
        for i, blk in enumerate(self.blocks):
            kp = [] if st["k"][i] is None else [st["k"][i]]
            vp = [] if st["v"][i] is None else [st["v"][i]]
            n = sum(k.shape[2] for k in kp) + 1
            mask = torch.ones(B, 1, 1, n, dtype=torch.bool, device=x.device)
            x, k, v = layer_step(blk, x, cos, sin, kp, vp, mask)
            k = k if not kp else torch.cat([kp[0].to(k.dtype), k], 2)
            v = v if not vp else torch.cat([vp[0].to(v.dtype), v], 2)
            st["k"][i], st["v"][i] = k[:, :, -(self.window - 1):], v[:, :, -(self.window - 1):]
        return x

    def step(self, st, h, e_cur, s_prev, pos):
        """h [B, 1, d] the row input state, e_cur [B, ...] the current-frame input of r_cur, s_prev [B, 1024]."""
        return self._run_step(st, self.inputs(h, e_cur[:, None], s_prev[:, None]), pos)

    def _rowinit(self, cfg, n_blocks, ffn):
        self.window, self.head_dim, self.theta = cfg["window"], cfg["head_dim"], cfg["rope_theta"]
        self.blocks = nn.ModuleList(DecoderLayer(cfg["d"], cfg["n_heads"], cfg["n_kv"], cfg["head_dim"], ffn, cfg["eps"])
                                    for _ in range(n_blocks))


class CB2Stage(_Row):
    """CB2 picked per frame from the trunk state + E1[CB1] + S_{m-1}; holds the DualCodec tables of CB1..CB3."""

    def __init__(self, cfg, hc):
        super().__init__()
        d = cfg["d"]
        self._rowinit(cfg, len(cfg["cb2_layers"]), cfg["ffn"])
        self.cb2_norm = RMSNorm(d, cfg["eps"])
        self.cb2_head = AudioHead(d, cfg["audio_head_hidden"], cfg.get("n_codes", 4096))
        self.r_cur = nn.Linear(1024, d, bias=False)
        self.r_prev = nn.Linear(1024, d, bias=False)
        self.g_norm = RMSNorm(d, cfg["eps"])
        self.head_g = nn.Linear(d, hc, bias=False)
        self.head_s = nn.Linear(1024, hc, bias=False)
        self.register_buffer("ac_tables", torch.zeros(3, cfg.get("n_codes", 4096), 1024), persistent=False)

    def vec(self, c1, c2):
        e1 = self.ac_tables[0][c1.clamp_min(0)] * (c1 >= 0)[..., None].float()
        return e1 + self.ac_tables[1][c2.clamp_min(0)] * (c2 >= 0)[..., None].float()

    def e(self, lvl, c):
        return self.ac_tables[lvl - 1][c.clamp_min(0)] * (c >= 0)[..., None].float()

    def inputs(self, h, c1, s_prev):
        e1 = self.ac_tables[0][c1.clamp_min(0)] * (c1 >= 0)[..., None].float()
        dt = h.dtype
        return h + self.r_cur(e1.to(self.r_cur.weight.dtype)).to(dt) + \
            self.r_prev(s_prev.to(self.r_prev.weight.dtype)).to(dt)

    def logits(self, g):
        return self.cb2_head(self.cb2_norm(g)).float()

    def cond(self, g, s):
        return self.head_g(self.g_norm(g)) + self.head_s(s.to(self.head_s.weight.dtype))


class CB3Level(_Row):
    def __init__(self, cfg, hc):
        super().__init__()
        d = cfg["d"]
        self._rowinit(cfg, len(cfg["cb3_layers"]), cfg["ffn"])
        self.cb3_norm = RMSNorm(d, cfg["eps"])
        self.cb3_head = AudioHead(d, cfg["audio_head_hidden"], cfg.get("n_codes", 4096))
        self.r_cur = nn.Linear(1024, d, bias=False)
        self.r_prev = nn.Linear(1024, d, bias=False)
        self.g_norm = RMSNorm(d, cfg["eps"])
        self.head_g = nn.Linear(d, hc, bias=False)
        self.head_s = nn.Linear(1024, hc, bias=False)

    def inputs(self, h, e2, s_prev):
        dt = h.dtype
        return h + self.r_cur(e2.to(self.r_cur.weight.dtype)).to(dt) + \
            self.r_prev(s_prev.to(self.r_prev.weight.dtype)).to(dt)

    def logits(self, g3):
        return self.cb3_head(self.cb3_norm(g3)).float()

    def cond(self, g3, s3):
        return self.head_g(self.g_norm(g3)) + self.head_s(s3.to(self.head_s.weight.dtype))


class CBLevel(_Row):
    """CB4 .. CB7 (one block each); CB6 / CB7 (running_sum) read the running sum E1 + .. + E(k-1) of the frame."""

    def __init__(self, cfg, hc, ffn, hidden, running_sum):
        super().__init__()
        d = cfg["d"]
        self.running_sum = running_sum
        self._rowinit(cfg, 1, ffn)
        self.norm = RMSNorm(d, cfg["eps"])
        self.head = AudioHead(d, hidden, cfg.get("n_codes", 4096))
        self.r_cur = nn.Linear(1024, d, bias=False)
        self.r_prev = nn.Linear(1024, d, bias=False)
        self.g_norm = RMSNorm(d, cfg["eps"])
        self.head_g = nn.Linear(d, hc, bias=False)
        self.head_s = nn.Linear(1024, hc, bias=False)
        self.register_buffer("table", torch.zeros(cfg.get("n_codes", 4096), 1024), persistent=False)

    def e(self, c):
        return self.table[c.clamp_min(0)] * (c >= 0)[..., None].float()

    inputs = CB3Level.inputs

    def logits(self, g):
        return self.head(self.norm(g)).float()

    cond = CB3Level.cond


class CondRow(_Row):
    def __init__(self, cfg, hc):
        super().__init__()
        d = cfg["d"]
        self._rowinit(cfg, cfg["cond_depth"], cfg["ffn"])
        self.in_norm = RMSNorm(hc, cfg["eps"])
        self.in_proj = nn.Linear(hc, d, bias=False)
        self.frame_emb = nn.Embedding(5, d)
        self.out_norm = RMSNorm(d, cfg["eps"])
        self.out_proj = nn.Linear(d, hc, bias=False)

    def inputs(self, f, m_idx):
        x = self.in_proj(self.in_norm(f).to(self.in_proj.weight.dtype))
        return x + self.frame_emb(m_idx % 5).to(x.dtype)

    def out(self, z):
        return self.out_proj(self.out_norm(z))

    def step(self, st, f, m, pos):
        return self._run_step(st, self.inputs(f, torch.full((1,), m, dtype=torch.long, device=f.device)), pos)


# ============================================================================================ flow head
def timestep_embedding(t, dim=256, max_period=10000.0):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = t.float()[..., None] * 1000.0 * freqs
    return torch.cat([a.cos(), a.sin()], -1)


class _Block(nn.Module):
    def __init__(self, w, ffn):
        super().__init__()
        self.norm = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
        self.ada = nn.Linear(w, 3 * w)
        self.fc1 = nn.Linear(w, ffn)
        self.fc2 = nn.Linear(ffn, w)

    def forward(self, h, c):
        shift, scale, gate = self.ada(c).chunk(3, -1)
        y = self.norm(h) * (1 + scale) + shift
        return h + gate * self.fc2(F.silu(self.fc1(y)))


class FlowHead(nn.Module):
    """Per-latent-frame rectified-flow head: x_tau = (1 - tau) eps + tau x1, integrated from tau 0 to 1."""

    def __init__(self, cond_dim, x_dim=64, width=768, n_blocks=4, ffn=2048):
        super().__init__()
        self.in_proj = nn.Linear(x_dim, width)
        self.cond_proj = nn.Linear(cond_dim, width)
        self.t_mlp = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(_Block(width, ffn) for _ in range(n_blocks))
        self.final_norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, x_dim)

    def forward(self, x, tau, cond):
        c = F.silu(self.cond_proj(cond) + self.t_mlp(timestep_embedding(tau).to(cond.dtype)))
        h = self.in_proj(x)
        for b in self.blocks:
            h = b(h, c)
        shift, scale = self.final_ada(c).chunk(2, -1)
        return self.out(self.final_norm(h) * (1 + scale) + shift)

    @torch.no_grad()
    def sample(self, cond, noise, steps, solver="sde", noise_scale=0.8, churn=1.0, renoise=0.6):
        """solver "sde" (default): per step the predicted noise is replaced by fresh noise (share churn) scaled by
        renoise; the fresh noise is seeded from the start noise (reproducible). "euler": deterministic Euler."""
        x = noise.float() * noise_scale
        v = lambda x, t: self.forward(x.to(cond.dtype), torch.full(x.shape[:-1], t, device=x.device), cond).float()
        if solver == "euler":
            dt = 1.0 / steps
            for i in range(steps):
                x = x + dt * v(x, i * dt)
            return x
        assert solver == "sde", solver
        ts = [i / steps for i in range(steps + 1)]
        gen = torch.Generator(device="cpu").manual_seed(int(noise.float().abs().sum().item() * 1e4) % (2 ** 31 - 1))
        for i in range(steps):
            t, t1 = ts[i], ts[i + 1]
            vt = v(x, t)
            x1_hat, eps_hat = x + (1.0 - t) * vt, x - t * vt
            if i < steps - 1 and churn > 0:
                z = torch.randn(x.shape, generator=gen).to(x.device)
                eps_hat = math.sqrt(max(0.0, 1.0 - churn ** 2)) * eps_hat + churn * renoise * z
            x = t1 * x1_hat + (1.0 - t1) * eps_hat
        return x


# ============================================================================================ the adapter
REQUIRED = dict(one_token=True, lag=1, cb2_stage=True, cb3_level=True, cb45_levels=2, cb67_levels=2, head_prev_codes=2,
                head_cb1=True, prompt_cb1=True, prompt_onetok=False, a_sees_b=False, res_levels=0)


class VVAdapter(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        for k, v in REQUIRED.items():
            assert cfg.get(k, v) == v, f"this reference implementation needs {k} = {v!r}, config has {cfg.get(k)!r}"
        assert cfg["cond_depth"] > 0 and cfg["head_cond_dim"] > 0
        self.cfg = cfg
        d, hc = cfg["d"], cfg["head_cond_dim"]
        self.layers = nn.ModuleList(DecoderLayer(d, cfg["n_heads"], cfg["n_kv"], cfg["head_dim"], cfg["ffn"], cfg["eps"])
                                    for _ in range(cfg["n_layers"]))
        self.final_norm = RMSNorm(d, cfg["eps"])
        self.audio_head = AudioHead(d, cfg["audio_head_hidden"], cfg.get("n_codes", 4096))
        self.register_buffer("centroids", torch.zeros(cfg.get("n_cb0", 16384), 8), persistent=False)   # DualCodec CB0 (semantic) vectors
        self.register_buffer("cb1_vecs", torch.zeros(cfg.get("n_codes", 4096), 8), persistent=False)     # DualCodec CB1 codebook (8-d)
        self.cb0_proj = nn.Linear(8, d, bias=False)
        self.cb1_proj = nn.Linear(8, d, bias=False)
        self.text_emb = nn.Embedding(cfg["n_text_rows"], d)
        self.absent = nn.Parameter(torch.zeros(d))
        self.fb_proj = nn.Linear(64, d, bias=False)
        self.side_proj = nn.Linear(cfg["side_dim"], d, bias=False)
        self.cond_in = nn.Linear(d, hc, bias=False)
        self.readout_norm = RMSNorm(hc, cfg["eps"])
        self.phase_emb = nn.Embedding(3, hc)
        self.head = FlowHead(hc, 64, cfg["head_width"], cfg["head_blocks"], cfg["head_ffn"])
        self.head_c1 = nn.Linear(8, hc, bias=False)
        self.cb2 = CB2Stage(cfg, hc)
        self.cb3 = CB3Level(cfg, hc)
        self.head_prev = nn.ModuleList(nn.Linear(1024, hc, bias=False) for _ in range(cfg["head_prev_codes"]))
        self.cond_row = CondRow(cfg, hc)
        self.cb45 = nn.ModuleList(
            [CBLevel(cfg, hc, cfg["cb45_ffn"], cfg["cb45_head_hidden"], False) for _ in range(cfg["cb45_levels"])] +
            [CBLevel(cfg, hc, cfg["cb67_ffn"], cfg["cb67_head_hidden"], True) for _ in range(cfg["cb67_levels"])])
        self.pad_row = cfg["pad_row"]

    # ---------------------------------------------------------------------------------------- embeddings / prefix
    def emb_a(self, c0, cmask, side):
        e = self.cb0_proj(self.centroids[c0.clamp_min(0)])
        e = e + self.side_proj(side.to(e.dtype))
        return torch.where(cmask[..., None], e, self.absent.to(e.dtype))

    def emb_q(self, c1_in, m_idx):
        e = self.cb1_proj(self.cb1_vecs[c1_in.clamp_min(0)])
        e = torch.where((c1_in >= 0)[..., None], e, self.absent.to(e.dtype))
        pad = self.text_emb.weight[self.pad_row].to(e.dtype)
        return torch.where((m_idx == 0)[None, :, None], pad, e)

    def build_prefix(self, B, dev, prompt=None):
        """[CB0 prompt block][CB1 prompt block][PAD] (blocks left-padded per row) -> (emb, pos, valid, base)."""
        es, ps, vs = [], [], []
        if prompt is not None and prompt["codes"].shape[1] > 0:
            codes, plen = prompt["codes"], prompt["code_len"].long()
            Pc = codes.shape[1]
            s = torch.arange(Pc, device=dev)[None]
            pstart = (Pc - plen)[:, None]
            valid = s >= pstart
            src = (s - pstart).clamp_min(0)
            cr = codes.gather(1, src[..., None].expand(B, Pc, codes.shape[2]))
            e0 = self.cb0_proj(self.centroids[cr[..., 0].clamp_min(0)])
            e0 = torch.where(valid[..., None], e0, self.absent.to(e0.dtype))
            v0 = valid
            if not self.cfg.get("prompt_cb0", True):
                e0 = torch.zeros_like(e0)
                v0 = torch.zeros_like(valid)
            lat, llen = prompt["lat"], prompt["lat_len"].long()
            Pl = lat.shape[1]
            if Pl:
                u = torch.arange(Pl, device=dev)
                lp = readout_pos(u) + 1
                ok = (u[None] < llen[:, None]) & (lp[None] < plen[:, None])
                slot = (pstart + lp[None]).clamp(0, Pc - 1)
                fb = self.fb_proj(lat.to(self.fb_proj.weight.dtype)) * ok[..., None].to(self.fb_proj.weight.dtype)
                e0 = e0.scatter_add(1, slot[..., None].expand(B, Pl, e0.shape[2]), fb.to(e0.dtype))
                if not self.cfg.get("prompt_cb0", True):
                    v0 = (torch.zeros(B, Pc, dtype=torch.long, device=dev).scatter_add(1, slot, ok.long()) > 0) & valid
            pos = torch.where(valid, s - pstart + 1, torch.zeros_like(s))
            es.append(e0), ps.append(pos), vs.append(v0)
            c1 = torch.where(valid, cr[..., 1], torch.full_like(cr[..., 1], -1))
            es.append(self.cb1_proj(self.cb1_vecs[c1.clamp_min(0)])), ps.append(pos), vs.append(valid)
            base = plen
        else:
            base = torch.zeros(B, dtype=torch.long, device=dev)
        emb = self.text_emb(torch.full((B, 1), self.pad_row, device=dev, dtype=torch.long))
        es.append(emb)
        ps.append(base[:, None])
        vs.append(torch.ones(B, 1, dtype=torch.bool, device=dev))
        dt = emb.dtype
        return torch.cat([e.to(dt) for e in es], 1), torch.cat(ps, 1), torch.cat(vs, 1), base

    # ---------------------------------------------------------------------------------------- trunk attention
    def _vis(self, qt, qi, kt, ki):
        """0 = prefix (idx = order), 3 = trunk token T_s (idx = s): T_s sees the prefix and T_i, s - window < i <= s."""
        W = self.cfg["window"]
        pre_k = kt == 0
        out = (qt == 0) & pre_k & (ki <= qi)
        return out | ((qt == 3) & (pre_k | ((kt == 3) & (ki <= qi) & (ki > qi - W))))

    def _run(self, st, x, pos, qt, qi, qv):
        B, s, _ = x.shape
        dev = x.device
        L0 = st["kt"].numel()
        kt, ki = torch.cat([st["kt"], qt]), torch.cat([st["ki"], qi])
        kv = torch.cat([st["kv"], qv], 1)
        m = self._vis(qt[:, None], qi[:, None], kt[None], ki[None])[None] & kv[:, None, :]
        ar = torch.arange(s, device=dev)
        eye = torch.zeros(s, L0 + s, dtype=torch.bool, device=dev)
        eye[ar, L0 + ar] = True
        m = (m | eye[None])[:, None]
        cos, sin = rope_cos_sin(pos, self.cfg["head_dim"], self.cfg["rope_theta"])
        for i, layer in enumerate(self.layers):
            x, k, v = layer_step(layer, x, cos, sin, st["k"][i], st["v"][i], m)
            st["k"][i], st["v"][i] = [torch.cat(st["k"][i] + [k], 2)], [torch.cat(st["v"][i] + [v], 2)]
        st["kt"], st["ki"], st["kv"] = kt, ki, kv
        return x

    def _evict(self, st, s, min_n=64):
        dead = (st["kt"] == 3) & (st["ki"] <= s - self.cfg["window"])
        if int(dead.sum()) < min_n:
            return
        keep = torch.nonzero(~dead).flatten()
        for i in range(len(self.layers)):
            st["k"][i] = [torch.cat(st["k"][i], 2).index_select(2, keep)]
            st["v"][i] = [torch.cat(st["v"][i], 2).index_select(2, keep)]
        st["kt"], st["ki"], st["kv"] = st["kt"][keep], st["ki"][keep], st["kv"][:, keep]

    # ---------------------------------------------------------------------------------------- head condition
    def readout(self, h, t, c1):
        h = self.cond_in(h)
        c = self.readout_norm(h) + self.phase_emb(t % 3).to(h.dtype)
        return c + (self.head_c1(self.cb1_vecs[c1.clamp_min(0)]) * (c1 >= 0)[..., None].float()).to(c.dtype)

    def frame_cond(self, h, c1, g, s, g3, s3, prev):
        c = self.readout_norm(self.cond_in(h))
        c = c + (self.head_c1(self.cb1_vecs[c1.clamp_min(0)]) * (c1 >= 0)[..., None].float()).to(c.dtype)
        c = c + self.cb2.cond(g, s).to(c.dtype)
        c = c + self.cb3.cond(g3, s3).to(c.dtype)
        return c + prev.to(c.dtype)

    def cb1_logits(self, h):
        return self.audio_head(self.final_norm(h)).float()


# ============================================================================================ streaming sampler
class Stream:
    """Streaming inference state of one batch of requests. push() one code frame at a time; it returns the latent frame
    completed at that step ([B, 64] normalised) or None. Code picks of every level: self.picks[k] (k = 1..7).

        st = Stream(model, seeds, prompt=..., sampler=...)
        for s in range(J): x = st.push(cb0[:, s], mask[:, s], side[:, s])
    """

    @torch.no_grad()
    def __init__(self, model: VVAdapter, seeds, prompt=None, t_abs0=None, steps=24, solver="sde", noise_scale=0.8,
                 churn=1.0, renoise=0.6, temps=None):
        self.m = m = model
        self.seeds = seeds
        B = seeds.shape[0]
        self.dev = dev = seeds.device
        self.t_abs0 = torch.zeros(B, dtype=torch.long, device=dev) if t_abs0 is None else t_abs0
        self.j0 = (self.t_abs0 * 5) // 3
        self.kw = dict(steps=steps, solver=solver, noise_scale=noise_scale, churn=churn, renoise=renoise)
        self.temps = list(temps or [0.0] * 7)          # CB1 .. CB7 pick temperatures (0 = greedy)
        self.dt = _autocast_dtype() or torch.float32
        pe, pp, pv, base = m.build_prefix(B, dev, prompt)
        st = {"k": [[] for _ in m.layers], "v": [[] for _ in m.layers], "kt": torch.zeros(0, dtype=torch.long, device=dev),
              "ki": torch.zeros(0, dtype=torch.long, device=dev), "kv": torch.zeros(B, 0, dtype=torch.bool, device=dev)}
        Lp = pe.shape[1]
        m._run(st, pe.to(self.dt), pp, torch.zeros(Lp, dtype=torch.long, device=dev), torch.arange(Lp, device=dev), pv)
        st["base"], st["off"] = base, base
        self.st = st
        self.s = 0
        self.prev = torch.full((B,), -1, dtype=torch.long, device=dev)
        self.last_lat = None                            # the latent to feed at the next feed position
        self.s2, self.s3, self.rs = m.cb2.start(), m.cb3.start(), m.cond_row.start()
        self.s45 = [lv.start() for lv in m.cb45]
        z = lambda: torch.zeros(B, 1024, device=dev)
        self.s_prev, self.s3_prev = z(), z()
        self.s45_prev = [z() for _ in m.cb45]
        self.hist = [z() for _ in m.head_prev]
        self.picks = {k: [] for k in range(1, 8)}
        self.n_lat = 0

    def pos_q(self, m_):
        return (self.st["base"] if m_ == 0 else self.st["off"] + m_)[:, None]

    def _pick(self, logits, k, seed_add, m_):
        return pick_code(logits, self.seeds + seed_add, self.j0 + m_, self.temps[k - 1])

    @torch.no_grad()
    def push(self, cb0, mask, side):
        """cb0 [B] CB0 code of frame s, mask [B] bool (False: frame absent), side [B, side_dim] the frozen CB0 model's
        state at that token. Returns the latent completed at this step [B, 64] (normalised) or None."""
        m, s, dev, dt = self.m, self.s, self.dev, self.dt
        L = m.cfg["lag"]
        e = m.emb_a(cb0[:, None], mask[:, None], side[:, None])
        t_feed = self._feed_t(s)
        if t_feed is not None:
            e = e + m.fb_proj(self.last_lat[:, None].to(e.dtype)).to(e.dtype)
        mi = torch.tensor([s], device=dev) - L
        e_q = m.emb_q(self.prev[:, None], mi.clamp_min(0)).to(e.dtype) * (mi >= 0)[None, :, None].to(e.dtype)
        B = cb0.shape[0]
        h = m._run(self.st, (e + e_q).to(dt), self.st["off"][:, None] + 1 + s, torch.full((1,), 3, dtype=torch.long, device=dev),
                   torch.full((1,), s, dtype=torch.long, device=dev), torch.ones(B, 1, dtype=torch.bool, device=dev))
        out = None
        mf = s - L
        if mf >= 0:
            out = self._frame(h, mf)
        if s % 64 == 63:
            m._evict(self.st, s)
        self.s += 1
        return out

    @staticmethod
    def _readout_t(m_, lag):
        """Latent frame read out at CB1-row frame m_ (readout_pos(t) - lag == m_), or None."""
        s = m_ + lag
        t = (3 * s) // 5 - 1
        for c in (t, t + 1):
            if c >= 0 and readout_pos(c) == s:
                return c
        return None

    def _feed_t(self, s):
        """Latent t whose predecessor x_{t-1} is fed at frame s (feed_pos(t) == s), or None."""
        t = self._readout_t(s - 1, 0)
        return None if t is None else t + 1

    def _frame(self, h, mf):
        m, dev = self.m, self.dev
        B = h.shape[0]
        pick = self._pick(m.cb1_logits(h[:, 0]), 1, 0, mf)
        self.picks[1].append(pick)
        prev = self.prev = pick
        pq = self.pos_q(mf)
        g = m.cb2.step(self.s2, m.final_norm(h), prev, self.s_prev, pq)
        c2 = self._pick(m.cb2.logits(g[:, 0]), 2, CB2_SEED, mf)
        self.picks[2].append(c2)
        g3 = m.cb3.step(self.s3, m.cb2.cb2_norm(g), m.cb2.e(2, c2), self.s3_prev, pq)
        c3 = self._pick(m.cb3.logits(g3[:, 0]), 3, CB3_SEED, mf)
        self.picks[3].append(c3)
        g, sv = g[:, 0], m.cb2.vec(prev, c2)
        self.s_prev = sv
        g3, sv3 = g3[:, 0], sv + m.cb2.e(3, c3)
        self.s3_prev = sv3
        ext = None
        gp, nprev, eprev, sc = g3, m.cb3.cb3_norm, m.cb2.e(3, c3), sv3
        for i, lv in enumerate(m.cb45):
            if lv.running_sum:
                eprev = sc
            gk = lv.step(self.s45[i], nprev(gp)[:, None], eprev, self.s45_prev[i], pq)[:, 0]
            ck = self._pick(lv.logits(gk), 4 + i, CB47_SEED[i], mf)
            self.picks[4 + i].append(ck)
            sc = sc + lv.e(ck)
            self.s45_prev[i] = sc
            term = lv.cond(gk, sc)
            ext = term if ext is None else ext + term
            gp, nprev, eprev = gk, lv.norm, lv.e(ck)
        pt = 0
        for lin, v in zip(m.head_prev, self.hist[::-1]):
            pt = pt + lin(v.to(lin.weight.dtype))
        pt = pt + ext.to(pt.dtype)
        fm = m.frame_cond(h[:, 0], prev, g, sv, g3, sv3, pt)
        zr = m.cond_row.step(self.rs, fm[:, None], mf, pq)[:, 0]
        out = None
        t = self._readout_t(mf, m.cfg["lag"])
        if t is not None:
            tt = torch.full((B,), t, device=dev, dtype=torch.long)
            cond = self._readout_full(h[:, 0], tt, prev, g, sv, g3, sv3, self.hist[::-1])
            cond = cond + ext.to(cond.dtype)
            cond = cond + m.cond_row.out(zr).to(cond.dtype)
            x = m.head.sample(cond, frame_noise(self.seeds, self.t_abs0 + t).to(dev), **self.kw)
            self.last_lat = x.float().clone()           # float32, as the sampler's latent buffer
            assert t == self.n_lat, (t, self.n_lat)
            self.n_lat += 1
            out = self.last_lat
        self.hist = self.hist[1:] + [sv3]
        return out

    def _readout_full(self, h, t, c1, g, s, g3, s3, sp):
        m = self.m
        c = m.readout(h, t, c1)
        c = c + m.cb2.cond(g, s).to(c.dtype)
        c = c + m.cb3.cond(g3, s3).to(c.dtype)
        out = 0
        for lin, v in zip(m.head_prev, sp):
            out = out + lin(v.to(lin.weight.dtype))
        return c + out.to(c.dtype)


@torch.no_grad()
def generate(model: VVAdapter, cb0, cb0_mask, side, n_lat, seeds, prompt=None, t_abs0=None, **sampler):
    """Offline convenience: cb0 / cb0_mask [B, J] (J >= n_code_positions(n_lat)), side [B, J, side_dim] -> normalised
    latents [B, n_lat, 64] and the code picks {k: [B, J - lag]} (k = 1..7)."""
    st = Stream(model, seeds, prompt=prompt, t_abs0=t_abs0, **sampler)
    J = n_code_positions(n_lat)
    assert cb0.shape[1] >= J, (cb0.shape, J)
    lat = []
    for s in range(J):
        x = st.push(cb0[:, s], cb0_mask[:, s], side[:, s])
        if x is not None:
            lat.append(x)
    return torch.stack(lat, 1), {k: torch.stack(v, 1) for k, v in st.picks.items()}
