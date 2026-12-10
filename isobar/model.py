"""Isobar: a tiny encoder-only weather transformer (MLX).

2x2 patches of the 64x32 grid -> 512 tokens -> pre-norm blocks (QK-norm attention +
attention bias, SwiGLU MLP) -> per-patch head predicting the 6-hour change of every channel.

Attention bias options:
  none    no bias; position comes only from a learned absolute embedding
  static  one learned bias per layer and head (Pangu-style, not state-dependent)
  gab     Geometric Attention Bias: each layer compresses the current state into weights that
          mix a shared template bank, so the bias can follow the flow
  gab_local  like gab, but every query token picks its own template mix from its features,
          so different regions can follow different flows at the same time

Templates are indexed by (query latitude, key latitude, longitude offset), so every bias is
invariant to shifting the globe east-west and wraps around the date line.
"""

import json
from dataclasses import asdict, dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from isobar.data import CHANNELS, LAT, LON, STEP

N_EXTRA = 3  # land-sea mask, orography, cos solar zenith angle at the target time


@dataclass
class Config:
    dim: int = 96
    layers: int = 8
    heads: int = 4
    mlp_mult: float = 2.0
    bias: str = "gab"
    gab_pool: int = 4  # channels per region after average pooling
    gab_hidden: int = 32
    gab_templates: int = 16
    patch: int = 2

    @property
    def grid(self) -> tuple[int, int]:
        return 32 // self.patch, 64 // self.patch

    @property
    def tokens(self) -> int:
        return self.grid[0] * self.grid[1]


def relative_index(nlat: int, nlon: int) -> np.ndarray:
    """(T, T) index into a flattened (nlat, nlat, nlon) template of each query/key token pair."""
    i = np.repeat(np.arange(nlat), nlon)
    a = np.tile(np.arange(nlon), nlat)
    dlon = (a[None, :] - a[:, None]) % nlon
    return ((i[:, None] * nlat + i[None, :]) * nlon + dlon).astype(np.int32)


class GAB(nn.Module):
    """State-conditioned mixing weights over the shared template bank.

    Tokens are averaged into 2x2-token regions and pooled to a few channels before compression,
    which keeps the layer small on 512 tokens.
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        nlat, nlon = cfg.grid
        self.compress = nn.Linear((nlat // 2) * (nlon // 2) * cfg.gab_pool, cfg.gab_hidden)
        self.norm1 = nn.LayerNorm(cfg.gab_hidden)
        self.mix = nn.Linear(cfg.gab_hidden, cfg.heads * cfg.gab_templates)
        self.norm2 = nn.LayerNorm(cfg.gab_templates)

    def __call__(self, x, templates):
        B, T, D = x.shape
        c = self.cfg
        nlat, nlon = c.grid
        z = x.reshape(B, nlat // 2, 2, nlon // 2, 2, c.gab_pool, D // c.gab_pool).mean((2, 4, 6))
        z = self.norm1(nn.gelu(self.compress(z.reshape(B, -1))))
        z = self.norm2(nn.gelu(self.mix(z)).reshape(B, c.heads, c.gab_templates))
        return (z @ templates).reshape(B, c.heads, T, T)


class LocalGAB(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.mix = nn.Linear(cfg.dim, cfg.heads * cfg.gab_templates)
        self.norm = nn.LayerNorm(cfg.gab_templates)

    def __call__(self, x, templates):
        B, T, D = x.shape
        H, K = self.cfg.heads, self.cfg.gab_templates
        z = self.norm(nn.gelu(self.mix(x)).reshape(B, T, H, K))
        z = z.transpose(1, 0, 2, 3).reshape(T, B * H, K)
        rows = templates.reshape(K, T, T).transpose(1, 0, 2)  # (query, template, key)
        return (z @ rows).reshape(T, B, H, T).transpose(1, 2, 0, 3)


class StaticBias(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.w = mx.random.normal((cfg.heads, cfg.gab_templates))

    def __call__(self, x, templates):
        T = self.cfg.tokens
        return (self.w @ templates).reshape(1, self.cfg.heads, T, T)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d, h = cfg.dim, cfg.heads
        self.h = h
        self.n1 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qn = nn.RMSNorm(d // h)
        self.kn = nn.RMSNorm(d // h)
        self.proj = nn.Linear(d, d, bias=False)
        biases = {"gab": GAB, "gab_local": LocalGAB, "static": StaticBias}
        self.bias = biases[cfg.bias](cfg) if cfg.bias in biases else None
        self.n2 = nn.RMSNorm(d)
        hid = int(cfg.mlp_mult * d)
        self.up = nn.Linear(d, 2 * hid, bias=False)
        self.down = nn.Linear(hid, d, bias=False)
        self.proj.weight = mx.zeros_like(self.proj.weight)
        self.down.weight = mx.zeros_like(self.down.weight)

    def __call__(self, x, templates):
        B, T, D = x.shape
        y = self.n1(x)
        qkv = self.qkv(y).reshape(B, T, 3, self.h, D // self.h).transpose(2, 0, 3, 1, 4)
        q, k, v = self.qn(qkv[0]), self.kn(qkv[1]), qkv[2]
        bias = self.bias(y, templates).astype(x.dtype) if self.bias is not None else None
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=(D // self.h) ** -0.5, mask=bias)
        x = x + self.proj(a.transpose(0, 2, 1, 3).reshape(B, T, D))
        g, u = mx.split(self.up(self.n2(x)), 2, axis=-1)
        return x + self.down(nn.silu(g) * u)


class Isobar(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d, p, C = cfg.dim, cfg.patch, len(CHANNELS)
        nlat, nlon = cfg.grid
        self.embed = nn.Linear(p * p * (2 * C + N_EXTRA), d)
        self.pos = mx.random.normal((cfg.tokens, d)) * 0.02
        if cfg.bias != "none":
            self.templates = mx.random.normal((cfg.gab_templates, nlat * nlat * nlon)) * 0.02
            self._idx = mx.array(relative_index(nlat, nlon).reshape(-1))
        self.blocks = [Block(cfg) for _ in range(cfg.layers)]
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, p * p * C)
        self.head.weight = mx.zeros_like(self.head.weight)
        self.head.bias = mx.zeros_like(self.head.bias)

    def __call__(self, x):
        """x: (B, 32, 64, 2C + N_EXTRA) normalized inputs -> (B, 32, 64, C) 6-hour change in diff-std units"""
        B, p = x.shape[0], self.cfg.patch
        nlat, nlon = self.cfg.grid
        x = x.reshape(B, nlat, p, nlon, p, -1).transpose(0, 1, 3, 2, 4, 5).reshape(B, self.cfg.tokens, -1)
        h = (self.embed(x) + self.pos).astype(self.blocks[0].qkv.weight.dtype)
        templates = self.templates[:, self._idx] if self.cfg.bias != "none" else None
        for b in self.blocks:
            h = b(h, templates)
        y = self.head(self.norm(h.astype(self.head.weight.dtype)))
        y = y.reshape(B, nlat, nlon, p, p, -1).transpose(0, 1, 3, 2, 4, 5)
        return y.reshape(B, 32, 64, -1)


def cos_zenith(t: np.ndarray) -> np.ndarray:
    """Cosine of the solar zenith angle on the grid at times t: (..., 32, 64)."""
    t = np.asarray(t, "datetime64[m]")
    doy = (t.astype("datetime64[D]") - t.astype("datetime64[Y]")).astype(np.float64)
    hour = (t - t.astype("datetime64[D]")).astype(np.float64) / 60
    decl = np.deg2rad(-23.44) * np.cos(2 * np.pi * (doy + 10) / 365.25)
    lat = np.deg2rad(LAT)[:, None]
    ha = np.deg2rad((hour[..., None, None] + LON[None, :] / 15 - 12) * 15)
    d = decl[..., None, None]
    return (np.sin(lat) * np.sin(d) + np.cos(lat) * np.cos(d) * np.cos(ha)).astype(np.float32)


class Stepper:
    """Turns physical states into model inputs and model outputs back into the next state."""

    def __init__(self, stats: dict, constants: np.ndarray):
        self.mean = mx.array(np.array(stats["mean"], np.float32))
        self.std = mx.array(np.array(stats["std"], np.float32))
        self.dstd = mx.array(np.array(stats["diff_std"], np.float32))
        c = constants.astype(np.float32)
        c = (c - c.mean((0, 1))) / c.std((0, 1))
        self.const = mx.array(c)

    @staticmethod
    def forcing(t: np.ndarray) -> np.ndarray:
        """Forcing for a step from time t: (..., 32, 64, 1)."""
        return cos_zenith(np.asarray(t) + STEP)[..., None]

    def __call__(self, model, prev, cur, forcing):
        """prev, cur: (B, 32, 64, C) physical states at t-6h and t -> state at t+6h"""
        B = cur.shape[0]
        x = mx.concatenate(
            [
                (cur - self.mean) / self.std,
                (cur - prev) / self.dstd,
                mx.broadcast_to(self.const, (B, 32, 64, 2)),
                forcing,
            ],
            -1,
        )
        return cur + model(x) * self.dstd


def count_params(m: nn.Module) -> int:
    return sum(v.size for _, v in tree_flatten(m.parameters()))


def save(m: Isobar, path: str):
    m.save_weights(path + ".safetensors")
    with open(path + ".json", "w") as f:
        json.dump(asdict(m.cfg), f)


def load(path: str) -> Isobar:
    with open(path + ".json") as f:
        m = Isobar(Config(**json.load(f)))
    m.load_weights(path + ".safetensors")
    m.eval()
    return m
