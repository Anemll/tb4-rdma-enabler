"""VQ CDxK + pcs (forge formats: VQ=4x64 Bonsai, 2x64 release 0.2 vq3pA MLP) Core AI packages for the TP=2 MLP test: the Llama-3-8B MLP (H 4096, F 14336)
with every matrix stored as 64 four-component centroids (one 6-bit index per 4 output channels, ~1.5 bits / weight)
and a per-output-channel scale applied after the conv, built with forge's exact-LUT palettizer (KNOWN_LUTS: no
k-means). The full MLP and both shards share each matrix's codebook; the shards take index slices (gate / up: output
rows, down: input columns, same scales), so y_full == y_tp0 + y_tp1. Random codebooks / indices (timing test).
    [VQ=2x64] [HID=5120 FFN=17408] MODEL=/Volumes/SSD4TB/Qwen3.8-27B BUILDPY build_mlp_vq.py OUT_DIR [T,T,...]    (BUILDPY: Core AI SDK venv; FORGE_DIR: anemll-forge checkout)"""
import os, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as Fn

# ANEMLL forge (https://github.com/Anemll/anemll-forge): env FORGE_DIR, default a sibling checkout of this repo
V02 = os.environ.get("FORGE_DIR", str(Path(__file__).resolve().parents[3] / "anemll-forge"))
sys.path[:0] = [V02 + "/coreai", V02 + "/scripts"]
import qwen38_coreai_build as B  # noqa: E402

H, F = int(os.environ.get("HID", 4096)), int(os.environ.get("FFN", 14336))   # env HID / FFN: 5120 / 17408 for Qwen3.8-27B
CD, K = (int(v) for v in os.environ.get("VQ", "4x64").split("x"))   # vector length x centroids: 4x64 (Bonsai), 2x64 (vq3pA)
out = Path(sys.argv[1]); TS = [int(t) for t in (sys.argv[2] if len(sys.argv) > 2 else "1,8,64").split(",")]
rng = np.random.default_rng(0)


def vq(cout, cin):
    """One matrix: codebook (K, CD), indices (cout / CD, cin), per-output-channel scale (cout,)."""
    lut = rng.standard_normal((K, CD)).astype(np.float16)
    idx = rng.integers(0, K, (cout // CD, cin), dtype=np.uint8)
    scale = (rng.uniform(0.8, 1.2, cout) / cin ** 0.5).astype(np.float16)
    return lut, idx, scale


G, U, D = vq(F, H), vq(F, H), vq(H, F)
h = F // 2


class VQConv(nn.Module):
    """1x1 conv whose weight is lut[idx] (registered for exact palettization), then * per-channel scale (forge QConv)."""

    def __init__(self, lut, idx, scale):
        super().__init__()
        w = lut[idx].transpose(0, 2, 1).reshape(idx.shape[0] * CD, idx.shape[1]).astype(np.float16)
        B.KNOWN_LUTS[B.wkey(w)] = (lut, np.ascontiguousarray(idx))
        self.conv = nn.Conv2d(w.shape[1], w.shape[0], 1, bias=False)
        self.conv.weight = nn.Parameter(torch.from_numpy(w).view(w.shape[0], w.shape[1], 1, 1), requires_grad=False)
        self.register_buffer("scale", torch.from_numpy(scale).view(1, -1, 1, 1))

    def forward(self, x):
        return self.conv(x) * self.scale


class MLP(nn.Module):
    def __init__(self, g, u, d, T):
        super().__init__(); self.g, self.u, self.d, self.T = VQConv(*g), VQConv(*u), VQConv(*d), T

    def example(self):
        return (torch.zeros(1, H, 1, self.T, dtype=torch.float16),)

    def forward(self, x):
        return self.d(Fn.silu(self.g(x)) * self.u(x))


def rows(m, a, b):    # gate / up shard: output channels a..b (index rows a/CD..b/CD), same codebook
    return m[0], m[1][a // CD:b // CD], m[2][a:b]


def cols(m, a, b):    # down shard: input columns a..b, same codebook and output scales
    return m[0], m[1][:, a:b], m[2]


def name(T):
    return f"d{T}" if T <= 8 else f"p{T}"


def save(label, g, u, d):
    t0 = time.time()
    mb = B.save_program([(name(T), MLP(g, u, d, T).eval().half(), ["x"], ["y"]) for T in TS], out / f"mlp_{label}.aimodel")
    print(f"built {out / f'mlp_{label}.aimodel'} ({', '.join(name(T) for T in TS)}): {mb:.0f} MB in {time.time() - t0:.0f}s",
          flush=True)


out.mkdir(parents=True, exist_ok=True)
save("tp0", rows(G, 0, h), rows(U, 0, h), cols(D, 0, h))
save("tp1", rows(G, h, F), rows(U, h, F), cols(D, h, F))
save("full", G, U, D)
