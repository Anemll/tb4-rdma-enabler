"""Build fp16 Core AI packages for a TP=2 test of the Llama-3-8B MLP (H 4096, F 14336): the full MLP and its two
tensor-parallel shards (F split in half: gate/up rows, down columns), from one set of random weights, so
y_full(x) == y_tp0(x) + y_tp1(x). One entry per row count T (layout [1, H, 1, T], forge style): d1, d8, p64 ...
    BUILDPY build_mlp.py OUT_DIR [T,T,...]        (BUILDPY: the Core AI build venv with torch + coreai_torch)"""
import os, sys, shutil, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as Fn
import coreai_torch
from coreai_opt.casting import cast_to_16_bit_precision

H, F = int(os.environ.get("HID", 4096)), int(os.environ.get("FFN", 14336))   # env HID / FFN: 5120 / 17408 for Qwen3.8-27B
out = Path(sys.argv[1]); TS = [int(t) for t in (sys.argv[2] if len(sys.argv) > 2 else "1,8,64").split(",")]
torch.manual_seed(0)
Wg = (torch.randn(F, H) / H ** 0.5).half(); Wu = (torch.randn(F, H) / H ** 0.5).half()
Wd = (torch.randn(H, F) / F ** 0.5).half()


def conv(w):
    c = nn.Conv2d(w.shape[1], w.shape[0], 1, bias=False).half()
    c.weight.data = w[:, :, None, None].contiguous(); return c


class MLP(nn.Module):
    def __init__(self, g, u, d, T):
        super().__init__(); self.g, self.u, self.d, self.T = conv(g), conv(u), conv(d), T
    def example(self):
        return (torch.zeros(1, H, 1, self.T, dtype=torch.float16),)
    def forward(self, x):
        return self.d(Fn.silu(self.g(x)) * self.u(x))


def name(T):
    return f"d{T}" if T <= 8 else f"p{T}"


def save(label, g, u, d):
    t0 = time.time(); path = out / f"mlp_{label}.aimodel"
    conv_ = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    for T in TS:
        m = MLP(g, u, d, T).eval()
        ep = torch.export.export(m, m.example(), strict=False).run_decompositions(coreai_torch.get_decomp_table())
        cast_to_16_bit_precision(ep)
        conv_.add_exported_program(ep, input_names=["x"], output_names=["y"], entrypoint_name=name(T))
    prog = conv_.to_coreai(); prog.optimize()
    shutil.rmtree(path, ignore_errors=True); prog.save_asset(path)
    mb = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6
    print(f"built {path} ({', '.join(name(T) for T in TS)}): {mb:.0f} MB in {time.time() - t0:.0f}s", flush=True)


out.mkdir(parents=True, exist_ok=True)
h = F // 2
save("tp0", Wg[:h], Wu[:h], Wd[:, :h])
save("tp1", Wg[h:], Wu[h:], Wd[:, h:])
save("full", Wg, Wu, Wd)
