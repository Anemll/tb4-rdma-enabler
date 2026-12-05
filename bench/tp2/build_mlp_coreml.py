"""CoreML counterpart of build_mlp.py: the Llama-3-8B MLP (H 4096, F 14336; env HID / FFN for others) and its TP=2 shards from one set of
random weights (same generator and order as build_mlp.py), one compiled model per row count T (layout [1, H, 1, T]):
    OUT/mlp_{tp0,tp1,full}_T{T}.mlmodelc   (y_full == y_tp0 + y_tp1)
    [LABELS=tp0,tp1,full] PY build_mlp_coreml.py OUT_DIR [T,T,...]   (PY: a venv with torch + coremltools)
Uneven splits (e.g. the TP=3 star of tp2_mlp -S): SHARDS=label:f0:f1,... builds rows [f0, f1) of F per label instead,
    SHARDS=q2:7168:10752,q3:10752:14336 PY build_mlp_coreml.py OUT_DIR 1,8,64   (with tp0 = [0, 7168): y_full = sum)"""
import os, shutil, sys, time
import numpy as np
import torch
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

H, F = int(os.environ.get("HID", 4096)), int(os.environ.get("FFN", 14336))   # env HID / FFN: 5120 / 17408 for Qwen3.8-27B
out = sys.argv[1]; TS = [int(t) for t in (sys.argv[2] if len(sys.argv) > 2 else "1,8,64").split(",")]
TARGET = ct.target.macOS15
torch.manual_seed(0)
Wg = (torch.randn(F, H) / H ** 0.5).half().numpy(); Wu = (torch.randn(F, H) / H ** 0.5).half().numpy()
Wd = (torch.randn(H, F) / F ** 0.5).half().numpy()


def build(label, g, u, d, T):
    g4, u4, d4 = g[:, :, None, None], u[:, :, None, None], d[:, :, None, None]

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, H, 1, T), dtype=types.fp16)], opset_version=TARGET)
    def mlp(x):
        a = mb.conv(x=x, weight=g4); b = mb.conv(x=x, weight=u4)
        return mb.conv(x=mb.mul(x=mb.silu(x=a), y=b), weight=d4, name="y")

    t0 = time.time()
    m = ct.convert(mlp, convert_to="mlprogram", minimum_deployment_target=TARGET,
                   compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
    pkg = os.path.join(out, f"mlp_{label}_T{T}.mlpackage"); mlc = pkg.replace(".mlpackage", ".mlmodelc")
    for p in (pkg, mlc):
        shutil.rmtree(p, ignore_errors=True)
    m.save(pkg)
    shutil.copytree(ct.models.utils.compile_model(pkg), mlc)
    shutil.rmtree(pkg)
    print(f"built {mlc} in {time.time() - t0:.0f}s", flush=True)


os.makedirs(out, exist_ok=True)
h = F // 2
LABELS = os.environ.get("LABELS", "tp0,tp1,full").split(",")
if os.environ.get("SHARDS"):
    shards = [(lab, int(a), int(b)) for lab, a, b in (s.split(":") for s in os.environ["SHARDS"].split(","))]
    for lab, a, b in shards:
        if not 0 <= a < b <= F: sys.exit(f"shard {lab}: rows [{a}, {b}) outside [0, {F})")
    for T in TS:
        for lab, a, b in shards:
            build(lab, Wg[a:b], Wu[a:b], Wd[:, a:b], T)
    sys.exit(0)
for T in TS:
    if "tp0" in LABELS: build("tp0", Wg[:h], Wu[:h], Wd[:, :h], T)
    if "tp1" in LABELS: build("tp1", Wg[h:], Wu[h:], Wd[:, h:], T)
    if "full" in LABELS: build("full", Wg, Wu, Wd, T)
