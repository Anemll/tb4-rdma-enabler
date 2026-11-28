"""Models to decompose the ANE's fixed per-call cost (run with ../ane_launch_bench --soak), all fp16, input [1, 4096, 1, 1]:
  A  conv_cout{C}:  one 1x1 conv 4096 -> C            (weights 8 KB x C: time vs bytes -> bandwidth + intercept)
  B  chain{N}:      N chained 1x1 convs 4096 -> 4096   (32 MB each: per-layer cost beyond its weight transfer)
  C  adds{N}:       N chained elementwise adds          (no weights: per-op cost)
    PY build_fixedcost_models.py OUT_DIR       (PY: a venv with coremltools, e.g. anemll-bench's)"""
import os, shutil, sys
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

OUT = sys.argv[1]
H = 4096
TARGET = ct.target.macOS15
rng = np.random.default_rng(0)


def w(cout, cin):
    return (rng.standard_normal((cout, cin, 1, 1)) / np.sqrt(cin)).astype(np.float16)


def save(prog, name):
    m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=TARGET,
                   compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
    pkg, mlc = os.path.join(OUT, name + ".mlpackage"), os.path.join(OUT, name + ".mlmodelc")
    for p in (pkg, mlc):
        shutil.rmtree(p, ignore_errors=True)
    m.save(pkg)
    shutil.copytree(ct.models.utils.compile_model(pkg), mlc)
    shutil.rmtree(pkg)
    print("built", mlc, flush=True)


spec = [mb.TensorSpec(shape=(1, H, 1, 1), dtype=types.fp16)]
os.makedirs(OUT, exist_ok=True)
for C in (512, 1024, 2048, 4096, 8192, 14336):
    W = w(C, H)

    @mb.program(input_specs=spec, opset_version=TARGET)
    def conv(x):
        return mb.conv(x=x, weight=W, name="y")
    save(conv, f"conv_cout{C}")
for N in (1, 2, 4, 8):
    Ws = [w(H, H) for _ in range(N)]

    @mb.program(input_specs=spec, opset_version=TARGET)
    def chain(x):
        for i, Wi in enumerate(Ws):
            x = mb.conv(x=x, weight=Wi, name="y" if i == N - 1 else f"c{i}")
        return x
    save(chain, f"chain{N}")
for N in (1, 4, 16, 64):
    @mb.program(input_specs=spec, opset_version=TARGET)
    def adds(x):
        for i in range(N):
            x = mb.add(x=x, y=np.float16(0.001 * (i + 1)), name="y" if i == N - 1 else f"a{i}")
        return x
    save(adds, f"adds{N}")
