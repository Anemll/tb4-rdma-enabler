#!/usr/bin/env python3
"""Generate small Core ML models for ANE dispatch-overhead benchmarking.

  tiny          y = x + 1 on [1,64,1,1]                    -> pure per-call overhead
  tp2_oproj_8b  Llama-3-8B o_proj, TP=2 shard: 2048 -> 4096  (16 MB fp16 weights)
  tp2_mlp_8b    Llama-3-8B MLP,    TP=2 shard: 4096 -> 7168 (gate,up) -> 4096 (176 MB)

Writes <out>/<name>.mlpackage and <out>/<name>.mlmodelc.
Usage: python gen_models.py [out_dir]   (needs coremltools + numpy)
"""
import os
import shutil
import sys

import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "models")
TARGET = ct.target.macOS15
rng = np.random.default_rng(0)


def w(cout, cin):
    return (rng.standard_normal((cout, cin, 1, 1)) * (1.0 / np.sqrt(cin))).astype(np.float16)


def spec(c):
    return [mb.TensorSpec(shape=(1, c, 1, 1), dtype=types.fp16)]


def save(prog, name):
    m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=TARGET,
                   compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
    pkg = os.path.join(OUT, name + ".mlpackage")
    mlc = os.path.join(OUT, name + ".mlmodelc")
    for p in (pkg, mlc):
        shutil.rmtree(p, ignore_errors=True)
    m.save(pkg)
    shutil.copytree(ct.models.utils.compile_model(pkg), mlc)
    print("wrote", mlc)


def main():
    os.makedirs(OUT, exist_ok=True)

    @mb.program(input_specs=spec(64), opset_version=TARGET)
    def tiny(x):
        return mb.add(x=x, y=np.float16(1.0), name="y")
    save(tiny, "tiny")

    H, HEADS_HALF, F_HALF = 4096, 2048, 7168
    Wo = w(H, HEADS_HALF)

    @mb.program(input_specs=spec(HEADS_HALF), opset_version=TARGET)
    def oproj(x):
        return mb.conv(x=x, weight=Wo, name="y")
    save(oproj, "tp2_oproj_8b")

    Wg, Wu, Wd = w(F_HALF, H), w(F_HALF, H), w(H, F_HALF)

    @mb.program(input_specs=spec(H), opset_version=TARGET)
    def mlp(x):
        g = mb.conv(x=x, weight=Wg)
        u = mb.conv(x=x, weight=Wu)
        h = mb.mul(x=mb.silu(x=g), y=u)
        return mb.conv(x=h, weight=Wd, name="y")
    save(mlp, "tp2_mlp_8b")


if __name__ == "__main__":
    main()
