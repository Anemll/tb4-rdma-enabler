# PY: a Python with coremltools + numpy (e.g. make models PY=../../anemll-bench/env-anemll-bench/bin/python)
PY ?= python3

ane_dispatch_bench: ane_dispatch_bench.m
	xcrun clang -O2 -mmacosx-version-min=15.0 -fobjc-arc -fblocks -framework Foundation -framework CoreML -framework IOSurface -ldl -o $@ $<

models:
	$(PY) -I gen_models.py models

.PHONY: models clean
clean:
	rm -rf ane_dispatch_bench models
