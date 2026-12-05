# Build on each Mac with its own toolchain (the bridge links that OS's CoreAI.framework).
# The Core AI bridge comes from ANEMLL forge (MIT): https://github.com/Anemll/anemll-forge
#   make FORGE_DIR=path/to/anemll-forge      or      make BRIDGE_SWIFT=path/to/CoreAIBridge.swift
FORGE_DIR ?= ../../../anemll-forge
BRIDGE_SWIFT ?= $(FORGE_DIR)/coreai/swift_bridge/CoreAIBridge.swift
OUT ?= build
# MLX wheel (lib/libjaccl.dylib + headers), in the same venv path on both Macs
JACCL_DIR ?= $(HOME)/mlx_jaccl/.venv/lib/python3.13/site-packages/mlx

all: $(OUT)/tp2_mlp

$(OUT)/libcoreai_bridge.dylib: $(BRIDGE_SWIFT)
	mkdir -p $(OUT)
	xcrun swiftc -O -swift-version 5 -emit-library -module-name CoreAIBridge \
		-Xlinker -install_name -Xlinker @rpath/libcoreai_bridge.dylib $< -o $@

$(OUT)/jaccl_backend.o: jaccl_backend.cpp
	mkdir -p $(OUT)
	xcrun clang++ -std=c++20 -O2 -Wall -I$(JACCL_DIR)/include/mlx/distributed/jaccl/lib -c $< -o $@

$(OUT)/tp2_mlp: tp2_mlp.c coreml_backend.m metal_backend.mm $(OUT)/jaccl_backend.o $(OUT)/libcoreai_bridge.dylib
	xcrun clang++ -x c -O2 -Wall -c tp2_mlp.c -o $(OUT)/tp2_mlp.o
	xcrun clang -O2 -Wall -fobjc-arc -c coreml_backend.m -o $(OUT)/coreml_backend.o
	xcrun clang++ -std=c++17 -O2 -Wall -fobjc-arc -c metal_backend.mm -o $(OUT)/metal_backend.o
	xcrun clang++ -O2 -o $@ $(OUT)/tp2_mlp.o $(OUT)/coreml_backend.o $(OUT)/metal_backend.o $(OUT)/jaccl_backend.o -L$(OUT) -lcoreai_bridge \
		-Wl,-rpath,@executable_path -L$(JACCL_DIR)/lib -ljaccl -Wl,-rpath,$(JACCL_DIR)/lib -lrdma -framework CoreML -framework Metal -framework MetalPerformanceShaders -framework Foundation

clean:
	rm -rf $(OUT)

.PHONY: all clean
