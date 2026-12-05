# TP=2 MLP on two M6 Neural Engines over Thunderbolt RDMA: results and handoff

Tests from 25 Nov 2026, run by the tb4-rdma-enabler session. They answer one question: what does splitting one MLP
layer across the ANEs of two Macs, joined by RDMA over TB4, gain compared with running it on one Mac?

The code and builders are in this folder. Every number below is a median over 2,000-5,000 calls unless noted. "Speedup"
means the full MLP on one Mac divided by one TP2 step: each Mac runs its half, then the two halves are summed over RDMA.

## Summary

| MLP (one layer) | Weights | Speedup at T=1 (decode) | T=8 | T=64 |
|---|---|---|---|---|
| Llama-3-8B size (4096 / 14336), fp16 | 352 MB | **1.80x** | 1.79x | 1.64x |
| Llama-3-8B size, VQ 4x64 + pcs | 33 MB | **1.41x** | 1.32x | 1.32x |
| Qwen3.8-27B size (5120 / 17408), fp16 | 535 MB | **1.87x** | 1.85x | **2.27x** |
| Qwen3.8-27B size, VQ 4x64 + pcs | 50 MB | **1.48x** | 1.40x | 1.74x |
| Qwen3.8-27B size, **VQ3 (2x64 + pcs, release 0.2 format)** | 100 MB | **1.56-1.58x** | 1.50x | 1.78-1.79x |
| Same VQ3, all-reduce via Apple JACCL | 100 MB | 1.56x | 1.47x | 1.61x |

Core AI ran on both ANEs (bonded mode 2) on both Macs, with my ibverbs all-reduce unless noted. In every run the
summed halves matched the unsplit MLP within fp16 rounding: relative RMS 3.6e-4 for fp16, 4.7e-4 for VQ.

Main findings:

1. **The network is not the bottleneck at decode.** The all-reduce of one token's hidden state (8-10 KB fp16) takes
   12-26 us, which is 1-5% of a TP2 step.
2. **TP2 is limited by the ANE's per-call launch cost** (measured in "What the fixed cost is"):
   - about 62 us per call for a program on one ANE;
   - more if the program is bonded across both ANEs, as Core AI programs are: about 53 us for a program with no
     weights, but only 6-28 us for a weighted layer and about 20 us for a half-MLP call;
   - about 17 us once per call for the first layer that carries weights;
   - 15-20 us for Core AI's own runtime.

   That makes about 100-130 us per Core AI call on a weighted program. Layers inside the same call add only their weight transfer, and QoS
   has no effect. With fp16 the launch cost is small against weight streaming, so TP2 nears 2x. With VQ the
   streaming shrinks 4-10x, the launch cost dominates, and TP2 falls to about 1.4-1.6x per MLP call.

   An earlier version of this doc said the fixed cost was 170-195 us, estimated as 2 x half - full. That overstated
   it, because the full MLP also streams its weights a few percent faster than a half does.
3. **TP2 beats 2x at T=64 for the Qwen fp16 MLP (2.27x).** The full MLP at 64 rows takes 2.5x as long as one half,
   not 2x. My guess is that the full 64-row working set overflows the ANE's on-chip memory while a half fits. This is
   not verified in the HWX.
4. **JACCL works over TB4 with RDMAEnabler,** but its all-reduce bandwidth peaks at about 2.6 GB/s each way, against
   4.3 GB/s for a hand-written ibverbs exchange. It is ahead only for tiny messages, and only because my pack and sum
   are scalar (see below).

## Rig

| | m6 (node 0) | m6b (node 1) |
|---|---|---|
| SoC / RAM | Apple M6 (T8152), 32 GB | Apple M6, 24 GB |
| macOS | 27.3, 26C5047e | 27.3, 26C5047e. Updated from 27.2.1 26B131 on 25 Nov; see "m6b ANE hang" |
| Link | en3 "Thunderbolt 4" = `rdma_en3`, 10.1.12.6/24 | en2 "Thunderbolt 1" = `rdma_en2`, 10.1.12.62/16 |
| RDMA | RDMAEnabler, plus KDK IORDMAFamily `664E11CA` and AppleThunderboltRDMA `92813955` in the AuxKC; `rdma_ctl` enabled; ports patched to "Supported Link Speed" 14 | same |
| Security | SIP custom: kext signing, filesystem and kernel integrity off; Permissive | same idea |

- **Cable:** one TB4 cable, direct, with the Thunderbolt Bridge removed. `ibv_devinfo` shows the ports
  `PORT_ACTIVE 4X`; the 10 Gbps it reports is per lane, 40 Gbps in total.
- **Raw link** (`ibv_uc_pingpong`, m6 to m6b): 5.41 us per iteration at 128 B and 37.4 Gbit/s at 4 MB (rx-depth 1).
  Against the M4 Pro (TB5) on 12 Nov it was 5.78 us and 37.4 Gbit/s.
- **Copying files to m6b:** go over the TB link with `rsync -e "ssh -o HostKeyAlias=m6b.local" ... 10.1.12.62:`.
  1.26 GB takes about 9 s.

## Method

- **Split.** gate and up are split by output channels and down by input channels (Megatron style). Each Mac computes
  y_k = down_k(silu(gate_k x) * up_k x) for its half of F. Then y = y_0 + y_1, which is an all-reduce of a T x H fp16
  tensor. Layout is [1, H, 1, T], forge style. Entries d1, d8 and p64 give T = 1, 8 and 64.
- **Phases.** Each T runs these in lockstep on both nodes:
  - `shard`: the half MLP alone, on both nodes at once.
  - `allreduce`: pack the ANE output into a contiguous buffer, exchange over RDMA, sum in fp16, unpack.
  - `TP2 step`: shard plus allreduce. The node that finishes its shard first waits inside the exchange.
  - `single`: node 0 runs the unsplit MLP alone, with the same input.
- **Correctness.** Node 0 compares y_tp0 + y_tp1 from the last TP2 step with y_full.
- **Inputs and weights.** Inputs are deterministic and identical on both nodes. Weights are random (seed 0), and the
  full model and both halves are cut from the same tensors. For VQ, the full model and both halves share each
  matrix's codebook, and the halves take slices of the index matrix.
- **What this does not cover.** It measures one MLP layer per ANE call. It does not cover attention, a whole layer
  (two all-reduces), multi-layer chunks, real trained weights, or Hadamard rotations.

## Results

### All-reduce alone (no ANE): `tp2_mlp -a`

Both nodes send their T x H fp16 partial at the same time. In the ibverbs column, "exchange" is the bare RDMA send
and receive, and "all-reduce" adds the scalar pack and fp16 sum. For JACCL, `all_sum` is on packed buffers and
"all-reduce" adds pack and unpack.

| T (H=5120) | Bytes | ibv exchange | ibv all-reduce | JACCL all_sum | JACCL all-reduce |
|---|---|---|---|---|---|
| 1 | 10 KB | 5.7 us | 19.4 us | 9.5 us | **13.0 us** |
| 2 | 20 KB | 7.4 | 28.6 | 10.5 | **17.6** |
| 4 | 40 KB | 11.9 | 33.5 | 18.2 | **26.7** |
| 8 | 80 KB | 21.0 | **32.4** | 34.5 | 43.0 |
| 16 | 160 KB | 39.5 | **54.0** | 66.2 | 79.5 |
| 32 | 320 KB | 76.5 | **89.1** | 128.8 | 138.5 |
| 64 | 640 KB | 151 (4.34 GB/s each way) | **174.5** | 252 (2.60 GB/s) | 271.8 |

At H=4096 the ibverbs exchange took 5.8 us at 8 KB and 121 us at 512 KB, which is 4.33 GB/s each way, about 35 Gbit/s
in both directions at once. Sums were exact in every case.

### ANE call times on one Mac, Llama size (m6, 26C5047e, idle ANE)

| | Core AI (bonded) | CoreML (outputBackings) |
|---|---|---|
| Half MLP, T=1 / 8 / 64 | 1254 / 1252 / 1261 us | 1269 / 1286 / 1453 us |
| Full MLP, T=1 / 8 / 64 | 2312 / 2310 / 2347 us | 2335 / 2357 / 2538 us |

The private-API bench (`bench/ane_dispatch_bench`, 176 MB `tp2_mlp_8b`) gave about the same on both Macs: m6
`ane.direct` 1235 us, CoreML+backing 1215 us; m6b on 27.2.1 `ane.direct` 1233 us, CoreML+backing 1258 us. CoreML
matches Core AI at decode but is 8-15% slower at T=64 on m6. m6b's CoreML at T=64 was not slow (1274-1320 us).

### TP2: Llama-3-8B MLP size (H 4096, F 14336)

| Config | T=1 step / single | T=8 | T=64 | All-reduce T=1/8/64 |
|---|---|---|---|---|
| fp16, CoreML on both | 1276 / 2338 us: 1.83x | 1.83x | 1.60x | 17.8 / 27.2 / 139 us |
| fp16, Core AI m6 + CoreML m6b | 1268 / 2311: 1.82x | 1.79x | 1.66x | 19.2 / 27.1 / 141 |
| fp16, Core AI on both (after m6b update) | 1284 / 2316: **1.80x** | 1.79x | 1.64x | 19.3 / 26.5 / 140 |
| VQ 4x64 + pcs, Core AI on both | 322 / 453: **1.41x** | 1.32x | 1.32x | 16.2 / 26.4 / 140 |

### TP2: Qwen3.8-27B MLP size (H 5120, F 17408), Core AI on both

| Format | Single, T=1/8/64 | TP2 step, T=1/8/64 | Speedup | All-reduce |
|---|---|---|---|---|
| fp16 (535 MB) | 3415 / 3422 / 4551 us | 1823 / 1845 / 2004 us | **1.87x / 1.85x / 2.27x** | 23 / 32 / 175 us |
| VQ 4x64 + pcs (50 MB) | 636 / 627 / 1427 | 431 / 447 / 819 | **1.48x / 1.40x / 1.74x** | 23 / 35 / 174 |
| VQ3 2x64 + pcs (100 MB), ibv | 805 / 806 / 1487 | 511 / 538 / 832 | **1.58x / 1.50x / 1.79x** | 26 / 34 / 174 |
| VQ3 2x64 + pcs, JACCL | 804 / 806 / 1463 | 515 / 549 / 909 | 1.56x / 1.47x / 1.61x | 12.5 / 46 / 274 |

At T=1 the two all-reduces give the same step time even though JACCL's all-reduce takes half as long: the two shards
finish about 10 us apart, and that wait hides the difference.

### TP3 star: M1 Max + m6 + m6b on Metal GPUs, Qwen3.8-27B MLP size (5 Dec 2026)

Three Macs cabled in a line, M1 Max = m6 = m6b, run as a star around m6 (`tp2_mlp -S`). The M1 Max
(MacBookPro18,2, 32-core GPU, 64 GB) runs the RDMAEnabler single-SID build. Split: M1 Max F rows 0-8703 (half), m6
8704-13055, m6b 13056-17407 (a quarter each). Each leaf sends its partial to m6, which sums the three and sends the
total back. Every node runs on its GPU through `metal_backend.mm` (`-B metal`; no CoreML, no model files).
Decode, T=1, 1000 iterations. m6 had Low Power Mode on (`pmset lowpowermode 1`), which slows it and makes it noisy.

**Read ceilings** (a pure-read Metal kernel, uint4 loads over 1 GB): M1 Max 360 GB/s (rated 409.6), M6 156 GB/s.

**One Mac, full MLP.** Actual GB/s = bytes of weights and block scales read per call / time. GPU = command-buffer GPU
time; per call = wall clock, including about 250 us (M1 Max) or 175 us (M6) to submit and wait.

| Mac | fp16 (535 MB), GPU / per call | int8 (284 MB) | MXFP4 (142 MB) |
|---|---|---|---|
| M1 Max | 1497 us: **357** / 304 GB/s | 808 us: **351** / 271 | 485 us: 293 / 195 |
| m6b | 3508 us: **152** / 145 | 1960 us: 145 / 133 | 920 us: **154** / 128 |
| m6 (Low Power Mode) | 3883 us: 138 / 129 | 2400 us: 118 / 108 | 1433 us: 99 / 86 |

For comparison, llama.cpp's Apple Silicon table (discussion #4167, LLaMA 7B, M1 Max 32-core) works out to 310 GB/s at
F16, 288 at Q8_0 and 234 at Q4_0 per generated token, and every Max chip there reaches 78-85% of its rated bandwidth
at F16. The fp16 and int8 kernels here are at 98-99% of the measured read ceiling. MXFP4 on the M1 Max is limited by
the nibble decode (a 256-entry table per threadgroup took it from 173 to 293 GB/s).

**TP3 step at T=1** (actual GB/s per node: GPU / per call; all nodes = weight bytes per step / step time):

| Weights | M1 Max (half) | m6 (quarter) | m6b (quarter) | Step | All nodes |
|---|---|---|---|---|---|
| fp16 | 350 / 265 | 146 / 121 | 151 / 126 | **1163 us** | 460 GB/s |
| int8 | 344 / 216 | 141 / 102 | 145 / 104 | **754 us** | 377 GB/s |
| MXFP4 | 272 / 141 | 121 / 77 | 145 / 88 | **526 us** | 270 GB/s |

The star all-reduce took 18-24 us. The sum of the shards matched the full MLP in every format (rel RMS 3.4-3.5e-4).
Against fp16, int8's output differs by 0.66% rel RMS and MXFP4's by 17.9%. A numpy model of the same MXFP4 rule gives
18.6%: that is plain round-to-nearest MXFP4 on random weights, not a kernel error.

The fixed submit-and-wait cost does not shrink with the weights, so it limits the cluster: an MXFP4 step is 526 us
while the GPUs work 245-293 us of it. `TP2_MTL_SYNC=event` (the CPU spins on a shared event the GPU signals) cut a lone
small call from 298 to 161 us on the M1 Max and from 226 to 84 us on M6, but made the TP3 step slower.

Other results from the same session:
- **Larger T:** fp16 TP3 on Metal took 1176 / 1648 / 3571 us at T = 1 / 8 / 64. At T=64 the M1 Max's half is the
  bottleneck (3.17 ms against 1.36 ms for m6b's quarter): that size is compute-bound, where the M1 Max GPU is weaker.
- **Best Metal path per GPU for T > 1:** M1 Max `TP2_MTL_PATH=mm` (8x8 SIMD-group matrix tiles: 2289 / 6177 us for
  the full MLP at T = 8 / 64); M6 the default (GEMV-style up to T=16, MPS above: 4298 / 4688 us on m6b).
- **CoreML instead of Metal:** CoreML-GPU on all three gave 1380 / 2585 / 4072 us at T = 1 / 8 / 64. At Llama size the
  M1 Max's ANE ran its half at only 51 GB/s (3.46 ms), so with the M1 Max on its ANE the TP3 step was slower than m6
  alone (0.77x).
- **Llama-3-8B size, CoreML on the ANE (m6, m6b) and GPU (M1 Max):** 896 us at T=1, 1.52x faster than TP2 m6-m6b
  measured the same day (1358 us).

## Findings and gotchas, in more detail

### Apple `librdma` (UC queue pairs), found while writing the ibverbs path

- **4 MiB receive limit.** `QP -> RTR` fails with `-12` (ENOMEM) once the posted receive buffers total 4 MiB or more.
  3.5 MiB works. `ibv_uc_pingpong`'s "4 MB" test is 4,190,208 bytes, just under the limit.
- **Exact-size receives.** A UC receive completes with `local length error` unless the message exactly fills the
  posted buffer, so a smaller message fails. The driver therefore opens a fresh QP per message size, with receives
  posted at exactly that size.
- **Path MTU.** 1024, `ibv_uc_pingpong`'s default. The port reports `active_mtu` 4096; that was not tested here.

### m6b ANE hang on 27.2.1, fixed by updating to 26C5047e

- **Symptom.** With the three RDMA kexts loaded, every Core AI ANE call on m6b waited exactly 100 s and failed with
  `ANEProgramProcessRequestDirect() status=0xf statusType=0x9: Request cancelled`. This happened in mode 0 and in
  mode 2, with packages built on m6 or on m6b itself, and on a fresh boot.
- **What mactop showed.** During the wait both ANE clusters read 100% busy, but ANE reads stayed at the idle 4 GB/s.
  So the request was taken but the program never streamed its weights.
- **What still worked on m6b at the same time.** The same 176 MB MLP ran fine through CoreML and the private
  `_ANEClient` API with the kexts loaded (`ane.direct` 1233 us), as did the same Core AI package on the GPU (1.51 ms)
  and on the CPU. So the kexts do not block large ANE programs in general. The hang was specific to Core AI's ANE
  path on 27.2.1.
- **Fix.** After updating m6b to 26C5047e and reinstalling the kexts, Core AI ran: mode 0 1339 us, mode 2 1357 us.
- **Related.** forge memory `ane-variant-wedge` describes the same symptom on m6 on 27.2 and 26C5035r between 13 and
  15 Nov. On 26C5047e, m6 ran forge's `mix_L0` (109 MB) at 1.8-2.3 ms and `v8_shared2 ffn2_L0` (567 MB) at 2.53 ms
  with all three kexts and RDMA active, with no hang.
- **Reading mactop.** The per-cluster busy % does not show whether a program is running. Look at ANE read GB/s
  instead: tens of GB/s means it is running, about 4 GB/s means it is idle.

### Bonded mode

From the forge session's notes, with one test of mine:

- `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2` keeps only the bonded variant, one program across ane0 and ane1. Mode 0
  keeps the bonded and the non-bonded variant, and evidently runs the bonded one.
- The mode is not reliably part of the compile cache key.
- Measured: both modes gave the same time for the shard (1253 us) and for forge's compute-bound `hot.aimodel`
  (1.285 ms). mactop showed both clusters busy in mode 0, mode 2 and CoreML alike.

### Installing RDMAEnabler (rdma-setup.sh fixes made today)

- **An OS update keeps the old kexts.** The update rebuilds the AuxKC from the old staged Apple kexts and leaves
  RDMAEnabler out. Run `rdma-setup.sh verify` after every update; it now lists the booted AuxKC contents.
- **Approving the kexts.** `kmutil rebuild` waits only 60 s for approval and timed out three times. `kmutil load -p
  RDMAEnabler.kext -r /Library/Extensions` instead leaves a pending Allow in Privacy & Security with no time limit.
  The script now uses `kmutil load`.
- **The AuxKC is in Preboot.** `/Library/KernelCollections/AuxiliaryKernelExtensions.kc` may not exist, so the
  script now checks with `kmutil inspect`.

### Timing hygiene

- forge's v8 server shares m6's ANE when it is serving, which can slow m6-side numbers. m6's CoreML T=64 shard
  (1458 us) was probably affected.
- m6b's numbers taken right after a boot or OS update include background load.

## Per-call cost: Core AI vs CoreML vs the private ANE API (m6, 26C5047e)

These are the same fp16 Llama-size MLP programs at T=1, with the ANE idle. The private rows use
`bench/ane_launch_bench.m` (CoreML-compiled MIL through `_ANEInMemoryModel`).

In the table, "2 x half - full" was a first estimate of the cost per call. It overstates the true launch cost by
roughly 50-60 us: the full MLP streams its weights a few percent faster than a half. The real decomposition is in
"What the fixed cost is" below.

| Path | Half | Full | 2 x half - full |
|---|---|---|---|
| Core AI (bonded, through libcoreai_bridge) | 1254 us | 2312 us | ~196 us |
| CoreML (outputBackings) | 1265 | 2345 | ~185 |
| Private, through aned (`evaluateWithQoS`) | 1233 | 2297 | ~169 |
| Private, direct (`doEvaluateDirectWithModel`, mapped IOSurfaces) | 1235 | 2294 | ~176 |
| **Private, direct, compiled non-bonded** (`kANEFDisableBondedNetworksKey`) | **1214** | **2288** | **~140** |
| One-op `y = x + 1` model at 64 channels, private direct (too small to be bonded; see below) | 75-77 | | |

- **Core AI already uses the private direct path.** The m6b failure came from `_ANEProgramForEvaluation
  processRequest:... ANEProgramProcessRequestDirect()`. Core AI's own runtime adds about 15-20 us per call on top.
  That is bonded against bonded: the default private build also runs the bonded variant (1254 vs 1235 us).
  Non-bonded saves another 21 us (1214 us), so the private non-bonded path is about 40 us below Core AI per half-MLP call.
- **Loading Core AI's compiled programs through the private API is not possible here.** They sit in aned's cache as
  `model.hwx` and `model.src` (`/Library/Caches/com.apple.aned/<build>/ModelAssetsCache/<process>/...`), but
  `_ANEDeviceInfo.precompiledModelChecksDisabled` is 0 on this release build. So no external `.hwx` can be loaded.
- **Non-bonded saves about 20 us per MLP call** at the same weight-streaming speed. These MLPs are bound by memory
  bandwidth, which both ANEs share.

### What the fixed cost is

Models are built by `build_fixedcost_models.py` (in `/Volumes/SSD4TB/ane_fixedcost`) and timed with
`ane_launch_bench --soak`: private direct path, mapped IOSurfaces, fp16, T=1, median of 1,300-35,000 calls each.

| Program | Non-bonded | Bonded build | What it shows |
|---|---|---|---|
| 1 / 4 / 16 / 64 chained adds, [1, 4096, 1, 1] | 63.5 / 61.3 / 64.1 / 60.9 us | 119 / 117 / 121 / 115 us | **launch floor; about 0 us per extra op** |
| One add at 64 / 512 / 1024 / 4096 / 16384 channels | 62.6 / 61.5 / 62.7 / 62.6 / 83.8 us | 66.5 / 114.9 / 115.5 / 115.7 / 114.5 us | I/O size is flat up to 256 KB. A bonded program costs about +53 us per call; at 64 channels the compiler apparently doesn't split it. |
| One 4096 -> C conv, C = 512 ... 14336 (4-112 MB) | 93 / 133 / 198 / 302 / 540 / 859 us | 100 / 139 / 205 / 325 / 590 / 887 us | 6.96 us/MB, which is 144 GB/s; intercept about 79 us (non-bonded) |
| N chained 4096x4096 convs (32 MB each), N = 1 / 2 / 4 / 8 in **one call** | 303 / 532 / 959 / 1850 us | 328 / 540 / 968 / 1793 us | each added layer costs 214-229 us, which is just its 32 MB at 144-152 GB/s: **about 0 us per-layer overhead** |
| QoS 33 / 25 / 21 / 0 (realTime) on adds1, conv_cout512 and chain1 | within 2-4 us | within 2-4 us | QoS does not change the launch cost |

In summary, the cost of one ANE call is:

| Component | Cost |
|---|---|
| Launch (user to kernel to firmware to ANE to interrupt and back) | **~62 us** |
| Extra if the program is bonded across both ANEs | **~+53 us** with no weights; **6-28 us** for one weighted conv (4-112 MB); ~20 us per half-MLP call |
| First weight-carrying layer (first weight fetch / pipeline fill), once per call | **~+17 us** |
| Core AI's own runtime (Core AI calls the same direct path) | +15-20 us |
| Every op or layer after that, inside the same call | only its weight bytes at about 144-160 GB/s |

So a Core AI (bonded) call on a weighted program carries about 100-130 us before any weights move, and a private non-bonded call about
80 us.

**Chaining layers inside one program removes the launch cost for every layer but the first.** Eight 4096x4096 layers
in one call take 1850 us against 8 x 303 = 2424 us as separate calls, which saves about 72 us per layer.

For TP2 this cannot cross an all-reduce. Every TP segment (attention part, MLP part) needs its own call unless the
reduction happens inside the ANE program. The ANE compiler does have AllReduce / ReduceScatter layers, but only
within one Mac. So per TP segment, the levers are:

- use non-bonded programs (saves about 20 us per MLP call; up to 53 us for a call with almost no weights);
- skip Core AI's runtime and call the private direct path (saves 15-20 us, measured bonded against bonded; the two
  levers add up to about 40 us per half-MLP call);
- the chaining API, to overlap or hide the launch (see "Chaining").

### Launch options tested

Half MLP, private direct path with mapped IOSurfaces, QoS userInteractive. All rows check the output was written.

| Option | Result |
|---|---|
| QoS userInteractive 33 / userInitiated 25 / default 21 / utility 17 | all ~1234 us |
| QoS background 9 | 2081 us (throttled) |
| aned path, unmapped | +37 us |
| `kANEFSkipPreparePhaseKey`, `kANEFEnableLateLatchKey`, `kANEFDisableIOFencesUseSharedEventsKey`, `kANEFEnablePowerSavingKey` YES/NO, `kANEFKeepModelMemoryWiredKey`, `kANEFAneInstanceHint=0`, `kANEFProcedureVariantHint=0` | no effect (within +/-6 us) |
| `kANEFProcedureVariantHint=1` | -14 us in one run, about 0 in the next |
| `kANEFAneInstanceHint=1` | rejected (no error), also for a non-bonded program; may need to be set at load |
| Real time (`beginRealTimeTask` + `loadRealTimeModel`, QoS realTime = 0) | load refused; probably needs an entitlement |
| Performance stats | Neither a model mask (setter, load option or eval option) nor a request `_ANEPerformanceStatsIOSurface` array (statType 0-2; 3 is invalid) fills `hwExecutionTime`, on the direct or the aned path. Probably needs an entitlement or an internal build. |

Note: the old `ane_dispatch_bench` passed QoS 0, which turns out to be `_ANEQoSMapper`'s realTime value.

### Private API on 27.3 (26C5047e) compared with 27.2

- **Dump.** `bench/ane_api_dump.m` dumps the framework at run time; the output is
  `bench/ane_api_27.3_26C5047e.txt`. It has 43 classes, 911 methods with type encodings, and 167 exported NSString
  keys with their values. Diff against it after the next OS update.
- **What changed since Nov 12 (27.2).** `_ANEClient`, `_ANEInMemoryModel` and `_ANERequest` are identical, with no
  method added or removed. The other classes had only counts recorded on Nov 12, so they cannot be diffed.
- **Not yet tried:** `_ANEInMemoryModel setQueueDepth:` with asynchronous requests in flight. That raises
  throughput, not the latency of dependent steps.

### Bonded vs non-bonded on the private path

| Private build (CoreML-compiled MIL) | Compiler flags in the HWX | Instance symbols | Half / full, T=1 | Half / full, T=64 |
|---|---|---|---|---|
| Default ("mode 0", both variants; runs the bonded one) | `--fdisable-bonded-networks=false --enable-nonbonded-networks=true` | `_ane0_P_`, `_ane1_P_` | 1235 / 2294 us | 1248 / 2399 us |
| Default + `kANEFProcedureVariantHint=1` (runs non-bonded) | same build | same | 1228 us half | 1244 / 2341 us |
| Non-bonded only (`kANEFDisableBondedNetworksKey`) | `--fdisable-bonded-networks=true --enable-nonbonded-networks=true` | none | **1214-1217 / 2288 us** | **1234 / 2327 us** |

- **Size.** The default build is 280 MB for the half MLP (560 MB full): both variants, with the weights partly
  duplicated. The non-bonded build is 168 MB (336 MB), one copy.
- **Bonded never helps these MLPs,** at T=1 or T=64. They are bound by memory bandwidth. The one case where the
  bonded build won was 8 chained 32 MB layers in one call (1793 vs 1850 us, "What the fixed cost is").
- **No way to build bonded-only through the private compile.** There is no exported key for
  `--enable-nonbonded-networks=false` (Core AI mode 2).
- **Where CoreML's T=64 slowness comes from.** CoreML takes 1453 us for the T=64 half, but the same compiled program
  takes 1234-1248 us through the private path. So the extra time is in CoreML's own runtime.
- **mactop.** It shows both clusters 100% busy in every case. Its ANE read GB/s differs between the variants (94 vs
  59), which tells them apart but is not a direct traffic measure.

### Chaining (data chaining) on 26C5047e: how far it got

Probe: `bench/ane_chain_probe.m`.

1. **The request validates.** A `_ANEChainingRequest` validates with input `_ANEBuffer` (symbol 0, source 0), an
   `_ANEIOSurfaceOutputSets` holding an output `_ANEBuffer` (source 1) and a stats IOSurface (it is required: a nil
   stats surface gives a nil output set), an `_ANESharedSignalEvent` on an `IOSurfaceSharedEvent`, and
   transactionHandle 1.
2. **The driver refuses to prepare it.** `prepareChainingWithModel:` with the in-memory model's `_ANEModel` reaches
   the driver without crashing (a report on maderix/ANE said it crashes), but fails with `ANEProgramChainingPrepare()
   Failed: Program chaining prepare error` (code 15). That held for all 48 combinations of load and prepare options
   (`kANEFDisableIOFencesUseSharedEventsKey`, `kANEFEnableFWToFWSignal`, guessed `enableChaining` keys) and signal
   event types 0-2.
3. **Why, from the KDK's AppleH16ANEInterface (with symbols):**
   - The prepare checks `ANEProgramResource::isChainingEnabled()`.
   - The load path rejects with "IPC2.0: enableChaining requested on a non-RTGraph program", "enableChaining is not
     supported on a program with a bonded-only procedure", and the same for programs with coalesced IO.
   - Other rules: one chaining request per program; shared chaining buffers must not be multi-planar.
   - Per-step kernel entry points: `ANE_ProgramInputsReady` and `ANE_ProgramOutputSetEnqueue`, with completions via
     `signalChainingSharedEvents`. Events include InputTriggerOverflow and OutputSetUnderflow.
4. **The program is probably already the right kind.** ANECompiler builds "multi-flavor" programs (bonded plus
   non-bonded, which is our default private build) as RTGraph (`--use-extended-macho-format`).
5. **Missing piece:** how user space sets the load flag `enableChaining`. It is not an exported key or a string in
   AppleNeuralEngine or ANEServices. It is probably a bit in the program-create / load arguments, possibly set
   through `loadModelNewInstance:options:modelInstParams:qos:error:` (`_ANEModelInstanceParameters`). Next step:
   disassemble the load path (ANEServices `ANEProgramCreate` / `_ANEProgramForEvaluation`) to find it.
6. **Side finding.** ANECompiler has AllReduce, AllGather and ReduceScatter layers that "can be added to a chain",
   with mesh-axis sharding and "intra-die and inter-die decomposition". These are compiler-level collectives,
   presumably for bonded or multi-die programs, and a possible later route to TP inside the ANE program itself.

## Open items for forge or further investigation

1. **Vectorize the pack and sum.** Use NEON fp16 for the sum and a memcpy fast path for contiguous layouts. My T=1
   all-reduce would drop from about 19-26 us to roughly 7 us. Better still, register the ANE output IOSurface as the
   RDMA send buffer.
2. **Cut the launch cost per TP segment, and compare against the right baseline.** At decode, TP2 is bounded by
   the per-call launch cost (about 100-130 us for Core AI bonded, about 80 us for private non-bonded). Within one
   call, extra layers are free apart from their weights. So forge's single-Mac baseline, which runs 4-8 layers per
   call, pays this cost once per 4-8 layers. TP pays it at least twice per layer, once for attention and once for
   the MLP. Comparing TP2 against one MLP per call overstates its gain.

   Next measurements: a whole TP2 layer with two all-reduces, using private non-bonded calls, against forge's
   chunked single-Mac build.
3. **Use the real vq3pA weights and rotations.** Use the release export
   (`/Volumes/SSD4TB/anemll-forge-research/exports/release_vq3pA_mixh_s600_k1_mat`). The input Hadamard rotation is
   replicated on both Macs. The mid rotation (17408 = 17 blocks of 1024) needs a 9/8-block split: 9216 and 8192
   channels, about 6% imbalance.
4. **Overlap or chunk the all-reduce at T>=64.** There it is 140-175 us, 20% of a VQ TP2 step.
5. **Try pipeline parallelism (layers split across the two Macs) as the alternative.** It keeps forge's large
   multi-layer calls and sends one hidden state per boundary. It does not help single-stream decode latency, but it
   does help with several streams or speculative tokens in flight.
6. **Tune JACCL or extend my ibverbs path.** JACCL's 2.6 GB/s ceiling against 4.3 GB/s raw is worth a look in its
   mesh `all_sum` (chunking, pipelining). The other option is to grow the ibverbs path into a small collective
   library.
7. **Explain the superlinear T=64 fp16 result** by checking both HWX tilings with forge's `hwx_mode.py`.

## Files and how to reproduce

Code is in `bench/tp2/` of tb4-rdma-enabler:

| File | What it is |
|---|---|
| `tp2_mlp.c` | Driver. TP2 node (`-r 0/1`), local timing (`-l`; with `-f REF` it also compares outputs), all-reduce only (`-a`), star TP over 3+ Macs (`-S`: hub `-r 0 -d DEV1,DEV2 -p IP1,IP2`, leaves `-r 1`, `-r 2`, ...). Backends `-B coreai` (default), `-B coreml` or `-B metal`; all-reduce `-R ibv` (default) or `-R jaccl`; `-H` hidden size; `-e d1,d8,p64`; `-n` iterations. `TP2_COMPUTE=1/2` selects GPU or CPU for Core AI / CoreML. |
| `coreml_backend.m` | CoreML backend: reused input, preallocated `outputBackings`. |
| `metal_backend.mm` | Metal GPU backend (`-B metal`). `-m` / `-f` are shard specs `F:a:b[:f16\|i8\|mxfp4]` (rows a..b-1 of F); the weights are generated on the GPU from a hash, so shards are exact slices of one MLP. fp16 for any T; int8 and MXFP4 for T=1. Env `TP2_MTL_PATH=gemv\|mm\|mps` (T > 1), `TP2_MTL_RPS` (rows per SIMD group), `TP2_MTL_FP4=lut\|bits`, `TP2_MTL_SYNC=event`. Prints actual GB/s. |
| `stubs.c` | Stand-ins for the Core AI bridge (`-DSTUB_COREAI`), JACCL (`-DSTUB_JACCL`) or CoreML (`-DSTUB_COREML`) on Macs that can't build them. |
| `jaccl_backend.cpp` | C ABI over Apple JACCL (`libjaccl.dylib` from the MLX 0.32.5 wheel). |
| `build_mlp.py` | fp16 Core AI packages: full, tp0 and tp1 at T = 1, 8, 64. Env `HID` / `FFN`. |
| `build_mlp_vq.py` | VQ Core AI packages through forge's exact-LUT palettizer (`KNOWN_LUTS`). Env `VQ=4x64` or `2x64`, `HID`, `FFN`, `FORGE_DIR` (anemll-forge checkout). |
| `build_mlp_coreml.py` | CoreML `.mlmodelc` versions; `LABELS=tp1` builds one label only; `SHARDS=label:f0:f1,...` builds uneven shards; env `HID` / `FFN`. |
| `Makefile` | Builds the bridge (`libcoreai_bridge.dylib` from forge's `CoreAIBridge.swift`), the driver and the JACCL shim. Build on each Mac with its own toolchain. |

**Environments**

| | Path |
|---|---|
| Core AI builder (m6) | `~/SourceRelease/GITHUB/ML_playground/ane-vector-lut/coreai/.venv/bin/python` (torch 2.11, coreai_torch 0.4.2). A copy on m6b is at `~/tp2_mlp/{py,venv}`. |
| CoreML builder (m6) | `anemll-bench/env-anemll-bench/bin/python` (torch 2.5.1, coremltools 9.0) |
| JACCL / MLX | `~/mlx_jaccl/.venv`, same path on both Macs |

**Packages**

| | Path |
|---|---|
| m6 | `/Volumes/SSD4TB/tp2_mlp{,_coreml,_vq,_qwen_fp16,_qwen_vq,_qwen_vq3}/` |
| m6b | `~/tp2_mlp/{pkg_m6b,coreml_m6b,vq,qwen_fp16,qwen_vq,qwen_vq3}/`. Sources and driver are in `~/tp2_mlp/src`. |

**Build**

```sh
# Core AI VQ3 at Qwen size (m6). Copy mlp_tp1.aimodel to m6b.
cd bench/tp2
VQ=2x64 HID=5120 FFN=17408 MODEL=/Volumes/SSD4TB/Qwen3.8-27B \
  ~/SourceRelease/GITHUB/ML_playground/ane-vector-lut/coreai/.venv/bin/python build_mlp_vq.py /Volumes/SSD4TB/tp2_mlp_qwen_vq3 1,8,64

make FORGE_DIR=path/to/anemll-forge                  # m6 (https://github.com/Anemll/anemll-forge; default ../../../anemll-forge)
make BRIDGE_SWIFT=CoreAIBridge.swift                 # m6b, in ~/tp2_mlp/src
```

**Run TP2**

Start node 1 first:

```sh
# m6b
cd ~/tp2_mlp && src/build/tp2_mlp -B coreai -H 5120 -r 1 -d rdma_en2 -m qwen_vq3/mlp_tp1.aimodel -n 3000

# m6
bench/tp2/build/tp2_mlp -B coreai -H 5120 -r 0 -d rdma_en3 -p 10.1.12.62 \
  -m /Volumes/SSD4TB/tp2_mlp_qwen_vq3/mlp_tp0.aimodel -f /Volumes/SSD4TB/tp2_mlp_qwen_vq3/mlp_full.aimodel -n 3000
```

**Variants**

- **JACCL:** add `-R jaccl` on both Macs, and set `MLX_JACCL_COORDINATOR=10.1.12.6:18700` and
  `MLX_IBV_DEVICES=$HOME/mlx_jaccl/devices.json`. The device file holds `[[null,"rdma_en3"],["rdma_en2",null]]`.
- **All-reduce only:** replace `-m` / `-f` with `-a -H 5120 -e 1,2,4,8,16,32,64`.
- **Local timing:** `build/tp2_mlp -l -H 5120 -m PKG -e d1,d8,p64`.

**Run TP3 (star, Metal)**

Start the leaves first. The TCP side channel uses LAN addresses, because on m6 all of 10.1.12.x routes out of one
Thunderbolt port. On an M1 Max whose Xcode is older than its CommandLineTools SDK, compile with the Xcode sysroot, the
CLT headers and a `librdma.tbd` with the `arm64e.x1` targets removed, and link `stubs.c` built with
`-DSTUB_COREAI -DSTUB_JACCL`.

```sh
# M1 Max (leaf 1, half; TP2_MTL_PATH=mm only matters for T > 1)
TP2_MTL_PATH=mm build/tp2_mlp -S -r 1 -d rdma_en3 -B metal -H 5120 -e d1 -m 17408:0:8704:mxfp4 -n 1000
# m6b (leaf 2, quarter)
build/tp2_mlp -S -r 2 -d rdma_en2 -B metal -H 5120 -e d1 -m 17408:13056:17408:mxfp4 -n 1000
# m6 (hub, quarter; checks the sum against the full MLP)
build/tp2_mlp -S -r 0 -d rdma_en2,rdma_en7 -p M1MAX_LAN_IP,M6B_LAN_IP -B metal -H 5120 -e d1 \
  -m 17408:8704:13056:mxfp4 -f 17408:0:17408:mxfp4 -n 1000
```
