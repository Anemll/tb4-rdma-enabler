// Metal GPU backend for tp2_mlp (-B metal): the SwiGLU MLP  y = Wd · (silu(Wg x) * (Wu x))  over rows [a, b) of F,
// fp16 weights and activations, fp32 accumulation. No CoreML, no model files: the weights are generated on the GPU
// from a hash of each element's global index, so every shard of one (H, F) is an exact slice of the same full MLP
// and the shards' outputs sum to the full MLP's output. Model spec (-m / -f): "F:a:b[:fmt]", e.g. 17408:8704:13056.
// x and y are [1, H, 1, T] fp16 with T contiguous (strides {H*T, T, T, 1}), in shared memory.
// T <= TP2_MTL_MPS_T (default 16): fused GEMV-style kernels (16-byte weight loads; T > 1: TP2_MTL_RPS rows, default 2,
// per SIMD group so the activation reads are shared).
// Sync: waitUntilCompleted, or TP2_MTL_SYNC=event (GPU signals a shared event, the CPU spins on it: less latency).
// Decode (T = 1) can also run on quantized copies of the same weights: TP2_MTL_W=i8 (32-weight blocks, fp16 scale,
// 8.5 bits/weight) or mxfp4 (OCP MX: FP4 E2M1 in 32-weight blocks with an E8M0 scale, 4.25 bits/weight).
// Larger T: MPSMatrixMultiplication for both projections and a SiLU kernel between them. TP2_MTL_PATH=gemv|mm|mps
// overrides the choice for T > 1; mm = SIMD-group matrix (8x8 tile) kernels for T a multiple of 8 (slower than MPS
// at T=64 and than gemv at T=8 on m6b, Qwen3.8-27B size: 7.4 / 5.0 ms vs 4.7 / 4.3 ms).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *SRC = R"MSL(
#include <metal_stdlib>
using namespace metal;
// Compile-time: T (rows), HD (hidden), FS (shard rows), FTOT (full F), A0 (shard's first row of F), NSG (SIMD groups /
// threadgroup), RPS (rows per SIMD group)

static inline float rnd(uint i, uint m) {  // uniform on [-sqrt 3, sqrt 3): unit variance
	uint x = i * 0x9E3779B1u ^ (m * 0x85EBCA77u + 0x165667B1u);
	x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
	return ((float)x * (2.0f / 4294967296.0f) - 1.0f) * 1.7320508f;
}
// The fp16 weights. gu: [2 FS][HD], rows < FS are Wg rows A0.., the rest Wu rows A0..; d: [HD][FS] = Wd[:, A0 : A0 + FS]
static inline half wgu_val(uint r, uint h) {
	uint m = r < FS ? 0 : 1, f = A0 + (r < FS ? r : r - FS);
	return half(rnd(f * HD + h, m) * rsqrt((float)HD));
}
static inline half wd_val(uint h, uint c) { return half(rnd(h * FTOT + A0 + c, 2) * rsqrt((float)FTOT)); }
kernel void init_gu(device half *w [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
	uint r = gid / HD, h = gid % HD;
	if (r < 2 * FS) w[gid] = wgu_val(r, h);
}
kernel void init_d(device half *w [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
	uint h = gid / FS, c = gid % FS;
	if (h < HD) w[gid] = wd_val(h, c);
}
// Quantized copies of the same fp16 weights, in 32-weight blocks along the reduction axis (one thread per block).
// dims = {rows, cols, 0 for gu / 1 for d}. int8: q [rows][cols] + fp16 scale [rows][cols/32] (max |w| -> 127).
// MXFP4 (OCP MX): FP4 E2M1 nibbles [rows][cols/2] (element 2i in the low nibble of byte i) + E8M0 exponent [rows][cols/32].
static inline void block_vals(uint3 dims, uint r, uint b, thread float *v, thread float &mx) {
	mx = 0;
	for (uint i = 0; i < 32; i++) {
		v[i] = float(dims.z ? wd_val(r, b * 32 + i) : wgu_val(r, b * 32 + i));
		mx = max(mx, fabs(v[i]));
	}
}
kernel void quant_i8(device char *q [[buffer(0)]], device half *s [[buffer(1)]], constant uint3 &dims [[buffer(2)]],
                     uint gid [[thread_position_in_grid]]) {
	uint nb = dims.y / 32, r = gid / nb, b = gid % nb;
	if (r >= dims.x) return;
	float v[32], mx; block_vals(dims, r, b, v, mx);
	half hs = half(mx / 127.0f); float inv = float(hs) > 0 ? 1.0f / float(hs) : 0.0f;
	for (uint i = 0; i < 32; i++) q[(ulong)r * dims.y + b * 32 + i] = char(clamp(rint(v[i] * inv), -127.0f, 127.0f));
	s[(ulong)r * nb + b] = hs;
}
kernel void quant_fp4(device uchar *q [[buffer(0)]], device uchar *e [[buffer(1)]], constant uint3 &dims [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
	uint nb = dims.y / 32, r = gid / nb, b = gid % nb;
	if (r >= dims.x) return;
	float v[32], mx; block_vals(dims, r, b, v, mx);
	int ex = mx > 0 ? clamp((int)floor(log2(mx)) - 2, -126, 127) : -126;  // OCP: the largest element lands in [4, 8), clamped to 6
	float inv = exp2(-(float)ex);
	for (uint i = 0; i < 32; i += 2) {
		uint c[2];
		for (uint k = 0; k < 2; k++) {
			float a = fabs(v[i + k] * inv);
			uint m = a < 0.25f ? 0 : a < 0.75f ? 1 : a < 1.25f ? 2 : a < 1.75f ? 3 : a < 2.5f ? 4 : a < 3.5f ? 5 : a < 5.0f ? 6 : 7;
			c[k] = m | (v[i + k] < 0 && m ? 8u : 0u);
		}
		q[(ulong)r * (dims.y / 2) + b * 16 + i / 2] = uchar(c[0] | (c[1] << 4));
	}
	e[(ulong)r * nb + b] = uchar(ex + 127);
}
static inline float silu(float g) { return g / (1.0f + exp(-g)); }

// act[r][t] = silu(Wg[r] . x[:, t]) * (Wu[r] . x[:, t]); one SIMD group per RPS rows (RPS = 1 when T = 1)
kernel void gate_up(device const half *w [[buffer(0)]], device const half *x [[buffer(1)]], device half *act [[buffer(2)]],
                    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
	uint r0 = (tg * NSG + sg) * RPS;
	if (r0 >= FS) return;
#if T == 1
	device const half4 *x4 = (device const half4 *)x;
	float ag[RPS], au[RPS];
	for (uint q = 0; q < RPS; q++) { ag[q] = 0; au[q] = 0; }
	for (uint i = lane; i < HD / 8; i += 32) {
		float4 x0 = float4(x4[2 * i]), x1 = float4(x4[2 * i + 1]);
		for (uint q = 0; q < RPS; q++) {
			device const half4 *g4 = (device const half4 *)(w + (ulong)(r0 + q) * HD) + 2 * i;
			device const half4 *u4 = (device const half4 *)(w + (ulong)(r0 + q + FS) * HD) + 2 * i;
			ag[q] += dot(float4(g4[0]), x0) + dot(float4(g4[1]), x1);
			au[q] += dot(float4(u4[0]), x0) + dot(float4(u4[1]), x1);
		}
	}
	for (uint q = 0; q < RPS; q++) { ag[q] = simd_sum(ag[q]); au[q] = simd_sum(au[q]); }
	if (lane == 0) for (uint q = 0; q < RPS; q++) act[r0 + q] = half(silu(ag[q]) * au[q]);
#else
	float4 ag[RPS][T / 4], au[RPS][T / 4];
	for (uint q = 0; q < RPS; q++) for (uint j = 0; j < T / 4; j++) { ag[q][j] = 0; au[q][j] = 0; }
	for (uint i = lane; i < HD / 8; i += 32) {
		float4 g[RPS][2], u[RPS][2];
		for (uint q = 0; q < RPS; q++) {
			device const half4 *g4 = (device const half4 *)(w + (ulong)(r0 + q) * HD) + 2 * i;
			device const half4 *u4 = (device const half4 *)(w + (ulong)(r0 + q + FS) * HD) + 2 * i;
			g[q][0] = float4(g4[0]); g[q][1] = float4(g4[1]); u[q][0] = float4(u4[0]); u[q][1] = float4(u4[1]);
		}
		device const half4 *xr = (device const half4 *)(x + (ulong)(8 * i) * T);  // x rows 8i .. 8i+7, T values each
		for (uint k = 0; k < 8; k++)
			for (uint j = 0; j < T / 4; j++) {
				float4 xv = float4(xr[k * (T / 4) + j]);
				for (uint q = 0; q < RPS; q++) { ag[q][j] += g[q][k / 4][k % 4] * xv; au[q][j] += u[q][k / 4][k % 4] * xv; }
			}
	}
	for (uint q = 0; q < RPS; q++) for (uint j = 0; j < T / 4; j++) { ag[q][j] = simd_sum(ag[q][j]); au[q][j] = simd_sum(au[q][j]); }
	if (lane == 0)
		for (uint q = 0; q < RPS; q++) for (uint j = 0; j < T / 4; j++) for (uint c = 0; c < 4; c++)
			act[(ulong)(r0 + q) * T + 4 * j + c] = half(silu(ag[q][j][c]) * au[q][j][c]);
#endif
}
// y[h][t] = Wd[h] . act[:, t]; one SIMD group per RPS output rows
kernel void down(device const half *w [[buffer(0)]], device const half *act [[buffer(1)]], device half *y [[buffer(2)]],
                 uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
	uint h0 = (tg * NSG + sg) * RPS;
	if (h0 >= HD) return;
#if T == 1
	device const half4 *a4 = (device const half4 *)act;
	float a[RPS];
	for (uint q = 0; q < RPS; q++) a[q] = 0;
	for (uint i = lane; i < FS / 8; i += 32) {
		float4 a0 = float4(a4[2 * i]), a1 = float4(a4[2 * i + 1]);
		for (uint q = 0; q < RPS; q++) {
			device const half4 *w4 = (device const half4 *)(w + (ulong)(h0 + q) * FS) + 2 * i;
			a[q] += dot(float4(w4[0]), a0) + dot(float4(w4[1]), a1);
		}
	}
	for (uint q = 0; q < RPS; q++) a[q] = simd_sum(a[q]);
	if (lane == 0) for (uint q = 0; q < RPS; q++) y[h0 + q] = half(a[q]);
#else
	float4 a[RPS][T / 4];
	for (uint q = 0; q < RPS; q++) for (uint j = 0; j < T / 4; j++) a[q][j] = 0;
	for (uint i = lane; i < FS / 8; i += 32) {
		float4 wv[RPS][2];
		for (uint q = 0; q < RPS; q++) {
			device const half4 *w4 = (device const half4 *)(w + (ulong)(h0 + q) * FS) + 2 * i;
			wv[q][0] = float4(w4[0]); wv[q][1] = float4(w4[1]);
		}
		device const half4 *ar = (device const half4 *)(act + (ulong)(8 * i) * T);
		for (uint k = 0; k < 8; k++)
			for (uint j = 0; j < T / 4; j++) {
				float4 av = float4(ar[k * (T / 4) + j]);
				for (uint q = 0; q < RPS; q++) a[q][j] += wv[q][k / 4][k % 4] * av;
			}
	}
	for (uint q = 0; q < RPS; q++) for (uint j = 0; j < T / 4; j++) a[q][j] = simd_sum(a[q][j]);
	if (lane == 0)
		for (uint q = 0; q < RPS; q++) for (uint j = 0; j < T / 4; j++) for (uint c = 0; c < 4; c++)
			y[(ulong)(h0 + q) * T + 4 * j + c] = half(a[q][j][c]);
#endif
}
#if T == 1
// Quantized decode (T = 1): each lane takes one 32-weight block per row per step; RPS rows share the activation loads.
static inline float dot_i8(device const char *p, thread const float4 *xv) {
	uint4 w0 = ((device const uint4 *)p)[0], w1 = ((device const uint4 *)p)[1];
	return dot(float4(as_type<char4>(w0.x)), xv[0]) + dot(float4(as_type<char4>(w0.y)), xv[1]) +
	       dot(float4(as_type<char4>(w0.z)), xv[2]) + dot(float4(as_type<char4>(w0.w)), xv[3]) +
	       dot(float4(as_type<char4>(w1.x)), xv[4]) + dot(float4(as_type<char4>(w1.y)), xv[5]) +
	       dot(float4(as_type<char4>(w1.z)), xv[6]) + dot(float4(as_type<char4>(w1.w)), xv[7]);
}
// E2M1 nibble -> fp16 bits (exponent field e+14 for e > 0, subnormal 0.5 for e = 0) = value * 2^-14; the 2^14 is in the scale
static inline float dot_fp4(device const uchar *p, thread const float4 *xv) {
	uint4 w = ((device const uint4 *)p)[0];
	float d = 0;
	for (uint k = 0; k < 4; k++)
		for (uint j = 0; j < 8; j++) {
			uint n = (w[k] >> (4 * j)) & 15u;
			d += float(as_type<half>(ushort(((n & 7u) << 9) | ((n & 8u) << 12)))) * xv[2 * k + j / 4][j % 4];
		}
	return d;
}
static inline float sc_i8(device const half *s, ulong i) { return float(s[i]); }
static inline float sc_fp4(device const uchar *e, ulong i) { return as_type<float>(uint(e[i]) << 23) * 16384.0f; }
#define QGEMV(NAME, QT, ST, DOT, SC) \
kernel void gate_up_##NAME(device const QT *q [[buffer(0)]], device const ST *s [[buffer(1)]], device const half *x [[buffer(2)]], \
                           device half *act [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], \
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
	uint r0 = (tg * NSG + sg) * RPS; \
	if (r0 >= FS) return; \
	float ag[RPS], au[RPS]; \
	for (uint k = 0; k < RPS; k++) { ag[k] = 0; au[k] = 0; } \
	for (uint b = lane; b < HD / 32; b += 32) { \
		float4 xv[8]; \
		for (uint k = 0; k < 8; k++) xv[k] = float4(((device const half4 *)(x + b * 32))[k]); \
		for (uint k = 0; k < RPS; k++) { \
			ulong rg = r0 + k, ru = r0 + k + FS; \
			ag[k] += DOT(q + QOFF(rg, HD, b), xv) * SC(s, rg * (HD / 32) + b); \
			au[k] += DOT(q + QOFF(ru, HD, b), xv) * SC(s, ru * (HD / 32) + b); \
		} \
	} \
	for (uint k = 0; k < RPS; k++) { ag[k] = simd_sum(ag[k]); au[k] = simd_sum(au[k]); } \
	if (lane == 0) for (uint k = 0; k < RPS; k++) act[r0 + k] = half(silu(ag[k]) * au[k]); \
} \
kernel void down_##NAME(device const QT *q [[buffer(0)]], device const ST *s [[buffer(1)]], device const half *act [[buffer(2)]], \
                        device half *y [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], \
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
	uint h0 = (tg * NSG + sg) * RPS; \
	if (h0 >= HD) return; \
	float a[RPS]; \
	for (uint k = 0; k < RPS; k++) a[k] = 0; \
	for (uint b = lane; b < FS / 32; b += 32) { \
		float4 xv[8]; \
		for (uint k = 0; k < 8; k++) xv[k] = float4(((device const half4 *)(act + b * 32))[k]); \
		for (uint k = 0; k < RPS; k++) { \
			ulong r = h0 + k; \
			a[k] += DOT(q + QOFF(r, FS, b), xv) * SC(s, r * (FS / 32) + b); \
		} \
	} \
	for (uint k = 0; k < RPS; k++) a[k] = simd_sum(a[k]); \
	if (lane == 0) for (uint k = 0; k < RPS; k++) y[h0 + k] = half(a[k]); \
}
#define QOFF(r, cols, b) ((r) * (cols) + (b) * 32)
QGEMV(i8, char, half, dot_i8, sc_i8)
#undef QOFF
#define QOFF(r, cols, b) ((r) * ((cols) / 2) + (b) * 16)
QGEMV(fp4, uchar, uchar, dot_fp4, sc_fp4)
#undef QOFF
// MXFP4 with a decode table: lut[byte] = the byte's two E2M1 values (low nibble, high nibble), built per threadgroup
static inline float dot_fp4l(device const uchar *p, thread const float4 *xv, threadgroup const float2 *lut) {
	uint4 w = ((device const uint4 *)p)[0];
	float d = 0;
	for (uint k = 0; k < 4; k++) {
		uchar4 by = as_type<uchar4>(w[k]);
		for (uint j = 0; j < 4; j++) {  // byte 4k + j holds elements 8k + 2j and 8k + 2j + 1
			float2 v = lut[by[j]];
			d += v.x * xv[2 * k + j / 2][(2 * j) % 4] + v.y * xv[2 * k + j / 2][(2 * j) % 4 + 1];
		}
	}
	return d;
}
static inline float e2m1(uint n) { float m = (n & 7u) < 2 ? 0.5f * (n & 1u) : (1.0f + 0.5f * (n & 1u)) * exp2((float)((n >> 1) & 3u) - 1.0f); return n & 8u ? -m : m; }
static inline float sc_fp4l(device const uchar *e, ulong i) { return as_type<float>(uint(e[i]) << 23); }
#define LUT_INIT \
	threadgroup float2 lut[256]; \
	for (uint i = sg * 32 + lane; i < 256; i += NSG * 32) lut[i] = float2(e2m1(i & 15u), e2m1(i >> 4)); \
	threadgroup_barrier(mem_flags::mem_threadgroup);
#define QGEMVL(NAME, DOT, SC) \
kernel void gate_up_##NAME(device const uchar *q [[buffer(0)]], device const uchar *s [[buffer(1)]], device const half *x [[buffer(2)]], \
                           device half *act [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], \
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
	LUT_INIT \
	uint r0 = (tg * NSG + sg) * RPS; \
	if (r0 >= FS) return; \
	float ag[RPS], au[RPS]; \
	for (uint k = 0; k < RPS; k++) { ag[k] = 0; au[k] = 0; } \
	for (uint b = lane; b < HD / 32; b += 32) { \
		float4 xv[8]; \
		for (uint k = 0; k < 8; k++) xv[k] = float4(((device const half4 *)(x + b * 32))[k]); \
		for (uint k = 0; k < RPS; k++) { \
			ulong rg = r0 + k, ru = r0 + k + FS; \
			ag[k] += DOT(q + rg * (HD / 2) + b * 16, xv, lut) * SC(s, rg * (HD / 32) + b); \
			au[k] += DOT(q + ru * (HD / 2) + b * 16, xv, lut) * SC(s, ru * (HD / 32) + b); \
		} \
	} \
	for (uint k = 0; k < RPS; k++) { ag[k] = simd_sum(ag[k]); au[k] = simd_sum(au[k]); } \
	if (lane == 0) for (uint k = 0; k < RPS; k++) act[r0 + k] = half(silu(ag[k]) * au[k]); \
} \
kernel void down_##NAME(device const uchar *q [[buffer(0)]], device const uchar *s [[buffer(1)]], device const half *act [[buffer(2)]], \
                        device half *y [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], \
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
	LUT_INIT \
	uint h0 = (tg * NSG + sg) * RPS; \
	if (h0 >= HD) return; \
	float a[RPS]; \
	for (uint k = 0; k < RPS; k++) a[k] = 0; \
	for (uint b = lane; b < FS / 32; b += 32) { \
		float4 xv[8]; \
		for (uint k = 0; k < 8; k++) xv[k] = float4(((device const half4 *)(act + b * 32))[k]); \
		for (uint k = 0; k < RPS; k++) { \
			ulong r = h0 + k; \
			a[k] += DOT(q + r * (FS / 2) + b * 16, xv, lut) * SC(s, r * (FS / 32) + b); \
		} \
	} \
	for (uint k = 0; k < RPS; k++) a[k] = simd_sum(a[k]); \
	if (lane == 0) for (uint k = 0; k < RPS; k++) y[h0 + k] = half(a[k]); \
}
QGEMVL(fp4l, dot_fp4l, sc_fp4l)
#endif
#if (T % 8) == 0
#define NT (T / 8)
// SIMD-group matrix path (T a multiple of 8): one SIMD group per 8 rows x all T columns, 8x8 tiles, fp32 accumulators
kernel void gate_up_mm(device const half *w [[buffer(0)]], device const half *x [[buffer(1)]], device half *act [[buffer(2)]],
                       uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {
	uint r0 = (tg * NSG + sg) * 8;
	if (r0 >= FS) return;
	simdgroup_float8x8 cg[NT], cu[NT];
	for (uint n = 0; n < NT; n++) { cg[n] = simdgroup_float8x8(0); cu[n] = simdgroup_float8x8(0); }
	device const half *wg = w + (ulong)r0 * HD, *wu = w + (ulong)(r0 + FS) * HD;
	for (uint k = 0; k < HD; k += 8) {
		simdgroup_half8x8 ag, au;
		simdgroup_load(ag, wg + k, HD); simdgroup_load(au, wu + k, HD);
		for (uint n = 0; n < NT; n++) {
			simdgroup_half8x8 b;
			simdgroup_load(b, x + (ulong)k * T + 8 * n, T);
			simdgroup_multiply_accumulate(cg[n], ag, b, cg[n]);
			simdgroup_multiply_accumulate(cu[n], au, b, cu[n]);
		}
	}
	for (uint n = 0; n < NT; n++) {
		simdgroup_half8x8 o;
		for (uint e = 0; e < 2; e++) o.thread_elements()[e] = half(silu(cg[n].thread_elements()[e]) * cu[n].thread_elements()[e]);
		simdgroup_store(o, act + (ulong)r0 * T + 8 * n, T);
	}
}
kernel void down_mm(device const half *w [[buffer(0)]], device const half *act [[buffer(1)]], device half *y [[buffer(2)]],
                    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {
	uint h0 = (tg * NSG + sg) * 8;
	if (h0 >= HD) return;
	simdgroup_float8x8 c[NT];
	for (uint n = 0; n < NT; n++) c[n] = simdgroup_float8x8(0);
	device const half *wr = w + (ulong)h0 * FS;
	for (uint k = 0; k < FS; k += 8) {
		simdgroup_half8x8 a;
		simdgroup_load(a, wr + k, FS);
		for (uint n = 0; n < NT; n++) {
			simdgroup_half8x8 b;
			simdgroup_load(b, act + (ulong)k * T + 8 * n, T);
			simdgroup_multiply_accumulate(c[n], a, b, c[n]);
		}
	}
	for (uint n = 0; n < NT; n++) {
		simdgroup_half8x8 o;
		for (uint e = 0; e < 2; e++) o.thread_elements()[e] = half(c[n].thread_elements()[e]);
		simdgroup_store(o, y + (ulong)h0 * T + 8 * n, T);
	}
}
#endif
// MPS path: gu = [2 FS][T] (gate rows, then up rows) -> act [FS][T]
kernel void silu_mul(device const half *gu [[buffer(0)]], device half *act [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
	if (gid >= FS * T) return;
	float g = gu[gid], u = gu[FS * T + gid];
	act[gid] = half(silu(g) * u);
}
)MSL";

#define NSG 8
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static NSMutableDictionary<NSString *, NSArray *> *weights;  // "fmt:H:F:a:b" -> weight buffers, shared by every T

typedef struct {
	id<MTLComputePipelineState> gate_up, down, silu, gate_up_mm, down_mm, gate_up_q, down_q;
	id<MTLBuffer> wgu, wd, x, y, act, gu, gq, gs, dq, ds;  // gq/gs, dq/ds: quantized weights and their block scales
	MPSMatrixMultiplication *mm1, *mm2;
	MPSMatrix *mW, *mX, *mGU, *mD, *mA, *mY;
	int H, FS, T, mps, rps, mm, fmt;  // path: mm (SIMD-group matrix), else mps, else GEMV-style; fmt 0 f16, 1 i8, 2 mxfp4
} mtl_t;

static void seterr(char *err, int cap, NSString *s) { snprintf(err, cap, "%s", s.UTF8String); }
static id<MTLComputePipelineState> pipe(id<MTLLibrary> lib, NSString *name, char *err, int cap) {
	NSError *e = nil;
	id<MTLFunction> fn = [lib newFunctionWithName:name];
	id<MTLComputePipelineState> p = fn ? [dev newComputePipelineStateWithFunction:fn error:&e] : nil;
	if (!p) seterr(err, cap, [NSString stringWithFormat:@"pipeline %@: %@", name, e ? e.localizedDescription : @"no function"]);
	return p;
}
static double last_gpu_us;  // GPU execution time of the last mtl_run (GPUEndTime - GPUStartTime); 0 with TP2_MTL_SYNC=event
static id<MTLSharedEvent> done_ev;  // TP2_MTL_SYNC=event: the GPU signals this at the end, the CPU spins on its value
static uint64_t done_n;
static int sync_event = -1;
extern "C" double mtl_last_gpu_us(void) { return last_gpu_us; }
static int wait_ok(id<MTLCommandBuffer> cb, char *err, int cap) {
	[cb waitUntilCompleted];
	last_gpu_us = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
	if (cb.status == MTLCommandBufferStatusCompleted) return 0;
	seterr(err, cap, [NSString stringWithFormat:@"command buffer failed: %@", cb.error.localizedDescription]);
	return -1;
}

extern "C" void *mtl_open(const char *spec, int H, int T, char *err, int cap) {
	@autoreleasepool {
		int F, a, b; char sf[16] = "";
		if (sscanf(spec, "%d:%d:%d:%15s", &F, &a, &b, sf) < 3 || a < 0 || b <= a || b > F) {
			snprintf(err, cap, "-B metal: model spec is F:a:b[:f16|i8|mxfp4] (rows [a, b) of F), got '%s'", spec); return NULL;
		}
		int FS = b - a;
		if (H % 8 || FS % 8) { snprintf(err, cap, "-B metal: H (%d) and b - a (%d) must be multiples of 8", H, FS); return NULL; }
		if (!dev) {
			dev = MTLCreateSystemDefaultDevice(); queue = [dev newCommandQueue];
			weights = [NSMutableDictionary dictionary];
			if (!dev || !queue) { snprintf(err, cap, "no Metal device"); return NULL; }
		}
		const char *mt = getenv("TP2_MTL_MPS_T");
		mtl_t *m = (mtl_t *)calloc(1, sizeof *m);
		const char *rp = getenv("TP2_MTL_RPS");
		const char *path = getenv("TP2_MTL_PATH");  // gemv | mm | mps (T > 1); default gemv up to TP2_MTL_MPS_T, else mps
		const char *wf = sf[0] ? sf : getenv("TP2_MTL_W");  // weight format (spec suffix, else env): f16 | i8 | mxfp4 (T = 1)
		m->fmt = !wf || !strcmp(wf, "f16") ? 0 : !strcmp(wf, "i8") ? 1 : !strcmp(wf, "mxfp4") ? 2 : -1;
		if (m->fmt < 0) { snprintf(err, cap, "TP2_MTL_W must be f16, i8 or mxfp4"); return NULL; }
		if (m->fmt && (T != 1 || H % 32 || FS % 32 || a % 32)) {
			snprintf(err, cap, "TP2_MTL_W=%s: decode only (T = 1; got %d), with H, a and b - a multiples of 32", wf, T); return NULL;
		}
		m->H = H; m->FS = FS; m->T = T; m->rps = rp ? atoi(rp) : T == 1 ? (m->fmt ? 2 : 1) : 2;
		if (T > 1 && path) { m->mm = !strcmp(path, "mm"); m->mps = !strcmp(path, "mps"); }
		else if (T > 1) m->mps = T > (mt ? atoi(mt) : 16);
		if (m->mm && T % 8) { snprintf(err, cap, "-B metal: the mm path needs T a multiple of 8"); return NULL; }
		if ((T != 1 && T % 4) || m->rps < 1 || FS % m->rps || H % m->rps) {
			snprintf(err, cap, "-B metal: T must be 1 or a multiple of 4, and H, b - a multiples of TP2_MTL_RPS"); return NULL;
		}
		MTLCompileOptions *o = [MTLCompileOptions new];
		o.preprocessorMacros = @{@"T": @(T), @"HD": @(H), @"FS": @(FS), @"FTOT": @(F), @"A0": @(a), @"NSG": @(NSG), @"RPS": @(m->rps)};
		o.mathMode = MTLMathModeSafe;
		NSError *e = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:@(SRC) options:o error:&e];
		if (!lib) { seterr(err, cap, [NSString stringWithFormat:@"Metal compile: %@", e.localizedDescription]); return NULL; }
		if (!(m->gate_up = pipe(lib, @"gate_up", err, cap)) || !(m->down = pipe(lib, @"down", err, cap)) ||
		    !(m->silu = pipe(lib, @"silu_mul", err, cap))) return NULL;
		if (m->mm && (!(m->gate_up_mm = pipe(lib, @"gate_up_mm", err, cap)) || !(m->down_mm = pipe(lib, @"down_mm", err, cap)))) return NULL;
		const char *f4 = getenv("TP2_MTL_FP4");  // mxfp4 decode: lut (default, 256-entry table per threadgroup) | bits
		NSString *qn = m->fmt == 1 ? @"i8" : f4 && !strcmp(f4, "bits") ? @"fp4" : @"fp4l";
		if (m->fmt && (!(m->gate_up_q = pipe(lib, [@"gate_up_" stringByAppendingString:qn], err, cap)) ||
		               !(m->down_q = pipe(lib, [@"down_" stringByAppendingString:qn], err, cap)))) return NULL;

		NSString *key = [NSString stringWithFormat:@"%d:%d:%d:%d:%d", m->fmt, H, F, a, b];
		NSArray *w = weights[key];
		if (!w && m->fmt) {  // quantize this shard's weights once, on the GPU (32-weight blocks along the reduction axis)
			size_t qb = m->fmt == 1 ? 32 : 16, sb = m->fmt == 1 ? 2 : 1;  // bytes per block: weights, scale
			size_t ngb = (size_t)2 * FS * (H / 32), ndb = (size_t)H * (FS / 32);
			id<MTLBuffer> gq = [dev newBufferWithLength:ngb * qb options:MTLResourceStorageModePrivate];
			id<MTLBuffer> gs = [dev newBufferWithLength:ngb * sb options:MTLResourceStorageModePrivate];
			id<MTLBuffer> dq = [dev newBufferWithLength:ndb * qb options:MTLResourceStorageModePrivate];
			id<MTLBuffer> ds = [dev newBufferWithLength:ndb * sb options:MTLResourceStorageModePrivate];
			id<MTLComputePipelineState> pq = pipe(lib, m->fmt == 1 ? @"quant_i8" : @"quant_fp4", err, cap);
			if (!gq || !gs || !dq || !ds || !pq) { if (pq) snprintf(err, cap, "quantized weight buffers"); return NULL; }
			uint32_t dg[4] = {(uint32_t)(2 * FS), (uint32_t)H, 0, 0}, dd[4] = {(uint32_t)H, (uint32_t)FS, 1, 0};
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
			[ce setComputePipelineState:pq];
			[ce setBuffer:gq offset:0 atIndex:0]; [ce setBuffer:gs offset:0 atIndex:1]; [ce setBytes:dg length:16 atIndex:2];
			[ce dispatchThreads:MTLSizeMake(ngb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
			[ce setBuffer:dq offset:0 atIndex:0]; [ce setBuffer:ds offset:0 atIndex:1]; [ce setBytes:dd length:16 atIndex:2];
			[ce dispatchThreads:MTLSizeMake(ndb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
			[ce endEncoding]; [cb commit];
			if (wait_ok(cb, err, cap)) return NULL;
			w = @[gq, gs, dq, ds]; weights[key] = w;
		}
		if (!w) {  // generate this shard's weights once, on the GPU
			id<MTLBuffer> wgu = [dev newBufferWithLength:(size_t)2 * FS * H * 2 options:MTLResourceStorageModePrivate];
			id<MTLBuffer> wd = [dev newBufferWithLength:(size_t)H * FS * 2 options:MTLResourceStorageModePrivate];
			id<MTLComputePipelineState> pg = pipe(lib, @"init_gu", err, cap), pd = pipe(lib, @"init_d", err, cap);
			if (!wgu || !wd || !pg || !pd) { if (!wgu || !wd) snprintf(err, cap, "weight buffers (%d x %d)", FS, H); return NULL; }
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
			[ce setComputePipelineState:pg]; [ce setBuffer:wgu offset:0 atIndex:0];
			[ce dispatchThreads:MTLSizeMake((NSUInteger)2 * FS * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
			[ce setComputePipelineState:pd]; [ce setBuffer:wd offset:0 atIndex:0];
			[ce dispatchThreads:MTLSizeMake((NSUInteger)H * FS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
			[ce endEncoding]; [cb commit];
			if (wait_ok(cb, err, cap)) return NULL;
			w = @[wgu, wd]; weights[key] = w;
		}
		if (m->fmt) { m->gq = w[0]; m->gs = w[1]; m->dq = w[2]; m->ds = w[3]; }
		else { m->wgu = w[0]; m->wd = w[1]; }
		m->x = [dev newBufferWithLength:(size_t)H * T * 2 options:MTLResourceStorageModeShared];
		m->y = [dev newBufferWithLength:(size_t)H * T * 2 options:MTLResourceStorageModeShared];
		m->act = [dev newBufferWithLength:(size_t)FS * T * 2 options:MTLResourceStorageModePrivate];
		memset(m->x.contents, 0, (size_t)H * T * 2);
		if (m->mps) {
			m->gu = [dev newBufferWithLength:(size_t)2 * FS * T * 2 options:MTLResourceStorageModePrivate];
			MPSDataType f16 = MPSDataTypeFloat16;
#define MD(r, c) [MPSMatrixDescriptor matrixDescriptorWithRows:(r) columns:(c) rowBytes:(size_t)(c) * 2 dataType:f16]
			m->mW = [[MPSMatrix alloc] initWithBuffer:m->wgu descriptor:MD(2 * FS, H)];
			m->mX = [[MPSMatrix alloc] initWithBuffer:m->x descriptor:MD(H, T)];
			m->mGU = [[MPSMatrix alloc] initWithBuffer:m->gu descriptor:MD(2 * FS, T)];
			m->mD = [[MPSMatrix alloc] initWithBuffer:m->wd descriptor:MD(H, FS)];
			m->mA = [[MPSMatrix alloc] initWithBuffer:m->act descriptor:MD(FS, T)];
			m->mY = [[MPSMatrix alloc] initWithBuffer:m->y descriptor:MD(H, T)];
#undef MD
			m->mm1 = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:NO
				resultRows:2 * FS resultColumns:T interiorColumns:H alpha:1.0 beta:0.0];
			m->mm2 = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:NO
				resultRows:H resultColumns:T interiorColumns:FS alpha:1.0 beta:0.0];
		}
		return m;
	}
}

extern "C" int mtl_info(void *h, int64_t xs[4], int64_t xst[4], void **xa, int64_t ys[4], int64_t yst[4], void **ya) {
	mtl_t *m = (mtl_t *)h;
	int64_t s[4] = {1, m->H, 1, m->T}, st[4] = {(int64_t)m->H * m->T, m->T, m->T, 1};
	for (int i = 0; i < 4; i++) { xs[i] = ys[i] = s[i]; xst[i] = yst[i] = st[i]; }
	*xa = m->x.contents; *ya = m->y.contents;
	return 0;
}

// Bytes of weights (and block scales) one call reads: what "actual GB/s" divides by
extern "C" double mtl_weight_bytes(void *h) {
	mtl_t *m = (mtl_t *)h;
	double n = 3.0 * m->H * m->FS;  // weights: gate + up + down
	return m->fmt == 1 ? n * (1 + 2.0 / 32) : m->fmt == 2 ? n * (0.5 + 1.0 / 32) : n * 2;
}

extern "C" int mtl_run(void *h, char *err, int cap) {
	@autoreleasepool {
		mtl_t *m = (mtl_t *)h;
		id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
		if (m->fmt) {
			id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
			[ce setComputePipelineState:m->gate_up_q];
			[ce setBuffer:m->gq offset:0 atIndex:0]; [ce setBuffer:m->gs offset:0 atIndex:1];
			[ce setBuffer:m->x offset:0 atIndex:2]; [ce setBuffer:m->act offset:0 atIndex:3];
			[ce dispatchThreadgroups:MTLSizeMake((m->FS / m->rps + NSG - 1) / NSG, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * NSG, 1, 1)];
			[ce setComputePipelineState:m->down_q];
			[ce setBuffer:m->dq offset:0 atIndex:0]; [ce setBuffer:m->ds offset:0 atIndex:1];
			[ce setBuffer:m->act offset:0 atIndex:2]; [ce setBuffer:m->y offset:0 atIndex:3];
			[ce dispatchThreadgroups:MTLSizeMake((m->H / m->rps + NSG - 1) / NSG, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * NSG, 1, 1)];
			[ce endEncoding];
		} else if (m->mps) {
			[m->mm1 encodeToCommandBuffer:cb leftMatrix:m->mW rightMatrix:m->mX resultMatrix:m->mGU];
			id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
			[ce setComputePipelineState:m->silu]; [ce setBuffer:m->gu offset:0 atIndex:0]; [ce setBuffer:m->act offset:0 atIndex:1];
			[ce dispatchThreads:MTLSizeMake((NSUInteger)m->FS * m->T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
			[ce endEncoding];
			[m->mm2 encodeToCommandBuffer:cb leftMatrix:m->mD rightMatrix:m->mA resultMatrix:m->mY];
		} else if (m->mm) {
			id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
			[ce setComputePipelineState:m->gate_up_mm];
			[ce setBuffer:m->wgu offset:0 atIndex:0]; [ce setBuffer:m->x offset:0 atIndex:1]; [ce setBuffer:m->act offset:0 atIndex:2];
			[ce dispatchThreadgroups:MTLSizeMake((m->FS / 8 + NSG - 1) / NSG, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * NSG, 1, 1)];
			[ce setComputePipelineState:m->down_mm];
			[ce setBuffer:m->wd offset:0 atIndex:0]; [ce setBuffer:m->act offset:0 atIndex:1]; [ce setBuffer:m->y offset:0 atIndex:2];
			[ce dispatchThreadgroups:MTLSizeMake((m->H / 8 + NSG - 1) / NSG, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * NSG, 1, 1)];
			[ce endEncoding];
		} else {
			id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
			[ce setComputePipelineState:m->gate_up];
			[ce setBuffer:m->wgu offset:0 atIndex:0]; [ce setBuffer:m->x offset:0 atIndex:1]; [ce setBuffer:m->act offset:0 atIndex:2];
			[ce dispatchThreadgroups:MTLSizeMake((m->FS / m->rps + NSG - 1) / NSG, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * NSG, 1, 1)];
			[ce setComputePipelineState:m->down];
			[ce setBuffer:m->wd offset:0 atIndex:0]; [ce setBuffer:m->act offset:0 atIndex:1]; [ce setBuffer:m->y offset:0 atIndex:2];
			[ce dispatchThreadgroups:MTLSizeMake((m->H / m->rps + NSG - 1) / NSG, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * NSG, 1, 1)];
			[ce endEncoding];
		}
		if (sync_event < 0) { const char *sy = getenv("TP2_MTL_SYNC"); sync_event = sy && !strcmp(sy, "event"); }
		if (sync_event) {  // spin on the event instead of waitUntilCompleted (no completion-thread wakeup)
			if (!done_ev) done_ev = [dev newSharedEvent];
			[cb encodeSignalEvent:done_ev value:++done_n];
			[cb commit];
			while (done_ev.signaledValue < done_n) {
				if (cb.status == MTLCommandBufferStatusError) return wait_ok(cb, err, cap);
			}
			last_gpu_us = 0;
			return 0;
		}
		[cb commit];
		return wait_ok(cb, err, cap);
	}
}
