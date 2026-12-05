// tp2_mlp: tensor-parallel (TP=2) Llama-3-8B MLP across two Macs. Each node runs its half of the MLP on the
// dual ANE through Core AI (libcoreai_bridge, bonded compile mode 2), then the two partial outputs are summed over
// RDMA on Thunderbolt (ibverbs UC send/recv): y = y_tp0 + y_tp1. Per row count T (package entries d1, d8, p64):
//   shard      local half-MLP call alone (both nodes at once)
//   allreduce  pack + RDMA exchange + sum of the T x 4096 fp16 partials alone
//   tp2        shard + allreduce, lockstep (what one TP=2 MLP costs)
//   single     node 0 only: the unsplit MLP on one Mac (with -f), plus a y_tp0 + y_tp1 == y_full check
//
//   node 1 (listens): tp2_mlp -r 1 -d rdma_en2 -m mlp_tp1.aimodel
//   node 0:           tp2_mlp -r 0 -d rdma_en3 -p 10.1.12.62 -m mlp_tp0.aimodel -f mlp_full.aimodel
//   options: -H 4096 (hidden size; 5120 for Qwen3.8-27B)  -e d1,d8,p64 (entries)  -n 2000 (iterations per phase)  -P 18600 (TCP port for setup / barriers)
//   local only (no RDMA): tp2_mlp -l -m PKG [-e ...] [-n ...]   times each entry on this Mac (first call too);
//     with -f REF also compares -m's output with REF's for the same x (e.g. -B metal -m F:0:F:mxfp4 -f F:0:F)
//   all-reduce only (no ANE): add -a instead of -m/-f; -e takes row counts (default 1,8,64)
//   all-reduce via Apple's JACCL instead of ibverbs: -R jaccl (env MLX_JACCL_COORDINATOR, MLX_IBV_DEVICES)
//   CoreML instead of Core AI: -B coreml, with -m/-f as prefixes of PREFIX_T<T>.mlmodelc (build_mlp_coreml.py)
//   Metal GPU kernels instead: -B metal, with -m/-f as shard specs F:a:b (metal_backend.mm; weights made on the GPU)
//   star (-S): TP over 3+ Macs cabled as a star or line around a hub. Node 0 is the hub, with one RDMA link per leaf
//     (-d DEV1,DEV2 -p LEAF1_IPV4,LEAF2_IPV4); leaves run -r 1, -r 2, ... with their own -d. Each leaf sends its
//     partial to the hub, which sums all partials and sends the total back. Shards may be uneven (SHARDS= in
//     build_mlp_coreml.py). Works with -a, and with -f on the hub for the check against the unsplit MLP.
#include <arpa/inet.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <mach/mach_time.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

// ---- libcoreai_bridge C ABI (CoreAIBridge.swift) ----
extern int32_t cai_abi_version(void);
extern void *cai_model_load(const char *path, int32_t compute, int32_t check, char *err, int32_t cap);
extern void *cai_function_load(void *model, const char *name, char *err, int32_t cap);
extern int32_t cai_function_describe(void *fn, char *buf, int32_t cap);
extern void *cai_buffer_create(int32_t dtype, int32_t rank, const int64_t *shape, const int64_t *strides, char *err,
                               int32_t cap);
extern void *cai_buffer_address(void *buf);
extern void *cai_binding_create(void *fn, int32_t nin, const char **in_names, void **in_bufs, int32_t nout,
                                const char **out_names, void **out_bufs, int32_t nst, const char **st_names,
                                void **st_bufs, char *err, int32_t cap);
extern int32_t cai_run(int32_t n, void **bindings, double *times_ms, char *err, int32_t cap);
// ---- CoreML backend (coreml_backend.m): -B coreml; -m / -f are then path prefixes, entry T loads PREFIX_T<T>.mlmodelc
extern void *cml_open(const char *path, int compute, char *err, int cap);
extern int cml_info(void *h, int64_t xs[4], int64_t xst[4], void **xa, int64_t ys[4], int64_t yst[4], void **ya);
extern int cml_run(void *h, char *err, int cap);
static int use_coreml = 0;
// ---- Metal GPU backend (metal_backend.mm): -B metal; -m / -f are then shard specs F:a:b (rows [a, b) of F), with
// weights generated on the GPU (no files), e.g. -H 5120 -m 17408:0:8704 and -f 17408:0:17408 for the check
extern void *mtl_open(const char *spec, int H, int T, char *err, int cap);
extern int mtl_info(void *h, int64_t xs[4], int64_t xst[4], void **xa, int64_t ys[4], int64_t yst[4], void **ya);
extern int mtl_run(void *h, char *err, int cap);
extern double mtl_last_gpu_us(void);
extern double mtl_weight_bytes(void *h);
static int use_metal = 0;
// ---- JACCL all-reduce (jaccl_backend.cpp): -R jaccl replaces this file's ibverbs all-reduce with Apple's JACCL
extern int jac_init(char *err, int cap);
extern int jac_rank(void);
extern int jac_size(void);
extern void jac_all_sum_f16(const void *in, void *out, size_t n_bytes);
static int use_jaccl = 0;
static void *jbuf_in, *jbuf_out;  // contiguous fp16 staging for JACCL (sized in main)

static int H = 4096;  // hidden size (-H; Llama-3-8B 4096, Qwen3.8-27B 5120)
#define RING_MAX 64
static int RING = 4;  // posted receives; lockstep keeps the peer at most ~2 ahead (env TP2_RING)
// Apple librdma: QP -> RTR fails with -ENOMEM once the posted receive buffers total 4 MiB (3.5 MiB works).
#define SEND_ID 0xffffffffULL
typedef _Float16 f16;

static char err[4096];
// Core AI compute preference (bridge codes): 0 neural engine (default), 1 GPU, 2 CPU. Env TP2_COMPUTE.
static int compute_pref(void) { return getenv("TP2_COMPUTE") ? atoi(getenv("TP2_COMPUTE")) : 0; }
static mach_timebase_info_data_t tb;
static double now_us(void) { return (double)mach_absolute_time() * tb.numer / tb.denom / 1e3; }
static void die(const char *fmt, ...) {
	va_list ap; va_start(ap, fmt); fprintf(stderr, "tp2_mlp: "); vfprintf(stderr, fmt, ap); fprintf(stderr, "\n");
	va_end(ap); exit(1);
}

// ---- Core AI function with one fp16 [1, H, 1, T] input x and output y ----
typedef struct { int64_t shape[4], strides[4]; } tdesc;
typedef struct { void *fn, *x, *y, *bind, *cml; void *xa, *ya; tdesc dx, dy; int T; } func_t;
static int entry_rows(const char *e);

static void parse_arr(const char *p, int64_t *out, int max) {
	p = strchr(p, '['); if (!p) die("bad describe JSON");
	p++;
	for (int n = 0; *p && *p != ']' && n < max;) {
		while (*p == ' ' || *p == ',') p++;
		if (*p == ']') break;
		out[n++] = strtoll(p, (char **)&p, 10);
	}
}
static void describe(void *fn, const char *section, tdesc *d) {
	int n = cai_function_describe(fn, NULL, 0);
	char *b = calloc(n + 16, 1); cai_function_describe(fn, b, n + 16);
	char key[32]; snprintf(key, sizeof key, "\"%s\"", section);
	char *s = strstr(b, key); if (!s) die("no %s in %s", section, b);
	char *sh = strstr(s, "\"shape\""), *st = strstr(s, "\"strides\"");
	if (!sh || !st) die("no shape/strides in %s", b);
	parse_arr(sh, d->shape, 4); parse_arr(st, d->strides, 4);
	if (!strstr(s, "float16")) die("expected float16 tensors: %s", b);
	free(b);
}
static void *buffer(const tdesc *d) {
	void *b = cai_buffer_create(0 /* float16 */, 4, d->shape, d->strides, err, sizeof err);
	if (!b) die("buffer: %s", err);
	return b;
}
static void func_open(func_t *f, void *model, const char *entry) {
	memset(f, 0, sizeof *f);
	if (use_metal) {
		if (!(f->cml = mtl_open((const char *)model, H, entry_rows(entry), err, sizeof err))) die("metal %s: %s", (const char *)model, err);
		mtl_info(f->cml, f->dx.shape, f->dx.strides, &f->xa, f->dy.shape, f->dy.strides, &f->ya);
		f->T = (int)f->dx.shape[3];
		return;
	}
	if (use_coreml) {
		char path[1024]; snprintf(path, sizeof path, "%s_T%d.mlmodelc", (const char *)model, entry_rows(entry));
		if (!(f->cml = cml_open(path, compute_pref(), err, sizeof err))) die("coreml %s: %s", path, err);
		if (cml_info(f->cml, f->dx.shape, f->dx.strides, &f->xa, f->dy.shape, f->dy.strides, &f->ya)) die("%s: not rank 4", path);
		if (f->dx.shape[1] != H || f->dy.shape[1] != H) die("%s: expected [1, %d, 1, T] (set -H to the model's hidden size)", path, H);
		f->T = (int)f->dx.shape[3];
		return;
	}
	f->fn = cai_function_load(model, entry, err, sizeof err); if (!f->fn) die("function %s: %s", entry, err);
	describe(f->fn, "inputs", &f->dx); describe(f->fn, "outputs", &f->dy);
	if (f->dx.shape[1] != H || f->dy.shape[1] != H) die("%s: expected [1, %d, 1, T] (set -H to the model's hidden size)", entry, H);
	f->T = (int)f->dx.shape[3];
	f->x = buffer(&f->dx); f->y = buffer(&f->dy);
	const char *xn[] = {"x"}, *yn[] = {"y"};
	f->bind = cai_binding_create(f->fn, 1, xn, &f->x, 1, yn, &f->y, 0, NULL, NULL, err, sizeof err);
	if (!f->bind) die("binding %s: %s", entry, err);
	f->xa = cai_buffer_address(f->x); f->ya = cai_buffer_address(f->y);
}
static void func_run(func_t *f) {
	if (use_metal ? mtl_run(f->cml, err, sizeof err) : use_coreml ? cml_run(f->cml, err, sizeof err) : cai_run(1, &f->bind, NULL, err, sizeof err)) die("run: %s", err);
}
static void *out_buffer(func_t *f) {  // a second output-shaped buffer (the all-reduce result)
	if (!use_coreml && !use_metal) return cai_buffer_address(buffer(&f->dy));
	size_t n = (size_t)(f->dy.shape[0] * f->dy.strides[0]) * sizeof(f16);
	void *p = aligned_alloc(16384, (n + 16383) & ~(size_t)16383); memset(p, 0, n); return p;
}
static inline f16 *at(void *base, const tdesc *d, int c, int t) {
	return (f16 *)base + c * d->strides[1] + t * d->strides[3];
}
static void fill_x(func_t *f) {  // deterministic, identical on both nodes; ~unit variance
	uint64_t s = 12345;
	f16 *x = f->xa;
	for (int c = 0; c < H; c++)
		for (int t = 0; t < f->T; t++) {
			s = s * 6364136223846793005ULL + 1442695040888963407ULL;
			*at(x, &f->dx, c, t) = (f16)((((s >> 40) / 16777216.0) * 2 - 1) * 1.7);
		}
}

// ---- RDMA (UC send/recv), TCP side channel ----
typedef struct { uint16_t lid; uint32_t qpn, psn; } qpinfo;
// Apple librdma quirks (UC):
//  - a receive completes with "local length error" unless the message fills the posted buffer exactly, so the
//    receives are posted at the exact message size, with a fresh QP per message size (rdma_qp);
//  - QP -> RTR fails with -ENOMEM once the posted receive buffers total 4 MiB (3.5 MiB works).
typedef struct {
	struct ibv_context *ctx; struct ibv_pd *pd; struct ibv_cq *cq; struct ibv_qp *qp; struct ibv_mr *smr, *rmr;
	uint8_t *sbuf, *rbuf; size_t slot, msg; enum ibv_mtu mtu; uint16_t lid; qpinfo me;
	int pend[RING_MAX], ph, pn;  // received slots not consumed yet (FIFO)
	int sent;                    // the last posted send has completed
} rdma_t;

static void post_recv(rdma_t *r, int i) {
	struct ibv_sge sge = {.addr = (uintptr_t)(r->rbuf + i * r->slot), .length = (uint32_t)r->msg, .lkey = r->rmr->lkey};
	struct ibv_recv_wr wr = {.wr_id = (uint64_t)i, .sg_list = &sge, .num_sge = 1}, *bad;
	if (ibv_post_recv(r->qp, &wr, &bad)) die("ibv_post_recv: %s", strerror(errno));
}
static void rdma_open(rdma_t *r, const char *name, size_t slot) {  // device, buffers, CQ (QPs come per size)
	int n; struct ibv_device **dl = ibv_get_device_list(&n), *dev = NULL;
	for (int i = 0; dl && i < n; i++) if (!strcmp(ibv_get_device_name(dl[i]), name)) dev = dl[i];
	if (!dev) die("no RDMA device %s (ibv_devices)", name);
	if (!(r->ctx = ibv_open_device(dev))) die("ibv_open_device %s", name);
	if (!(r->pd = ibv_alloc_pd(r->ctx))) die("ibv_alloc_pd");
	r->slot = (slot + 16383) & ~(size_t)16383;
	r->sbuf = aligned_alloc(16384, r->slot); r->rbuf = aligned_alloc(16384, r->slot * RING);
	memset(r->sbuf, 0, r->slot); memset(r->rbuf, 0, r->slot * RING);
	if (!(r->smr = ibv_reg_mr(r->pd, r->sbuf, r->slot, IBV_ACCESS_LOCAL_WRITE))) die("ibv_reg_mr send");
	if (!(r->rmr = ibv_reg_mr(r->pd, r->rbuf, r->slot * RING, IBV_ACCESS_LOCAL_WRITE))) die("ibv_reg_mr recv");
	if (!(r->cq = ibv_create_cq(r->ctx, RING + 32, NULL, NULL, 0))) die("ibv_create_cq");
	struct ibv_port_attr pa;
	if (ibv_query_port(r->ctx, 1, &pa)) die("ibv_query_port");
	if (pa.state != IBV_PORT_ACTIVE) die("%s port is not active", name);
	r->lid = pa.lid;
	r->mtu = getenv("TP2_MTU") ? (enum ibv_mtu)atoi(getenv("TP2_MTU")) : IBV_MTU_1024;  // ibv_uc_pingpong's default
	printf("%s: port active_mtu %d, using %d; %d receive slots of up to %zu KB\n", name, 128 << pa.active_mtu,
	       128 << r->mtu, RING, r->slot / 1024);
	srand48(getpid() * now_us());
}
static void barrier(int fd);
static void xfer(int fd, void *in, const void *out, size_t n);
// A fresh UC QP whose receives are posted at exactly `msg` bytes, connected to the peer's (both sides call this).
static void rdma_qp(rdma_t *r, int fd, size_t msg) {
	if (use_jaccl) { barrier(fd); return; }  // JACCL owns its connections
	if (msg > r->slot) die("message %zu KB > slot %zu KB", msg >> 10, r->slot >> 10);
	if (msg * RING >= (4u << 20)) die("%d receives x %zu KB >= 4 MiB: RTR would fail (-ENOMEM)", RING, msg >> 10);
	if (r->qp) {
		ibv_destroy_qp(r->qp);
		struct ibv_wc wc[16]; while (ibv_poll_cq(r->cq, 16, wc) > 0) {}
	}
	r->msg = msg; r->ph = r->pn = 0;
	struct ibv_qp_init_attr ia = {.send_cq = r->cq, .recv_cq = r->cq, .qp_type = IBV_QPT_UC,
		.cap = {.max_send_wr = 8, .max_recv_wr = RING, .max_send_sge = 1, .max_recv_sge = 1}};
	if (!(r->qp = ibv_create_qp(r->pd, &ia))) die("ibv_create_qp: %s", strerror(errno));
	struct ibv_qp_attr a = {.qp_state = IBV_QPS_INIT, .pkey_index = 0, .port_num = 1, .qp_access_flags = 0};
	if (ibv_modify_qp(r->qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
		die("QP -> INIT");
	for (int i = 0; i < RING; i++) post_recv(r, i);
	r->me = (qpinfo){.lid = r->lid, .qpn = r->qp->qp_num, .psn = (uint32_t)(lrand48() & 0xffffff)};
	qpinfo rem; xfer(fd, &rem, &r->me, sizeof rem);
	a = (struct ibv_qp_attr){.qp_state = IBV_QPS_RTR, .path_mtu = r->mtu, .dest_qp_num = rem.qpn, .rq_psn = rem.psn,
		.ah_attr = {.is_global = 0, .dlid = rem.lid, .sl = 0, .src_path_bits = 0, .port_num = 1}};
	int rc = ibv_modify_qp(r->qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN);
	if (rc) die("QP -> RTR: %s (mtu %d, dlid 0x%x)", strerror(rc), 128 << r->mtu, rem.lid);
	a = (struct ibv_qp_attr){.qp_state = IBV_QPS_RTS, .sq_psn = r->me.psn};
	if (ibv_modify_qp(r->qp, &a, IBV_QP_STATE | IBV_QP_SQ_PSN)) die("QP -> RTS");
	barrier(fd);  // both QPs ready (receives posted) before anyone sends
}
static void post_send_msg(rdma_t *r, size_t bytes) {  // send `bytes` from sbuf; poll_link sets r->sent
	struct ibv_sge sge = {.addr = (uintptr_t)r->sbuf, .length = (uint32_t)bytes, .lkey = r->smr->lkey};
	struct ibv_send_wr wr = {.wr_id = SEND_ID, .sg_list = &sge, .num_sge = 1, .opcode = IBV_WR_SEND,
		.send_flags = IBV_SEND_SIGNALED}, *bad;
	r->sent = 0;
	if (ibv_post_send(r->qp, &wr, &bad)) die("ibv_post_send: %s", strerror(errno));
}
static int poll_link(rdma_t *r, size_t bytes) {  // one CQ poll: notes send completions, queues received slots
	struct ibv_wc wc[8]; int n = ibv_poll_cq(r->cq, 8, wc);
	if (n < 0) die("ibv_poll_cq");
	for (int i = 0; i < n; i++) {
		if (wc[i].status != IBV_WC_SUCCESS) die("completion error: %s", ibv_wc_status_str(wc[i].status));
		if (wc[i].wr_id == SEND_ID) { r->sent = 1; continue; }
		if (wc[i].byte_len != bytes) die("got %u bytes, expected %zu", wc[i].byte_len, bytes);
		r->pend[(r->ph + r->pn++) % RING] = (int)wc[i].wr_id;
	}
	return n;
}
static int take_recv(rdma_t *r) { int s = r->pend[r->ph]; r->ph = (r->ph + 1) % RING; r->pn--; return s; }
// Send `bytes` from sbuf, return the slot holding the peer's message (FIFO; the peer may already be one ahead).
static int exchange(rdma_t *r, size_t bytes) {
	post_send_msg(r, bytes);
	double t0 = now_us();
	while (!r->sent || !r->pn)
		if (!poll_link(r, bytes) && now_us() - t0 > 5e6) die("RDMA exchange timed out (5 s): peer gone or message lost (UC)");
	return take_recv(r);
}
// y (model layout) -> pack -> exchange -> out = mine + peer's (model layout). Identical result on both nodes.
static void allreduce_raw(rdma_t *r, void *y, const tdesc *d, int T, void *o) {
	if (use_jaccl) {  // pack -> JACCL all_sum (sum computed by JACCL) -> unpack
		f16 *a = jbuf_in, *b = jbuf_out;
		for (int c = 0; c < H; c++) for (int t = 0; t < T; t++) a[c * T + t] = *at(y, d, c, t);
		jac_all_sum_f16(a, b, (size_t)H * T * sizeof(f16));
		for (int c = 0; c < H; c++) for (int t = 0; t < T; t++) *at(o, d, c, t) = b[c * T + t];
		return;
	}
	f16 *s = (f16 *)r->sbuf;
	for (int c = 0; c < H; c++) for (int t = 0; t < T; t++) s[c * T + t] = *at(y, d, c, t);
	int slot = exchange(r, (size_t)H * T * sizeof(f16));
	f16 *p = (f16 *)(r->rbuf + slot * r->slot);
	for (int c = 0; c < H; c++)
		for (int t = 0; t < T; t++) *at(o, d, c, t) = (f16)((float)s[c * T + t] + (float)p[c * T + t]);
	post_recv(r, slot);
}
static void allreduce(rdma_t *r, func_t *f, void *out) { allreduce_raw(r, f->ya, &f->dy, f->T, out); }

// ---- star (-S): the hub (node 0) holds one link per leaf; every node ends with the same total ----
#define MAXL 8
static int star = 0, myrank = 0, nlinks = 0;
static rdma_t links[MAXL];
static int lfd[MAXL], lrank[MAXL];   // per link: TCP side channel and the rank at its far end (hub: the leaves; leaf: 0)
static int ordn, ordr[MAXL];          // the hub's link order (leaf ranks), known to every node: the summation order
// y (model layout) -> out = node 0's partial + each leaf's, in the hub's link order (model layout).
// raw: transport only (no pack / sum / unpack), for timing the bare star exchange.
// Model layout <-> packed [H][T], row by row (the model's T axis is contiguous; rows may be padded).
static void pack_rows(f16 *dst, const void *y, const tdesc *d, int T) {
	if (d->strides[3] != 1) { for (int c = 0; c < H; c++) for (int t = 0; t < T; t++) dst[c * T + t] = *at((void *)y, d, c, t); return; }
	if (d->strides[1] == T) { memcpy(dst, y, (size_t)H * T * sizeof(f16)); return; }
	for (int c = 0; c < H; c++) memcpy(dst + (size_t)c * T, (const f16 *)y + c * d->strides[1], T * sizeof(f16));
}
static void unpack_rows(void *o, const tdesc *d, const f16 *src, int T) {
	if (d->strides[3] != 1) { for (int c = 0; c < H; c++) for (int t = 0; t < T; t++) *at(o, d, c, t) = src[c * T + t]; return; }
	if (d->strides[1] == T) { memcpy(o, src, (size_t)H * T * sizeof(f16)); return; }
	for (int c = 0; c < H; c++) memcpy((f16 *)o + c * d->strides[1], src + (size_t)c * T, T * sizeof(f16));
}
static void allreduce_star(void *y, const tdesc *d, int T, void *o, int raw) {
	size_t bytes = (size_t)H * T * sizeof(f16);
	if (myrank != 0) {  // leaf: partial -> hub, total <- hub
		rdma_t *r = &links[0];
		if (!raw) pack_rows((f16 *)r->sbuf, y, d, T);
		int slot = exchange(r, bytes);
		if (!raw) unpack_rows(o, d, (f16 *)(r->rbuf + slot * r->slot), T);
		post_recv(r, slot);
		return;
	}
	int slot[MAXL]; f16 *p[MAXL]; double t0 = now_us();
	for (int i = 0; i < nlinks; i++) {  // every leaf's partial
		while (!links[i].pn)
			if (!poll_link(&links[i], bytes) && now_us() - t0 > 5e6) die("star: no partial from node %d in 5 s", lrank[i]);
		slot[i] = take_recv(&links[i]); p[i] = (f16 *)(links[i].rbuf + slot[i] * links[i].slot);
	}
	if (!raw) {  // total = own + each leaf's in link order (fp32), packed into link 0's send buffer, copied to the rest
		f16 *q = (f16 *)links[0].sbuf;
		const f16 *mine = y;
		if (d->strides[3] != 1 || d->strides[1] != T) {  // padded model rows: pack own partial first
			static f16 *own; static size_t ownn;
			if (ownn < bytes) { free(own); own = malloc(bytes); ownn = bytes; }
			pack_rows(own, y, d, T); mine = own;
		}
		size_t n = (size_t)H * T;
		if (nlinks == 2) {
			const f16 *a = p[0], *b = p[1];
			for (size_t k = 0; k < n; k++) q[k] = (f16)((float)mine[k] + (float)a[k] + (float)b[k]);
		} else {
			for (size_t k = 0; k < n; k++) {
				float s = (float)mine[k];
				for (int i = 0; i < nlinks; i++) s += (float)p[i][k];
				q[k] = (f16)s;
			}
		}
		for (int i = 1; i < nlinks; i++) memcpy(links[i].sbuf, q, bytes);
		unpack_rows(o, d, q, T);
	}
	for (int i = 0; i < nlinks; i++) { post_recv(&links[i], slot[i]); post_send_msg(&links[i], bytes); }
	t0 = now_us();
	for (int i = 0; i < nlinks; i++)
		while (!links[i].sent)
			if (!poll_link(&links[i], bytes) && now_us() - t0 > 5e6) die("star: send to node %d did not complete", lrank[i]);
}
static void fill(f16 *p, int n, uint64_t s) {
	for (int i = 0; i < n; i++) {
		s = s * 6364136223846793005ULL + 1442695040888963407ULL;
		p[i] = (f16)((((s >> 40) / 16777216.0) * 2 - 1) * 1.7);
	}
}
static int entry_rows(const char *e) { return atoi(e[0] == 'd' || e[0] == 'p' ? e + 1 : e); }

static int tcp_open(const char *peer, int port) {
	int fd;
	if (!peer) {
		int l = socket(AF_INET, SOCK_STREAM, 0), one = 1;
		setsockopt(l, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
		struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons(port), .sin_addr.s_addr = INADDR_ANY};
		if (bind(l, (void *)&a, sizeof a) || listen(l, 1)) die("listen on %d: %s", port, strerror(errno));
		printf("waiting for node 0 on TCP port %d\n", port); fflush(stdout);
		if ((fd = accept(l, NULL, NULL)) < 0) die("accept");
		close(l);
	} else {
		struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons(port)};
		if (inet_pton(AF_INET, peer, &a.sin_addr) != 1) die("peer must be an IPv4 address: %s", peer);
		for (int i = 0;; i++) {
			fd = socket(AF_INET, SOCK_STREAM, 0);
			if (!connect(fd, (void *)&a, sizeof a)) break;
			close(fd);
			if (i > 600) die("connect %s:%d: %s", peer, port, strerror(errno));
			usleep(100000);
		}
	}
	int one = 1; setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
	return fd;
}
static void xfer(int fd, void *in, const void *out, size_t n) {  // send n bytes, receive n bytes
	if (write(fd, out, n) != (ssize_t)n) die("tcp write");
	for (size_t got = 0; got < n;) {
		ssize_t k = read(fd, (char *)in + got, n - got);
		if (k <= 0) die("tcp read (peer exited?)");
		got += k;
	}
}
static void barrier(int fd) { char a = 1, b; xfer(fd, &b, &a, 1); }

// ---- stats ----
typedef struct { double med, p10, p90, mean; } stats;
static int cmpd(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); }
static stats summarize(double *v, int n) {
	double m = 0; for (int i = 0; i < n; i++) m += v[i];
	qsort(v, n, sizeof *v, cmpd);
	return (stats){v[n / 2], v[n / 10], v[n * 9 / 10], m / n};
}

// ---- star driver (-S) ----
static void barrier_all(void) { for (int i = 0; i < nlinks; i++) barrier(lfd[i]); }
static void qp_all(size_t bytes) { for (int i = 0; i < nlinks; i++) rdma_qp(&links[i], lfd[i], bytes); }
// Hub: collect every leaf's stats (and one value each) and return them with its own first; leaves send theirs.
static void gather(stats st[4], double v, stats all[][4], double *vall) {
	stats junk[4]; double jv;
	if (myrank != 0) { xfer(lfd[0], junk, st, sizeof junk); xfer(lfd[0], &jv, &v, sizeof v); return; }
	memcpy(all[0], st, sizeof junk); vall[0] = v;
	for (int i = 0; i < nlinks; i++) { xfer(lfd[i], all[1 + i], st, sizeof junk); xfer(lfd[i], &vall[1 + i], &v, sizeof v); }
}
static void print_row(const char *name, stats all[][4], int ph) {
	printf("  %-18s", name);
	for (int k = 0; k <= nlinks; k++)
		printf("  node%d %7.1f / %7.1f / %7.1f", k ? lrank[k - 1] : 0, all[k][ph].med, all[k][ph].p10, all[k][ph].p90);
	printf("\n");
}
static int star_main(char *devs, char *peers, const char *pkg, const char *full, const char *entries, int iters,
                     int port, int aronly) {
	int maxT = 64;
	if (aronly) {
		char l[256]; snprintf(l, sizeof l, "%s", entries); maxT = 1;
		for (char *sv, *e = strtok_r(l, ",", &sv); e; e = strtok_r(NULL, ",", &sv))
			if (entry_rows(e) > maxT) maxT = entry_rows(e);
	}
	size_t slot = (size_t)H * maxT * sizeof(f16);
	int32_t ord[MAXL + 1] = {0}, junk[MAXL + 1] = {0};
	if (myrank == 0) {  // hub: one device + leaf address per link, in the order given
		char *s1, *s2, *d = strtok_r(devs, ",", &s1), *p = strtok_r(peers, ",", &s2);
		for (; d && p; d = strtok_r(NULL, ",", &s1), p = strtok_r(NULL, ",", &s2)) {
			if (nlinks == MAXL) die("-S: at most %d leaves", MAXL);
			rdma_open(&links[nlinks], d, slot);
			lfd[nlinks] = tcp_open(p, port);
			int32_t me = 0, r; xfer(lfd[nlinks], &r, &me, sizeof r);
			lrank[nlinks] = r;
			printf("link %d: %s <-> node %d (%s)\n", nlinks, d, r, p);
			nlinks++;
		}
		if (d || p || !nlinks) die("-S hub: give one -d device per -p leaf address (comma-separated)");
		ord[0] = nlinks; for (int i = 0; i < nlinks; i++) ord[1 + i] = lrank[i];
		for (int i = 0; i < nlinks; i++) xfer(lfd[i], junk, ord, sizeof ord);
	} else {  // leaf: one link, to the hub
		rdma_open(&links[0], devs, slot);
		lfd[0] = tcp_open(NULL, port);
		int32_t me = myrank, h; xfer(lfd[0], &h, &me, sizeof h);
		xfer(lfd[0], ord, junk, sizeof ord);
		nlinks = 1; lrank[0] = 0;
	}
	ordn = ord[0]; for (int i = 0; i < ordn; i++) ordr[i] = ord[1 + i];
	printf("star: node %d of %d (%s), summation order node 0", myrank, ordn + 1, myrank ? "leaf" : "hub");
	for (int i = 0; i < ordn; i++) printf(" + node %d", ordr[i]);
	printf("\n"); fflush(stdout);
	stats all[MAXL + 1][4]; double vall[MAXL + 1];

	if (aronly) {  // the star all-reduce alone, on fixed data; every node checks the total
		double *ex = malloc(sizeof(double) * iters), *ar = malloc(sizeof(double) * iters);
		char l[256]; snprintf(l, sizeof l, "%s", entries);
		for (char *sv, *e = strtok_r(l, ",", &sv); e; e = strtok_r(NULL, ",", &sv)) {
			int T = entry_rows(e), n = H * T; size_t bytes = (size_t)n * sizeof(f16);
			qp_all(bytes);
			tdesc d = {{1, H, 1, T}, {(int64_t)H * T, T, T, 1}};
			f16 *y = malloc(bytes), *o = malloc(bytes), *tmp = malloc(bytes); float *acc = malloc(sizeof(float) * n);
			fill(y, n, 1000 + myrank);
			fill(tmp, n, 1000); for (int i = 0; i < n; i++) acc[i] = (float)tmp[i];  // same order as the hub
			for (int k = 0; k < ordn; k++) { fill(tmp, n, 1000 + ordr[k]); for (int i = 0; i < n; i++) acc[i] += (float)tmp[i]; }
			barrier_all();
			for (int i = 0; i < 50; i++) allreduce_star(y, &d, T, o, 0);  // warm-up
			barrier_all();
			for (int i = 0; i < iters; i++) { double a = now_us(); allreduce_star(y, &d, T, o, 1); ex[i] = now_us() - a; }
			barrier_all();
			for (int i = 0; i < iters; i++) { double a = now_us(); allreduce_star(y, &d, T, o, 0); ar[i] = now_us() - a; }
			double maxd = 0;
			for (int i = 0; i < n; i++) { double dd = (double)(f16)acc[i] - (double)o[i]; if (dd < 0) dd = -dd; if (dd > maxd) maxd = dd; }
			stats st[4] = {summarize(ex, iters), summarize(ar, iters), {0}, {0}};
			gather(st, maxd, all, vall);
			if (myrank == 0) {
				printf("[T=%d] star all-reduce, %zu KB per message (median / p10 / p90 us)\n", T, bytes >> 10);
				print_row("exchange (RDMA)", all, 0); print_row("all-reduce (+sum)", all, 1);
				printf("  check vs the sum of all partials: max |error|");
				for (int k = 0; k <= nlinks; k++) printf(" node%d %g", k ? lrank[k - 1] : 0, vall[k]);
				printf("\n"); fflush(stdout);
			}
			free(y); free(o); free(tmp); free(acc);
		}
		barrier_all();
		return 0;
	}

	double t0 = now_us();
	void *model = (use_coreml || use_metal) ? (void *)pkg : cai_model_load(pkg, compute_pref(), 1, err, sizeof err);
	if (!model) die("load %s: %s", pkg, err);
	void *fmodel = NULL;
	if (full && !(fmodel = (use_coreml || use_metal) ? (void *)full : cai_model_load(full, compute_pref(), 1, err, sizeof err))) die("load %s: %s", full, err);
	printf("packages loaded in %.1f s\n", (now_us() - t0) / 1e6);
	double *ts = malloc(sizeof(double) * iters), *gts = malloc(sizeof(double) * iters);
	char list[256]; snprintf(list, sizeof list, "%s", entries);
	for (char *save, *e = strtok_r(list, ",", &save); e; e = strtok_r(NULL, ",", &save)) {
		func_t f, g; func_open(&f, model, e); fill_x(&f);
		qp_all((size_t)H * f.T * sizeof(f16));
		void *ysum = out_buffer(&f);
		t0 = now_us();
		for (int i = 0; i < 20; i++) func_run(&f);
		printf("[%s] T=%d: shard ready (first calls %.1f s)\n", e, f.T, (now_us() - t0) / 1e6); fflush(stdout);
		stats st[4] = {{0}};  // shard, all-reduce, TP step, shard GPU time (Metal)
		barrier_all();
		for (int ph = 0; ph < 3; ph++) {  // 0 shard, 1 all-reduce, 2 TP step
			barrier_all();
			for (int i = 0; i < iters; i++) {
				double a = now_us();
				if (ph != 1) func_run(&f);
				if (ph == 0 && use_metal) gts[i] = mtl_last_gpu_us();
				if (ph != 0) allreduce_star(f.ya, &f.dy, f.T, ysum, 0);
				ts[i] = now_us() - a;
			}
			st[ph] = summarize(ts, iters);
		}
		if (use_metal) st[3] = summarize(gts, iters);
		barrier_all();
		gather(st, use_metal ? mtl_weight_bytes(f.cml) : 0, all, vall);  // each node's weight bytes per call
		stats single = {0}, gsingle = {0}; double maxd = 0, maxy = 0, se = 0, sy = 0;
		if (fmodel) {  // hub: the total vs the unsplit MLP, then its time on one Mac (the leaves idle)
			func_open(&g, fmodel, e); fill_x(&g);
			for (int i = 0; i < 20; i++) func_run(&g);
			for (int c = 0; c < H; c++)
				for (int t = 0; t < f.T; t++) {
					double a = *at(g.ya, &g.dy, c, t), b = *at(ysum, &f.dy, c, t), dd = a - b;
					if (dd < 0) dd = -dd;
					if (dd > maxd) maxd = dd;
					if ((a < 0 ? -a : a) > maxy) maxy = a < 0 ? -a : a;
					se += dd * dd; sy += a * a;
				}
			for (int i = 0; i < iters; i++) { double a = now_us(); func_run(&g); ts[i] = now_us() - a; if (use_metal) gts[i] = mtl_last_gpu_us(); }
			single = summarize(ts, iters);
			if (use_metal) gsingle = summarize(gts, iters);
		}
		barrier_all();
		if (myrank == 0) {
			printf("[%s] T=%d, %zu KB per message, %d nodes (median / p10 / p90 us)\n", e, f.T,
			       (size_t)H * f.T * sizeof(f16) / 1024, nlinks + 1);
			print_row("shard", all, 0); print_row("all-reduce (star)", all, 1); print_row("TP step", all, 2);
			if (use_metal) {  // actual GB/s: the weight bytes each node reads per call, over its wall and GPU time
				double tot = 0;
				print_row("shard GPU time", all, 3);
				printf("  %-18s", "actual GB/s");
				for (int k = 0; k <= nlinks; k++) {
					tot += vall[k];
					printf("  node%d %3.0f MB: %3.0f call, %3.0f GPU  ", k ? lrank[k - 1] : 0, vall[k] / 1e6,
					       vall[k] / all[k][0].med / 1e3, vall[k] / all[k][3].med / 1e3);
				}
				printf("\n  %-18s  %.0f MB per step in %.1f us: %.0f GB/s\n", "all nodes", tot / 1e6, all[0][2].med,
				       tot / all[0][2].med / 1e3);
			}
			if (fmodel) {
				printf("  %-18s  node0 %7.1f / %7.1f / %7.1f\n", "single (full MLP)", single.med, single.p10, single.p90);
				if (use_metal) {
					double fb = mtl_weight_bytes(g.cml);
					printf("  %-18s  node0 GPU %7.1f us; %.0f MB: %.0f GB/s per call, %.0f GB/s GPU\n", "", gsingle.med,
					       fb / 1e6, fb / single.med / 1e3, fb / gsingle.med / 1e3);
				}
				printf("  TP%d speedup %.2fx over node 0 alone; check sum of shards vs y_full: max |diff| %.4g "
				       "(max |y| %.3g), rel RMS %.2e\n", nlinks + 1, single.med / st[2].med, maxd, maxy,
				       sy > 0 ? __builtin_sqrt(se / sy) : 0);
			}
			fflush(stdout);
		}
	}
	barrier_all();
	return 0;
}

int main(int argc, char **argv) {
	mach_timebase_info(&tb);
	int role = -1, iters = 2000, port = 18600, ch, local = 0, aronly = 0;
	const char *dev = NULL, *peer = NULL, *pkg = NULL, *full = NULL, *entries = "d1,d8,p64";
	while ((ch = getopt(argc, argv, "aB:H:R:lSr:d:p:m:f:e:n:P:")) != -1) switch (ch) {
		case 'a': aronly = 1; break;
		case 'S': star = 1; break;
		case 'l': local = 1; break;
		case 'r': role = atoi(optarg); break;
		case 'd': dev = optarg; break;
		case 'p': peer = optarg; break;
		case 'm': pkg = optarg; break;
		case 'f': full = optarg; break;
		case 'e': entries = optarg; break;
		case 'n': iters = atoi(optarg); break;
		case 'P': port = atoi(optarg); break;
		case 'H': H = atoi(optarg); break;
		case 'R': use_jaccl = !strcmp(optarg, "jaccl"); if (!use_jaccl && strcmp(optarg, "ibv")) die("-R ibv|jaccl"); break;
		case 'B':
			use_coreml = !strcmp(optarg, "coreml"); use_metal = !strcmp(optarg, "metal");
			if (!use_coreml && !use_metal && strcmp(optarg, "coreai")) die("-B coreai|coreml|metal");
			break;
		default: die("usage: see the header of tp2_mlp.c");
	}
	if (local && pkg) {
		setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2", 0);
		printf("local: %s (%s), compute %s, bonded mode %s\n", pkg, use_metal ? "Metal GPU" : use_coreml ? "CoreML" : "Core AI", (const char *[]){"ANE", "GPU", "CPU", "default"}[compute_pref() & 3], getenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE")); fflush(stdout);
		double t = now_us();
		void *m = (use_coreml || use_metal) ? (void *)pkg : cai_model_load(pkg, compute_pref(), 1, err, sizeof err); if (!m) die("load %s: %s", pkg, err);
		printf("  loaded in %.1f s\n", (now_us() - t) / 1e6);
		double *v = malloc(sizeof(double) * iters); char l[256]; snprintf(l, sizeof l, "%s", entries);
		for (char *sv, *e = strtok_r(l, ",", &sv); e; e = strtok_r(NULL, ",", &sv)) {
			func_t f; func_open(&f, m, e); fill_x(&f);
			t = now_us(); func_run(&f); double first = (now_us() - t) / 1e3;
			for (int i = 0; i < 10; i++) func_run(&f);
			double *gv = malloc(sizeof(double) * iters);
			for (int i = 0; i < iters; i++) { double a = now_us(); func_run(&f); v[i] = now_us() - a; if (use_metal) gv[i] = mtl_last_gpu_us(); }
			stats s = summarize(v, iters);
			printf("  [%s] T=%d: first call %.1f ms; median %.1f us (p10 %.1f, p90 %.1f)", e, f.T, first, s.med, s.p10, s.p90);
			if (use_metal) {
				stats g = summarize(gv, iters); double wb = mtl_weight_bytes(f.cml);
				printf("; GPU time %.1f us (p10 %.1f, p90 %.1f)\n      %.1f MB per call: %.0f GB/s per call, %.0f GB/s GPU",
				       g.med, g.p10, g.p90, wb / 1e6, wb / s.med / 1e3, wb / g.med / 1e3);
			}
			printf("\n"); free(gv);
			if (full) {  // same x through the -f model: how far -m's output is from it (e.g. a quantized MLP vs fp16)
				void *fm = (use_coreml || use_metal) ? (void *)full : cai_model_load(full, compute_pref(), 1, err, sizeof err);
				if (!fm) die("load %s: %s", full, err);
				func_t g; func_open(&g, fm, e); fill_x(&g); func_run(&g); func_run(&f);
				double maxd = 0, se = 0, sy = 0;
				for (int c = 0; c < H; c++)
					for (int t = 0; t < f.T; t++) {
						double ref = *at(g.ya, &g.dy, c, t), d = *at(f.ya, &f.dy, c, t) - ref;
						if (d < 0) d = -d;
						if (d > maxd) maxd = d;
						se += d * d; sy += ref * ref;
					}
				printf("      vs %s: max |diff| %.4g, rel RMS %.3e\n", full, maxd, sy > 0 ? __builtin_sqrt(se / sy) : 0);
			}
			fflush(stdout);
		}
		return 0;
	}
	if (role < 0 || (!star && role > 1) || !dev || (!pkg && !aronly) || (role == 0 && !peer))
		die("need -r 0|1 (-S: 0 hub, 1.. leaves) -d DEV, -m PKG (or -a), and -p PEER on node 0");
	if (star && use_jaccl) die("-S uses its own star all-reduce over ibverbs, not -R jaccl");
	if (role != 0) full = NULL;
	setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2", 0);
	if (getenv("TP2_RING")) RING = atoi(getenv("TP2_RING"));
	if (RING < 2 || RING > RING_MAX) die("TP2_RING must be 2..%d", RING_MAX);
	if (aronly && !strcmp(entries, "d1,d8,p64")) entries = "1,8,64";
	if (star) {
		myrank = role;
		if (!aronly && !use_coreml && !use_metal && cai_abi_version() != 1) die("bridge ABI %d != 1", cai_abi_version());
		printf("node %d (%s): %s, %s, %d iterations per phase\n", role, role ? "leaf" : "hub", dev,
		       aronly ? "all-reduce only (no ANE)" : use_metal ? "Metal GPU" : use_coreml ? "CoreML" : "Core AI", iters);
		return star_main((char *)dev, (char *)peer, pkg, full, entries, iters, port, aronly);
	}
	int maxT = 64;
	if (aronly) {
		char l[256]; snprintf(l, sizeof l, "%s", entries); maxT = 1;
		for (char *sv, *e = strtok_r(l, ",", &sv); e; e = strtok_r(NULL, ",", &sv))
			if (entry_rows(e) > maxT) maxT = entry_rows(e);
		printf("node %d: %s, all-reduce only (no ANE), T = %s, %d iterations per phase\n", role, dev, entries, iters);
	} else {
		if (!use_coreml && !use_metal && cai_abi_version() != 1) die("bridge ABI %d != 1", cai_abi_version());
		printf("node %d: %s, %s %s, bonded mode %s, %d iterations per phase\n", role, dev, use_metal ? "Metal GPU" : use_coreml ? "CoreML" : "Core AI package", pkg,
		       getenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE"), iters);
	}

	rdma_t r = {0};
	int fd;
	if (use_jaccl) {  // JACCL: its own RDMA setup; this program keeps only the TCP side channel (barriers, stats)
		char rk[8]; snprintf(rk, sizeof rk, "%d", role); setenv("MLX_RANK", rk, 0);
		if (!getenv("MLX_JACCL_COORDINATOR") || !getenv("MLX_IBV_DEVICES"))
			die("-R jaccl needs MLX_JACCL_COORDINATOR=<rank 0 ip>:<port> and MLX_IBV_DEVICES=<devices.json>");
		size_t cap = ((size_t)H * maxT * sizeof(f16) + 16383) & ~(size_t)16383;
		jbuf_in = aligned_alloc(16384, cap); jbuf_out = aligned_alloc(16384, cap);
		fd = tcp_open(role == 0 ? peer : NULL, port);
		double t = now_us();
		if (jac_init(err, sizeof err)) die("JACCL init: %s", err);
		printf("JACCL group: rank %d of %d (init %.0f ms), coordinator %s\n", jac_rank(), jac_size(), (now_us() - t) / 1e3,
		       getenv("MLX_JACCL_COORDINATOR"));
	} else {
		rdma_open(&r, dev, (size_t)H * maxT * sizeof(f16));  // largest message
		fd = tcp_open(role == 0 ? peer : NULL, port);
	}
	printf("connected to the peer (TCP side channel); one RDMA QP per message size follows\n");

	if (aronly) {  // the TP2 all-reduce alone: both nodes send their T x 4096 fp16 partial at once, then sum
		double *ex = malloc(sizeof(double) * iters), *ar = malloc(sizeof(double) * iters);
		char l[256]; snprintf(l, sizeof l, "%s", entries);
		for (char *sv, *e = strtok_r(l, ",", &sv); e; e = strtok_r(NULL, ",", &sv)) {
			int T = entry_rows(e), n = H * T; size_t bytes = (size_t)n * sizeof(f16);
			rdma_qp(&r, fd, bytes);
			tdesc d = {{1, H, 1, T}, {(int64_t)H * T, T, T, 1}};
			f16 *y = malloc(bytes), *o = malloc(bytes), *yp = malloc(bytes);
			fill(y, n, 1000 + role); fill(yp, n, 1000 + (1 - role));  // the peer's partial, regenerated for the check
			barrier(fd);
			for (int i = 0; i < 50; i++) allreduce_raw(&r, y, &d, T, o);  // warm-up
			barrier(fd);
			for (int i = 0; i < iters; i++) {  // raw exchange: send + receive, no pack / sum
				double a = now_us();
				if (use_jaccl) jac_all_sum_f16(y, o, bytes);  // packed already: the bare collective
				else { int s = exchange(&r, bytes); post_recv(&r, s); }
				ex[i] = now_us() - a;
			}
			barrier(fd);
			for (int i = 0; i < iters; i++) { double a = now_us(); allreduce_raw(&r, y, &d, T, o); ar[i] = now_us() - a; }
			double maxd = 0;
			for (int i = 0; i < n; i++) {
				double dd = (double)(f16)((float)y[i] + (float)yp[i]) - (double)o[i];
				if (dd < 0) dd = -dd;
				if (dd > maxd) maxd = dd;
			}
			stats st[2] = {summarize(ex, iters), summarize(ar, iters)}, ps[2]; double pmax;
			xfer(fd, ps, st, sizeof st); xfer(fd, &pmax, &maxd, sizeof maxd);
			if (role == 0) {
				printf("[T=%d] %zu KB per message each way (median / p10 / p90 us; GB/s each way at the median)\n", T,
				       bytes >> 10);
				const char *nm[2] = {use_jaccl ? "JACCL all_sum (packed)" : "exchange (RDMA)", use_jaccl ? "all-reduce (+pack/unpack)" : "all-reduce (+pack/sum)"};
				for (int k = 0; k < 2; k++)
					printf("  %-24s node0 %7.1f / %7.1f / %7.1f   node1 %7.1f / %7.1f / %7.1f   %5.2f GB/s\n", nm[k],
					       st[k].med, st[k].p10, st[k].p90, ps[k].med, ps[k].p10, ps[k].p90, bytes / st[k].med / 1e3);
				printf("  check y0 + y1: max |error| node0 %g, node1 %g\n", maxd, pmax);
				fflush(stdout);
			}
			free(y); free(o); free(yp);
		}
		barrier(fd);
		return 0;
	}

	double t0 = now_us();
	void *model = (use_coreml || use_metal) ? (void *)pkg : cai_model_load(pkg, compute_pref(), 1, err, sizeof err);
	if (!model) die("load %s: %s", pkg, err);
	void *fmodel = NULL;
	if (full && !(fmodel = (use_coreml || use_metal) ? (void *)full : cai_model_load(full, compute_pref(), 1, err, sizeof err))) die("load %s: %s", full, err);
	printf("packages loaded in %.1f s\n", (now_us() - t0) / 1e6);
	double *ts = malloc(sizeof(double) * iters);

	char list[256]; snprintf(list, sizeof list, "%s", entries);
	for (char *save, *e = strtok_r(list, ",", &save); e; e = strtok_r(NULL, ",", &save)) {
		func_t f, g; func_open(&f, model, e); fill_x(&f);
		rdma_qp(&r, fd, (size_t)H * f.T * sizeof(f16));
		void *ysum_addr = out_buffer(&f);
		t0 = now_us();
		for (int i = 0; i < 20; i++) func_run(&f);  // first call specializes / compiles for the ANE
		printf("[%s] T=%d: shard ready (first calls %.1f s)\n", e, f.T, (now_us() - t0) / 1e6); fflush(stdout);
		stats st[3];
		barrier(fd);
		for (int ph = 0; ph < 3; ph++) {  // 0 shard, 1 allreduce, 2 tp2 step
			barrier(fd);
			for (int i = 0; i < iters; i++) {
				double a = now_us();
				if (ph != 1) func_run(&f);
				if (ph != 0) allreduce(&r, &f, ysum_addr);
				ts[i] = now_us() - a;
			}
			st[ph] = summarize(ts, iters);
		}
		barrier(fd);
		stats peer_st[3]; xfer(fd, peer_st, st, sizeof st);
		stats single = {0}; double maxd = 0, maxy = 0, se = 0, sy = 0;
		if (fmodel) {  // node 0: correctness vs the unsplit MLP, then its time on one Mac (node 1 idles)
			func_open(&g, fmodel, e); fill_x(&g);
			for (int i = 0; i < 20; i++) func_run(&g);
			f16 *yf = g.ya;
			for (int c = 0; c < H; c++)
				for (int t = 0; t < f.T; t++) {
					double a = *at(yf, &g.dy, c, t), b = *at(ysum_addr, &f.dy, c, t), d = a - b;
					if (d < 0) d = -d;
					if (d > maxd) maxd = d;
					if ((a < 0 ? -a : a) > maxy) maxy = a < 0 ? -a : a;
					se += d * d; sy += a * a;
				}
			for (int i = 0; i < iters; i++) { double a = now_us(); func_run(&g); ts[i] = now_us() - a; }
			single = summarize(ts, iters);
		}
		barrier(fd);
		if (role == 0) {
			const char *nm[3] = {"shard (half MLP)", "allreduce", "TP2 step"};
			printf("[%s] T=%d, %zu KB per all-reduce message (median / p10 / p90 us)\n", e, f.T,
			       (size_t)H * f.T * sizeof(f16) / 1024);
			for (int ph = 0; ph < 3; ph++)
				printf("  %-18s node0 %8.1f / %8.1f / %8.1f   node1 %8.1f / %8.1f / %8.1f\n", nm[ph], st[ph].med,
				       st[ph].p10, st[ph].p90, peer_st[ph].med, peer_st[ph].p10, peer_st[ph].p90);
			if (fmodel) {
				printf("  %-18s node0 %8.1f / %8.1f / %8.1f\n", "single (full MLP)", single.med, single.p10,
				       single.p90);
				printf("  TP2 speedup %.2fx over one Mac; check y_tp0+y_tp1 vs y_full: max |diff| %.4g "
				       "(max |y| %.3g), rel RMS %.2e\n", single.med / st[2].med, maxd, maxy,
				       sy > 0 ? __builtin_sqrt(se / sy) : 0);
			}
			fflush(stdout);
		}
	}
	barrier(fd);
	return 0;
}
