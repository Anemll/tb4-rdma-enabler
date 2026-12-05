// Stand-ins for the backends a Mac can't build, so tp2_mlp still links (it then fails cleanly if one is used).
//   -DSTUB_COREAI  no libcoreai_bridge (e.g. an SDK without CoreAI.framework): use -B coreml
//   -DSTUB_JACCL   no MLX JACCL wheel: use the default -R ibv
//   -DSTUB_COREML  no CoreML backend: all-reduce only (-a)
// e.g. on an M1 Max with an Xcode 26 SDK: clang ... tp2_mlp.c coreml_backend.m stubs.c -DSTUB_COREAI -DSTUB_JACCL
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef STUB_COREAI
int32_t cai_abi_version(void) { return 0; }
void *cai_model_load(const char *p, int32_t c, int32_t k, char *e, int32_t cap) { snprintf(e, cap, "built without the Core AI bridge (use -B coreml)"); return NULL; }
void *cai_function_load(void *m, const char *n, char *e, int32_t cap) { snprintf(e, cap, "no Core AI bridge"); return NULL; }
int32_t cai_function_describe(void *f, char *b, int32_t cap) { return 0; }
void *cai_buffer_create(int32_t d, int32_t r, const int64_t *s, const int64_t *st, char *e, int32_t cap) { snprintf(e, cap, "no Core AI bridge"); return NULL; }
void *cai_buffer_address(void *b) { return NULL; }
void *cai_binding_create(void *f, int32_t ni, const char **in, void **ib, int32_t no, const char **on, void **ob,
                         int32_t ns, const char **sn, void **sb, char *e, int32_t cap) { snprintf(e, cap, "no Core AI bridge"); return NULL; }
int32_t cai_run(int32_t n, void **b, double *t, char *e, int32_t cap) { snprintf(e, cap, "no Core AI bridge"); return -1; }
#endif

#ifdef STUB_COREML
void *cml_open(const char *p, int c, char *e, int cap) { snprintf(e, cap, "built without the CoreML backend"); return NULL; }
int cml_info(void *h, int64_t xs[4], int64_t xst[4], void **xa, int64_t ys[4], int64_t yst[4], void **ya) { return -1; }
int cml_run(void *h, char *e, int cap) { snprintf(e, cap, "no CoreML backend"); return -1; }
#endif

#ifdef STUB_JACCL
int jac_init(char *e, int cap) { snprintf(e, cap, "built without JACCL (use -R ibv)"); return -1; }
int jac_rank(void) { return 0; }
int jac_size(void) { return 1; }
void jac_all_sum_f16(const void *in, void *out, size_t n) { (void)in; (void)out; (void)n; }
#endif
