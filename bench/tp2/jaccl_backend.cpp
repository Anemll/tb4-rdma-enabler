// JACCL all-reduce backend for tp2_mlp (-R jaccl): a C ABI over Apple's JACCL library (libjaccl.dylib, shipped in
// the MLX wheel: mlx/lib + mlx/include/mlx/distributed/jaccl/lib). jaccl::init reads its configuration from the
// environment: MLX_RANK, MLX_JACCL_COORDINATOR (rank 0's ip:port) and MLX_IBV_DEVICES (path of a JSON file with the
// RDMA device matrix, e.g. [[null, "rdma_en3"], ["rdma_en2", null]]).
#include <cstdio>
#include <exception>
#include <memory>

#include "jaccl/jaccl.h"

static std::shared_ptr<jaccl::Group> g;

extern "C" int jac_init(char *err, int cap) {
	try {
		g = jaccl::init(true);
	} catch (const std::exception &e) {
		snprintf(err, cap, "%s", e.what());
		return 1;
	}
	if (!g) {
		snprintf(err, cap, "jaccl::init returned no group (MLX_RANK / MLX_JACCL_COORDINATOR / MLX_IBV_DEVICES?)");
		return 1;
	}
	return 0;
}
extern "C" int jac_rank(void) { return g->rank(); }
extern "C" int jac_size(void) { return g->size(); }
extern "C" void jac_all_sum_f16(const void *in, void *out, size_t n_bytes) {
	g->all_sum(in, out, n_bytes, jaccl::Float16);
}
extern "C" void jac_barrier(void) { g->barrier(); }
