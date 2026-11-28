// CoreML backend for tp2_mlp (C ABI): one compiled model with one fp16 input x and one fp16 output y, run with a
// reused input array and a preallocated output backing (the fastest public path in bench/ane_dispatch_bench).
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <stdint.h>
#include <stdio.h>

@interface CMLFn : NSObject
@property MLModel *model;
@property MLMultiArray *x, *y;
@property id<MLFeatureProvider> fp;
@property MLPredictionOptions *po;
@end
@implementation CMLFn
@end

static void seterr(char *err, int cap, NSString *s) { snprintf(err, cap, "%s", s.UTF8String); }

// compute: 0 CPU + neural engine, 1 CPU + GPU, 2 CPU only, 3 all
void *cml_open(const char *path, int compute, char *err, int cap) {
	@autoreleasepool {
		NSError *e = nil;
		MLModelConfiguration *cfg = [MLModelConfiguration new];
		cfg.computeUnits = compute == 1 ? MLComputeUnitsCPUAndGPU : compute == 2 ? MLComputeUnitsCPUOnly
		                 : compute == 3 ? MLComputeUnitsAll : MLComputeUnitsCPUAndNeuralEngine;
		MLModel *m = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:@(path)] configuration:cfg error:&e];
		if (!m) { seterr(err, cap, e.description ?: @"load failed"); return NULL; }
		MLFeatureDescription *in = m.modelDescription.inputDescriptionsByName.allValues.firstObject;
		MLFeatureDescription *out = m.modelDescription.outputDescriptionsByName.allValues.firstObject;
		CMLFn *f = [CMLFn new];
		f.model = m;
		f.x = [[MLMultiArray alloc] initWithShape:in.multiArrayConstraint.shape dataType:MLMultiArrayDataTypeFloat16 error:&e];
		NSArray *os = out.multiArrayConstraint.shape.count ? out.multiArrayConstraint.shape : in.multiArrayConstraint.shape;
		f.y = [[MLMultiArray alloc] initWithShape:os dataType:MLMultiArrayDataTypeFloat16 error:&e];
		if (!f.x || !f.y) { seterr(err, cap, e.description ?: @"array alloc failed"); return NULL; }
		f.fp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{in.name : f.x} error:&e];
		f.po = [MLPredictionOptions new];
		f.po.outputBackings = @{out.name : f.y};
		return (__bridge_retained void *)f;
	}
}

static void info(MLMultiArray *a, int64_t shape[4], int64_t strides[4], void **addr) {
	for (int i = 0; i < 4; i++) { shape[i] = a.shape[i].longLongValue; strides[i] = a.strides[i].longLongValue; }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
	*addr = a.dataPointer;
#pragma clang diagnostic pop
}

int cml_info(void *h, int64_t xs[4], int64_t xst[4], void **xa, int64_t ys[4], int64_t yst[4], void **ya) {
	CMLFn *f = (__bridge CMLFn *)h;
	if (f.x.shape.count != 4 || f.y.shape.count != 4) return -1;
	info(f.x, xs, xst, xa); info(f.y, ys, yst, ya);
	return 0;
}

int cml_run(void *h, char *err, int cap) {
	@autoreleasepool {
		CMLFn *f = (__bridge CMLFn *)h;
		NSError *e = nil;
		if (![f.model predictionFromFeatures:f.fp options:f.po error:&e]) { seterr(err, cap, e.description ?: @"predict failed"); return 1; }
		return 0;
	}
}
