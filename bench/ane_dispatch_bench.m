// ANE per-call latency: Core ML vs private AppleNeuralEngine paths, same model.
//
//   make -C bench          (or see Makefile)
//   bench/ane_dispatch_bench bench/models/tiny.mlmodelc [iters]
//
// Paths timed (median / p10 / p90 of single synchronous calls):
//   coreml            MLModel predictionFromFeatures (CPU+ANE), reused feature provider
//   coreml+backing    same, with preallocated outputBackings
//   ane.evaluate      _ANEInMemoryModel evaluateWithQoS          (private, via aned)
//   ane.direct        _ANEClient doEvaluateDirectWithModel        (private, bypasses aned)
//   ane.*+map         same after mapIOSurfacesWithRequest:cacheInference:YES
//   ane.realtime      _ANEClient evaluateRealTimeWithModel         (if permitted)
//
// Private-API code follows ~/Models/ANE/tools/ane_mil_bench.m.
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <dlfcn.h>
#import <mach/mach_time.h>
#import <objc/message.h>

static mach_timebase_info_data_t tb;
static double us(uint64_t t) { return (double)t * tb.numer / tb.denom / 1e3; }

typedef BOOL (^Call)(void);

static void report(const char *name, int iters, Call call) {
	for (int i = 0; i < 20; i++) {
		if (!call()) { printf("  %-18s FAILED\n", name); return; }
	}
	double *ts = malloc(sizeof(double) * iters);
	for (int i = 0; i < iters; i++) {
		uint64_t s = mach_absolute_time();
		if (!call()) { printf("  %-18s FAILED at iter %d\n", name, i); free(ts); return; }
		ts[i] = us(mach_absolute_time() - s);
	}
	qsort_b(ts, iters, sizeof(double), ^int(const void *a, const void *b) {
		double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y;
	});
	printf("  %-18s median %9.1f us   p10 %9.1f   p90 %9.1f   (n=%d)\n", name,
	       ts[iters / 2], ts[iters / 10], ts[iters * 9 / 10], iters);
	free(ts);
}

static NSUInteger tensorBytes(NSString *type) {
	NSRegularExpression *re = [NSRegularExpression regularExpressionWithPattern:@"tensor<(\\w+), \\[([0-9, ]+)\\]>" options:0 error:nil];
	NSTextCheckingResult *m = [re firstMatchInString:type options:0 range:NSMakeRange(0, type.length)];
	if (!m) return 0;
	NSString *dt = [type substringWithRange:[m rangeAtIndex:1]];
	NSUInteger n = 1;
	for (NSString *d in [[type substringWithRange:[m rangeAtIndex:2]] componentsSeparatedByString:@","]) n *= (NSUInteger)[d integerValue];
	return n * ([dt isEqualToString:@"fp32"] || [dt isEqualToString:@"int32"] ? 4 : [dt isEqualToString:@"fp16"] ? 2 : 1);
}

static IOSurfaceRef surface(NSUInteger bytes) {
	bytes = bytes * 4 + (1 << 20); // ANE pads rows; oversize like ane_mil_bench
	return IOSurfaceCreate((__bridge CFDictionaryRef) @{
		(id)kIOSurfaceWidth : @(bytes), (id)kIOSurfaceHeight : @1, (id)kIOSurfaceBytesPerElement : @1,
		(id)kIOSurfaceBytesPerRow : @(bytes), (id)kIOSurfaceAllocSize : @(bytes), (id)kIOSurfacePixelFormat : @0});
}

static void fillSurface(IOSurfaceRef s) {
	IOSurfaceLock(s, 0, NULL);
	uint16_t *p = IOSurfaceGetBaseAddress(s);
	size_t n = IOSurfaceGetAllocSize(s) / 2;
	for (size_t i = 0; i < n; i++) p[i] = 0x3C00; // fp16 1.0
	IOSurfaceUnlock(s, 0, NULL);
}

static size_t nonzeroBytes(IOSurfaceRef s) {
	IOSurfaceLock(s, kIOSurfaceLockReadOnly, NULL);
	const uint8_t *p = IOSurfaceGetBaseAddress(s);
	size_t n = IOSurfaceGetAllocSize(s), nz = 0;
	for (size_t i = 0; i < n; i++) nz += p[i] != 0;
	IOSurfaceUnlock(s, kIOSurfaceLockReadOnly, NULL);
	return nz;
}

// Print where Core ML places each op (ANE vs CPU), so the Core ML numbers can be trusted.
static void printPlacement(NSURL *url, MLModelConfiguration *cfg) {
	dispatch_semaphore_t sem = dispatch_semaphore_create(0);
	[MLComputePlan loadContentsOfURL:url configuration:cfg completionHandler:^(MLComputePlan *plan, NSError *err) {
		if (!plan) { printf("  placement: n/a (%s)\n", err.localizedDescription.UTF8String); dispatch_semaphore_signal(sem); return; }
		NSMutableDictionary<NSString *, NSNumber *> *count = [NSMutableDictionary dictionary];
		MLModelStructureProgramFunction *fn = plan.modelStructure.program.functions[@"main"];
		for (MLModelStructureProgramOperation *op in fn.block.operations) {
			if ([op.operatorName hasPrefix:@"const"]) continue;
			id<MLComputeDeviceProtocol> dev = [plan computeDeviceUsageForMLProgramOperation:op].preferredComputeDevice;
			NSString *k = [dev isKindOfClass:MLNeuralEngineComputeDevice.class] ? @"ANE"
			            : [dev isKindOfClass:MLGPUComputeDevice.class] ? @"GPU" : dev ? @"CPU" : @"none";
			count[k] = @(count[k].intValue + 1);
		}
		printf("  coreml placement:  %s\n", [[count description] stringByReplacingOccurrencesOfString:@"\n" withString:@" "].UTF8String);
		dispatch_semaphore_signal(sem);
	}];
	dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
}

static void benchCoreML(NSURL *url, int iters) {
	NSError *e = nil;
	MLModelConfiguration *cfg = [MLModelConfiguration new];
	cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
	printPlacement(url, cfg);
	MLModel *m = [MLModel modelWithContentsOfURL:url configuration:cfg error:&e];
	if (!m) { printf("  coreml load failed: %s\n", e.description.UTF8String); return; }
	MLFeatureDescription *in = m.modelDescription.inputDescriptionsByName.allValues.firstObject;
	MLFeatureDescription *out = m.modelDescription.outputDescriptionsByName.allValues.firstObject;
	MLMultiArray *x = [[MLMultiArray alloc] initWithShape:in.multiArrayConstraint.shape dataType:MLMultiArrayDataTypeFloat16 error:&e];
	for (NSInteger i = 0; i < x.count; i++) x[i] = @1.0;
	MLDictionaryFeatureProvider *fp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{in.name : x} error:&e];

	report("coreml", iters, ^BOOL {
		@autoreleasepool { return [m predictionFromFeatures:fp error:nil] != nil; }
	});

	NSArray *oshape = out.multiArrayConstraint.shape.count ? out.multiArrayConstraint.shape : in.multiArrayConstraint.shape;
	MLMultiArray *y = [[MLMultiArray alloc] initWithShape:oshape dataType:MLMultiArrayDataTypeFloat16 error:&e];
	MLPredictionOptions *po = [MLPredictionOptions new];
	po.outputBackings = @{out.name : y};
	report("coreml+backing", iters, ^BOOL {
		@autoreleasepool { return [m predictionFromFeatures:fp options:po error:nil] != nil; }
	});
}

static void benchPrivate(NSString *dir, int iters) {
	NSError *e = nil;
	NSString *mil = [NSString stringWithContentsOfFile:[dir stringByAppendingPathComponent:@"model.mil"] encoding:NSUTF8StringEncoding error:&e];
	NSData *wb = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"weights/weight.bin"]];
	if (!mil) { printf("  cannot read model.mil\n"); return; }

	NSRegularExpression *sig = [NSRegularExpression regularExpressionWithPattern:@"func main<\\w+>\\((.*)\\) \\{" options:0 error:nil];
	NSString *params = [mil substringWithRange:[[sig firstMatchInString:mil options:0 range:NSMakeRange(0, mil.length)] rangeAtIndex:1]];
	NSMutableArray *inBytes = [NSMutableArray array], *outBytes = [NSMutableArray array];
	NSRegularExpression *tre = [NSRegularExpression regularExpressionWithPattern:@"tensor<\\w+, \\[[0-9, ]+\\]> \\w+" options:0 error:nil];
	for (NSTextCheckingResult *m in [tre matchesInString:params options:0 range:NSMakeRange(0, params.length)])
		[inBytes addObject:@(tensorBytes([params substringWithRange:m.range]))];
	NSRegularExpression *ore = [NSRegularExpression regularExpressionWithPattern:@"\\} -> \\(([^)]*)\\);" options:0 error:nil];
	NSString *outs = [mil substringWithRange:[[ore firstMatchInString:mil options:0 range:NSMakeRange(0, mil.length)] rangeAtIndex:1]];
	for (NSString *name in [outs componentsSeparatedByString:@", "]) {
		NSString *pat = [NSString stringWithFormat:@"(tensor<\\w+, \\[[0-9, ]+\\]>) %@ = ", name];
		NSRegularExpression *dre = [NSRegularExpression regularExpressionWithPattern:pat options:0 error:nil];
		[outBytes addObject:@(tensorBytes([mil substringWithRange:[[dre firstMatchInString:mil options:0 range:NSMakeRange(0, mil.length)] rangeAtIndex:1]]))];
	}

	Class D = NSClassFromString(@"_ANEInMemoryModelDescriptor"), I = NSClassFromString(@"_ANEInMemoryModel");
	Class AR = NSClassFromString(@"_ANERequest"), AIO = NSClassFromString(@"_ANEIOSurfaceObject");
	Class C = NSClassFromString(@"_ANEClient");
	NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
	NSDictionary *weights = wb ? @{@"@model_path/weights/weight.bin" : @{@"offset" : @0, @"data" : wb}} : @{};
	id desc = ((id(*)(Class, SEL, id, id, id))objc_msgSend)(D, @selector(modelWithMILText:weights:optionsPlist:), milData, weights, nil);
	id mdl = ((id(*)(Class, SEL, id))objc_msgSend)(I, @selector(inMemoryModelWithDescriptor:), desc);
	if (!mdl) { printf("  _ANEInMemoryModel: no model\n"); return; }

	NSString *hx = ((id(*)(id, SEL))objc_msgSend)(mdl, @selector(hexStringIdentifier));
	NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
	NSFileManager *fm = NSFileManager.defaultManager;
	[fm createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
	[milData writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];
	if (wb) [wb writeToFile:[td stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];

	uint64_t t0 = mach_absolute_time();
	if (!((BOOL(*)(id, SEL, unsigned, id, NSError **))objc_msgSend)(mdl, @selector(compileWithQoS:options:error:), 0, @{}, &e)) {
		printf("  compile failed: %s\n", e.description.UTF8String); return;
	}
	if (!((BOOL(*)(id, SEL, unsigned, id, NSError **))objc_msgSend)(mdl, @selector(loadWithQoS:options:error:), 0, @{}, &e)) {
		printf("  load failed: %s\n", e.description.UTF8String); return;
	}
	printf("  (private compile+load %.0f ms)\n", us(mach_absolute_time() - t0) / 1e3);

	NSMutableArray *ins = [NSMutableArray array], *outsObj = [NSMutableArray array], *ii = [NSMutableArray array], *oi = [NSMutableArray array];
	IOSurfaceRef outSurf = NULL;
	for (NSUInteger k = 0; k < inBytes.count; k++) {
		IOSurfaceRef s = surface([inBytes[k] unsignedIntegerValue]);
		fillSurface(s);
		[ins addObject:((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(AIO, @selector(objectWithIOSurface:), s)];
		[ii addObject:@(k)];
	}
	for (NSUInteger k = 0; k < outBytes.count; k++) {
		IOSurfaceRef s = surface([outBytes[k] unsignedIntegerValue]);
		if (!outSurf) outSurf = s;
		[outsObj addObject:((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(AIO, @selector(objectWithIOSurface:), s)];
		[oi addObject:@(k)];
	}
	id req = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(AR,
		@selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:), ins, ii, outsObj, oi, nil, nil, @0);

	id client = ((id(*)(Class, SEL))objc_msgSend)(C, @selector(sharedConnection));
	id aneModel = ((id(*)(id, SEL))objc_msgSend)(mdl, @selector(model));

	Call evaluate = ^BOOL {
		NSError *err = nil;
		return ((BOOL(*)(id, SEL, unsigned, id, id, NSError **))objc_msgSend)(mdl, @selector(evaluateWithQoS:options:request:error:), 0, @{}, req, &err);
	};
	Call direct = ^BOOL {
		NSError *err = nil;
		return ((BOOL(*)(id, SEL, id, id, id, unsigned, NSError **))objc_msgSend)(client,
			@selector(doEvaluateDirectWithModel:options:request:qos:error:), aneModel, @{}, req, 0, &err);
	};

	report("ane.evaluate", iters, evaluate);
	printf("    output nonzero bytes: %zu\n", nonzeroBytes(outSurf));
	report("ane.direct", iters, direct);

	NSError *me = nil;
	BOOL mapped = ((BOOL(*)(id, SEL, id, BOOL, NSError **))objc_msgSend)(mdl, @selector(mapIOSurfacesWithRequest:cacheInference:error:), req, YES, &me);
	if (mapped) {
		report("ane.evaluate+map", iters, evaluate);
		report("ane.direct+map", iters, direct);
	} else {
		printf("  mapIOSurfaces failed: %s\n", me.description.UTF8String);
	}

	@try {
		NSError *re = nil;
		((void (*)(id, SEL))objc_msgSend)(client, @selector(beginRealTimeTask));
		BOOL ok = ((BOOL(*)(id, SEL, id, id, unsigned, NSError **))objc_msgSend)(client, @selector(loadRealTimeModel:options:qos:error:), aneModel, @{}, 0, &re);
		if (ok) {
			report("ane.realtime", iters, ^BOOL {
				NSError *err = nil;
				return ((BOOL(*)(id, SEL, id, id, id, NSError **))objc_msgSend)(client,
					@selector(evaluateRealTimeWithModel:options:request:error:), aneModel, @{}, req, &err);
			});
			((BOOL(*)(id, SEL, id, id, unsigned, NSError **))objc_msgSend)(client, @selector(unloadRealTimeModel:options:qos:error:), aneModel, @{}, 0, &re);
		} else {
			printf("  ane.realtime       not available: %s\n", re.localizedDescription.UTF8String ?: "load failed");
		}
		((void (*)(id, SEL))objc_msgSend)(client, @selector(endRealTimeTask));
	} @catch (NSException *ex) {
		printf("  ane.realtime       exception: %s\n", ex.reason.UTF8String);
	}

	if (mapped) ((void (*)(id, SEL, id))objc_msgSend)(mdl, @selector(unmapIOSurfacesWithRequest:), req);
	((BOOL(*)(id, SEL, unsigned, NSError **))objc_msgSend)(mdl, @selector(unloadWithQoS:error:), 0, &e);
	[fm removeItemAtPath:td error:nil];
}

int main(int argc, char *argv[]) {
	@autoreleasepool {
		mach_timebase_info(&tb);
		dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
		if (argc < 2) { fprintf(stderr, "usage: %s model.mlmodelc [iters]\n", argv[0]); return 1; }
		NSString *dir = [NSString stringWithUTF8String:argv[1]];
		int iters = argc > 2 ? atoi(argv[2]) : 2000;
		printf("== %s\n", dir.lastPathComponent.UTF8String);
		benchCoreML([NSURL fileURLWithPath:dir], iters);
		benchPrivate(dir, iters);
	}
	return 0;
}
