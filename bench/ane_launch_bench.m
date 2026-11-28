// Private ANE launch options on this OS (AppleNeuralEngine.framework), one model:
//   - QoS levels from _ANEQoSMapper, evaluate via aned vs direct, IOSurface mapping
//   - evaluate option keys (kANEF*) one at a time
//   - compile option kANEFDisableBondedNetworksKey (non-bonded program) with --nonbonded
//   - hardware execution time from _ANEPerformanceStats (wall time vs ANE time = host / firmware overhead)
// Each row zeroes the output first and checks it was written, so an option that silently skips work shows up.
//   xcrun clang -O2 -fobjc-arc -framework Foundation -framework IOSurface -o ane_launch_bench ane_launch_bench.m
//   ./ane_launch_bench model.mlmodelc [iters] [--nonbonded]      (CoreML-compiled MIL + weights)
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <dlfcn.h>
#import <mach/mach_time.h>
#import <objc/message.h>

static mach_timebase_info_data_t tb;
static double us(uint64_t t) { return (double)t * tb.numer / tb.denom / 1e3; }
static NSString *K(const char *sym) {  // exported NSString constant by name
	void **p = dlsym(RTLD_DEFAULT, sym);
	return p && *p ? (__bridge NSString *)*p : @(sym);
}
#define MSG(ret, ...) ((ret(*)(__VA_ARGS__))objc_msgSend)

static NSUInteger tensorBytes(NSString *type) {
	NSRegularExpression *re = [NSRegularExpression regularExpressionWithPattern:@"tensor<(\\w+), \\[([0-9, ]+)\\]>" options:0 error:nil];
	NSTextCheckingResult *m = [re firstMatchInString:type options:0 range:NSMakeRange(0, type.length)];
	if (!m) return 0;
	NSString *dt = [type substringWithRange:[m rangeAtIndex:1]];
	NSUInteger n = 1;
	for (NSString *d in [[type substringWithRange:[m rangeAtIndex:2]] componentsSeparatedByString:@","]) n *= (NSUInteger)d.integerValue;
	return n * ([dt isEqualToString:@"fp32"] || [dt isEqualToString:@"int32"] ? 4 : [dt isEqualToString:@"fp16"] ? 2 : 1);
}
static IOSurfaceRef surface(NSUInteger bytes) {
	bytes = bytes * 4 + (1 << 20);  // ANE pads rows; oversize like ane_dispatch_bench
	return IOSurfaceCreate((__bridge CFDictionaryRef) @{
		(id)kIOSurfaceWidth : @(bytes), (id)kIOSurfaceHeight : @1, (id)kIOSurfaceBytesPerElement : @1,
		(id)kIOSurfaceBytesPerRow : @(bytes), (id)kIOSurfaceAllocSize : @(bytes), (id)kIOSurfacePixelFormat : @0});
}
static void fillSurface(IOSurfaceRef s, uint16_t v) {
	IOSurfaceLock(s, 0, NULL);
	uint16_t *p = IOSurfaceGetBaseAddress(s);
	for (size_t i = 0, n = IOSurfaceGetAllocSize(s) / 2; i < n; i++) p[i] = v;
	IOSurfaceUnlock(s, 0, NULL);
}
static size_t nonzero(IOSurfaceRef s) {
	IOSurfaceLock(s, kIOSurfaceLockReadOnly, NULL);
	const uint8_t *p = IOSurfaceGetBaseAddress(s);
	size_t n = IOSurfaceGetAllocSize(s), nz = 0;
	for (size_t i = 0; i < n; i++) nz += p[i] != 0;
	IOSurfaceUnlock(s, kIOSurfaceLockReadOnly, NULL);
	return nz;
}
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

typedef BOOL (^Call)(NSError **);
static IOSurfaceRef gOut;
// Runs call iters times; prints median / p10 / p90 wall time, optional median HW time, and whether the output was written.
static void row(const char *name, int iters, Call call, double (^hw)(void)) {
	fillSurface(gOut, 0);
	NSError *e = nil;
	for (int i = 0; i < 20; i++)
		if (!call(&e)) { printf("  %-34s FAILED: %s\n", name, (e.localizedDescription ?: @"(no error)").UTF8String); return; }
	double *t = malloc(sizeof(double) * iters), *h = malloc(sizeof(double) * iters);
	for (int i = 0; i < iters; i++) {
		uint64_t s = mach_absolute_time();
		if (!call(&e)) { printf("  %-34s FAILED at %d: %s\n", name, i, e.localizedDescription.UTF8String); free(t); free(h); return; }
		t[i] = us(mach_absolute_time() - s);
		h[i] = hw ? hw() : 0;
	}
	qsort(t, iters, sizeof(double), cmpd); qsort(h, iters, sizeof(double), cmpd);
	printf("  %-34s median %8.1f us  p10 %8.1f  p90 %8.1f", name, t[iters / 2], t[iters / 10], t[iters * 9 / 10]);
	if (hw) printf("   ANE hw %8.1f us (host+fw %6.1f)", h[iters / 2], t[iters / 2] - h[iters / 2]);
	printf("   %s\n", nonzero(gOut) ? "out ok" : "OUTPUT NOT WRITTEN");
	free(t); free(h);
}

int main(int argc, char **argv) {
	@autoreleasepool {
		mach_timebase_info(&tb);
		dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
		if (argc < 2) { fprintf(stderr, "usage: %s model.mlmodelc [iters] [--nonbonded]\n", argv[0]); return 1; }
		NSString *dir = @(argv[1]);
		int iters = argc > 2 && argv[2][0] != '-' ? atoi(argv[2]) : 2000;
		BOOL nonbonded = NO;
		for (int i = 2; i < argc; i++) if (!strcmp(argv[i], "--nonbonded")) nonbonded = YES;

		Class DI = NSClassFromString(@"_ANEDeviceInfo"), QM = NSClassFromString(@"_ANEQoSMapper");
		printf("== %s (%s)\n", dir.lastPathComponent.UTF8String, nonbonded ? "compiled NON-bonded" : "default compile");
		printf("device: %u ANEs, %u cores, arch %s, subtype %s, build %s\n", MSG(unsigned, Class, SEL)(DI, @selector(numANEs)),
		       MSG(unsigned, Class, SEL)(DI, @selector(numANECores)), [MSG(id, Class, SEL)(DI, @selector(aneArchitectureType)) UTF8String],
		       [MSG(id, Class, SEL)(DI, @selector(aneSubType)) UTF8String], [MSG(id, Class, SEL)(DI, @selector(buildVersion)) UTF8String]);
		const char *qn[] = {"realTime", "userInteractive", "userInitiated", "default", "utility", "background"};
		SEL qs[] = {@selector(aneRealTimeTaskQoS), @selector(aneUserInteractiveTaskQoS), @selector(aneUserInitiatedTaskQoS),
		            @selector(aneDefaultTaskQoS), @selector(aneUtilityTaskQoS), @selector(aneBackgroundTaskQoS)};
		unsigned qv[6];
		printf("QoS:");
		for (int i = 0; i < 6; i++) { qv[i] = MSG(unsigned, Class, SEL)(QM, qs[i]); printf(" %s=%u", qn[i], qv[i]); }
		printf("\n");

		// ---- model: MIL + weights from the .mlmodelc, compiled and loaded in memory ----
		NSError *e = nil;
		NSString *mil = [NSString stringWithContentsOfFile:[dir stringByAppendingPathComponent:@"model.mil"] encoding:NSUTF8StringEncoding error:&e];
		NSData *wb = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"weights/weight.bin"]];
		if (!mil) { printf("cannot read model.mil\n"); return 1; }
		NSRegularExpression *sig = [NSRegularExpression regularExpressionWithPattern:@"func main<\\w+>\\((.*)\\) \\{" options:0 error:nil];
		NSString *params = [mil substringWithRange:[[sig firstMatchInString:mil options:0 range:NSMakeRange(0, mil.length)] rangeAtIndex:1]];
		NSRegularExpression *tre = [NSRegularExpression regularExpressionWithPattern:@"tensor<\\w+, \\[[0-9, ]+\\]> \\w+" options:0 error:nil];
		NSUInteger inB = tensorBytes([params substringWithRange:[tre firstMatchInString:params options:0 range:NSMakeRange(0, params.length)].range]);
		NSRegularExpression *ore = [NSRegularExpression regularExpressionWithPattern:@"\\} -> \\(([^)]*)\\);" options:0 error:nil];
		NSString *oname = [[[mil substringWithRange:[[ore firstMatchInString:mil options:0 range:NSMakeRange(0, mil.length)] rangeAtIndex:1]]
			componentsSeparatedByString:@", "] firstObject];
		NSRegularExpression *dre = [NSRegularExpression regularExpressionWithPattern:[NSString stringWithFormat:@"(tensor<\\w+, \\[[0-9, ]+\\]>) %@ = ", oname] options:0 error:nil];
		NSUInteger outB = tensorBytes([mil substringWithRange:[[dre firstMatchInString:mil options:0 range:NSMakeRange(0, mil.length)] rangeAtIndex:1]]);

		Class D = NSClassFromString(@"_ANEInMemoryModelDescriptor"), IM = NSClassFromString(@"_ANEInMemoryModel");
		Class AR = NSClassFromString(@"_ANERequest"), AIO = NSClassFromString(@"_ANEIOSurfaceObject");
		Class C = NSClassFromString(@"_ANEClient"), PS = NSClassFromString(@"_ANEPerformanceStats");
		NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
		NSDictionary *weights = wb ? @{@"@model_path/weights/weight.bin" : @{@"offset" : @0, @"data" : wb}} : @{};
		id desc = MSG(id, Class, SEL, id, id, id)(D, @selector(modelWithMILText:weights:optionsPlist:), milData, weights, nil);
		id mdl = MSG(id, Class, SEL, id)(IM, @selector(inMemoryModelWithDescriptor:), desc);
		NSString *hx = MSG(id, id, SEL)(mdl, @selector(hexStringIdentifier));
		NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
		[NSFileManager.defaultManager createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
		[milData writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];
		if (wb) [wb writeToFile:[td stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];

		NSDictionary *copt = nonbonded ? @{K("kANEFDisableBondedNetworksKey") : @YES} : @{};
		MSG(void, id, SEL, unsigned)(mdl, @selector(setPerfStatsMask:), 0xFFFFFFFFu);  // all stats (decoded per request)
		uint64_t t0 = mach_absolute_time();
		if (!MSG(BOOL, id, SEL, unsigned, id, NSError **)(mdl, @selector(compileWithQoS:options:error:), qv[3], copt, &e)) {
			printf("compile failed: %s\n", e.description.UTF8String); return 1;
		}
		if (!MSG(BOOL, id, SEL, unsigned, id, NSError **)(mdl, @selector(loadWithQoS:options:error:), qv[3], @{}, &e)) {
			printf("load failed: %s\n", e.description.UTF8String); return 1;
		}
		printf("compile+load %.0f ms, in %lu B, out %lu B, perfStatsMask 0x%x\n", us(mach_absolute_time() - t0) / 1e3, (unsigned long)inB,
		       (unsigned long)outB, MSG(unsigned, id, SEL)(mdl, @selector(perfStatsMask)));

		IOSurfaceRef in = surface(inB); fillSurface(in, 0x3C00);
		gOut = surface(outB);
		id inO = MSG(id, Class, SEL, IOSurfaceRef)(AIO, @selector(objectWithIOSurface:), in);
		id outO = MSG(id, Class, SEL, IOSurfaceRef)(AIO, @selector(objectWithIOSurface:), gOut);
		id stats = MSG(id, Class, SEL)(PS, @selector(new));
		id req = MSG(id, Class, SEL, id, id, id, id, id, id, id)(AR, @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
			@[ inO ], @[ @0 ], @[ outO ], @[ @0 ], nil, nil, @0);
		id reqPS = MSG(id, Class, SEL, id, id, id, id, id, id, id)(AR, @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
			@[ inO ], @[ @0 ], @[ outO ], @[ @0 ], nil, stats, @0);
		id client = MSG(id, Class, SEL)(C, @selector(sharedConnection));
		id model = MSG(id, id, SEL)(mdl, @selector(model));

		Call (^direct)(id, NSDictionary *, unsigned) = ^Call(id r, NSDictionary *o, unsigned q) {
			return ^BOOL(NSError **err) {
				return MSG(BOOL, id, SEL, id, id, id, unsigned, NSError **)(client, @selector(doEvaluateDirectWithModel:options:request:qos:error:), model, o, r, q, err);
			};
		};
		Call (^viaAned)(NSDictionary *, unsigned) = ^Call(NSDictionary *o, unsigned q) {
			return ^BOOL(NSError **err) {
				return MSG(BOOL, id, SEL, unsigned, id, id, NSError **)(mdl, @selector(evaluateWithQoS:options:request:error:), q, o, req, err);
			};
		};

		// --soak SEC [HINT]: only run direct +map (qos userInteractive) for SEC seconds with an optional
		// kANEFProcedureVariantHint, for watching the ANE clusters in mactop. Prints the median.
		for (int i = 2; i + 1 < argc; i++) if (!strcmp(argv[i], "--soak")) {
			double secs = atof(argv[i + 1]);
			NSDictionary *o = i + 2 < argc && argv[i + 2][0] != '-' ? @{K("kANEFProcedureVariantHint") : @(atoi(argv[i + 2]))} : @{};
			MSG(BOOL, id, SEL, id, BOOL, NSError **)(mdl, @selector(mapIOSurfacesWithRequest:cacheInference:error:), req, YES, &e);
			NSMutableArray *ts = [NSMutableArray array];
			uint64_t end = mach_absolute_time() + (uint64_t)(secs * 1e9 * tb.denom / tb.numer);
			while (mach_absolute_time() < end) {
				uint64_t s0 = mach_absolute_time();
				if (!MSG(BOOL, id, SEL, id, id, id, unsigned, NSError **)(client, @selector(doEvaluateDirectWithModel:options:request:qos:error:), model, o, req,
				         getenv("SOAK_QOS") ? (unsigned)atoi(getenv("SOAK_QOS")) : qv[1], &e)) {
					printf("soak FAILED: %s\n", e.localizedDescription.UTF8String); return 1;
				}
				[ts addObject:@(us(mach_absolute_time() - s0))];
			}
			[ts sortUsingSelector:@selector(compare:)];
			printf("soak qos %s %s%s: %lu calls, median %.1f us, out %s\n", getenv("SOAK_QOS") ?: "33", nonbonded ? "non-bonded compile" : "default compile",
			       o.count ? [NSString stringWithFormat:@", variant hint %@", o.allValues[0]].UTF8String : "", (unsigned long)ts.count,
			       [ts[ts.count / 2] doubleValue], nonzero(gOut) ? "ok" : "NOT WRITTEN");
			return 0;
		}
		printf("-- path and QoS (unmapped IOSurfaces)\n");
		row("aned evaluate, qos default", iters, viaAned(@{}, qv[3]), nil);
		row("direct, qos default", iters, direct(req, @{}, qv[3]), nil);
		BOOL mapped = MSG(BOOL, id, SEL, id, BOOL, NSError **)(mdl, @selector(mapIOSurfacesWithRequest:cacheInference:error:), req, YES, &e);
		printf("-- mapIOSurfaces(cacheInference) %s\n", mapped ? "ok" : e.localizedDescription.UTF8String);
		row("aned evaluate +map", iters, viaAned(@{}, qv[3]), nil);
		for (int i = 1; i < 6; i++) {
			char n[64]; snprintf(n, sizeof n, "direct +map, qos %s", qn[i]);
			row(n, iters, direct(req, @{}, qv[i]), nil);
		}
		printf("-- evaluate options (direct +map, qos userInteractive)\n");
		struct { const char *name; id key; id val; } opts[] = {
			{"kANEFSkipPreparePhaseKey=YES", K("kANEFSkipPreparePhaseKey"), @YES},
			{"kANEFEnableLateLatchKey=YES", K("kANEFEnableLateLatchKey"), @YES},
			{"kANEFDisableIOFencesUseSharedEvents=YES", K("kANEFDisableIOFencesUseSharedEventsKey"), @YES},
			{"kANEFEnablePowerSavingKey=NO", K("kANEFEnablePowerSavingKey"), @NO},
			{"kANEFEnablePowerSavingKey=YES", K("kANEFEnablePowerSavingKey"), @YES},
			{"kANEFAneInstanceHint=0", K("kANEFAneInstanceHint"), @0},
			{"kANEFAneInstanceHint=1", K("kANEFAneInstanceHint"), @1},
			{"kANEFProcedureVariantHint=0", K("kANEFProcedureVariantHint"), @0},
			{"kANEFProcedureVariantHint=1", K("kANEFProcedureVariantHint"), @1},
			{"kANEFKeepModelMemoryWiredKey=YES", K("kANEFKeepModelMemoryWiredKey"), @YES},
		};
		for (size_t i = 0; i < sizeof opts / sizeof *opts; i++)
			row(opts[i].name, iters, direct(req, @{opts[i].key : opts[i].val}, qv[1]), nil);

		printf("-- ANE hardware time (request with _ANEPerformanceStats, direct, qos userInteractive)\n");
		if (mapped) MSG(void, id, SEL, id)(mdl, @selector(unmapIOSurfacesWithRequest:), req);
		BOOL mappedPS = MSG(BOOL, id, SEL, id, BOOL, NSError **)(mdl, @selector(mapIOSurfacesWithRequest:cacheInference:error:), reqPS, YES, &e);
		row(mappedPS ? "direct +map +perfStats" : "direct +perfStats (unmapped)", iters, direct(reqPS, @{}, qv[1]), ^double {
			id st = MSG(id, id, SEL)(reqPS, @selector(perfStats));
			return st ? MSG(uint64_t, id, SEL)(st, @selector(hwExecutionTime)) / 1e3 : 0;
		});
		id st = MSG(id, id, SEL)(reqPS, @selector(perfStats));
		printf("   last perfStats: %s\n", st ? [[[st description] stringByReplacingOccurrencesOfString:@"\n" withString:@" "] substringToIndex:MIN(400, [st description].length)].UTF8String : "(none)");

		printf("-- performance stats: where does the mask have to go?\n");
		{
			NSString *mk = K("kANEFPerformanceStatsMask");
			unsigned masks[] = {0x1, 0xF, 0xFF, 0xFFFF};
			for (int mi = 0; mi < 4; mi++) for (int how = 0; how < 3; how++) {
				unsigned m = masks[mi];
				NSDictionary *lo = how == 0 ? @{mk : @(m)} : @{}, *eo = how == 1 ? @{mk : @(m)} : @{};
				MSG(BOOL, id, SEL, unsigned, NSError **)(mdl, @selector(unloadWithQoS:error:), qv[3], &e);
				MSG(void, id, SEL, unsigned)(mdl, @selector(setPerfStatsMask:), m);
				if (!MSG(BOOL, id, SEL, unsigned, id, NSError **)(mdl, @selector(loadWithQoS:options:error:), qv[3], lo, &e)) {
					printf("  mask 0x%x %s: load failed %s\n", m, how == 0 ? "load-opt" : how == 1 ? "eval-opt" : "setter", e.localizedDescription.UTF8String);
					continue;
				}
				if (how == 2) MSG(void, id, SEL, unsigned)(mdl, @selector(setPerfStatsMask:), m);
				id ps2 = MSG(id, Class, SEL)(PS, @selector(new));
				id r2 = MSG(id, Class, SEL, id, id, id, id, id, id, id)(AR, @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
					@[ inO ], @[ @0 ], @[ outO ], @[ @0 ], nil, ps2, @0);
				id mdl2 = MSG(id, id, SEL)(mdl, @selector(model));
				BOOL ok = MSG(BOOL, id, SEL, id, id, id, unsigned, NSError **)(client, @selector(doEvaluateDirectWithModel:options:request:qos:error:), mdl2, eo, r2, qv[1], &e);
				id st2 = MSG(id, id, SEL)(r2, @selector(perfStats));
				NSArray *arr = MSG(id, id, SEL)(r2, @selector(perfStatsArray));
				printf("  mask 0x%-5x %-9s eval %s, model mask 0x%x, perfStats %s hw %llu ns, perfStatsArray %lu\n", m,
				       how == 0 ? "load-opt" : how == 1 ? "eval-opt" : "setter", ok ? "ok" : "FAIL", MSG(unsigned, id, SEL)(mdl, @selector(perfStatsMask)),
				       st2 ? "set" : "nil", st2 ? MSG(unsigned long long, id, SEL)(st2, @selector(hwExecutionTime)) : 0ULL, (unsigned long)arr.count);
				if (st2 && MSG(unsigned long long, id, SEL)(st2, @selector(hwExecutionTime))) {
					printf("    %s\n", [[[st2 description] stringByReplacingOccurrencesOfString:@"\n" withString:@" "] substringToIndex:MIN(300, [st2 description].length)].UTF8String);
				}
			}
			MSG(void, id, SEL, unsigned)(mdl, @selector(setPerfStatsMask:), 0);
		}
		printf("-- real time (beginRealTimeTask + loadRealTimeModel)\n");
		@try {
			MSG(void, id, SEL)(client, @selector(beginRealTimeTask));
			BOOL ok = MSG(BOOL, id, SEL, id, id, unsigned, NSError **)(client, @selector(loadRealTimeModel:options:qos:error:), model, @{}, qv[0], &e);
			if (ok) {
				row("evaluateRealTime", iters, ^BOOL(NSError **err) {
					return MSG(BOOL, id, SEL, id, id, id, NSError **)(client, @selector(evaluateRealTimeWithModel:options:request:error:), model, @{}, reqPS, err);
				}, nil);
				MSG(BOOL, id, SEL, id, id, unsigned, NSError **)(client, @selector(unloadRealTimeModel:options:qos:error:), model, @{}, qv[0], &e);
			} else {
				printf("  loadRealTimeModel failed: %s\n", (e.localizedDescription ?: @"(no error)").UTF8String);
			}
			MSG(void, id, SEL)(client, @selector(endRealTimeTask));
		} @catch (NSException *ex) {
			printf("  real time: exception %s\n", ex.reason.UTF8String);
		}
		if (mappedPS) MSG(void, id, SEL, id)(mdl, @selector(unmapIOSurfacesWithRequest:), reqPS);
		MSG(BOOL, id, SEL, unsigned, NSError **)(mdl, @selector(unloadWithQoS:error:), qv[3], &e);
		[NSFileManager.defaultManager removeItemAtPath:td error:nil];
	}
	return 0;
}
