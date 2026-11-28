// Probe of the private ANE data-chaining API (prepareChainingWithModel / enqueueSets / buffersReady) on an in-memory
// MIL model: builds a _ANEChainingRequest (inputs, output set + stats surface, IOSurfaceSharedEvent signal), then tries
// prepare over a grid of load / prepare options. Status 25 Nov 2026 (26C5047e): the request validates, the driver
// refuses every prepare ("Program chaining prepare error"): the program must be loaded with the kernel flag
// enableChaining (IPC2.0) and be an RTGraph program; how user space sets that flag is not found yet. See
// tp2/TP2_RESULTS.md, "Chaining".
//   xcrun clang -O1 -fobjc-arc -framework Foundation -framework IOSurface -o ane_chain_probe ane_chain_probe.m
//   ./ane_chain_probe model.mlmodelc
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <dlfcn.h>
#import <mach/mach_time.h>
#import <objc/message.h>
#define MSG(ret, ...) ((ret(*)(__VA_ARGS__))objc_msgSend)

static IOSurfaceRef surf(size_t b) {
	return IOSurfaceCreate((__bridge CFDictionaryRef) @{(id)kIOSurfaceWidth : @(b), (id)kIOSurfaceHeight : @1,
		(id)kIOSurfaceBytesPerElement : @1, (id)kIOSurfaceBytesPerRow : @(b), (id)kIOSurfaceAllocSize : @(b), (id)kIOSurfacePixelFormat : @0});
}
static void fill(IOSurfaceRef s, uint16_t v) {
	IOSurfaceLock(s, 0, NULL); uint16_t *p = IOSurfaceGetBaseAddress(s);
	for (size_t i = 0, n = IOSurfaceGetAllocSize(s) / 2; i < n; i++) p[i] = v;
	IOSurfaceUnlock(s, 0, NULL);
}
static size_t nz(IOSurfaceRef s) {
	IOSurfaceLock(s, 1, NULL); const uint8_t *p = IOSurfaceGetBaseAddress(s); size_t n = IOSurfaceGetAllocSize(s), z = 0;
	for (size_t i = 0; i < n; i++) z += p[i] != 0;
	IOSurfaceUnlock(s, 1, NULL); return z;
}
static NSString *K(const char *sym) { void **p = dlsym(RTLD_DEFAULT, sym); return p && *p ? (__bridge NSString *)*p : @(sym); }
#define STEP(label, expr)                                                                                     \
	do {                                                                                                      \
		@try {                                                                                                \
			NSError *e_ = nil; (void)e_;                                                                      \
			BOOL ok_ = (expr);                                                                                \
			printf("%-28s %s %s\n", label, ok_ ? "OK" : "FAILED", ok_ ? "" : (err.description ?: @"(no error)").UTF8String); \
			if (!ok_) goto done;                                                                              \
		} @catch (NSException * x) {                                                                          \
			printf("%-28s EXCEPTION %s: %s\n", label, x.name.UTF8String, x.reason.UTF8String); goto done;     \
		}                                                                                                     \
	} while (0)

int main(int argc, char **argv) {
	@autoreleasepool {
		dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
		NSString *dir = @(argv[1]);
		NSError *err = nil;
		NSString *mil = [NSString stringWithContentsOfFile:[dir stringByAppendingPathComponent:@"model.mil"] encoding:NSUTF8StringEncoding error:&err];
		NSData *wb = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"weights/weight.bin"]];
		id desc = MSG(id, Class, SEL, id, id, id)(NSClassFromString(@"_ANEInMemoryModelDescriptor"), @selector(modelWithMILText:weights:optionsPlist:),
			[mil dataUsingEncoding:NSUTF8StringEncoding], wb ? @{@"@model_path/weights/weight.bin" : @{@"offset" : @0, @"data" : wb}} : @{}, nil);
		id mdl = MSG(id, Class, SEL, id)(NSClassFromString(@"_ANEInMemoryModel"), @selector(inMemoryModelWithDescriptor:), desc);
		NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:MSG(id, id, SEL)(mdl, @selector(hexStringIdentifier))];
		[NSFileManager.defaultManager createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
		[[mil dataUsingEncoding:NSUTF8StringEncoding] writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];
		if (wb) [wb writeToFile:[td stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];
		unsigned Q = 33;
		STEP("compile", MSG(BOOL, id, SEL, unsigned, id, NSError **)(mdl, @selector(compileWithQoS:options:error:), 21, @{}, &err));
		{
			NSString *kIO = K("kANEFDisableIOFencesUseSharedEventsKey"), *kFW = K("kANEFEnableFWToFWSignal");
			NSArray *optSets = @[ @{@"enableChaining" : @YES}, @{@"kANEFEnableChainingKey" : @YES}, @{@"EnableChaining" : @YES},
			                      @{@"kANEFEnableChaining" : @YES, kFW : @YES, kIO : @YES} ];
			const char *optNames[] = {"enableChaining", "kANEFEnableChainingKey", "EnableChaining", "kANEFEnableChaining+FW+IO"};
			Class AIO = NSClassFromString(@"_ANEIOSurfaceObject"), BUF = NSClassFromString(@"_ANEBuffer");
			IOSurfaceRef in = surf(1 << 20), out = surf(1 << 20), stats = surf(1 << 16);
			fill(in, 0x3C00); fill(out, 0);
			id inO = MSG(id, Class, SEL, IOSurfaceRef)(AIO, @selector(objectWithIOSurface:), in);
			id outO = MSG(id, Class, SEL, IOSurfaceRef)(AIO, @selector(objectWithIOSurface:), out);
			id inB = MSG(id, Class, SEL, id, id, long)(BUF, @selector(bufferWithIOSurfaceObject:symbolIndex:source:), inO, @0, 0);
			id outB = MSG(id, Class, SEL, id, id, long)(BUF, @selector(bufferWithIOSurfaceObject:symbolIndex:source:), outO, @0, 1);
			id client = MSG(id, Class, SEL)(NSClassFromString(@"_ANEClient"), @selector(sharedConnection));
			NSMutableDictionary *errs = [NSMutableDictionary dictionary];
			int okCount = 0;
			for (int lo = 0; lo < 4; lo++) {
				MSG(BOOL, id, SEL, unsigned, NSError **)(mdl, @selector(unloadWithQoS:error:), 21, &err);
				if (!MSG(BOOL, id, SEL, unsigned, id, NSError **)(mdl, @selector(loadWithQoS:options:error:), 21, optSets[lo], &err)) {
					printf("load %s FAILED: %s\n", optNames[lo], err.localizedDescription.UTF8String); continue;
				}
				id model = MSG(id, id, SEL)(mdl, @selector(model));
				for (int po = 0; po < 4; po++) for (long et = 0; et < 3; et++) for (int sn = 0; sn < 1; sn++) {
					id oset = MSG(id, Class, SEL, IOSurfaceRef, id)(NSClassFromString(@"_ANEIOSurfaceOutputSets"), @selector(objectWithstatsSurRef:outputBuffer:), sn ? NULL : stats, @[ outB ]);
					id ev = [[NSClassFromString(@"IOSurfaceSharedEvent") alloc] init];
					id sig = MSG(id, Class, SEL, uint64_t, unsigned, long, id)(NSClassFromString(@"_ANESharedSignalEvent"),
						@selector(signalEventWithValue:symbolIndex:eventType:sharedEvent:), 1, 0, et, ev);
					id creq = MSG(id, Class, SEL, id, id, id, id, id, id, id, id, id)(NSClassFromString(@"_ANEChainingRequest"),
						@selector(chainingRequestWithInputs:outputSets:lbInputSymbolId:lbOutputSymbolId:procedureIndex:signalEvents:transactionHandle:fwEnqueueDelay:memoryPoolId:),
						@[ inB ], @[ oset ], @[], @[], @0, @[ sig ], @1, @0, @0);
					NSError *pe = nil; BOOL ok = NO; NSString *why;
					@try {
						ok = MSG(BOOL, id, SEL, id, id, id, unsigned, NSError **)(client, @selector(prepareChainingWithModel:options:chainingReq:qos:error:), model, optSets[po], creq, Q, &pe);
						why = ok ? @"OK" : (pe.localizedDescription ?: @"(no error)");
					} @catch (NSException *x) { why = [NSString stringWithFormat:@"EXCEPTION %@", x.reason]; }
					if (ok) { okCount++; printf("PREPARE OK: load %s, prepare %s, eventType %ld, stats %s\n", optNames[lo], optNames[po], et, sn ? "nil" : "surface"); }
					errs[why] = @([errs[why] intValue] + 1);
				}
			}
			printf("prepare attempts: %d ok; outcomes:\n", okCount);
			for (NSString *k in errs) printf("  %3d x %s\n", [errs[k] intValue], k.UTF8String);
		}
	done:
		MSG(BOOL, id, SEL, unsigned, NSError **)(mdl, @selector(unloadWithQoS:error:), 21, &err);
		[NSFileManager.defaultManager removeItemAtPath:td error:nil];
	}
	return 0;
}
