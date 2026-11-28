// Dump the private AppleNeuralEngine.framework API of this OS: every ObjC class in the image with its class /
// instance methods (+ type encodings) and properties, then the exported option keys (k* NSString constants) with
// their values. Diff two dumps to see what an OS update added or removed.
//   xcrun clang -fobjc-arc -framework Foundation -o ane_api_dump ane_api_dump.m && ./ane_api_dump > api.txt
#import <Foundation/Foundation.h>
#import <dlfcn.h>
#import <objc/runtime.h>

static const char *FW = "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/Versions/A/AppleNeuralEngine";

static void methods(Class c, char kind) {
	unsigned n = 0;
	Method *ms = class_copyMethodList(c, &n);
	NSMutableArray *a = [NSMutableArray array];
	for (unsigned i = 0; i < n; i++)
		[a addObject:[NSString stringWithFormat:@"  %c %s  %s", kind, sel_getName(method_getName(ms[i])),
		                                        method_getTypeEncoding(ms[i]) ?: ""]];
	free(ms);
	for (NSString *s in [a sortedArrayUsingSelector:@selector(compare:)]) printf("%s\n", s.UTF8String);
}

int main(int argc, char **argv) {
	@autoreleasepool {
		if (!dlopen(FW, RTLD_NOW)) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
		unsigned n = 0;
		const char **names = objc_copyClassNamesForImage(FW, &n);
		NSMutableArray *cls = [NSMutableArray array];
		for (unsigned i = 0; i < n; i++) [cls addObject:@(names[i])];
		free(names);
		[cls sortUsingSelector:@selector(compare:)];
		printf("# AppleNeuralEngine.framework: %u classes\n", n);
		for (NSString *name in cls) {
			Class c = NSClassFromString(name);
			Class sup = class_getSuperclass(c);
			unsigned pc = 0;
			objc_property_t *ps = class_copyPropertyList(c, &pc);
			printf("\n== %s : %s\n", name.UTF8String, sup ? class_getName(sup) : "-");
			methods(object_getClass(c), '+');
			methods(c, '-');
			for (unsigned i = 0; i < pc; i++) printf("  @property %s  %s\n", property_getName(ps[i]), property_getAttributes(ps[i]));
			free(ps);
		}
		// Option keys: exported symbol names come in on stdin (from dyld_info -exports); print NSString values.
		if (argc > 1 && !strcmp(argv[1], "--keys")) {
			printf("\n# exported NSString constants\n");
			char line[512];
			void *h = dlopen(FW, RTLD_NOW);
			while (fgets(line, sizeof line, stdin)) {
				char *s = strtok(line, " \t\n");
				if (!s) continue;
				if (*s == '_') s++;
				void **p = dlsym(h, s);
				if (!p || !*p) continue;
				id o = (__bridge id)*p;
				@try {
					if ([o isKindOfClass:NSString.class]) printf("  %s = \"%s\"\n", s, [(NSString *)o UTF8String]);
				} @catch (NSException *e) {
				}
			}
		}
	}
	return 0;
}
