// matrixconst: arithmetic with a constant on all elements of a simdgroup matrix, as in "m.thread_elements() * 0.5f + 3.0f". In the compiled shader such a constant has
// 64 elements; before NativeMetal #121 the shader compiler took every constant with more than 16 as 0 without a word, so the example stored 0 everywhere.
// Each kernel changes 16 matrices of 8 x 8, float and half; the same is computed here on the CPU. All numbers are exact in half. Build: ../build.sh
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string>
struct Case { const char *name, *code; double (*want)(double); };
static const Case cases[] = {
    {"times and plus", "e = e * T(0.5) + T(3.0);", [](double x) { return x * 0.5 + 3; }},
    {"plus", "e = e + T(1.25);", [](double x) { return x + 1.25; }},
    {"constant minus", "e = T(1.5) - e;", [](double x) { return 1.5 - x; }},
    {"divided by", "e = e / T(4.0);", [](double x) { return x / 4; }},
    {"only the constant", "e = T(7.0);", [](double) { return 7.0; }},
    {"two constants after each other", "e = (e - T(2.0)) * T(-3.0);", [](double x) { return (x - 2) * -3; }},
    {"a number from a buffer (was right before)", "e = e * k;", [](double x) { return x * 2.5; }},
    {"element by element (was right before)", "e[0] = e[0] * T(0.5) + T(3.0); e[1] = e[1] * T(0.5) + T(3.0);", [](double x) { return x * 0.5 + 3; }},
};
int main() { @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [d newCommandQueue]; printf("%s\n", d.name.UTF8String); int bad = 0, n = 0; enum { M = 16 };
    for (const Case &c : cases) for (int half = 0; half < 2; half++) { @autoreleasepool { n++; NSError *e = nil; const char *T = half ? "half" : "float";
        std::string src = "#include <metal_stdlib>\nusing namespace metal; typedef " + std::string(T) + " T;\nkernel void f(device const T *in [[buffer(0)]], device T *out [[buffer(1)]], constant T &k [[buffer(2)]], uint g [[threadgroup_position_in_grid]]) {\n"
            "  simdgroup_matrix<T, 8, 8> m(T(0)); simdgroup_load(m, in + g * 64, 8); auto e = m.thread_elements(); " + c.code + " m.thread_elements() = e; simdgroup_store(m, out + g * 64, 8); }\n";
        id<MTLLibrary> l = [d newLibraryWithSource:@(src.c_str()) options:nil error:&e]; id<MTLComputePipelineState> p = l ? [d newComputePipelineStateWithFunction:[l newFunctionWithName:@"f"] error:&e] : nil;
        if (!p) { bad++; printf("WRONG  %s, %s: %s\n", c.name, T, e.localizedDescription.UTF8String); continue; }
        if (p.threadExecutionWidth != 32) { bad++; printf("WRONG  %s, %s: SIMD groups of %lu threads, this test needs 32\n", c.name, T, (unsigned long)p.threadExecutionWidth); continue; }
        id<MTLBuffer> in = [d newBufferWithLength:M * 64 * 4 options:MTLResourceStorageModeShared], out = [d newBufferWithLength:M * 64 * 4 options:MTLResourceStorageModeShared]; memset(out.contents, 0xff, out.length);
        for (int i = 0; i < M * 64; i++) { const double v = (i % 251 - 100) * 0.25; if (half) ((__fp16 *)in.contents)[i] = (__fp16)v; else ((float *)in.contents)[i] = (float)v; }
        const float kf = 2.5f; const __fp16 kh = 2.5f; id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> x = [cb computeCommandEncoder]; [x setComputePipelineState:p]; [x setBuffer:in offset:0 atIndex:0]; [x setBuffer:out offset:0 atIndex:1];
        [x setBytes:half ? (const void *)&kh : &kf length:half ? 2 : 4 atIndex:2]; [x dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; [x endEncoding]; [cb commit]; [cb waitUntilCompleted];
        int wrong = 0; double got = 0, want = 0; for (int i = 0; i < M * 64; i++) { const double v = half ? ((__fp16 *)in.contents)[i] : ((float *)in.contents)[i], g = half ? ((__fp16 *)out.contents)[i] : ((float *)out.contents)[i], w = c.want(v);
            if (!(g == w) && !wrong++) { got = g; want = w; } }
        const bool ok = !wrong && !cb.error; bad += !ok; if (ok) printf("ok     %s, %s\n", c.name, T);
        else printf("WRONG  %s, %s: %d of %d elements, the first is %g instead of %g%s%s\n", c.name, T, wrong, M * 64, got, want, cb.error ? ", " : "", cb.error.localizedDescription.UTF8String ?: ""); } }
    printf("matrixconst: %s, %d of %d kernels wrong\n", bad ? "FAILED" : "PASS", bad, n); return bad != 0; } }
