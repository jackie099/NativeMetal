// waitcommit: waitUntilCompleted and waitUntilScheduled on a command buffer that nobody has committed yet. Both have to wait until another thread commits it.
// Before NativeMetal #118 they committed it themselves, in the middle of the other thread's encoding: work encoded afterwards was lost or the job failed
// (Weather crashed on quit that way). A completion handler added after the commit is no part of this: Apple's Metal aborts the program there. Each round: thread W waits, thread E opens an encoder, sleeps, encodes, commits. Build: ../build.sh
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <atomic>
#include <signal.h>
#include <thread>
#include <unistd.h>
static NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
"vertex float4 vs(uint i [[vertex_id]]) { return float4(float2((i << 1) & 2, i & 2) * 2 - 1, 0, 1); }\n"
"fragment float4 fs(constant float4 &c [[buffer(0)]]) { return c; }\n"
"kernel void ks(device uint *o [[buffer(0)]], constant uint &k [[buffer(1)]], uint i [[thread_position_in_grid]]) { o[i] = i * k; }\n";
int main() { @autoreleasepool {
    signal(SIGALRM, [](int) { static const char m[] = "waitcommit: FAILED, a wait never came back\n"; write(1, m, sizeof m - 1); _exit(1); }); alarm(60);
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [d newCommandQueue]; NSError *e = nil; printf("%s\n", d.name.UTF8String); fflush(stdout);
    id<MTLLibrary> l = [d newLibraryWithSource:src options:nil error:&e]; if (!l) { printf("waitcommit: FAILED, %s\n", e.localizedDescription.UTF8String); return 1; }
    id<MTLComputePipelineState> cp = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@"ks"] error:&e];
    MTLRenderPipelineDescriptor *rd = [MTLRenderPipelineDescriptor new]; rd.vertexFunction = [l newFunctionWithName:@"vs"]; rd.fragmentFunction = [l newFunctionWithName:@"fs"]; rd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    id<MTLRenderPipelineState> rp = [d newRenderPipelineStateWithDescriptor:rd error:&e]; if (!cp || !rp) { printf("waitcommit: FAILED, %s\n", e.localizedDescription.UTF8String); return 1; }
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO]; td.usage = MTLTextureUsageRenderTarget; td.storageMode = MTLStorageModePrivate;
    static const char *kinds[] = {"open render pass", "open compute encoder", "nothing encoded yet"}; int bad = 0, n = 0;
    for (int kind = 0; kind < 3; kind++) for (int scheduled = 0; scheduled < 2; scheduled++) for (int round = 0; round < 5; round++) { @autoreleasepool {
        id<MTLTexture> t = [d newTextureWithDescriptor:td]; id<MTLBuffer> back = [d newBufferWithLength:64 * 256 options:MTLResourceStorageModeShared], o = [d newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [q commandBuffer]; std::atomic<bool> open{false}, committing{false}; bool early = false; MTLCommandBufferStatus before = MTLCommandBufferStatusNotEnqueued;
        std::thread encode([&] { @autoreleasepool {
            id<MTLRenderCommandEncoder> r = nil; id<MTLComputeCommandEncoder> c = nil; const uint32_t k = 3 + round;
            if (kind == 0) { MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor renderPassDescriptor]; p.colorAttachments[0].texture = t; p.colorAttachments[0].loadAction = MTLLoadActionClear; p.colorAttachments[0].storeAction = MTLStoreActionStore; r = [cb renderCommandEncoderWithDescriptor:p]; }
            if (kind == 1) c = [cb computeCommandEncoder];
            open = true; usleep(40000); before = cb.status; // W has been waiting for a while now
            if (!r) { MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor renderPassDescriptor]; p.colorAttachments[0].texture = t; p.colorAttachments[0].loadAction = MTLLoadActionClear; p.colorAttachments[0].storeAction = MTLStoreActionStore;
                if (!c) c = [cb computeCommandEncoder]; [c setComputePipelineState:cp]; [c setBuffer:o offset:0 atIndex:0]; [c setBytes:&k length:4 atIndex:1]; [c dispatchThreads:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; [c endEncoding]; c = nil; r = [cb renderCommandEncoderWithDescriptor:p]; }
            const float color[4] = {1, 0, 1, 1}; [r setRenderPipelineState:rp]; [r setFragmentBytes:color length:16 atIndex:0]; [r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; [r endEncoding];
            if (kind == 0) { c = [cb computeCommandEncoder]; [c setComputePipelineState:cp]; [c setBuffer:o offset:0 atIndex:0]; [c setBytes:&k length:4 atIndex:1]; [c dispatchThreads:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; [c endEncoding]; }
            id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder]; [b copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(64, 64, 1) toBuffer:back destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:0]; [b endEncoding];
            committing = true; [cb commit]; } });
        while (!open) usleep(100);
        if (scheduled) { [cb waitUntilScheduled]; early = !committing; }
        [cb waitUntilCompleted]; early |= !committing; encode.join(); if (early) [cb waitUntilCompleted];
        const uint32_t *px = (const uint32_t *)back.contents, *v = (const uint32_t *)o.contents; int wrong = 0; for (int i = 0; i < 4096; i++) wrong += px[i] != 0xffff00ffu; for (uint32_t i = 0; i < 1024; i++) wrong += v[i] != i * (3 + round);
        const bool ok = !early && before == MTLCommandBufferStatusNotEnqueued && !wrong && cb.status == MTLCommandBufferStatusCompleted && !cb.error; n++; bad += !ok;
        if (!ok) printf("WRONG  %s, %s, round %d: %s, status before the commit %d, at the end %d, %d results wrong, error %s\n", kinds[kind], scheduled ? "waitUntilScheduled" : "waitUntilCompleted", round,
                        early ? "the wait came back before the commit" : "the wait was long enough", (int)before, (int)cb.status, wrong, cb.error.localizedDescription.UTF8String ?: "none"); } }
    printf("waitcommit: %s, %d of %d waits wrong\n", bad ? "FAILED" : "PASS", bad, n); return bad != 0; } }
