// emptytiles: passes that keep the old picture and draw into few tiles. The driver now leaves out tiles in which nothing is drawn (NativeMetal #148); a tile that is left out by
// mistake shows the old picture, state that a left-out tile should have set damages what comes after. All rectangles lie on whole pixels, the picture is computed on the CPU too.
// The memoryless depth texture keeps the pass in tile memory. For comparison: NATIVE_METAL_DISABLE_VSC_EMPTY_TILE_SKIP=1 ./emptytiles must give PASS too, and is slower in "time". Build: ../build.sh
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <vector>
static const char *src = R"(#include <metal_stdlib>
using namespace metal; struct R { float4 rect; float4 color; }; struct V { float4 p [[position]]; float4 c [[flat]]; };
vertex V vs(uint v [[vertex_id]], uint i [[instance_id]], constant R *r [[buffer(0)]], constant float2 &size [[buffer(1)]]) { float2 q = float2(v & 1, v >> 1); float2 p = mix(r[i].rect.xy, r[i].rect.zw, q) / size * 2 - 1;
  return { float4(p.x, -p.y, 0.5, 1), r[i].color }; }
fragment float4 fs(V v [[stage_in]]) { return v.c; })";
struct R { float rect[4], color[4]; }; enum { W = 1600, H = 1200 };
typedef std::vector<R> Rs; typedef std::vector<uint32_t> Px;
static uint32_t pixel(const float *c) { uint32_t v = 0; const int at[4] = {16, 8, 0, 24}; for (int i = 0; i < 4; i++) v |= (uint32_t)lround(c[i] * 255) << at[i]; return v; } // BGRA8
static R box(int x, int y, int w, int h, int n) { return {{(float)x, (float)y, (float)(x + w), (float)(y + h)}, {((n * 37) % 256) / 255.f, ((n * 91 + 5) % 256) / 255.f, ((n * 53 + 80) % 256) / 255.f, 1}}; }
static void cpu(Px &p, const Rs &rs) { for (const R &r : rs) for (int y = MAX(0, (int)r.rect[1]); y < MIN((int)H, (int)r.rect[3]); y++) for (int x = MAX(0, (int)r.rect[0]); x < MIN((int)W, (int)r.rect[2]); x++) p[(size_t)y * W + (size_t)x] = pixel(r.color); }
int main() { @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [d newCommandQueue]; NSError *e = nil; id<MTLLibrary> l = [d newLibraryWithSource:@(src) options:nil error:&e]; printf("%s\n", d.name.UTF8String);
    MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new]; pd.vertexFunction = [l newFunctionWithName:@"vs"]; pd.fragmentFunction = [l newFunctionWithName:@"fs"]; pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm; pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    id<MTLRenderPipelineState> ps = l ? [d newRenderPipelineStateWithDescriptor:pd error:&e] : nil; if (!ps) { printf("emptytiles: FAILED, %s\n", e.localizedDescription.UTF8String); return 1; }
    MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new]; dd.depthCompareFunction = MTLCompareFunctionAlways; dd.depthWriteEnabled = YES; id<MTLDepthStencilState> ds = [d newDepthStencilStateWithDescriptor:dd];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:W height:H mipmapped:NO]; td.storageMode = MTLStorageModePrivate; td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead; id<MTLTexture> t = [d newTextureWithDescriptor:td];
    td.pixelFormat = MTLPixelFormatDepth32Float; td.storageMode = MTLStorageModeMemoryless; td.usage = MTLTextureUsageRenderTarget; id<MTLTexture> z = [d newTextureWithDescriptor:td];
    id<MTLBuffer> back = [d newBufferWithLength:W * H * 4 options:MTLResourceStorageModeShared];
    auto pass = [&](id<MTLCommandBuffer> cb, const Rs &rs, bool clear) { MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor]; rp.colorAttachments[0].texture = t; rp.colorAttachments[0].loadAction = clear ? MTLLoadActionClear : MTLLoadActionLoad;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 1, 1); rp.colorAttachments[0].storeAction = MTLStoreActionStore; rp.depthAttachment.texture = z; rp.depthAttachment.loadAction = MTLLoadActionDontCare; rp.depthAttachment.storeAction = MTLStoreActionDontCare;
        id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:rp]; [r setRenderPipelineState:ps]; [r setDepthStencilState:ds]; const float size[2] = {W, H}; [r setVertexBytes:size length:8 atIndex:1];
        for (const R &x : rs) { [r setVertexBytes:&x length:sizeof x atIndex:0]; [r drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4]; } [r endEncoding]; };
    auto some = [](int x, int y, int n0, int count) { Rs r; for (int i = 0; i < count; i++) r.push_back(box(x + i * 9, y + i * 7, 60, 40, n0 + i)); return r; };
    Rs spread, outside, thin; for (int i = 0; i < 24; i++) { spread.push_back(box((i * 389) % (W - 90), (i * 263) % (H - 70), 90, 70, i + 40)); outside.push_back(box(W + 10 + i * 5, 20 * i, 30, 30, i)); } for (int i = 0; i < 8; i++) thin.push_back(box(i * 200 + 3, 0, 1, H, i + 9));
    struct Case { const char *name; std::vector<Rs> passes; bool clear; } cases[] = { {"one corner", {some(10, 10, 1, 16)}, false}, {"the last tile", {some(W - 220, H - 170, 20, 16)}, false}, {"nothing visible", {outside}, false}, {"nothing visible, then a corner", {outside, some(700, 500, 60, 16)}, false},
        {"a corner, nothing, a corner", {some(100, 900, 3, 12), outside, some(1300, 40, 30, 12)}, false}, {"spread over the picture", {spread}, false}, {"lines of one pixel through all rows", {thin}, false}, {"corner after a clear (no tile may be left out)", {some(30, 700, 11, 16)}, true} };
    int bad = 0, n = 0; Px want(W * H); for (const Case &c : cases) { @autoreleasepool { n++; Rs base; for (int i = 0; i < 48; i++) base.push_back(box((i % 8) * 200, (i / 8) * 200, 200, 200, i + 100)); cpu(want, base);
        id<MTLCommandBuffer> cb = [q commandBuffer]; pass(cb, base, false); [cb commit]; cb = [q commandBuffer]; if (c.clear) std::fill(want.begin(), want.end(), 0xff0000ffu);
        for (const Rs &r : c.passes) { pass(cb, r, c.clear); cpu(want, r); }
        id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder]; [b copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, H, 1) toBuffer:back destinationOffset:0 destinationBytesPerRow:W * 4 destinationBytesPerImage:W * H * 4]; [b endEncoding];
        [cb commit]; [cb waitUntilCompleted]; const uint32_t *got = (const uint32_t *)back.contents; int wrong = 0, at = 0; for (int i = 0; i < W * H; i++) if (got[i] != want[(size_t)i] && !wrong++) at = i;
        bad += wrong || cb.error; if (wrong || cb.error) printf("WRONG  %s: %d pixels, the first at %d,%d is %08x instead of %08x %s\n", c.name, wrong, at % W, at / W, got[at], want[(size_t)at], cb.error.localizedDescription.UTF8String ?: ""); else printf("ok     %s\n", c.name); } }
    double gpu = 0; for (int i = 0; i < 60; i++) @autoreleasepool { id<MTLCommandBuffer> cb = [q commandBuffer]; pass(cb, some(10, 10, 1, 16), false); [cb commit]; [cb waitUntilCompleted]; if (i >= 10) gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1000 / 50; }
    printf("time   one corner: %.3f ms on the GPU\nemptytiles: %s, %d of %d pictures wrong\n", gpu, bad ? "FAILED" : "PASS", bad, n); return bad != 0; } }
