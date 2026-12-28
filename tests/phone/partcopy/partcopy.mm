// partcopy: copies of a part of one private texture into another, or into another place of the same one, at offsets and widths that are no multiple of 4 bytes.
// Private textures have no CPU mapping, and a texture that is only read is linear in this driver: before NativeMetal #146 such a copy failed, and with it every
// other command of its command buffer (labels missing in Maps). What must come out is computed here on the CPU, byte by byte, with the rest of the texture.
// Also checks that a fill in the same command buffer was done. Build: ../build.sh
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <vector>
typedef std::vector<uint8_t> Bytes;
struct Case { const char *name; MTLPixelFormat f; int bytes, block, W, H, levels, slices; // bytes per block of block x block pixels
              int sl, ss, sx, sy, w, h, dl, ds, dx, dy; bool same; };                       // source level, slice, x, y; size; target
static const Case cases[] = {
    {"R8, odd offsets and width", MTLPixelFormatR8Unorm, 1, 1, 256, 200, 1, 1, 0, 0, 3, 5, 13, 11, 0, 0, 7, 9, false},
    {"R8, one pixel", MTLPixelFormatR8Unorm, 1, 1, 256, 200, 1, 1, 0, 0, 255, 199, 1, 1, 0, 0, 1, 0, false},
    {"R8, wide", MTLPixelFormatR8Unorm, 1, 1, 1000, 300, 1, 1, 0, 0, 1, 1, 997, 298, 0, 0, 2, 1, false},
    {"R8, aligned start, odd width", MTLPixelFormatR8Unorm, 1, 1, 256, 200, 1, 1, 0, 0, 64, 5, 33, 40, 0, 0, 128, 9, false},
    {"R8, rows between each other in one texture", MTLPixelFormatR8Unorm, 1, 1, 256, 200, 1, 1, 0, 0, 1, 1, 30, 30, 0, 0, 61, 6, true},
    {"A8", MTLPixelFormatA8Unorm, 1, 1, 200, 100, 1, 1, 0, 0, 5, 3, 50, 41, 0, 0, 99, 58, false},
    {"RG8", MTLPixelFormatRG8Unorm, 2, 1, 130, 100, 1, 1, 0, 0, 1, 2, 17, 19, 0, 0, 100, 80, false},
    {"R16Float", MTLPixelFormatR16Float, 2, 1, 130, 100, 1, 1, 0, 0, 3, 0, 1, 100, 0, 0, 128, 0, false},
    {"R8, small level into large level", MTLPixelFormatR8Unorm, 1, 1, 256, 200, 5, 1, 3, 0, 1, 1, 29, 21, 1, 0, 5, 7, false},
    {"R8, slice 2 into slice 1", MTLPixelFormatR8Unorm, 1, 1, 100, 60, 1, 3, 0, 2, 9, 9, 51, 33, 0, 1, 3, 1, false},
    {"RGBA8, small, inside one texture", MTLPixelFormatRGBA8Unorm, 4, 1, 100, 60, 1, 1, 0, 0, 1, 2, 31, 37, 0, 0, 50, 5, true},
    {"BC1, inside one texture", MTLPixelFormatBC1_RGBA, 8, 4, 128, 64, 1, 1, 0, 0, 4, 8, 36, 24, 0, 0, 80, 16, true},
};
static id<MTLDevice> dev; static id<MTLCommandQueue> queue; static uint32_t seed = 1;
struct Level { int w, h, row; size_t at; };                                                 // blocks, bytes per row in the buffer, start in the buffer
static std::vector<Level> layout(const Case &c, size_t &total) {
    std::vector<Level> v; total = 0;
    for (int s = 0; s < c.slices; s++) for (int l = 0; l < c.levels; l++) {
        const int w = (std::max(1, c.W >> l) + c.block - 1) / c.block, h = (std::max(1, c.H >> l) + c.block - 1) / c.block, row = (w * c.bytes + 255) & ~255;
        v.push_back({w, h, row, total}); total += (size_t)row * h; }
    return v; }
static bool finish(id<MTLCommandBuffer> cb, const char *what) {
    [cb commit]; [cb waitUntilCompleted]; if (cb.status == MTLCommandBufferStatusCompleted && !cb.error) return true;
    printf("  %s: %s\n", what, cb.error.localizedDescription.UTF8String ?: "not completed"); return false; }
static void all(const Case &c, id<MTLBlitCommandEncoder> b, id<MTLTexture> t, id<MTLBuffer> buf, const std::vector<Level> &v, bool up) { // the whole texture from or into a buffer
    for (int s = 0, i = 0; s < c.slices; s++) for (int l = 0; l < c.levels; l++, i++) { const MTLSize z = MTLSizeMake(std::max(1, c.W >> l), std::max(1, c.H >> l), 1);
        if (up) [b copyFromBuffer:buf sourceOffset:v[i].at sourceBytesPerRow:v[i].row sourceBytesPerImage:0 sourceSize:z toTexture:t destinationSlice:s destinationLevel:l destinationOrigin:MTLOriginMake(0, 0, 0)];
        else [b copyFromTexture:t sourceSlice:s sourceLevel:l sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:z toBuffer:buf destinationOffset:v[i].at destinationBytesPerRow:v[i].row destinationBytesPerImage:0]; } }
static bool run(const Case &c) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:c.f width:c.W height:c.H mipmapped:NO];
    d.mipmapLevelCount = c.levels; d.storageMode = MTLStorageModePrivate; d.usage = MTLTextureUsageShaderRead;
    if (c.slices > 1) { d.textureType = MTLTextureType2DArray; d.arrayLength = c.slices; }
    size_t total; const std::vector<Level> v = layout(c, total); id<MTLTexture> tex[2]; id<MTLBuffer> in[2], out[2]; Bytes want[2]; const int target = c.same ? 0 : 1;
    id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    for (int i = 0; i < 2; i++) { tex[i] = [dev newTextureWithDescriptor:d]; in[i] = [dev newBufferWithLength:total options:MTLResourceStorageModeShared]; out[i] = [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
        want[i].resize(total); uint8_t *p = (uint8_t *)in[i].contents;
        for (size_t k = 0; k < total; k++) { seed = seed * 1664525 + 1013904223; p[k] = want[i][k] = c.f == MTLPixelFormatR16Float ? (seed >> 24) & 0x3f : seed >> 24; } // no NaN among the half floats
        all(c, b, tex[i], in[i], v, true); }
    [b endEncoding]; if (!finish(cb, "upload")) return false;
    id<MTLBuffer> mark = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    cb = [queue commandBuffer]; b = [cb blitCommandEncoder]; [b fillBuffer:mark range:NSMakeRange(0, 256) value:0x5a];
    [b copyFromTexture:tex[0] sourceSlice:c.ss sourceLevel:c.sl sourceOrigin:MTLOriginMake(c.sx, c.sy, 0) sourceSize:MTLSizeMake(c.w, c.h, 1) toTexture:tex[target] destinationSlice:c.ds destinationLevel:c.dl destinationOrigin:MTLOriginMake(c.dx, c.dy, 0)];
    [b endEncoding]; bool ok = finish(cb, "copy"); if (((uint8_t *)mark.contents)[255] != 0x5a) { printf("  the fill in the same command buffer is missing\n"); ok = false; }
    const Level &S = v[c.ss * c.levels + c.sl], &D = v[c.ds * c.levels + c.dl]; const Bytes from = want[0]; const int w = (c.w + c.block - 1) / c.block, h = (c.h + c.block - 1) / c.block; // the copy again, on the CPU
    for (int y = 0; y < h; y++) memcpy(&want[target][D.at + (size_t)D.row * (c.dy / c.block + y) + c.dx / c.block * c.bytes], &from[S.at + (size_t)S.row * (c.sy / c.block + y) + c.sx / c.block * c.bytes], w * c.bytes);
    cb = [queue commandBuffer]; b = [cb blitCommandEncoder]; for (int i = 0; i < 2; i++) all(c, b, tex[i], out[i], v, false); [b endEncoding]; if (!finish(cb, "read back")) return false;
    int wrong = 0; for (int i = 0; i < 2; i++) for (size_t n = 0; n < v.size(); n++) for (int y = 0; y < v[n].h; y++) for (int x = 0; x < v[n].w * c.bytes; x++) { const size_t k = v[n].at + (size_t)v[n].row * y + x;
        const uint8_t g = ((uint8_t *)out[i].contents)[k]; if (g != want[i][k] && !wrong++) printf("  first wrong byte: texture %d, slice %zu, level %zu, x %d (bytes), y %d: %02x instead of %02x\n", i, n / c.levels, n % c.levels, x, y, g, want[i][k]); }
    if (wrong) printf("  %d bytes wrong\n", wrong);
    return ok && !wrong; }
int main() { @autoreleasepool {
    dev = MTLCreateSystemDefaultDevice(); queue = [dev newCommandQueue]; int bad = 0, n = 0; printf("%s\n", dev.name.UTF8String); if (!queue) { puts("partcopy: FAILED, no device"); return 1; }
    for (const Case &c : cases) { @autoreleasepool { n++; if (c.block > 1 && !dev.supportsBCTextureCompression) { printf("not here  %s\n", c.name); continue; } const bool ok = run(c); bad += !ok; printf("%s  %s\n", ok ? "ok    " : "WRONG ", c.name); } }
    printf("partcopy: %s, %d of %d copies wrong\n", bad ? "FAILED" : "PASS", bad, n); return bad != 0; } }
