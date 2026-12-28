// SPDX-License-Identifier: BSD-2-Clause-Patent
// loadTexture of the MTLIO classes (NativeMetalIO.inc) with sourceBytesPerImage given and 0, which Apple's own queue takes for "rows
// without a gap". Runs on the Mac's GPU, and compares with Apple's queue.
#import <Metal/Metal.h>
#include <algorithm>
#include <atomic>
#include <fcntl.h>
#include <mutex>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include "../../objc/NativeAdrenoMetalV2/NativeMetalIO.inc"

int main() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { puts("skipped: no GPU"); return 0; }
        const NSUInteger width = 64, height = 32;
        std::vector<uint8_t> want(width * 4 * height * 8); // another part for each case
        for (size_t i = 0; i < want.size(); ++i) want[i] = (uint8_t)((i * 2654435761u) >> 24);
        NSString *path = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSUUID UUID].UUIDString];
        [[NSData dataWithBytes:want.data() length:want.size()] writeToFile:path atomically:NO];
        NSURL *url = [NSURL fileURLWithPath:path];
        MTLIOCommandQueueDescriptor *desc = [MTLIOCommandQueueDescriptor new];
        id<MTLIOCommandQueue> queues[2] = {[[NMV2IOCommandQueue alloc] initWithDevice:device descriptor:desc],
                                           [device newIOCommandQueueWithDescriptor:desc error:nil]};
        id<MTLIOFileHandle> files[2] = {[[NMV2IOFileHandle alloc] initWithURL:url compressed:NO method:MTLIOCompressionMethodZlib error:nil],
                                        [device newIOFileHandleWithURL:url error:nil]};
        unlink(path.fileSystemRepresentation);
        int bad = 0;
        size_t at = 0;
        for (int apple = 0; apple < 2; ++apple) for (int bc1 = 0; bc1 < 2; ++bc1) for (int zero = 0; zero < 2; ++zero) {
            const NSUInteger row = bc1 ? width / 4 * 8 : width * 4, image = row * (bc1 ? height / 4 : height);
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:bc1 ? MTLPixelFormatBC1_RGBA : MTLPixelFormatRGBA8Unorm
                                                                                          width:width height:height mipmapped:NO];
            td.storageMode = MTLStorageModePrivate;
            id<MTLTexture> texture = [device newTextureWithDescriptor:td];
            id<MTLIOCommandBuffer> load = [queues[apple] commandBuffer];
            [load loadTexture:texture slice:0 level:0 size:MTLSizeMake(width, height, 1) sourceBytesPerRow:row sourceBytesPerImage:zero ? 0 : image
                destinationOrigin:MTLOriginMake(0, 0, 0) sourceHandle:files[apple] sourceHandleOffset:at];
            [load commit];
            [load waitUntilCompleted];
            id<MTLBuffer> back = [device newBufferWithLength:image options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [[device newCommandQueue] commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromTexture:texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(width, height, 1)
                         toBuffer:back destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:image];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const bool ok = load.status == MTLIOStatusComplete && !memcmp(back.contents, want.data() + at, image);
            printf("%s %s, %s, sourceBytesPerImage %s\n", ok ? "ok   " : "WRONG", apple ? "Apple's queue" : "our queue", bc1 ? "BC1" : "RGBA8",
                   zero ? "0" : "given");
            bad += !ok;
            at += width * 4 * height;
        }
        return bad != 0;
    }
}
