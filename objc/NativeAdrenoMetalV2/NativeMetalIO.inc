// NativeMetalIO.inc: Metal's fast resource loading (MTLIOCommandQueue) with normal file reads on the CPU. Uses only public Metal calls, so
// a test can run it on Apple's GPU, too. As measured on macOS, reading past the end of a file is no error and leaves the rest of the destination
// alone, copyStatusToBuffer writes 8 bytes, and a buffer cancelled before it runs loads nothing.

#include <compression.h>

// Files of MTLIOCompressionContext: this header, `count` entries, then the chunks.
struct NMV2IOFileHeader { uint32_t magic, version; uint64_t chunkBytes, count; };
struct NMV2IOChunk { uint64_t compressed, offset, bytes; };
static const uint32_t kNMV2IOMagic = 0xbadc0feeu;

static NSError *nm_v2_io_error(MTLIOError code, NSString *text) {
    return [NSError errorWithDomain:MTLIOErrorDomain code:code userInfo:@{NSLocalizedDescriptionKey : text}];
}

@interface NMV2IOFileHandle : NSObject <MTLIOFileHandle> {
@public
    int _fd;
    uint64_t _chunkBytes; // 0: a raw file
    std::vector<NMV2IOChunk> _chunks;
    compression_algorithm _algorithm;
}
@property (nullable, copy, atomic) NSString *label;
@end

@implementation NMV2IOFileHandle
- (void)dealloc {
    if (_fd >= 0) close(_fd);
}
- (instancetype)initWithURL:(NSURL *)url compressed:(BOOL)compressed method:(MTLIOCompressionMethod)method error:(NSError **)error {
    if (!(self = [super init])) return nil;
    _fd = url.fileSystemRepresentation ? open(url.fileSystemRepresentation, O_RDONLY | O_CLOEXEC) : -1;
    if (_fd < 0) {
        const BOOL missing = errno == ENOENT;
        if (error) *error = [NSError errorWithDomain:NSCocoaErrorDomain code:missing ? NSFileReadNoSuchFileError : NSFileReadUnknownError
                                            userInfo:@{NSURLErrorKey : url ?: [NSURL URLWithString:@""], NSUnderlyingErrorKey : [NSError errorWithDomain:NSPOSIXErrorDomain code:errno userInfo:nil]}];
        return nil;
    }
    if (!compressed) return self;
    NMV2IOFileHeader h{};
    struct stat st{};
    bool ok = fstat(_fd, &st) == 0 && pread(_fd, &h, sizeof(h), 0) == (ssize_t)sizeof(h) && h.magic == kNMV2IOMagic && h.version == 0u &&
              h.chunkBytes != 0u && h.chunkBytes <= (1ull << 30) && h.count <= (uint64_t)st.st_size / sizeof(NMV2IOChunk);
    if (ok && h.count) {
        _chunks.resize((size_t)h.count);
        const size_t want = _chunks.size() * sizeof(NMV2IOChunk);
        ok = want <= SSIZE_MAX && pread(_fd, _chunks.data(), want, sizeof(h)) == (ssize_t)want;
        for (const NMV2IOChunk &c : _chunks) {
            ok = ok && c.compressed <= 1u && c.offset <= (uint64_t)st.st_size && c.bytes <= (uint64_t)st.st_size - c.offset &&
                 (c.compressed || c.bytes <= h.chunkBytes);
        }
    }
    if (!ok) {
        if (error) *error = nm_v2_io_error(MTLIOErrorInternal, @"Failed to open the file because it was not compressed with MTLIOCompressionContext");
        return nil;
    }
    _chunkBytes = h.chunkBytes;
    switch (method) {
        case MTLIOCompressionMethodZlib: _algorithm = COMPRESSION_ZLIB; break;
        case MTLIOCompressionMethodLZFSE: _algorithm = COMPRESSION_LZFSE; break;
        case MTLIOCompressionMethodLZ4: _algorithm = COMPRESSION_LZ4_RAW; break;
        case MTLIOCompressionMethodLZMA: _algorithm = COMPRESSION_LZMA; break;
        case MTLIOCompressionMethodLZBitmap: _algorithm = COMPRESSION_LZBITMAP; break;
        default:
            if (error) *error = nm_v2_io_error(MTLIOErrorInternal, @"unknown compression method");
            return nil;
    }
    return self;
}
static bool nm_v2_io_pread(int fd, uint8_t *dst, uint64_t bytes, uint64_t at, uint64_t *done) {
    *done = 0;
    while (*done < bytes) {
        const ssize_t n = pread(fd, dst + *done, (size_t)std::min<uint64_t>(bytes - *done, 64u << 20), (off_t)(at + *done));
        if (n == 0) break; // past the end
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        *done += (uint64_t)n;
    }
    return true;
}
// Reads up to `bytes` of the (uncompressed) content. False: the file cannot be read or is damaged. The part behind the end stays as it was.
- (bool)readInto:(uint8_t *)dst bytes:(uint64_t)bytes at:(uint64_t)at {
    uint64_t got = 0;
    if (!_chunkBytes) return at > (uint64_t)INT64_MAX - bytes ? true : nm_v2_io_pread(_fd, dst, bytes, at, &got);
    std::vector<uint8_t> packed, whole;
    while (bytes) {
        const uint64_t index = at / _chunkBytes, skip = at % _chunkBytes;
        if (index >= _chunks.size()) return true;
        const NMV2IOChunk &c = _chunks[(size_t)index];
        const uint64_t want = std::min(bytes, _chunkBytes - skip);
        if (!c.compressed) {
            if (skip < c.bytes && !nm_v2_io_pread(_fd, dst, std::min(want, c.bytes - skip), c.offset + skip, &got)) return false;
        } else {
            packed.resize((size_t)c.bytes);
            if (!nm_v2_io_pread(_fd, packed.data(), c.bytes, c.offset, &got) || got != c.bytes) return false;
            const bool direct = skip == 0 && want == _chunkBytes;
            if (!direct) whole.resize((size_t)_chunkBytes);
            const size_t n = compression_decode_buffer(direct ? dst : whole.data(), (size_t)_chunkBytes, packed.data(), packed.size(), nullptr, _algorithm);
            if (n == 0) return false;
            if (!direct && skip < n) memcpy(dst, whole.data() + skip, (size_t)std::min<uint64_t>(want, n - skip));
        }
        dst += want;
        at += want;
        bytes -= want;
    }
    return true;
}
@end

@class NMV2IOCommandBuffer;
@interface NMV2IOCommandQueue : NSObject <MTLIOCommandQueue> {
@public
    id<MTLDevice> _device;
    dispatch_queue_t _work;
    std::mutex _copyLock;
    id<MTLCommandQueue> _copyQueue; // made for the first texture
}
@property (nullable, copy, atomic) NSString *label;
@end

@interface NMV2IOCommandBuffer : NSObject <MTLIOCommandBuffer> {
@public
    NMV2IOCommandQueue *_queue;
    NSMutableArray<BOOL (^)(NMV2IOCommandBuffer *)> *_commands; // a command returns NO to stop the buffer
    NSMutableArray<MTLIOCommandBufferHandler> *_handlers;
    dispatch_semaphore_t _committed;
    dispatch_group_t _running;
    std::mutex _lock;
    std::atomic<bool> _cancel;
    std::atomic<NSInteger> _status;
    BOOL _enqueued, _wasCommitted;
    NSError *_error;
}
@property (nullable, copy, atomic) NSString *label;
@end

@implementation NMV2IOCommandBuffer
- (instancetype)initWithQueue:(NMV2IOCommandQueue *)queue {
    if (!(self = [super init])) return nil;
    _queue = queue;
    _commands = [NSMutableArray new];
    _handlers = [NSMutableArray new];
    _committed = dispatch_semaphore_create(0);
    _running = dispatch_group_create();
    dispatch_group_enter(_running);
    _status = MTLIOStatusPending;
    return self;
}
- (void)dealloc {
    if (!_wasCommitted) dispatch_group_leave(_running); // a group must not be freed while it is entered
}
- (MTLIOStatus)status { return (MTLIOStatus)_status.load(); }
- (NSError *)error {
    std::lock_guard<std::mutex> g(_lock);
    return _error;
}
- (BOOL)fail:(NSString *)text {
    std::lock_guard<std::mutex> g(_lock);
    if (!_error) _error = nm_v2_io_error(MTLIOErrorInternal, text);
    return NO;
}
- (void)add:(BOOL (^)(NMV2IOCommandBuffer *))command {
    std::lock_guard<std::mutex> g(_lock);
    if (!_wasCommitted) [_commands addObject:command];
}
- (void)addCompletedHandler:(MTLIOCommandBufferHandler)block {
    std::lock_guard<std::mutex> g(_lock);
    if (block && !_wasCommitted) [_handlers addObject:[block copy]];
}
- (void)loadBytes:(void *)pointer size:(NSUInteger)size sourceHandle:(id<MTLIOFileHandle>)handle sourceHandleOffset:(NSUInteger)at {
    NMV2IOFileHandle *f = [handle isKindOfClass:[NMV2IOFileHandle class]] ? (NMV2IOFileHandle *)handle : nil;
    [self add:^BOOL(NMV2IOCommandBuffer *c) {
        return (f && pointer && [f readInto:(uint8_t *)pointer bytes:size at:at]) ? YES : [c fail:@"loadBytes: the file could not be read"];
    }];
}
// Runs one blit on the queue's own command queue and waits for it.
- (BOOL)copy:(void (^)(id<MTLBlitCommandEncoder>))encode {
    id<MTLCommandQueue> q;
    {
        std::lock_guard<std::mutex> g(_queue->_copyLock);
        if (!_queue->_copyQueue) _queue->_copyQueue = [_queue->_device newCommandQueue];
        q = _queue->_copyQueue;
    }
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
    if (!e) return NO;
    encode(e);
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted;
}
- (void)loadBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset size:(NSUInteger)size sourceHandle:(id<MTLIOFileHandle>)handle
    sourceHandleOffset:(NSUInteger)at {
    NMV2IOFileHandle *f = [handle isKindOfClass:[NMV2IOFileHandle class]] ? (NMV2IOFileHandle *)handle : nil;
    [self add:^BOOL(NMV2IOCommandBuffer *c) {
        if (!f || !buffer || offset > buffer.length || size > buffer.length - offset) return [c fail:@"loadBuffer: bad buffer, range or file"];
        if (!size) return YES;
        uint8_t *mem = buffer.storageMode == MTLStorageModePrivate ? nullptr : (uint8_t *)buffer.contents;
        if (mem) {
            if (![f readInto:mem + offset bytes:size at:at]) return [c fail:@"loadBuffer: the file could not be read"];
            if (buffer.storageMode == MTLStorageModeManaged) [buffer didModifyRange:NSMakeRange(offset, size)];
            return YES;
        }
        id<MTLBuffer> stage = [c->_queue->_device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!stage || ![f readInto:(uint8_t *)stage.contents bytes:size at:at]) return [c fail:@"loadBuffer: the file could not be read"];
        return [c copy:^(id<MTLBlitCommandEncoder> e) { [e copyFromBuffer:stage sourceOffset:0 toBuffer:buffer destinationOffset:offset size:size]; }]
                   ? YES : [c fail:@"loadBuffer: the copy to the private buffer failed"];
    }];
}
- (void)loadTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level size:(MTLSize)size
    sourceBytesPerRow:(NSUInteger)rowBytes sourceBytesPerImage:(NSUInteger)imageBytes destinationOrigin:(MTLOrigin)origin
    sourceHandle:(id<MTLIOFileHandle>)handle sourceHandleOffset:(NSUInteger)at {
    NMV2IOFileHandle *f = [handle isKindOfClass:[NMV2IOFileHandle class]] ? (NMV2IOFileHandle *)handle : nil;
    [self add:^BOOL(NMV2IOCommandBuffer *c) {
        if (!f || !texture || !size.width || !size.height || !size.depth) return [c fail:@"loadTexture: bad texture, size or file"];
        // 0 bytes per image: rows without a gap, as in a blit. For block formats more than needed, but never too little.
        const NSUInteger total = (imageBytes ? std::max(imageBytes, rowBytes) : rowBytes * size.height) * size.depth;
        id<MTLBuffer> stage = total ? [c->_queue->_device newBufferWithLength:total options:MTLResourceStorageModeShared] : nil;
        if (!stage || ![f readInto:(uint8_t *)stage.contents bytes:total at:at]) return [c fail:@"loadTexture: the file could not be read"];
        return [c copy:^(id<MTLBlitCommandEncoder> e) {
                   [e copyFromBuffer:stage sourceOffset:0 sourceBytesPerRow:rowBytes sourceBytesPerImage:imageBytes sourceSize:size
                           toTexture:texture destinationSlice:slice destinationLevel:level destinationOrigin:origin];
               }] ? YES : [c fail:@"loadTexture: the copy to the texture failed"];
    }];
}
- (void)copyStatusToBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset {
    [self add:^BOOL(NMV2IOCommandBuffer *c) {
        if (!buffer || offset > buffer.length || buffer.length - offset < 8 || !buffer.contents) return [c fail:@"copyStatusToBuffer: bad buffer or offset"];
        const int64_t s = MTLIOStatusComplete; // commands run in order, and a failed one ends the buffer
        memcpy((uint8_t *)buffer.contents + offset, &s, 8);
        return YES;
    }];
}
- (void)waitForEvent:(id<MTLSharedEvent>)event value:(uint64_t)value {
    [self add:^BOOL(NMV2IOCommandBuffer *c) {
        while (event && event.signaledValue < value && !c->_cancel) [event waitUntilSignaledValue:value timeoutMS:100];
        return YES;
    }];
}
- (void)signalEvent:(id<MTLSharedEvent>)event value:(uint64_t)value {
    [self add:^BOOL(NMV2IOCommandBuffer *c) { (void)c; if (event.signaledValue < value) event.signaledValue = value; return YES; }];
}
- (void)addBarrier {} // the commands of a buffer run one after another
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}
- (void)tryCancel { _cancel = true; }
- (void)enqueue {
    {
        std::lock_guard<std::mutex> g(_lock);
        if (_enqueued) return;
        _enqueued = YES;
    }
    dispatch_async(_queue->_work, ^{
        dispatch_semaphore_wait(self->_committed, DISPATCH_TIME_FOREVER);
        [self run];
    });
}
- (void)commit {
    BOOL enqueued;
    {
        std::lock_guard<std::mutex> g(_lock);
        if (_wasCommitted) return;
        _wasCommitted = YES;
        enqueued = _enqueued;
        _enqueued = YES;
    }
    if (enqueued) dispatch_semaphore_signal(_committed);
    else dispatch_async(_queue->_work, ^{ [self run]; });
}
- (void)run {
    @autoreleasepool {
        BOOL ok = YES, cancelled = NO;
        for (BOOL (^command)(NMV2IOCommandBuffer *) in _commands) {
            if ((cancelled = _cancel)) break;
            if (!(ok = command(self))) break;
        }
        _commands = nil;
        _status = !ok ? MTLIOStatusError : cancelled ? MTLIOStatusCancelled : MTLIOStatusComplete;
        NSArray<MTLIOCommandBufferHandler> *handlers = _handlers;
        _handlers = nil;
        for (MTLIOCommandBufferHandler h in handlers) h(self);
        dispatch_group_leave(_running);
    }
}
- (void)waitUntilCompleted { dispatch_group_wait(_running, DISPATCH_TIME_FOREVER); }
@end

@implementation NMV2IOCommandQueue
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTLIOCommandQueueDescriptor *)descriptor {
    if (!(self = [super init])) return nil;
    _device = device;
    const qos_class_t qos = descriptor.priority == MTLIOPriorityHigh  ? QOS_CLASS_USER_INITIATED
                            : descriptor.priority == MTLIOPriorityLow ? QOS_CLASS_UTILITY
                                                                      : QOS_CLASS_DEFAULT;
    _work = dispatch_queue_create("NativeMetalV2.io", dispatch_queue_attr_make_with_qos_class(
                                                          descriptor.type == MTLIOCommandQueueTypeSerial ? DISPATCH_QUEUE_SERIAL : DISPATCH_QUEUE_CONCURRENT, qos, 0));
    return self;
}
- (id<MTLIOCommandBuffer>)commandBuffer { return [[NMV2IOCommandBuffer alloc] initWithQueue:self]; }
- (id<MTLIOCommandBuffer>)commandBufferWithUnretainedReferences { return [[NMV2IOCommandBuffer alloc] initWithQueue:self]; }
- (void)enqueueBarrier { dispatch_barrier_async(_work, ^{}); }
@end
