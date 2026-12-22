// SPDX-License-Identifier: BSD-2-Clause-Patent
// Indirect command buffers in the V2 driver. Included by NativeAdrenoMetalV2.mm after its encoders.
#define NM_ICB_BASE NMV2Object
#define NM_ICB_BARRIER_STAGES (MTLRenderStageVertex | MTLRenderStageFragment)
#include "NativeMetalICB.h"

static id<MTLIndirectCommandBuffer> nm_v2_new_icb(id<MTLDevice> device,
                                                  MTLIndirectCommandBufferDescriptor *descriptor,
                                                  NSUInteger count,
                                                  MTLResourceOptions options) {
    if (!descriptor || count == 0u || count > (1u << 24)) {
        nm_v2_oslog_err("newIndirectCommandBuffer -> nil (descriptor=%d maxCommandCount=%lu)", descriptor != nil, (unsigned long)count);
        return nil;
    }
    return [[NMV2IndirectCommandBuffer alloc] initWithDevice:device
                                                  descriptor:descriptor
                                                       count:count
                                                     options:options
                                                  resourceID:MTLResourceID{nm_v2_next_trace_id()}];
}

// What a replay has already read. The GPU of a Mac reads it later, so a CPU change before the commit would be used there.
@interface NMV2IndirectUse : NSObject {
@public
    NMV2IndirectCommandBuffer *_icb;
    NSUInteger _first;
    std::vector<uint32_t> _serials;
    id<MTLBuffer> _rangeBuffer;
    NSUInteger _rangeOffset;
    MTLIndirectCommandBufferExecutionRange _range;
}
@end
@implementation NMV2IndirectUse
@end

static void nm_v2_icb_error(__unsafe_unretained NMV2CommandBuffer *cb, int32_t code, NSString *message) {
    nm_v2_oslog_err("indirect command buffer: %s", message.UTF8String ?: "");
    nm_v2_diag_logf("indirect command buffer: %s", message.UTF8String ?: "");
    if (!cb) return;
    NMV2_LOCK(cb) {
        if (!cb->_error) cb->_error = nm_make_error(code, message);
    }
}

static NSMutableArray *nm_v2_icb_uses(__unsafe_unretained NMV2CommandBuffer *cb) {
    if (!cb->_indirectUses) cb->_indirectUses = [NSMutableArray array];
    return cb->_indirectUses;
}

// The object and range of an execution, or nil after recording an error.
static NMV2IndirectCommandBuffer *nm_v2_icb_begin(__unsafe_unretained NMV2CommandBuffer *cb, id<MTLIndirectCommandBuffer> buffer, NSRange range) {
    if (![(id)buffer isKindOfClass:[NMV2IndirectCommandBuffer class]]) {
        nm_v2_icb_error(cb, NM_V2_ERR_INVALID_ARG, @"executeCommandsInBuffer: not an indirect command buffer of this device");
        return nil;
    }
    NMV2IndirectCommandBuffer *icb = (NMV2IndirectCommandBuffer *)buffer;
    if (!nm_icb_range_ok(icb, range)) {
        nm_v2_icb_error(cb, NM_V2_ERR_INVALID_ARG,
                        [NSString stringWithFormat:@"executeCommandsInBuffer: range {%lu, %lu} is outside the buffer's %lu commands",
                         (unsigned long)range.location, (unsigned long)range.length, (unsigned long)icb.size]);
        return nil;
    }
    if (!icb->_everEncoded && range.length) {
        static std::once_flag once;
        std::call_once(once, [] {
            nm_v2_oslog_err("indirect command buffer executed that the CPU never wrote: nothing is drawn (encoding from a shader is unsupported)");
        });
    }
    nm_v2_cb_retain_fast(cb, icb);
    if (range.length) {
        NMV2IndirectUse *use = [NMV2IndirectUse new];
        use->_icb = icb;
        use->_first = range.location;
        const auto first = icb->_serials.begin() + (ptrdiff_t)range.location;
        use->_serials.assign(first, first + (ptrdiff_t)range.length);
        [nm_v2_icb_uses(cb) addObject:use];
    }
    return icb;
}

// The range that a buffer holds, when the CPU can know it now.
static BOOL nm_v2_icb_read_range(__unsafe_unretained NMV2CommandBuffer *cb, id<MTLBuffer> buffer, NSUInteger offset, NSRange *out) {
    __unsafe_unretained NMV2Buffer *b = nm_v2_as_buffer(buffer);
    NSString *why = nil;
    if (!b || (offset & 3u) || offset > b->_length || b->_length - offset < sizeof(MTLIndirectCommandBufferExecutionRange)) {
        why = @"no valid range at this offset of the indirect range buffer";
    } else if (b->_gpuEverWritten.load(std::memory_order_acquire)) {
        why = @"an indirect range that the GPU writes is unsupported";
    } else if (b.storageMode == MTLStorageModePrivate) {
        why = @"an indirect range in a private buffer is unsupported";
    }
    const uint8_t *bytes = why ? nullptr : (const uint8_t *)b.contents;
    if (!why && !bytes) why = @"the indirect range buffer has no CPU contents";
    if (why) {
        nm_v2_icb_error(cb, NM_V2_ERR_UNSUPPORTED, [@"executeCommandsInBuffer:indirectBuffer: " stringByAppendingString:why]);
        return NO;
    }
    NMV2IndirectUse *use = [NMV2IndirectUse new];
    memcpy(&use->_range, bytes + offset, sizeof(use->_range));
    use->_rangeBuffer = buffer;
    use->_rangeOffset = offset;
    nm_v2_cb_retain_fast(cb, b);
    [nm_v2_icb_uses(cb) addObject:use];
    *out = NSMakeRange(use->_range.location, use->_range.length);
    return YES;
}

static void nm_v2_icb_check_uses(NMV2CommandBuffer *cb) {
    NSArray<NMV2IndirectUse *> *uses = cb->_indirectUses;
    cb->_indirectUses = nil;
    for (NMV2IndirectUse *use in uses) {
        BOOL changed = NO;
        if (use->_icb) {
            changed = !std::equal(use->_serials.begin(), use->_serials.end(), use->_icb->_serials.begin() + (ptrdiff_t)use->_first);
        } else {
            const uint8_t *bytes = (const uint8_t *)use->_rangeBuffer.contents;
            changed = !bytes || memcmp(bytes + use->_rangeOffset, &use->_range, sizeof(use->_range)) != 0;
        }
        if (!changed) continue;
        nm_v2_icb_error(cb, NM_V2_ERR_UNSUPPORTED,
                        use->_icb ? @"commands of an indirect command buffer were changed after executeCommandsInBuffer and before commit (unsupported)"
                                  : @"an indirect range was changed after executeCommandsInBuffer and before commit (unsupported)");
        return;
    }
}

// The primary classes leave these protocol methods out (the resolver then installs a stub that does nothing).
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wobjc-protocol-method-implementation"
@implementation NMV2RenderCommandEncoder (IndirectCommands)
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    if (_ended || !_slots || !_cmdBuf || !_cmdBuf->_batch) return;
    NMV2IndirectCommandBuffer *icb = nm_v2_icb_begin(_cmdBuf, buffer, range);
    if (!icb || !range.length) return;
    constexpr uint32_t n = kNMV2MaxComputeBufferSlots;
    static_assert(n == nm_icb::kSlots);
    // Objects in the slot table are kept alive by the command buffer.
    struct Slots {
        __unsafe_unretained NMV2Buffer *buffers[n];
        __unsafe_unretained NMV2TransientBO *transient[n];
        uint64_t offsets[n], sizes[n];
    } vertex, fragment;
    uint32_t strides[n];
    const uint32_t vertexMask = _vsBufMask, fragmentMask = _fsBufMask;
    const BOOL ownBuffers = !icb->_inheritBuffers;
    if (ownBuffers) {
        memcpy((void *)vertex.buffers, (const void *)_slots->vertexBuffers, sizeof(vertex.buffers));
        memcpy((void *)vertex.transient, (const void *)_slots->vertexTransientBuffers, sizeof(vertex.transient));
        memcpy(vertex.offsets, _slots->vertexOffsets, sizeof(vertex.offsets));
        memcpy(vertex.sizes, _slots->vertexSizes, sizeof(vertex.sizes));
        memcpy(strides, _slots->vertexAttributeStrides, sizeof(strides));
        memcpy((void *)fragment.buffers, (const void *)_slots->fragmentBuffers, sizeof(fragment.buffers));
        memcpy((void *)fragment.transient, (const void *)_slots->fragmentTransientBuffers, sizeof(fragment.transient));
        memcpy(fragment.offsets, _slots->fragmentOffsets, sizeof(fragment.offsets));
        memcpy(fragment.sizes, _slots->fragmentSizes, sizeof(fragment.sizes));
    }
    NMV2RenderPipelineState *pipeline = _pipeline;
    NMV2DepthStencilState *depthStencil = _depthStencil;
    const float bias[3] = {_depthBias, _depthSlopeScale, _depthBiasClamp};
    const uint32_t clip = _depthClipClamp, cull = _cullMode, clockwise = _frontFacingCw, fill = _fillMode;
    NMV2Buffer *factors = _tessFactors; // patch commands bring their own
    const uint64_t factorsOffset = _tessFactorsOffset;
    const uint32_t factorsStride = _tessInstanceStride;

    NSString *why = nil;
    if (icb->_inheritPipeline && !pipeline) why = @"the buffer inherits the pipeline state, but the encoder has none";
    else why = nm_icb::replay(icb, range, self, vertexMask, fragmentMask);
    if (why) nm_v2_icb_error(_cmdBuf, NM_V2_ERR_UNSUPPORTED, [@"executeCommandsInBuffer: " stringByAppendingString:why]);

    if (ownBuffers) {
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t bit = 1u << i;
            if (_slots->vertexBuffers[i] != vertex.buffers[i] || _slots->vertexTransientBuffers[i] != vertex.transient[i] ||
                _slots->vertexOffsets[i] != vertex.offsets[i] || _slots->vertexSizes[i] != vertex.sizes[i]) {
                _slots->vertexBuffers[i] = vertex.buffers[i];
                _slots->vertexTransientBuffers[i] = vertex.transient[i];
                _slots->vertexOffsets[i] = vertex.offsets[i];
                _slots->vertexSizes[i] = vertex.sizes[i];
                _vsDirtyVbSlotMask |= bit;
                _vsDirtyBufMask |= bit;
                _vsDirectUboDirtyBufMask |= bit;
            }
            if (_slots->vertexAttributeStrides[i] != strides[i]) {
                _slots->vertexAttributeStrides[i] = strides[i];
                _vsStrideMask = strides[i] ? (_vsStrideMask | bit) : (_vsStrideMask & ~bit);
                _vsDirtyVbSlotMask |= bit;
            }
            if (_slots->fragmentBuffers[i] != fragment.buffers[i] || _slots->fragmentTransientBuffers[i] != fragment.transient[i] ||
                _slots->fragmentOffsets[i] != fragment.offsets[i] || _slots->fragmentSizes[i] != fragment.sizes[i]) {
                _slots->fragmentBuffers[i] = fragment.buffers[i];
                _slots->fragmentTransientBuffers[i] = fragment.transient[i];
                _slots->fragmentOffsets[i] = fragment.offsets[i];
                _slots->fragmentSizes[i] = fragment.sizes[i];
                _fsDirtyBufMask |= bit;
                _fsDirectUboDirtyBufMask |= bit;
            }
        }
        _vsBufMask = vertexMask;
        _fsBufMask = fragmentMask;
    }
    if (pipeline) [self setRenderPipelineState:pipeline];
    else _pipeline = nil;
    _tessFactors = factors;
    _tessFactorsOffset = factorsOffset;
    _tessInstanceStride = factorsStride;
    if (icb->_ownRaster) {
        [self setDepthStencilState:depthStencil];
        [self setDepthBias:bias[0] slopeScale:bias[1] clamp:bias[2]];
        [self setTriangleFillMode:fill ? MTLTriangleFillModeLines : MTLTriangleFillModeFill];
        if (_depthClipClamp != clip || _cullMode != cull || _frontFacingCw != clockwise) {
            _depthClipClamp = clip;
            _cullMode = cull;
            _frontFacingCw = clockwise;
            _depthBiasDirty = YES;
        }
    }
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer
                 indirectBuffer:(id<MTLBuffer>)rangeBuffer
           indirectBufferOffset:(NSUInteger)offset {
    if (_ended || !_cmdBuf || !_cmdBuf->_batch) return;
    NSRange range;
    if (nm_v2_icb_read_range(_cmdBuf, rangeBuffer, offset, &range)) [self executeCommandsInBuffer:buffer withRange:range];
}
@end

@implementation NMV2DeferredRenderCommandEncoder (IndirectCommands)
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    [self _push:^(NMV2RenderCommandEncoder *e) { [e executeCommandsInBuffer:buffer withRange:range]; }];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer
                 indirectBuffer:(id<MTLBuffer>)rangeBuffer
           indirectBufferOffset:(NSUInteger)offset {
    [self _push:^(NMV2RenderCommandEncoder *e) { [e executeCommandsInBuffer:buffer indirectBuffer:rangeBuffer indirectBufferOffset:offset]; }];
}
@end

@implementation NMV2ComputeCommandEncoder (IndirectCommands)
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    if (!_cmdBuf || !_cmdBuf->_batch) return;
    NMV2IndirectCommandBuffer *icb = nm_v2_icb_begin(_cmdBuf, buffer, range);
    if (!icb || !range.length) return;
    constexpr uint32_t n = kNMV2MaxComputeBufferSlots;
    __unsafe_unretained NMV2Buffer *buffers[n];
    __unsafe_unretained NMV2TransientBO *transient[n];
    uint64_t offsets[n], sizes[n], memory[n];
    memcpy((void *)buffers, (const void *)_boundBuffers, sizeof(buffers));
    memcpy((void *)transient, (const void *)_boundTransientBuffers, sizeof(transient));
    memcpy(offsets, _boundOffsets, sizeof(offsets));
    memcpy(sizes, _boundSizes, sizeof(sizes));
    memcpy(memory, _threadgroupMemLengths, sizeof(memory));
    const uint32_t mask = _csBufMask;
    const NSUInteger blockWidth = _imageblockWidth, blockHeight = _imageblockHeight;
    NMV2ComputePipelineState *pipeline = _unspecializedPipeline;

    NSString *why = nil;
    if (icb->_inheritPipeline && !pipeline) why = @"the buffer inherits the pipeline state, but the encoder has none";
    else why = nm_icb::replay(icb, range, self, mask);
    if (why) nm_v2_icb_error(_cmdBuf, NM_V2_ERR_UNSUPPORTED, [@"executeCommandsInBuffer: " stringByAppendingString:why]);

    for (uint32_t i = 0; i < n; ++i) {
        if (_boundBuffers[i] != buffers[i] || _boundTransientBuffers[i] != transient[i] ||
            _boundOffsets[i] != offsets[i] || _boundSizes[i] != sizes[i]) {
            _boundBuffers[i] = buffers[i];
            _boundTransientBuffers[i] = transient[i];
            _boundOffsets[i] = offsets[i];
            _boundSizes[i] = sizes[i];
            _csDirtyBufMask |= 1u << i;
        }
        if (_threadgroupMemLengths[i] != memory[i]) {
            _threadgroupMemLengths[i] = memory[i];
            _computePipelineDirty = YES;
            _csBindlessDirty = YES;
        }
    }
    _csBufMask = mask;
    [self setImageblockWidth:blockWidth height:blockHeight];
    if (pipeline) {
        [self setComputePipelineState:pipeline];
    } else {
        _unspecializedPipeline = nil;
        _pipeline = nil;
    }
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer
                 indirectBuffer:(id<MTLBuffer>)rangeBuffer
           indirectBufferOffset:(NSUInteger)offset {
    if (!_cmdBuf || !_cmdBuf->_batch) return;
    NSRange range;
    if (nm_v2_icb_read_range(_cmdBuf, rangeBuffer, offset, &range)) [self executeCommandsInBuffer:buffer withRange:range];
}
@end

// These act on the recorded commands when they are encoded: an execution is replayed when it is encoded too, so the order
// inside and between command buffers of one encoding thread is kept.
@implementation NMV2BlitCommandEncoder (IndirectCommands)
- (void)resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    NMV2IndirectCommandBuffer *icb = [(id)buffer isKindOfClass:[NMV2IndirectCommandBuffer class]] ? (NMV2IndirectCommandBuffer *)buffer : nil;
    if (!icb || !nm_icb_range_ok(icb, range)) {
        nm_v2_icb_error(_cmdBuf, NM_V2_ERR_INVALID_ARG, @"resetCommandsInBuffer: bad buffer or range");
        return;
    }
    [icb nmClear:range];
}
- (void)copyIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)source
                      sourceRange:(NSRange)range
                      destination:(id<MTLIndirectCommandBuffer>)destination
                 destinationIndex:(NSUInteger)first {
    Class cls = [NMV2IndirectCommandBuffer class];
    if (![(id)source isKindOfClass:cls] || ![(id)destination isKindOfClass:cls] ||
        !nm_icb_range_ok((NMV2IndirectCommandBuffer *)source, range) ||
        !nm_icb_range_ok((NMV2IndirectCommandBuffer *)destination, NSMakeRange(first, range.length))) {
        nm_v2_icb_error(_cmdBuf, NM_V2_ERR_INVALID_ARG, @"copyIndirectCommandBuffer: bad buffer or range");
        return;
    }
    [(NMV2IndirectCommandBuffer *)destination nmCopy:range from:(NMV2IndirectCommandBuffer *)source to:first];
}
- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    (void)buffer; (void)range;  // nothing to prepare: commands are replayed one by one
}
@end
#pragma clang diagnostic pop
