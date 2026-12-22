// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
// Indirect command buffers: commands recorded by the CPU and replayed through an encoder's ordinary bind, draw and
// dispatch calls. This file knows nothing about the driver, so notes/icb/shim can run the same code on Apple's encoders.
// A shader cannot write these commands: there is no GPU copy of them.
#import <Metal/Metal.h>
#include <memory>
#include <vector>

#ifndef NM_ICB_BASE
#define NM_ICB_BASE NSObject
#endif
// Stages of a render command's setBarrier. Tile-based Apple GPUs cannot wait for fragment work inside a pass.
#ifndef NM_ICB_BARRIER_STAGES
#define NM_ICB_BARRIER_STAGES MTLRenderStageVertex
#endif

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-completeness"
namespace nm_icb {

constexpr NSUInteger kSlots = 31;
constexpr NSUInteger kNoStride = NSUIntegerMax;  // MTLAttributeStrideStatic

enum class Kind : uint8_t { None, Draw, DrawIndexed, DrawPatches, DrawIndexedPatches, DispatchThreadgroups, DispatchThreads, Refused };
enum RasterBit : uint8_t { DepthStencil = 1, DepthBias = 2, DepthClip = 4, Cull = 8, Winding = 16, Fill = 32 };

struct Binding {
    id<MTLBuffer> buffer;
    NSUInteger offset;
    NSUInteger stride;
    uint8_t slot;
};

struct Command {
    Kind kind = Kind::None;
    BOOL barrier = NO;
    const char *refused = nullptr;     // why the last draw of this command cannot run
    id pipeline = nil;
    std::vector<Binding> bindings[2];  // 0 vertex or kernel, 1 fragment
    std::vector<std::pair<uint8_t, NSUInteger>> threadgroupMemory;
    MTLPrimitiveType primitive = MTLPrimitiveTypePoint;
    MTLIndexType indexType = MTLIndexTypeUInt16;
    id<MTLBuffer> indexBuffer = nil;
    NSUInteger start = 0, count = 0, instances = 0, baseInstance = 0;  // start: first vertex or index buffer offset
    NSInteger baseVertex = 0;
    // Patch draws: start and count are patches, indexBuffer holds the control point indices.
    NSUInteger controlPoints = 0, controlPointIndexOffset = 0;
    id<MTLBuffer> patchIndices = nil, factors = nil;
    NSUInteger patchIndicesOffset = 0, factorsOffset = 0, factorsStride = 0;
    MTLSize grid = {0, 0, 0}, group = {0, 0, 0}, imageblock = {0, 0, 0};
    BOOL hasStageIn = NO;
    MTLRegion stageIn = {{0, 0, 0}, {0, 0, 0}};
    // Only used when the descriptor says that the encoder's value is not inherited. Metal's defaults.
    id<MTLDepthStencilState> depthStencil = nil;
    float bias[3] = {0, 0, 0};
    MTLDepthClipMode clip = MTLDepthClipModeClip;
    MTLCullMode cull = MTLCullModeNone;
    MTLWinding winding = MTLWindingClockwise;
    MTLTriangleFillMode fill = MTLTriangleFillModeFill;

    void bind(unsigned stage, id<MTLBuffer> buffer, NSUInteger offset, NSUInteger stride, NSUInteger slot) {
        if (slot >= kSlots) return;
        for (Binding &b : bindings[stage]) {
            if (b.slot == slot) { b.buffer = buffer; b.offset = offset; b.stride = stride; return; }
        }
        bindings[stage].push_back({buffer, offset, stride, (uint8_t)slot});
    }
};

} // namespace nm_icb

@interface NMV2IndirectCommandBuffer : NM_ICB_BASE <MTLIndirectCommandBuffer> {
@public
    __weak id<MTLDevice> _device;
    MTLIndirectCommandBufferDescriptor *_descriptor;
    MTLResourceOptions _options;
    MTLResourceID _resourceID;
    BOOL _inheritPipeline, _inheritBuffers, _strides;
    uint8_t _ownRaster;                                          // nm_icb::RasterBit: set by the command, not the encoder
    BOOL _everEncoded;                                           // some command was written by the CPU
    std::vector<std::unique_ptr<nm_icb::Command>> _commands;     // threads may encode different commands at once
    std::vector<uint32_t> _serials;                              // counts CPU changes of each command
}
@property(copy, nullable) NSString *label;
- (instancetype)initWithDevice:(id<MTLDevice>)device
                    descriptor:(MTLIndirectCommandBufferDescriptor *)descriptor
                         count:(NSUInteger)count
                       options:(MTLResourceOptions)options
                    resourceID:(MTLResourceID)resourceID;
// The blit encoder's operations. They happen on the GPU's timeline in Metal, so they do not count as CPU changes.
- (void)nmClear:(NSRange)range;
- (void)nmCopy:(NSRange)range from:(NMV2IndirectCommandBuffer *)source to:(NSUInteger)first;
@end

@interface NMV2IndirectRenderCommand : NSObject <MTLIndirectRenderCommand> {
@public
    NMV2IndirectCommandBuffer *_icb;
    NSUInteger _index;
}
@end

@interface NMV2IndirectComputeCommand : NSObject <MTLIndirectComputeCommand> {
@public
    NMV2IndirectCommandBuffer *_icb;
    NSUInteger _index;
}
@end

static inline BOOL nm_icb_range_ok(NMV2IndirectCommandBuffer *icb, NSRange r) {
    const NSUInteger n = icb->_commands.size();
    return r.location <= n && r.length <= n - r.location;
}

static inline nm_icb::Command &nm_icb_edit(NMV2IndirectCommandBuffer *icb, NSUInteger index) {
    std::unique_ptr<nm_icb::Command> &c = icb->_commands[index];
    if (!c) c = std::make_unique<nm_icb::Command>();
    icb->_serials[index]++;
    icb->_everEncoded = YES;
    return *c;
}

@implementation NMV2IndirectCommandBuffer
- (instancetype)initWithDevice:(id<MTLDevice>)device
                    descriptor:(MTLIndirectCommandBufferDescriptor *)descriptor
                         count:(NSUInteger)count
                       options:(MTLResourceOptions)options
                    resourceID:(MTLResourceID)resourceID {
    if (!(self = [super init])) return nil;
    _device = device;
    _descriptor = [descriptor copy];
    _options = options;
    _resourceID = resourceID;
    _inheritPipeline = descriptor.inheritPipelineState;
    _inheritBuffers = descriptor.inheritBuffers;
    _strides = descriptor.supportDynamicAttributeStride;
    if (!descriptor.inheritDepthStencilState) _ownRaster |= nm_icb::DepthStencil;
    if (!descriptor.inheritDepthBias) _ownRaster |= nm_icb::DepthBias;
    if (!descriptor.inheritDepthClipMode) _ownRaster |= nm_icb::DepthClip;
    if (!descriptor.inheritCullMode) _ownRaster |= nm_icb::Cull;
    if (!descriptor.inheritFrontFacingWinding) _ownRaster |= nm_icb::Winding;
    if (!descriptor.inheritTriangleFillMode) _ownRaster |= nm_icb::Fill;
    _commands.resize(count);
    _serials.resize(count);
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (MTLIndirectCommandBufferDescriptor *)descriptor { return [_descriptor copy]; }
- (NSUInteger)size { return _commands.size(); }
- (MTLResourceID)gpuResourceID { return _resourceID; }
- (uint64_t)uniqueIdentifier { return _resourceID._impl; }
- (uint64_t)gpuHandle { return _resourceID._impl; }
- (uint64_t)allocationID { return _resourceID._impl; }
- (NSUInteger)allocatedSize { return _commands.size() * sizeof(nm_icb::Command); }
- (MTLResourceOptions)resourceOptions { return _options; }
- (MTLResourceOptions)unfilteredResourceOptions { return _options; }
- (NSUInteger)protectionOptions { return 0; }
- (MTLStorageMode)storageMode {
    return (MTLStorageMode)((_options & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift);
}
- (MTLCPUCacheMode)cpuCacheMode {
    return (MTLCPUCacheMode)((_options & MTLResourceCPUCacheModeMask) >> MTLResourceCPUCacheModeShift);
}
- (MTLHazardTrackingMode)hazardTrackingMode {
    return (_options & MTLResourceHazardTrackingModeMask) == MTLResourceHazardTrackingModeUntracked
        ? MTLHazardTrackingModeUntracked : MTLHazardTrackingModeTracked;
}
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    (void)state;
    return MTLPurgeableStateNonVolatile;
}
- (id<MTLHeap>)heap { return nil; }
- (NSUInteger)heapOffset { return 0; }
- (void)makeAliasable {}
- (BOOL)isAliasable { return NO; }
- (BOOL)isComplete { return YES; }
- (BOOL)isWriteComplete { return YES; }
- (BOOL)isPurgeable { return NO; }
- (void)waitUntilComplete {}
- (kern_return_t)setOwnerWithIdentity:(task_id_token_t)token {
    (void)token;
    return KERN_SUCCESS;
}
- (id<MTLIndirectRenderCommand>)indirectRenderCommandAtIndex:(NSUInteger)index {
    if (index >= _commands.size()) return nil;
    NMV2IndirectRenderCommand *c = [NMV2IndirectRenderCommand new];
    c->_icb = self;
    c->_index = index;
    return c;
}
- (id<MTLIndirectComputeCommand>)indirectComputeCommandAtIndex:(NSUInteger)index {
    if (index >= _commands.size()) return nil;
    NMV2IndirectComputeCommand *c = [NMV2IndirectComputeCommand new];
    c->_icb = self;
    c->_index = index;
    return c;
}
- (void)resetWithRange:(NSRange)range {
    if (!nm_icb_range_ok(self, range)) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        _commands[range.location + i].reset();
        _serials[range.location + i]++;
    }
}
- (void)nmClear:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) _commands[range.location + i].reset();
}
- (void)nmCopy:(NSRange)range from:(NMV2IndirectCommandBuffer *)source to:(NSUInteger)first {
    std::vector<std::unique_ptr<nm_icb::Command>> copies(range.length);
    for (NSUInteger i = 0; i < range.length; ++i) {
        const std::unique_ptr<nm_icb::Command> &c = source->_commands[range.location + i];
        if (c) copies[i] = std::make_unique<nm_icb::Command>(*c);
    }
    for (NSUInteger i = 0; i < range.length; ++i) _commands[first + i] = std::move(copies[i]);
    if (source->_everEncoded) _everEncoded = YES;
}
@end

@implementation NMV2IndirectRenderCommand
- (nm_icb::Command &)edit { return nm_icb_edit(_icb, _index); }
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState { self.edit.pipeline = pipelineState; }
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    self.edit.bind(0, buffer, offset, nm_icb::kNoStride, index);
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer
                 offset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index {
    self.edit.bind(0, buffer, offset, stride, index);
}
- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    self.edit.bind(1, buffer, offset, nm_icb::kNoStride, index);
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance {
    nm_icb::Command &c = self.edit;
    c.kind = nm_icb::Kind::Draw;
    c.primitive = primitiveType;
    c.start = vertexStart;
    c.count = vertexCount;
    c.instances = instanceCount;
    c.baseInstance = baseInstance;
    c.indexBuffer = nil;
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance {
    nm_icb::Command &c = self.edit;
    c.kind = nm_icb::Kind::DrawIndexed;
    c.primitive = primitiveType;
    c.indexType = indexType;
    c.indexBuffer = indexBuffer;
    c.start = indexBufferOffset;
    c.count = indexCount;
    c.instances = instanceCount;
    c.baseVertex = baseVertex;
    c.baseInstance = baseInstance;
}
- (void)refuse:(const char *)why {
    nm_icb::Command &c = self.edit;
    c.kind = nm_icb::Kind::Refused;
    c.refused = why;
}
- (void)nmPatches:(nm_icb::Kind)kind points:(NSUInteger)points start:(NSUInteger)start count:(NSUInteger)count indices:(id<MTLBuffer>)indices offset:(NSUInteger)indicesOffset
    controlPoints:(id<MTLBuffer>)controlPoints offset:(NSUInteger)controlPointsOffset instances:(NSUInteger)instances base:(NSUInteger)base
          factors:(id<MTLBuffer>)factors offset:(NSUInteger)factorsOffset stride:(NSUInteger)stride {
    nm_icb::Command &c = self.edit;
    c.kind = kind;
    c.controlPoints = points;
    c.start = start;
    c.count = count;
    c.instances = instances;
    c.baseInstance = base;
    c.patchIndices = indices;
    c.patchIndicesOffset = indicesOffset;
    c.indexBuffer = controlPoints;
    c.controlPointIndexOffset = controlPointsOffset;
    c.factors = factors;
    c.factorsOffset = factorsOffset;
    c.factorsStride = stride;
}
- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints
                       patchStart:(NSUInteger)patchStart
                       patchCount:(NSUInteger)patchCount
                 patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
           patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
                    instanceCount:(NSUInteger)instanceCount
                     baseInstance:(NSUInteger)baseInstance
         tessellationFactorBuffer:(id<MTLBuffer>)buffer
   tessellationFactorBufferOffset:(NSUInteger)offset
tessellationFactorBufferInstanceStride:(NSUInteger)instanceStride {
    [self nmPatches:nm_icb::Kind::DrawPatches points:numberOfPatchControlPoints start:patchStart count:patchCount indices:patchIndexBuffer offset:patchIndexBufferOffset
         controlPoints:nil offset:0 instances:instanceCount base:baseInstance factors:buffer offset:offset stride:instanceStride];
}
- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints
                       patchStart:(NSUInteger)patchStart
                       patchCount:(NSUInteger)patchCount
                 patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
           patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
          controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer
    controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset
                    instanceCount:(NSUInteger)instanceCount
                     baseInstance:(NSUInteger)baseInstance
         tessellationFactorBuffer:(id<MTLBuffer>)buffer
   tessellationFactorBufferOffset:(NSUInteger)offset
tessellationFactorBufferInstanceStride:(NSUInteger)instanceStride {
    [self nmPatches:nm_icb::Kind::DrawIndexedPatches points:numberOfPatchControlPoints start:patchStart count:patchCount indices:patchIndexBuffer offset:patchIndexBufferOffset
         controlPoints:controlPointIndexBuffer offset:controlPointIndexBufferOffset instances:instanceCount base:baseInstance factors:buffer offset:offset stride:instanceStride];
}
- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {}
- (void)setObjectBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {}
- (void)setMeshBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {}
- (void)drawMeshThreadgroups:(MTLSize)threadgroupsPerGrid
 threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
   threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    [self refuse:"mesh shaders (drawMeshThreadgroups) are unsupported"];
}
- (void)drawMeshThreads:(MTLSize)threadsPerGrid
threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
  threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    [self refuse:"mesh shaders (drawMeshThreads) are unsupported"];
}
- (void)setBarrier { self.edit.barrier = YES; }
- (void)clearBarrier { self.edit.barrier = NO; }
- (void)setDepthStencilState:(id<MTLDepthStencilState>)depthStencilState { self.edit.depthStencil = depthStencilState; }
- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp {
    nm_icb::Command &c = self.edit;
    c.bias[0] = depthBias;
    c.bias[1] = slopeScale;
    c.bias[2] = clamp;
}
- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode { self.edit.clip = depthClipMode; }
- (void)setCullMode:(MTLCullMode)cullMode { self.edit.cull = cullMode; }
- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding { self.edit.winding = frontFacingWinding; }
- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode { self.edit.fill = fillMode; }
- (void)reset { [_icb resetWithRange:NSMakeRange(_index, 1)]; }
@end

@implementation NMV2IndirectComputeCommand
- (nm_icb::Command &)edit { return nm_icb_edit(_icb, _index); }
- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipelineState { self.edit.pipeline = pipelineState; }
- (void)setKernelBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    self.edit.bind(0, buffer, offset, nm_icb::kNoStride, index);
}
- (void)setKernelBuffer:(id<MTLBuffer>)buffer
                 offset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index {
    self.edit.bind(0, buffer, offset, stride, index);
}
- (void)concurrentDispatchThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    nm_icb::Command &c = self.edit;
    c.kind = nm_icb::Kind::DispatchThreadgroups;
    c.grid = threadgroupsPerGrid;
    c.group = threadsPerThreadgroup;
}
- (void)concurrentDispatchThreads:(MTLSize)threadsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    nm_icb::Command &c = self.edit;
    c.kind = nm_icb::Kind::DispatchThreads;
    c.grid = threadsPerGrid;
    c.group = threadsPerThreadgroup;
}
- (void)setBarrier { self.edit.barrier = YES; }
- (void)clearBarrier { self.edit.barrier = NO; }
- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height { self.edit.imageblock = MTLSizeMake(width, height, 1); }
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index >= nm_icb::kSlots) return;
    nm_icb::Command &c = self.edit;
    for (auto &t : c.threadgroupMemory) {
        if (t.first == index) { t.second = length; return; }
    }
    c.threadgroupMemory.push_back({(uint8_t)index, length});
}
- (void)setStageInRegion:(MTLRegion)region {
    nm_icb::Command &c = self.edit;
    c.hasStageIn = YES;
    c.stageIn = region;
}
- (void)reset { [_icb resetWithRange:NSMakeRange(_index, 1)]; }
@end

namespace nm_icb {

// Give `stage` exactly the buffers of `c`: slots it does not set are empty, whatever the encoder or the previous command
// left there. `bound` is the set of slots that hold something and is updated.
template <typename Bind> static void bindOnly(const Command &c, unsigned stage, uint32_t &bound, Bind bind) {
    uint32_t want = 0;
    for (const Binding &b : c.bindings[stage]) {
        if (!b.buffer || b.offset > b.buffer.length) continue;
        want |= 1u << b.slot;
        bind(b.buffer, b.offset, b.stride, b.slot);
    }
    for (uint32_t drop = bound & ~want; drop; drop &= drop - 1) bind((id<MTLBuffer>)nil, 0, kNoStride, __builtin_ctz(drop));
    bound = want;
}

// Run commands `range` on `enc`. The caller has checked the range, knows which buffer slots are in use and restores the
// encoder's state afterwards. Returns nil or why the replay stopped.
static NSString *replay(NMV2IndirectCommandBuffer *icb, NSRange range, id<MTLRenderCommandEncoder> enc, uint32_t vertexBound, uint32_t fragmentBound) {
    for (NSUInteger i = range.location; i < NSMaxRange(range); ++i) {
        const Command *c = icb->_commands[i].get();
        if (!c || c->kind == Kind::None) continue;
        if (c->kind == Kind::Refused) return [NSString stringWithFormat:@"indirect command %lu: %s", (unsigned long)i, c->refused];
        if (c->kind > Kind::DrawIndexedPatches) {
            return [NSString stringWithFormat:@"indirect command %lu is a dispatch, but a render encoder executes it", (unsigned long)i];
        }
        if (!c->count || !c->instances) continue;
        if (!icb->_inheritPipeline) {
            if (!c->pipeline) return [NSString stringWithFormat:@"indirect command %lu has no render pipeline and its buffer does not inherit one", (unsigned long)i];
            [enc setRenderPipelineState:c->pipeline];
        }
        if (!icb->_inheritBuffers) {
            bindOnly(*c, 0, vertexBound, [&](id<MTLBuffer> b, NSUInteger offset, NSUInteger stride, NSUInteger slot) {
                if (icb->_strides) [enc setVertexBuffer:b offset:offset attributeStride:stride atIndex:slot];
                else [enc setVertexBuffer:b offset:offset atIndex:slot];
            });
            bindOnly(*c, 1, fragmentBound, [&](id<MTLBuffer> b, NSUInteger offset, NSUInteger, NSUInteger slot) {
                [enc setFragmentBuffer:b offset:offset atIndex:slot];
            });
        }
        const uint8_t own = icb->_ownRaster;
        if (own & DepthStencil) [enc setDepthStencilState:c->depthStencil];
        if (own & DepthBias) [enc setDepthBias:c->bias[0] slopeScale:c->bias[1] clamp:c->bias[2]];
        if (own & DepthClip) [enc setDepthClipMode:c->clip];
        if (own & Cull) [enc setCullMode:c->cull];
        if (own & Winding) [enc setFrontFacingWinding:c->winding];
        if (own & Fill) [enc setTriangleFillMode:c->fill];
        if (c->barrier) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures
                            afterStages:NM_ICB_BARRIER_STAGES
                           beforeStages:NM_ICB_BARRIER_STAGES];
        }
        if (c->kind == Kind::DrawPatches || c->kind == Kind::DrawIndexedPatches) {
            [enc setTessellationFactorBuffer:c->factors offset:c->factorsOffset instanceStride:c->factorsStride];
            if (c->kind == Kind::DrawPatches) {
                [enc drawPatches:c->controlPoints patchStart:c->start patchCount:c->count patchIndexBuffer:c->patchIndices
                    patchIndexBufferOffset:c->patchIndicesOffset instanceCount:c->instances baseInstance:c->baseInstance];
            } else {
                [enc drawIndexedPatches:c->controlPoints patchStart:c->start patchCount:c->count patchIndexBuffer:c->patchIndices
                    patchIndexBufferOffset:c->patchIndicesOffset controlPointIndexBuffer:c->indexBuffer
                    controlPointIndexBufferOffset:c->controlPointIndexOffset instanceCount:c->instances baseInstance:c->baseInstance];
            }
        } else if (c->kind == Kind::Draw) {
            [enc drawPrimitives:c->primitive vertexStart:c->start vertexCount:c->count instanceCount:c->instances baseInstance:c->baseInstance];
        } else {
            [enc drawIndexedPrimitives:c->primitive
                            indexCount:c->count
                             indexType:c->indexType
                           indexBuffer:c->indexBuffer
                     indexBufferOffset:c->start
                         instanceCount:c->instances
                            baseVertex:c->baseVertex
                          baseInstance:c->baseInstance];
        }
    }
    return nil;
}

// The same for a compute encoder. Commands of one execution may overlap unless they carry a barrier; a serial encoder
// orders every dispatch anyway.
static NSString *replay(NMV2IndirectCommandBuffer *icb, NSRange range, id<MTLComputeCommandEncoder> enc, uint32_t bound) {
    uint32_t memory = 0;
    for (NSUInteger i = range.location; i < NSMaxRange(range); ++i) {
        const Command *c = icb->_commands[i].get();
        if (!c || c->kind == Kind::None) continue;
        if (c->kind != Kind::DispatchThreadgroups && c->kind != Kind::DispatchThreads) {
            return [NSString stringWithFormat:@"indirect command %lu is a draw, but a compute encoder executes it", (unsigned long)i];
        }
        if (!c->grid.width || !c->grid.height || !c->grid.depth) continue;
        if (!icb->_inheritPipeline) {
            if (!c->pipeline) return [NSString stringWithFormat:@"indirect command %lu has no compute pipeline and its buffer does not inherit one", (unsigned long)i];
            [enc setComputePipelineState:c->pipeline];
        }
        if (!icb->_inheritBuffers) {
            for (const Binding &b : c->bindings[0]) {
                if (b.stride != kNoStride) return [NSString stringWithFormat:@"indirect command %lu: kernel buffers with an attribute stride are unsupported", (unsigned long)i];
            }
            bindOnly(*c, 0, bound, [&](id<MTLBuffer> b, NSUInteger offset, NSUInteger, NSUInteger slot) {
                [enc setBuffer:b offset:offset atIndex:slot];
            });
        }
        uint32_t want = 0;
        for (const auto &t : c->threadgroupMemory) {
            want |= 1u << t.first;
            [enc setThreadgroupMemoryLength:t.second atIndex:t.first];
        }
        for (uint32_t drop = memory & ~want; drop; drop &= drop - 1) [enc setThreadgroupMemoryLength:0 atIndex:__builtin_ctz(drop)];
        memory = want;
        if (c->imageblock.width) [enc setImageblockWidth:c->imageblock.width height:c->imageblock.height];
        if (c->hasStageIn) [enc setStageInRegion:c->stageIn];
        if (c->barrier && enc.dispatchType == MTLDispatchTypeConcurrent) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
        }
        if (c->kind == Kind::DispatchThreads) [enc dispatchThreads:c->grid threadsPerThreadgroup:c->group];
        else [enc dispatchThreadgroups:c->grid threadsPerThreadgroup:c->group];
    }
    return nil;
}

} // namespace nm_icb
#pragma clang diagnostic pop
