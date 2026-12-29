// SPDX-License-Identifier: MIT
// What the 2D engine needs to know of a colour format, once for copies, direct rendering and tiles. The three had their own lists; the one for
// tiles lacked 16-bit SNORM, RGB9E5 and RGB10A2Uint, which then went through R2D_UNORM8. That is not only a wrong picture: an Adreno 730 hangs.
#pragma once

#include "pm4_a740/ib_writer.hpp"

namespace nm::pm4 {

inline bool a2d_is_uint(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_R8_UINT:
        case NM_FMT_STENCIL8:
        case NM_FMT_R16_UINT:
        case NM_FMT_RG8_UINT:
        case NM_FMT_R32_UINT:
        case NM_FMT_RG16_UINT:
        case NM_FMT_RGBA8_UINT:
        case NM_FMT_RGB10A2_UINT:
        case NM_FMT_RG32_UINT:
        case NM_FMT_RGBA16_UINT:
        case NM_FMT_RGBA32_UINT:
            return true;
        default:
            return false;
    }
}

inline bool a2d_is_sint(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_R8_SINT:
        case NM_FMT_R16_SINT:
        case NM_FMT_RG8_SINT:
        case NM_FMT_R32_SINT:
        case NM_FMT_RG16_SINT:
        case NM_FMT_RGBA8_SINT:
        case NM_FMT_RG32_SINT:
        case NM_FMT_RGBA16_SINT:
        case NM_FMT_RGBA32_SINT:
            return true;
        default:
            return false;
    }
}

inline enum a6xx_sp_a2d_output_ifmt_type a2d_output_ifmt(uint16_t fmt) {
    if (a2d_is_uint(fmt)) return OUTPUT_IFMT_2D_UINT;
    if (a2d_is_sint(fmt)) return OUTPUT_IFMT_2D_SINT;
    return OUTPUT_IFMT_2D_FLOAT;
}

// Mesa 85fda3b36405 tu_clear_blit.cc format_to_ifmt(): by the size of the red channel. SNORM8 uses R2D_UNORM8, never R2D_SNORM8 (#240.4).
inline enum a6xx_2d_ifmt a2d_ifmt(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_R8_UNORM_SRGB:
        case NM_FMT_RG8_UNORM_SRGB:
        case NM_FMT_RGBA8_UNORM_SRGB:
        case NM_FMT_BGRA8_UNORM_SRGB:
            return R2D_UNORM8_SRGB;
        case NM_FMT_R8_UINT:
        case NM_FMT_R8_SINT:
        case NM_FMT_RG8_UINT:
        case NM_FMT_RG8_SINT:
        case NM_FMT_RGBA8_UINT:
        case NM_FMT_RGBA8_SINT:
        case NM_FMT_STENCIL8:
            return R2D_INT8;
        case NM_FMT_RGB10A2_UINT:
        case NM_FMT_R16_UINT:
        case NM_FMT_R16_SINT:
        case NM_FMT_RG16_UINT:
        case NM_FMT_RG16_SINT:
        case NM_FMT_RGBA16_UINT:
        case NM_FMT_RGBA16_SINT:
            return R2D_INT16;
        case NM_FMT_R32_UINT:
        case NM_FMT_R32_SINT:
        case NM_FMT_RG32_UINT:
        case NM_FMT_RG32_SINT:
        case NM_FMT_RGBA32_UINT:
        case NM_FMT_RGBA32_SINT:
            return R2D_INT32;
        case NM_FMT_RGB10A2_UNORM:
        case NM_FMT_BGR10A2_UNORM:
        case NM_FMT_RG11B10_FLOAT:
        case NM_FMT_RGB9E5_FLOAT:
        case NM_FMT_R16_FLOAT:
        case NM_FMT_RG16_FLOAT:
        case NM_FMT_RGBA16_FLOAT:
            return R2D_FLOAT16;
        case NM_FMT_R16_UNORM:
        case NM_FMT_R16_SNORM:
        case NM_FMT_RG16_UNORM:
        case NM_FMT_RG16_SNORM:
        case NM_FMT_RGBA16_UNORM:
        case NM_FMT_RGBA16_SNORM:
        case NM_FMT_R32_FLOAT:
        case NM_FMT_RG32_FLOAT:
        case NM_FMT_RGBA32_FLOAT:
        case NM_FMT_DEPTH16_UNORM:
        case NM_FMT_DEPTH32_FLOAT:
            return R2D_FLOAT32;
        default:    // 8-bit UNORM and SNORM, the packed 16-bit formats, A8
            return R2D_UNORM8;
    }
}

// Mesa tu_clear_blit.cc:798: strictly fp16 and rg11b10f, not RGB10A2_UNORM (#240.4)
inline bool a2d_is_half(uint16_t fmt) {
    return fmt == NM_FMT_R16_FLOAT || fmt == NM_FMT_RG16_FLOAT || fmt == NM_FMT_RGBA16_FLOAT || fmt == NM_FMT_RG11B10_FLOAT;
}

}  // namespace nm::pm4
