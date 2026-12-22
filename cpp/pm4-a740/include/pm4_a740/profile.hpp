// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include "native_metal/resource_contract.h"

namespace nm::pm4 {
// Mesa 85fda3b freedreno_devices.py + fd6_gmem_cache.h. GMEM size and VA
// are platform inputs (PongAdrenoCp.cpp), not aliases for the marketing ID.
struct Profile {
    uint32_t ccu, tile_w, max_w, max_h, gmem_bytes, gmem_base, attr_bytes;
    bool startup_cs, implicit_linear_ij, event_sample_count;
    uint32_t uche_ways, tpl1, tpl1_hint, sp0, sp1, sp2, sp3, hlsq, pc_dbg,
             pc_9e24, vfd, gras, uche_11, uche_12;
    constexpr uint32_t sys_color() const { return ccu * 256 * 1024; }
    constexpr uint32_t tile_bytes() const { return gmem_bytes - attr_bytes - ccu * 8192; }
};
inline constexpr Profile fd725{
    4,64,1024,1024,0x200000,0,0, true,false,false,
    0x00840004,0x01000000,0x40724,0x1400,0x402400,0,0,0x8000,
    0x20080000,0x21fc7f00,0,0x800,0x40,0x03200000};
inline constexpr Profile fd740{
    6,96,2016,2032,0x300000,0x1000000,0, false,true,true,
    0x40004,0x11100000,0x724,0x10001400,0x400400,0x430800,0,0,
    0x100000,0x21585600,0x8000,0x4800,0,0};
inline constexpr Profile fd750{
    6,96,2016,2032,0x300000,0x1000000,0x48000, false,true,true,
    0x800000,0x11100000,0xc0700,0x10000400,0x400000,0x431800,0x800000,0,
    0x100000,0x01585600,0x8000,0x4800,0x80,0x40000000};
constexpr const Profile &profile(uint32_t id) {
    return id == NM_ADRENO725_CHIP_ID ? fd725 : id == NM_ADRENO750_CHIP_ID ? fd750 : fd740;
}
static_assert(fd725.tile_bytes()==0x1f8000 && fd725.sys_color()==0x100000);
static_assert(fd740.tile_bytes()==0x2f4000 && fd750.tile_bytes()==0x2ac000);
}
