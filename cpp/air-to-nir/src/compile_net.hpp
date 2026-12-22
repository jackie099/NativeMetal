// SPDX-License-Identifier: BSD-2-Clause-Patent
// The safety net: a failed check (assert, abort, exit, unreachable code) inside the compiler ends this one compile, not the
// process. nm_air_compile() catches it and returns an error, see air_to_nir_cabi.cpp. Include this file before all others.
//
// The Mesa archives must be built with asserts on and with the same names and NM_AIR_NET=1 (notes/airsweep/work/mesa.sh
// phonenet or hostnet). Build this code with -DNM_AIR_NET=0 to link it with archives that have no asserts, or with plain ones.
#pragma once

#ifndef NM_AIR_NET
#define NM_AIR_NET 1
#endif

#if NM_AIR_NET && defined(NM_AIR_HAS_MESA)
#undef NDEBUG
#define __assert_rtn nm_air_net_assert
#define abort nm_air_net_abort
#endif
