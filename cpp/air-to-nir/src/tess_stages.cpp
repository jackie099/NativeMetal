// SPDX-License-Identifier: BSD-2-Clause-Patent
// The two shaders in front of a post-tessellation vertex function. Metal has no shaders there: the tessellation factors come out of a
// buffer. The GPU has the stages of Vulkan, so the vertex shader runs once per patch (one "control point") and only passes on its number,
// and the control shader reads the factors, applies Metal's rules and writes the tessellation levels. The app's function is the evaluation
// shader (air_stage_in.inc). Rules measured on Apple's GPU, see notes/tess/report.md.
#include "air_to_nir_internal.hpp"

#include <cstring>

#ifdef NM_AIR_HAS_MESA
namespace {

nir_def *load_in(nir_builder *b, unsigned nc) { // what the vertex shader wrote
    struct _nir_load_per_vertex_input_indices idx{};
    idx.range = 1;
    idx.dest_type = nir_type_uint32;
    idx.io_semantics.location = VARYING_SLOT_VAR0;
    idx.io_semantics.num_slots = 1;
    return _nir_build_load_per_vertex_input(b, nc, 32, nir_imm_int(b, 0), nir_imm_int(b, 0), idx);
}

void store_out(nir_builder *b, nir_def *v, unsigned location, unsigned component = 0) {
    struct _nir_store_output_indices idx{};
    idx.range = 1;
    idx.component = component;
    idx.write_mask = (1u << v->num_components) - 1u;
    idx.src_type = nir_type_uint32;
    idx.io_semantics.location = location;
    idx.io_semantics.num_slots = 1;
    _nir_build_store_output(b, v, nir_imm_int(b, 0), idx);
}

nir_def *draw_words(nir_builder *b, unsigned at, unsigned nc) { // of NmAirTessDraw
    struct _nir_bindless_resource_ir3_indices r{};
    nir_def *table = _nir_build_bindless_resource_ir3(b, 32, nir_imm_int(b, 31), r);
    struct _nir_load_ubo_indices idx{};
    idx.align_mul = 4u;
    idx.range = NM_AIR_TESS_TABLE_BYTES;
    return _nir_build_load_ubo(b, nc, 32, table, nir_imm_int(b, int(NM_AIR_TESS_DRAW_OFFSET + at * 4u)), idx);
}

nir_def *load_mem(nir_builder *b, nir_def *va, unsigned nc, unsigned bits) {
    struct _nir_load_global_indices g{};
    g.access = ACCESS_NON_WRITEABLE;
    g.align_mul = bits / 8u;
    return _nir_build_load_global(b, nc, bits, va, g);
}

// patch number (patch start included), instance id, base instance
nir_shader *vertex_shader(struct ir3_compiler *c) {
    nir_builder bb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, ir3_get_compiler_options(c), "nm_tess_vs"), *b = &bb;
    nir_def *v = nir_load_vertex_id(b);
    store_out(b, nir_vec3(b, v, nir_load_instance_id(b), nir_load_base_instance(b)), VARYING_SLOT_VAR0);
    b->shader->num_outputs = 1;
    return b->shader;
}

nir_shader *control_shader(struct ir3_compiler *c, bool quad) {
    nir_builder bb = nir_builder_init_simple_shader(MESA_SHADER_TESS_CTRL, ir3_get_compiler_options(c), quad ? "nm_tess_quad" : "nm_tess_triangle"), *b = &bb;
    b->shader->info.tess._primitive_mode = quad ? TESS_PRIMITIVE_QUADS : TESS_PRIMITIVE_TRIANGLES;
    b->shader->info.tess.tcs_vertices_out = 1;
    b->fp_math_ctrl = nir_fp_no_fast_math; // the comparisons below must see NaN
    nir_def *in = load_in(b, 3), *patch = nir_channel(b, in, 0), *instance = nir_channel(b, in, 1);

    nir_def *d = draw_words(b, 0, 4), *e = draw_words(b, 4, 4), *pow2 = draw_words(b, 8, 1);
    nir_def *scale = nir_channel(b, e, 2), *top = nir_channel(b, e, 3);
    nir_def *off = nir_iadd(b, nir_imul(b, instance, nir_channel(b, d, 2)), nir_imul(b, patch, nir_channel(b, d, 3)));
    nir_def *va = nir_iadd(b, nir_pack_64_2x32(b, nir_channels(b, d, 0x3)), nir_u2u64(b, off));
    const unsigned edges = quad ? 4 : 3, n = quad ? 6 : 4;
    nir_def *lo = load_mem(b, va, 4, 16), *hi = quad ? load_mem(b, nir_iadd_imm(b, va, 8), 2, 16) : nullptr, *level[6], *keep = nir_imm_true(b);
    for (unsigned i = 0; i < n; ++i) {
        nir_def *f = nir_fmul(b, nir_f2f32(b, i < 4 ? nir_channel(b, lo, i) : nir_channel(b, hi, i - 4)), scale);
        if (i < edges) keep = nir_iand(b, keep, nir_flt(b, nir_imm_float(b, 0.0f), f)); // zero, negative or not a number: no patch
        f = nir_bcsel(b, nir_flt(b, nir_imm_float(b, 1.0f), f), f, nir_imm_float(b, 1.0f));
        f = nir_fmin(b, f, top);
        nir_def *up = nir_ishl(b, nir_imm_int(b, 1), nir_iadd_imm(b, nir_ufind_msb(b, nir_iadd_imm(b, nir_f2i32(b, nir_fceil(b, f)), -1)), 1));
        level[i] = nir_bcsel(b, nir_ine_imm(b, pow2, 0), nir_i2f32(b, up), f);
    }
    for (unsigned i = 0; i < edges; ++i) level[i] = nir_bcsel(b, keep, level[i], nir_imm_float(b, 0.0f));
    store_out(b, nir_vec(b, level, edges), VARYING_SLOT_TESS_LEVEL_OUTER);
    store_out(b, nir_vec(b, level + edges, n - edges), VARYING_SLOT_TESS_LEVEL_INNER);
    store_out(b, patch, VARYING_SLOT_PRIMITIVE_ID); // [[primitive_id]] of the fragment function

    // patch id: from the patch index buffer if there is one
    nir_def *list = nir_pack_64_2x32(b, nir_channels(b, e, 0x3));
    nir_push_if(b, nir_ine_imm(b, list, 0));
    nir_def *listed = load_mem(b, nir_iadd(b, list, nir_u2u64(b, nir_ishl_imm(b, patch, 2))), 1, 32);
    nir_pop_if(b, nullptr);
    store_out(b, nir_vec3(b, nir_if_phi(b, listed, patch), instance, nir_channel(b, in, 2)), VARYING_SLOT_PATCH0);
    b->shader->num_outputs = 4;
    return b->shader;
}

// false: too big for *out, or the compiler failed
bool finish(struct ir3_compiler *c, nir_shader *nir, bool quad, NmAirTessStage *out, char **disasm) {
    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
    struct ir3_shader_nir_options no{};
    ir3_finalize_nir(c, &no, nir);
    if (nir->info.stage == MESA_SHADER_TESS_CTRL) nir->info.patch_outputs_written = 1u; // not the primitive id: it lives in the factor buffer
    struct ir3_shader_options so{};
    so.api_wavesize = so.real_wavesize = IR3_SINGLE_OR_DOUBLE;
    struct ir3_shader *s = ir3_shader_from_nir(c, nir, &so);
    if (!s) return false;
    struct ir3_shader_key key{};
    key.tessellation = quad ? IR3_TESS_QUADS : IR3_TESS_TRIANGLES;
    struct ir3_shader_variant *v = ir3_shader_get_variant(s, &key, false, disasm != nullptr, nullptr, nullptr);
    const bool ok = v && v->bin && v->info.size && v->info.size <= sizeof(out->code) && !v->pvtmem_size && !v->constant_data_size &&
                    v->imm_state.count <= NM_AIR_TESS_MAX_IMM;
    if (ok) {
        const struct ir3_const_state *cs = ir3_const_state(v);
        std::memset(out, 0, sizeof(*out));
        std::memcpy(out->code, v->bin, v->info.size);
        out->code_bytes = v->info.size;
        out->instrlen = v->instrlen;
        out->constlen_vec4s = v->constlen;
        out->full_regs = uint32_t(v->info.max_reg + 1);
        out->half_regs = uint32_t(v->info.max_half_reg + 1);
        out->branchstack = ir3_shader_branchstack_hw(v);
        out->merged_regs = v->mergedregs;
        out->early_preamble = v->early_preamble;
        out->output_dwords = v->output_size;
        out->header_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_TCS_HEADER_IR3);
        out->rel_patch_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_REL_PATCH_ID_IR3);
        out->primitive_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_PRIMITIVE_ID);
        out->vertex_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_VERTEX_ID);
        out->instance_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_INSTANCE_ID);
        out->primitive_param_vec4 = cs->allocs.consts[IR3_CONST_ALLOC_PRIMITIVE_PARAM].offset_vec4;
        out->primitive_map_vec4 = cs->allocs.consts[IR3_CONST_ALLOC_PRIMITIVE_MAP].offset_vec4;
        out->primitive_map_dwords = v->input_size;
        out->driver_param_vec4 = cs->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;
        out->driver_param_dwords = cs->num_driver_params;
        out->imm_vec4 = cs->allocs.max_const_offset_vec4;
        out->imm_dwords = v->imm_state.count;
        for (unsigned i = 0; i < v->imm_state.count; ++i) out->imm[i] = v->imm_state.values[i];
        if (disasm && v->disasm_info.disasm) *disasm = strdup(v->disasm_info.disasm);
    }
    ir3_shader_destroy(s);
    return ok;
}

} // namespace

namespace nm::air {
bool build_tess_stages(void *mesa_ir3_compiler, bool quad, NmAirTessStage out[2], char **disasm) {
    auto *c = static_cast<struct ir3_compiler *>(mesa_ir3_compiler);
    return finish(c, vertex_shader(c), quad, &out[0], disasm) && finish(c, control_shader(c, quad), quad, &out[1], disasm ? disasm + 1 : nullptr);
}
} // namespace nm::air
#else
namespace nm::air { bool build_tess_stages(void *, bool, NmAirTessStage *, char **) { return false; } }
#endif
