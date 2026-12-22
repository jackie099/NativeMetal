// [[stage_in]] of a compute kernel: there is no fixed-function vertex fetch, so the kernel reads and converts its attributes itself,
// as the pipeline's MTLStageInputOutputDescriptor says. Element = region origin + position / step rate; with an index buffer
// region origin + index[position / step rate] (measured on Apple's GPU, notes/metal-suite/stagein).
uint32_t stage_in_buffers_ = 0u; // buffers it reads

// Words behind the imageblock part of __nm_buf_va_table: region origin x, y, 0, 0, then one stride per buffer for dynamic layouts.
nir_def *stage_in_word(uint32_t word) {
    uses_buffer_va_table_ = true;
    meta_.uses_bindless = true;
    struct _nir_load_ubo_indices idx{};
    idx.align_mul = 4u;
    idx.range = is_patch() ? NM_AIR_TESS_TABLE_BYTES : 544u;
    return _nir_build_load_ubo(&b_, 1, 32, make_bindless_handle(stage_desc_set(), 31u), nir_imm_int(&b_, int(400u + word * 4u)), idx);
}

nir_def *stage_in_read(uint32_t buffer, nir_def *offset, unsigned nc, unsigned bits) {
    PointerRef p{};
    p.kind = PtrKind::DeviceBuffer;
    p.metal_index = p.desc_slot = buffer;
    nir_def *va = materialize_buffer_va(p);
    if (!va) return nullptr;
    stage_in_buffers_ |= 1u << buffer;
    struct _nir_load_global_indices g{};
    g.access = ACCESS_NON_WRITEABLE;
    g.align_mul = bits / 8u;
    return _nir_build_load_global(&b_, nc, bits, nir_iadd(&b_, va, nir_u2u64(&b_, offset)), g);
}

// Post-tessellation vertex functions. The control shader (tess_stages.cpp) hands over patch id, instance id and base instance; everything
// else is read from the vertex buffers here. Words of the table: 0, 1 address of the control point indices, 2 control points per patch.
bool is_patch() const { return entry_.stage == AirStage::Vertex && entry_.patch_type != 0u; }
nir_def *patch_words_ = nullptr; // loaded while the arguments are bound, so in the first block
AirArgMeta control_points_;

nir_def *patch_word(unsigned i) {
    if (!patch_words_) {
        struct _nir_load_input_indices idx{};
        idx.range = 1;
        idx.dest_type = nir_type_uint32;
        idx.io_semantics.location = VARYING_SLOT_PATCH0;
        idx.io_semantics.num_slots = 1;
        patch_words_ = _nir_build_load_input(&b_, 3, 32, nir_imm_int(&b_, 0), idx);
    }
    return nir_channel(&b_, patch_words_, i);
}

nir_def *patch_size() { return entry_.patch_control_points ? nir_imm_int(&b_, int(entry_.patch_control_points)) : stage_in_word(2u); }

// Element of a vertex buffer for the control point cp, or for the patch (null).
nir_def *patch_element(uint32_t step, uint32_t rate, nir_def *cp) {
    if (step == 2u) { // per instance
        if (rate <= 1u) return patch_word(1);
        return nir_iadd(&b_, patch_word(2), nir_udiv_imm(&b_, nir_isub(&b_, patch_word(1), patch_word(2)), rate));
    }
    if (!cp || step == 3u) return patch_word(0);
    nir_def *e = nir_iadd(&b_, nir_imul(&b_, patch_word(0), patch_size()), cp);
    if (const uint32_t t = opts_.stage_in->index_type) { // 1: 16 bits, 2: 32 bits
        struct _nir_load_global_indices g{};
        g.access = ACCESS_NON_WRITEABLE;
        g.align_mul = t * 2u;
        nir_def *va = nir_pack_64_2x32_split(&b_, stage_in_word(0u), stage_in_word(1u));
        e = nir_u2u32(&b_, _nir_build_load_global(&b_, 1, t * 16u, nir_iadd(&b_, va, nir_u2u64(&b_, nir_imul_imm(&b_, e, t * 2u))), g));
    }
    return e;
}

bool read_control_point(nir_def *cp, uint32_t tid, AirVal &av) {
    if (tid >= cur_mod_->types.size() || cur_mod_->types[tid].kind != TypeKind::Struct) {
        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "control point is not a struct");
    }
    const std::vector<uint32_t> fields = cur_mod_->types[tid].fields;
    av = AirVal{};
    av.type_id = tid;
    av.is_agg = true;
    for (size_t i = 0; i < fields.size(); ++i) {
        AirVal m;
        m.type_id = fields[i];
        bool off = i >= control_points_.cp_fields.size() || control_points_.cp_fields[i].unused;
        if (!off && control_points_.cp_fields[i].fc_pred_global_val_id != UINT32_MAX) {
            uint32_t pv = 1;
            off = eval_static_global_u32(control_points_.cp_fields[i].fc_pred_global_val_id, pv) && pv == 0u;
        }
        if (off) m = make_zero_val(fields[i]);
        else if (!fetch_stage_in(control_points_.cp_fields[i].location_index, fields[i], m, cp)) return false;
        av.agg.push_back(std::move(m));
    }
    return true;
}

bool fetch_stage_in(uint32_t loc, uint32_t tid, AirVal &av, nir_def *cp = nullptr) {
    const NmAirStageIn *s = opts_.stage_in;
    if (!s) return fail(NM_AIR_ERR_UNSUPPORTED_STAGE, "a kernel with [[stage_in]] needs a stageInputDescriptor in its pipeline descriptor");
    const uint32_t buf = loc < 31u ? s->attr[loc].buffer : 31u, f = loc < 31u ? s->attr[loc].format : 0u;
    if (!f || buf >= 31u) return fail(NM_AIR_ERR_INVALID_ARGUMENT, "attribute " + std::to_string(loc) + " is not in the stageInputDescriptor");

    // which element
    const auto &l = s->layout[buf];
    nir_def *off = nir_imm_int(&b_, 0);
    if (is_patch()) {
        if (l.step > 4u) return fail(NM_AIR_ERR_INVALID_ARGUMENT, "step function of a vertex buffer layout is not one for patches");
        if (l.step != 0u) {
            nir_def *e = patch_element(l.step, l.rate, cp);
            off = l.stride == UINT32_MAX ? nir_imul(&b_, e, stage_in_word(4u + buf)) : nir_imul_imm(&b_, e, l.stride);
        }
    } else if (l.step != 0u) { // 0: constant
        if (l.step < 5u || l.step > 8u) return fail(NM_AIR_ERR_INVALID_ARGUMENT, "step function of a stage-in layout is not one for compute");
        const unsigned axis = (l.step == 6u || l.step == 8u) ? 1u : 0u;
        nir_def *pos = nir_iadd(&b_, nir_imul(&b_, nir_load_workgroup_id(&b_), nir_load_workgroup_size(&b_)), nir_load_local_invocation_id(&b_));
        nir_def *e = nir_channel(&b_, pos, axis);
        if (l.rate > 1u) e = nir_udiv_imm(&b_, e, l.rate);
        if (l.step >= 7u) {
            if (s->index_buffer >= 31u) return fail(NM_AIR_ERR_INVALID_ARGUMENT, "index buffer of a stage-in layout is out of range");
            nir_def *i = stage_in_read(s->index_buffer, nir_imul_imm(&b_, e, s->index_type ? 4 : 2), 1, s->index_type ? 32 : 16);
            if (!i) return fail(NM_AIR_ERR_UNSUPPORTED_STAGE, "[[stage_in]] in a kernel needs bindless buffers");
            e = nir_u2u32(&b_, i);
        }
        e = nir_iadd(&b_, e, stage_in_word(axis));
        off = l.stride == UINT32_MAX ? nir_imul(&b_, e, stage_in_word(4u + buf)) : nir_imul_imm(&b_, e, l.stride);
    }
    off = nir_iadd_imm(&b_, off, s->attr[loc].offset);

    // format: class (u, i: integers, U, S: normalized, f: float, others packed), components, bits
    char c = 0;
    unsigned n = 1, bits = 32;
    if (f <= 24u) { c = "uiUS"[(f - 1u) % 12u / 3u]; n = (f - 1u) % 3u + 2u; bits = f <= 12u ? 8u : 16u; }
    else if (f <= 27u) { c = 'f'; n = f - 23u; bits = 16; }
    else if (f <= 39u) { c = "fiu"[(f - 28u) / 4u]; n = (f - 28u) % 4u + 1u; }
    else if (f == 40u || f == 41u) c = f == 40u ? 'T' : 't';
    else if (f == 42u) { c = 'U'; n = 4; bits = 8; }
    else if (f >= 45u && f <= 52u) { c = "uiUS"[(f - 45u) % 4u]; bits = f <= 48u ? 8u : 16u; }
    else if (f == 53u) { c = 'f'; bits = 16; }
    else if (f == 54u || f == 55u) c = f == 54u ? 'r' : 'e';
    else return fail(NM_AIR_ERR_INVALID_ARGUMENT, "unknown attribute format " + std::to_string(f));
    nir_def *raw = stage_in_read(buf, off, n, bits), *v[4] = {};
    if (!raw) return fail(NM_AIR_ERR_UNSUPPORTED_STAGE, "[[stage_in]] in a kernel needs bindless buffers");
    auto bitsof = [&](unsigned at, unsigned w) { return nir_ubitfield_extract_imm(&b_, raw, at, w); };
    if (c == 't' || c == 'T') {
        n = 4;
        for (unsigned i = 0; i < 4u; ++i) {
            const unsigned w = i < 3u ? 10u : 2u;
            v[i] = c == 't' ? nir_fdiv_imm(&b_, nir_u2f32(&b_, bitsof(i * 10u, w)), i < 3u ? 1023.0 : 3.0)
                            : nir_fmax(&b_, nir_fdiv_imm(&b_, nir_i2f32(&b_, nir_ibitfield_extract_imm(&b_, raw, i * 10u, w)), i < 3u ? 511.0 : 1.0), nir_imm_float(&b_, -1.0f));
        }
    } else if (c == 'r') {
        n = 3;
        for (unsigned i = 0; i < 3u; ++i) v[i] = nir_f2f32(&b_, nir_u2u16(&b_, nir_ishl_imm(&b_, bitsof(i * 11u, i < 2u ? 11u : 10u), i < 2u ? 4 : 5)));
    } else if (c == 'e') {
        n = 3;
        nir_def *scale = nir_ishl_imm(&b_, nir_iadd_imm(&b_, bitsof(27u, 5u), 127 - 24), 23);
        for (unsigned i = 0; i < 3u; ++i) v[i] = nir_fmul(&b_, nir_u2f32(&b_, bitsof(i * 9u, 9u)), scale);
    } else {
        const double top = c == 'U' ? double((1u << bits) - 1u) : c == 'S' ? double((1u << (bits - 1u)) - 1u) : 1.0;
        for (unsigned i = 0; i < n; ++i) {
            nir_def *x = nir_channel(&b_, raw, i);
            if (c == 'f') v[i] = nir_f2f32(&b_, x);
            else if (c == 'u' || c == 'i') v[i] = c == 'u' ? nir_u2u32(&b_, x) : nir_i2i32(&b_, x);
            else if (c == 'U') v[i] = nir_fdiv_imm(&b_, nir_u2f32(&b_, x), top);
            else v[i] = nir_fmax(&b_, nir_fdiv_imm(&b_, nir_i2f32(&b_, x), top), nir_imm_float(&b_, -1.0f));
        }
        if (f == 42u) std::swap(v[0], v[2]);
    }

    // to the type of the argument; components that the format lacks are 0, 0, 0, 1
    uint32_t nc = 1, bs = 32;
    bool fp = false;
    get_vec_info(tid, nc, bs, fp);
    if (nc > 4u) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "stage-in attribute with more than four components");
    const bool ints = c == 'u' || c == 'i';
    for (unsigned i = n; i < nc; ++i) v[i] = i < 3u ? nir_imm_int(&b_, 0) : ints ? nir_imm_int(&b_, 1) : nir_imm_float(&b_, 1.0f);
    nir_def *r = nir_vec(&b_, v, nc);
    if (fp && ints) r = c == 'u' ? nir_u2f32(&b_, r) : nir_i2f32(&b_, r);
    if (bs != 32u) r = fp ? (bs == 16u ? to_half(r) : nir_f2fN(&b_, r, bs)) : bs == 1u ? nir_ine_imm(&b_, r, 0) : c == 'i' ? nir_i2iN(&b_, r, bs) : nir_u2uN(&b_, r, bs);
    av.ssa = r;
    return true;
}

// After all arguments are bound (patches: after the whole function): the driver has to know the buffers too (a buffer that is also an argument is known already).
void record_stage_in_buffers() {
    for (uint32_t k = 0; k < 31u; ++k) {
        if (!((stage_in_buffers_ >> k) & 1u)) continue;
        bool known = false;
        for (const NmAirBinding &m : meta_.bindings) {
            known |= m.metal_index == k && (m.kind == NM_AIR_BIND_BUFFER_CONSTANT || m.kind == NM_AIR_BIND_BUFFER_DEVICE || m.kind == NM_AIR_BIND_ARGUMENT_BUFFER);
        }
        if (known) continue;
        AirArgMeta a{};
        a.location_index = k;
        a.address_space = 1u;
        a.access = NM_AIR_ACCESS_READ;
        a.arg_name = "stageInBuffer." + std::to_string(k);
        mark_compact_slot_used(k);
        record_binding(NM_AIR_BIND_BUFFER_DEVICE, a, k);
    }
}
