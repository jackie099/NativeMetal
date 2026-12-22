// air_builtins.inc: Metal's saturating, high-half and averaging integer functions.
// Part of the class in air_to_nir.cpp. Checked bit by bit against Apple's GPU: notes/metal-suite (builtin-int-*).

    // Store a vector of 32-bit integers through an out argument (frexp). Part by part: the module may not have the vector's type.
    bool store_int_parts(const PointerRef &to, nir_def *v) {
        AirVal part;
        if (to.kind == PtrKind::LocalAlloca && to.local_is_scalar_or_vec) {
            part.type_id = to.local_elem_tid;
            part.ssa = v;
            return lower_store(to, part, 4u);
        }
        part.type_id = find_int_tid(32u);
        for (unsigned i = 0; i < v->num_components; ++i) {
            PointerRef at = to;
            part.ssa = nir_channel(&b_, v, i);
            if (i) at.byte_offset = at.byte_offset ? nir_iadd_imm(&b_, at.byte_offset, 4 * i) : nir_imm_int(&b_, 4 * i);
            if (!lower_store(at, part, 4u)) return false;
        }
        return true;
    }

    // Upper 32 bits of a 32 x 32 bit product, from 16 bit halves (no wide multiply in this GPU).
    nir_def *mul_high32(nir_def *x, nir_def *y, bool is_signed) {
        nir_def *xl = nir_iand_imm(&b_, x, 0xffff), *xh = nir_ushr_imm(&b_, x, 16), *yl = nir_iand_imm(&b_, y, 0xffff), *yh = nir_ushr_imm(&b_, y, 16);
        nir_def *hl = nir_imul(&b_, xh, yl);
        nir_def *mid = nir_iadd(&b_, nir_iadd(&b_, nir_ushr_imm(&b_, nir_imul(&b_, xl, yl), 16), nir_iand_imm(&b_, hl, 0xffff)), nir_imul(&b_, xl, yh));
        nir_def *hi = nir_iadd(&b_, nir_iadd(&b_, nir_imul(&b_, xh, yh), nir_ushr_imm(&b_, hl, 16)), nir_ushr_imm(&b_, mid, 16));
        if (!is_signed) return hi;
        hi = nir_isub(&b_, hi, nir_iand(&b_, nir_ishr_imm(&b_, x, 31), y));
        return nir_isub(&b_, hi, nir_iand(&b_, nir_ishr_imm(&b_, y, 31), x));
    }

    // Upper 64 bits of a 64 x 64 bit product, from four 32 x 32 bit ones.
    nir_def *mul_high64(nir_def *x, nir_def *y, bool is_signed) {
        auto wide = [&](nir_def *p, nir_def *q) { return nir_pack_64_2x32_split(&b_, nir_imul(&b_, p, q), mul_high32(p, q, false)); };
        nir_def *xl = nir_unpack_64_2x32_split_x(&b_, x), *xh = nir_unpack_64_2x32_split_y(&b_, x), *yl = nir_unpack_64_2x32_split_x(&b_, y), *yh = nir_unpack_64_2x32_split_y(&b_, y);
        auto high = [&](nir_def *v) { return nir_u2u64(&b_, nir_unpack_64_2x32_split_y(&b_, v)); };
        auto low = [&](nir_def *v) { return nir_u2u64(&b_, nir_unpack_64_2x32_split_x(&b_, v)); };
        nir_def *hl = wide(xh, yl), *lh = wide(xl, yh), *mid = nir_iadd(&b_, nir_iadd(&b_, high(wide(xl, yl)), low(hl)), low(lh));
        nir_def *hi = nir_iadd(&b_, nir_iadd(&b_, wide(xh, yh), nir_iadd(&b_, high(hl), high(lh))), high(mid));
        if (!is_signed) return hi;
        hi = nir_isub(&b_, hi, nir_iand(&b_, nir_ishr_imm(&b_, x, 63), y));
        return nir_isub(&b_, hi, nir_iand(&b_, nir_ishr_imm(&b_, y, 63), x));
    }

    // true: handled. Names look like air.add_sat.s.v4i32; signs are ".s." and ".u.".
    bool lower_wide_integer_builtin(const std::string &op, const std::vector<AirVal> &args, AirVal &out) {
        enum Kind { MulHi, MadHi, MadSat, AddSat, SubSat, Hadd, Rhadd, Max3, Min3 };
        static const struct { const char *name; Kind kind; unsigned args; } kNames[] = {
            {"air.mul_hi.", MulHi, 2}, {"air.mad_hi.", MadHi, 3}, {"air.mad_sat.", MadSat, 3}, {"air.add_sat.", AddSat, 2}, {"air.sub_sat.", SubSat, 2},
            {"air.hadd.", Hadd, 2}, {"air.rhadd.", Rhadd, 2}, {"air.max3.", Max3, 3}, {"air.min3.", Min3, 3}};
        for (const auto &n : kNames) {
            if (!starts_with(op, n.name)) continue;
            const bool s = starts_with(op.substr(std::strlen(n.name)), "s.");
            if ((!s && !starts_with(op.substr(std::strlen(n.name)), "u.")) || args.size() < n.args) return false;
            nir_def *v[3] = {};
            for (unsigned i = 0; i < n.args; ++i) if (!(v[i] = args[i].ssa)) return false;
            const unsigned bits = v[0]->bit_size;
            const bool narrow = bits < 32u, multiplies = n.kind == MulHi || n.kind == MadHi || n.kind == MadSat;
            if (bits == 1u) return false;   // stays a named error
            if (bits == 64u && multiplies) {
                nir_def *hi = mul_high64(v[0], v[1], s);
                if (n.kind == MulHi) { out.ssa = hi; return true; }
                if (n.kind == MadHi) { out.ssa = nir_iadd(&b_, hi, v[2]); return true; }
                nir_def *lo = nir_imul(&b_, v[0], v[1]), *sum = nir_iadd(&b_, lo, v[2]), *zero = nir_imm_int64(&b_, 0);
                hi = nir_iadd(&b_, hi, nir_b2i64(&b_, nir_ult(&b_, sum, lo)));
                if (!s) { out.ssa = nir_bcsel(&b_, nir_ieq(&b_, hi, zero), sum, nir_imm_int64(&b_, -1)); return true; }
                hi = nir_iadd(&b_, hi, nir_ishr_imm(&b_, v[2], 63));
                out.ssa = nir_bcsel(&b_, nir_ieq(&b_, hi, nir_ishr_imm(&b_, sum, 63)), sum, nir_bcsel(&b_, nir_ilt(&b_, hi, zero), nir_imm_int64(&b_, INT64_MIN), nir_imm_int64(&b_, INT64_MAX)));
                return true;
            }
            if (narrow) for (unsigned i = 0; i < n.args; ++i) v[i] = s ? nir_i2i32(&b_, v[i]) : nir_u2u32(&b_, v[i]);
            nir_def *a = v[0], *c = v[1], *d = v[2], *r = nullptr;
            const unsigned w = narrow ? 32u : bits;
            const uint64_t ones = bits == 64u ? ~0ull : (1ull << bits) - 1u;
            nir_def *top = nir_imm_intN_t(&b_, static_cast<int64_t>(s ? ones >> 1 : ones), w);
            nir_def *low = nir_imm_intN_t(&b_, s ? -static_cast<int64_t>(ones >> 1) - 1 : 0, w);
            auto clamp = [&](nir_def *x) { return s ? nir_imin(&b_, nir_imax(&b_, x, low), top) : nir_umin(&b_, x, top); };
            auto shift = [&](nir_def *x, unsigned by) { return s ? nir_ishr_imm(&b_, x, by) : nir_ushr_imm(&b_, x, by); };
            auto negative = [&](nir_def *x) { return nir_ilt(&b_, x, nir_imm_intN_t(&b_, 0, w)); };
            switch (n.kind) {
            case MulHi: case MadHi:
                r = narrow ? shift(nir_imul(&b_, a, c), bits) : mul_high32(a, c, s);
                if (n.kind == MadHi) r = nir_iadd(&b_, r, d);
                break;
            case MadSat:
                if (narrow) { r = clamp(nir_iadd(&b_, nir_imul(&b_, a, c), d)); break; }   // 65535 * 65535 + 65535 still fits
                {
                    nir_def *lo = nir_imul(&b_, a, c), *hi = mul_high32(a, c, s), *sum = nir_iadd(&b_, lo, d);
                    hi = nir_iadd(&b_, hi, nir_b2i32(&b_, nir_ult(&b_, sum, lo)));
                    if (!s) { r = nir_bcsel(&b_, nir_ieq_imm(&b_, hi, 0), sum, top); break; }
                    hi = nir_iadd(&b_, hi, nir_ishr_imm(&b_, d, 31));
                    r = nir_bcsel(&b_, nir_ieq(&b_, hi, nir_ishr_imm(&b_, sum, 31)), sum, nir_bcsel(&b_, negative(hi), low, top));
                }
                break;
            case AddSat:
                r = nir_iadd(&b_, a, c);
                if (narrow) r = clamp(r);
                else if (!s) r = nir_bcsel(&b_, nir_ult(&b_, r, a), top, r);
                else r = nir_bcsel(&b_, negative(nir_iand(&b_, nir_ixor(&b_, a, r), nir_ixor(&b_, c, r))), nir_bcsel(&b_, negative(a), low, top), r);
                break;
            case SubSat:
                r = nir_isub(&b_, a, c);
                if (!s) r = nir_bcsel(&b_, nir_ult(&b_, a, c), low, r);
                else if (narrow) r = clamp(r);
                else r = nir_bcsel(&b_, negative(nir_iand(&b_, nir_ixor(&b_, a, c), nir_ixor(&b_, a, r))), nir_bcsel(&b_, negative(a), low, top), r);
                break;
            case Hadd: r = nir_iadd(&b_, nir_iand(&b_, a, c), shift(nir_ixor(&b_, a, c), 1)); break;
            case Rhadd: r = nir_isub(&b_, nir_ior(&b_, a, c), shift(nir_ixor(&b_, a, c), 1)); break;
            case Max3: r = s ? nir_imax(&b_, nir_imax(&b_, a, c), d) : nir_umax(&b_, nir_umax(&b_, a, c), d); break;
            case Min3: r = s ? nir_imin(&b_, nir_imin(&b_, a, c), d) : nir_umin(&b_, nir_umin(&b_, a, c), d); break;
            }
            out.ssa = narrow ? nir_u2uN(&b_, r, bits) : r;
            return true;
        }
        return false;
    }

    nir_def *each_component(nir_def *v, const std::function<nir_def *(nir_def *)> &f) {
        nir_def *lanes[16];
        const unsigned n = std::min<unsigned>(v->num_components, 16u);
        for (unsigned i = 0; i < n; ++i) lanes[i] = f(nir_channel(&b_, v, i));
        return n == 1u ? lanes[0] : nir_vec(&b_, lanes, n);
    }

    // Bit n: lane n of the caller's quad runs this code and `cond` holds in it.
    nir_def *quad_lane_mask(nir_def *cond) {
        nir_def *lane = nir_load_subgroup_invocation(&b_), *all = _nir_build_ballot(&b_, 4, 32, cond);
        nir_def *word = nir_vector_extract(&b_, all, nir_ushr_imm(&b_, lane, 5));
        return nir_iand_imm(&b_, nir_ushr(&b_, word, nir_iand_imm(&b_, lane, 28)), 15);
    }
    // In straight-line fragment code all four lanes run (helper threads count, as in Metal), and reading them keeps the helpers alive.
    bool whole_quad_runs() const { return entry_.stage == AirStage::Fragment && dynamic_cf_depth_ == 0; }
    nir_def *quad_active() { return whole_quad_runs() ? nir_imm_int(&b_, 15) : quad_lane_mask(nir_imm_true(&b_)); }
    nir_def *quad_ballot(nir_def *cond) {
        if (entry_.stage != AirStage::Fragment) return quad_lane_mask(cond);
        nir_def *bit = nir_b2i32(&b_, cond), *mask = nir_imm_int(&b_, 0);
        for (int i = 0; i < 4; ++i) mask = nir_ior(&b_, mask, nir_ishl_imm(&b_, _nir_build_quad_broadcast(&b_, bit, nir_imm_int(&b_, i)), i));
        return nir_iand(&b_, mask, quad_active());
    }
    nir_def *quad_read(nir_def *v, nir_def *lane) {
        nir_def *at = nir_ior(&b_, nir_iand_imm(&b_, nir_load_subgroup_invocation(&b_), ~3), lane);
        return each_component(v, [&](nir_def *c) { return _nir_build_shuffle(&b_, c, at); });
    }

    // Built-ins without their own place in lower_intrinsic_call. `handled` stays false for names that are not here.
    bool lower_more_builtins(const std::string &op, const AirInst &inst, const std::vector<AirVal> &args, AirVal &out, bool &handled) {
        auto arg = [&](size_t i) -> nir_def * { return i < args.size() ? args[i].ssa : nullptr; };
        auto is = [&](const char *n) { return starts_with(op, n); };
        auto yes = [&](nir_def *r) { out.ssa = r; handled = true; return true; };

        // LLVM's own saturating integer operations
        static const struct { const char *from, *to; } kSat[] = {{"llvm.uadd.sat.", "air.add_sat.u."}, {"llvm.sadd.sat.", "air.add_sat.s."}, {"llvm.usub.sat.", "air.sub_sat.u."}, {"llvm.ssub.sat.", "air.sub_sat.s."}};
        for (const auto &k : kSat) if (is(k.from)) { handled = lower_wide_integer_builtin(k.to + op.substr(std::strlen(k.from)), args, out); return true; }

        // Bit fields that Mesa's 32-bit ones cannot do
        if ((is("air.insert_bits.")) && arg(0) && arg(1) && arg(2) && arg(3) && arg(0)->bit_size != 32u && arg(0)->bit_size != 1u) {
            nir_def *base = arg(0), *ins = arg(1), *off = as_u32(arg(2)), *n = as_u32(arg(3));
            const unsigned bs = base->bit_size;
            if (bs < 32u) return yes(nir_u2uN(&b_, nir_bitfield_insert(&b_, nir_u2u32(&b_, base), nir_u2u32(&b_, ins), off, n), bs));
            nir_def *all = nir_imm_int64(&b_, -1), *mask = nir_bcsel(&b_, nir_ult_imm(&b_, n, 64), nir_inot(&b_, nir_ishl(&b_, all, n)), all);
            nir_def *r = nir_ior(&b_, nir_iand(&b_, base, nir_inot(&b_, nir_ishl(&b_, mask, off))), nir_ishl(&b_, nir_iand(&b_, ins, mask), off));
            return yes(nir_bcsel(&b_, nir_ieq_imm(&b_, n, 0), base, r));
        }
        if ((is("air.extract_bits.")) && arg(0) && arg(1) && arg(2) && arg(0)->bit_size == 64u) {
            nir_def *off = as_u32(arg(1)), *n = as_u32(arg(2)), *back = nir_isub(&b_, nir_imm_int(&b_, 64), n);
            nir_def *top = nir_ishl(&b_, arg(0), nir_isub(&b_, back, off)), *r = is("air.extract_bits.s.") ? nir_ishr(&b_, top, back) : nir_ushr(&b_, top, back);
            return yes(nir_bcsel(&b_, nir_ieq_imm(&b_, n, 0), nir_imm_int64(&b_, 0), r));
        }
        // interleave(v): the bits of v.x go to the even places, those of v.y to the odd ones
        if (is("air.interleave.") && arg(0) && arg(0)->num_components == 2u) {
            const unsigned half = arg(0)->bit_size;
            auto spread = [&](nir_def *x) {
                static const uint32_t m[] = {0x00ff00ffu, 0x0f0f0f0fu, 0x33333333u, 0x55555555u};
                for (int i = 0; i < 4; ++i) x = nir_iand_imm(&b_, nir_ior(&b_, x, nir_ishl_imm(&b_, x, 8 >> i)), m[i]);
                return x;
            };
            auto weave = [&](nir_def *x, nir_def *y) { return nir_ior(&b_, spread(x), nir_ishl_imm(&b_, spread(y), 1)); };
            nir_def *x = nir_channel(&b_, arg(0), 0), *y = nir_channel(&b_, arg(0), 1);
            if (half < 32u) return yes(nir_u2uN(&b_, weave(nir_u2u32(&b_, x), nir_u2u32(&b_, y)), half * 2u));
            return yes(nir_pack_64_2x32_split(&b_, weave(nir_iand_imm(&b_, x, 0xffff), nir_iand_imm(&b_, y, 0xffff)), weave(nir_ushr_imm(&b_, x, 16), nir_ushr_imm(&b_, y, 16))));
        }
        if (is("air.deinterleave.") && arg(0) && arg(0)->num_components == 1u) {
            const unsigned bs = arg(0)->bit_size;
            auto squeeze = [&](nir_def *x) {
                static const uint32_t m[] = {0x33333333u, 0x0f0f0f0fu, 0x00ff00ffu, 0x0000ffffu};
                x = nir_iand_imm(&b_, x, 0x55555555u);
                for (int i = 0; i < 4; ++i) x = nir_iand_imm(&b_, nir_ior(&b_, x, nir_ushr_imm(&b_, x, 1 << i)), m[i]);
                return x;
            };
            auto both = [&](nir_def *v) { return nir_vec2(&b_, squeeze(v), squeeze(nir_ushr_imm(&b_, v, 1))); };
            if (bs < 64u) return yes(nir_u2uN(&b_, both(nir_u2u32(&b_, arg(0))), bs / 2u));
            nir_def *lo = both(nir_unpack_64_2x32_split_x(&b_, arg(0))), *hi = both(nir_unpack_64_2x32_split_y(&b_, arg(0)));
            return yes(nir_ior(&b_, lo, nir_ishl_imm(&b_, hi, 16)));
        }

        // ilogb: the exponent; 0 and nan give INT_MIN, infinity INT_MAX. nextafter: one step in the number's bits towards y.
        if (is("air.ilogb.") && arg(0)) {
            nir_def *x = arg(0)->bit_size == 16 ? exact_f2f32(arg(0)) : arg(0), *mag = nir_iand_imm(&b_, x, 0x7fffffff), *e = nir_ushr_imm(&b_, mag, 23);
            nir_def *none = nir_imm_int(&b_, INT32_MIN), *top = nir_bcsel(&b_, nir_ieq_imm(&b_, mag, 0x7f800000), nir_imm_int(&b_, INT32_MAX), none);
            return yes(nir_bcsel(&b_, nir_ieq_imm(&b_, e, 255), top, nir_bcsel(&b_, nir_ieq_imm(&b_, e, 0), none, nir_iadd_imm(&b_, e, -127))));
        }
        if (is("air.nextafter.") && arg(0) && arg(1)) {
            nir_def *x = arg(0), *y = arg(1);
            const unsigned bs = x->bit_size;
            const uint64_t inf = bs == 16 ? 0x7c00u : 0x7f800000u, low = (uint64_t(1) << (bs - 1)) - 1u;
            auto key = [&](nir_def *v) {   // integers in the order of the numbers, both zeros at 0
                nir_def *m = nir_iand_imm(&b_, v, low);
                return nir_bcsel(&b_, nir_ilt_imm(&b_, v, 0), nir_ineg(&b_, m), m);
            };
            nir_def *kx = key(x), *ky = key(y), *k = nir_iadd(&b_, kx, nir_bcsel(&b_, nir_ilt(&b_, kx, ky), nir_imm_intN_t(&b_, 1, bs), nir_imm_intN_t(&b_, -1, bs)));
            nir_def *r = nir_bcsel(&b_, nir_ilt_imm(&b_, k, 0), nir_ior_imm(&b_, nir_ineg(&b_, k), uint64_t(1) << (bs - 1)), k);
            nir_def *nan = nir_ior(&b_, nir_ult(&b_, nir_imm_intN_t(&b_, inf, bs), nir_iand_imm(&b_, x, low)), nir_ult(&b_, nir_imm_intN_t(&b_, inf, bs), nir_iand_imm(&b_, y, low)));
            return yes(nir_bcsel(&b_, nan, nir_imm_intN_t(&b_, bs == 16 ? 0x7e00 : 0x7fc00000, bs), nir_bcsel(&b_, nir_ieq(&b_, kx, ky), y, r)));
        }
        // interpolant<T, P>: read a varying at a chosen place of the pixel
        if (is("air.interpolate_") && !args.empty() && args[0].is_ptr && args[0].ptr.kind == PtrKind::Interpolant) {
            char where = 'p';
            nir_def *at = nullptr;
            if (is("air.interpolate_centroid_")) where = 'c';
            else if (is("air.interpolate_sample_") && arg(1)) { where = 'n'; at = as_u32(arg(1)); }
            else if (is("air.interpolate_offset_") && arg(1)) { where = 'o'; at = nir_fadd_imm(&b_, arg(1), -0.5); }   // Metal counts from the pixel's upper left corner
            uint32_t nc = 1, bs = 32;
            bool fp = false;
            get_vec_info(inst.type_id, nc, bs, fp);
            struct _nir_load_interpolated_input_indices idx{};
            idx.base = static_cast<int>(args[0].ptr.metal_index);
            idx.dest_type = nir_alu_type_for(inst.type_id);
            idx.io_semantics.location = VARYING_SLOT_VAR0 + args[0].ptr.metal_index;
            idx.io_semantics.num_slots = 1;
            return yes(_nir_build_load_interpolated_input(&b_, nc, bs, barycentric_at(contains(op, "no_perspective"), where, at), nir_imm_int(&b_, 0), idx));
        }
        if (is("air.get_sample_position.") && arg(1)) return yes(opts_.single_sample ? nir_imm_vec2(&b_, 0.5f, 0.5f) : nir_load_sample_pos_from_id(&b_, 32, as_u32(arg(1))));

        // Pixel formats kept in memory by the shader itself
        const bool to_half = contains(op, "f16") && opts_.allow_fp16;
        auto to32 = [&](nir_def *v) { return v->bit_size == 16 ? nir_f2f32(&b_, v) : v; };
        auto exact32 = [&](nir_def *v) { return v->bit_size == 16 ? exact_f2f32(v) : v; };
        auto fresult = [&](nir_def *v) { return yes(to_half ? nir_f2f16(&b_, v) : v); };
        auto field = [&](nir_def *u, unsigned at, unsigned bits) { return nir_iand_imm(&b_, nir_ushr_imm(&b_, u, at), (1u << bits) - 1u); };
        // (un)pack.(u|s)norm<count>x<bits>: 1x8, 2x8, 1x16 and 4x16 (4x8 and 2x16 have their own code). Lowest channel first.
        const bool unpack = is("air.unpack.");
        if ((unpack || is("air.pack.")) && arg(0)) {
            const size_t at = unpack ? 11u : 9u;
            const bool sn = op.compare(at, 5, "snorm") == 0;
            const unsigned count = op.size() > at + 7u && op[at + 6u] == 'x' ? unsigned(op[at + 5u] - '0') : 0u, bits = op.compare(at + 6u, 3, "x8.") == 0 ? 8u : op.compare(at + 6u, 4, "x16.") == 0 ? 16u : 0u;
            if (bits && ((bits == 8u && count <= 2u) || (bits == 16u && (count == 1u || count == 4u)))) {
                const double top = double((1u << (bits - (sn ? 1u : 0u))) - 1u);
                if (unpack) {
                    nir_def *c[4], *u = arg(0);
                    for (unsigned i = 0; i < count; ++i) {
                        nir_def *f = nir_u2u32(&b_, nir_ushr_imm(&b_, u, i * bits));
                        f = sn ? nir_ishr_imm(&b_, nir_ishl_imm(&b_, f, 32 - bits), 32 - bits) : nir_iand_imm(&b_, f, (1u << bits) - 1u);
                        c[i] = nir_fmul_imm(&b_, sn ? nir_i2f32(&b_, f) : nir_u2f32(&b_, f), 1.0 / top);
                        if (sn) c[i] = nir_fmax(&b_, c[i], nir_imm_float(&b_, -1.0f));
                    }
                    return fresult(count == 1u ? c[0] : nir_vec(&b_, c, count));
                }
                if (arg(0)->num_components == count) {
                    uint32_t nc = 1, bs = 32;
                    bool fp = false;
                    get_vec_info(inst.type_id, nc, bs, fp);
                    nir_def *v = to32(arg(0)), *r = nir_imm_intN_t(&b_, 0, bs);
                    v = nir_fclamp(&b_, v, nir_imm_float(&b_, sn ? -1.0f : 0.0f), nir_imm_float(&b_, 1.0f));
                    for (unsigned i = 0; i < count; ++i) {
                        nir_def *n = nir_f2i32(&b_, nir_fround_even(&b_, nir_fmul_imm(&b_, nir_channel(&b_, v, i), top)));
                        r = nir_ior(&b_, r, nir_ishl_imm(&b_, nir_u2uN(&b_, nir_iand_imm(&b_, n, (1u << bits) - 1u), bs), i * bits));
                    }
                    return yes(r);
                }
            }
        }
        // 11 and 10 bit floats without a sign: round the 32-bit float to the nearest, in integers. Negative gives 0, too big the largest number; infinity and nan stay.
        if (is("air.pack.unorm.rg11b10f.") && arg(0) && arg(0)->num_components == 3u) {
            nir_def *r = nir_imm_int(&b_, 0);
            for (unsigned i = 0; i < 3u; ++i) {
                const unsigned drop = i < 2u ? 17u : 18u;   // mantissa bits that go: 23 - 6, 23 - 5
                nir_def *in = nir_channel(&b_, exact32(arg(0)), i), *x = nir_fmax(&b_, in, nir_imm_float(&b_, 0.0f));
                const int top = 31 << (23u - drop);   // infinity in this format
                // below 2^-14 the format is a fixed point number
                nir_def *small = nir_f2u32(&b_, nir_fround_even(&b_, nir_fmul_imm(&b_, x, double(1u << (14u + 23u - drop)))));
                nir_def *even = nir_iand_imm(&b_, nir_ushr_imm(&b_, x, drop), 1);
                nir_def *big = nir_iadd_imm(&b_, nir_ushr_imm(&b_, nir_iadd(&b_, nir_iadd_imm(&b_, x, (1u << (drop - 1u)) - 1u), even), drop), -int((127u - 15u) << (23u - drop)));
                nir_def *v = nir_bcsel(&b_, nir_flt(&b_, x, nir_imm_float(&b_, 1.0f / 16384.0f)), small, nir_umin(&b_, big, nir_imm_int(&b_, top - 1)));
                v = nir_bcsel(&b_, nir_ieq_imm(&b_, in, 0x7f800000), nir_imm_int(&b_, top), v);
                v = nir_bcsel(&b_, nir_ult(&b_, nir_imm_int(&b_, 0x7f800000), nir_iand_imm(&b_, in, 0x7fffffff)), nir_imm_int(&b_, top | (1 << (22u - drop))), v);
                r = nir_ior(&b_, r, nir_ishl_imm(&b_, v, i * 11u));
            }
            return yes(r);
        }
        if (is("air.pack.unorm.rgb9e5.") && arg(0) && arg(0)->num_components == 3u) return yes(nir_format_pack_r9g9b9e5(&b_, exact32(arg(0))));
        if (is("air.unpack.snorm.rgb10a2.") && arg(0)) {
            nir_def *u = as_u32(arg(0)), *c[4];
            for (unsigned i = 0; i < 4u; ++i) {
                const unsigned bits = i < 3u ? 10u : 2u;
                nir_def *v = nir_ishr_imm(&b_, nir_ishl_imm(&b_, u, 32u - i * 10u - bits), 32u - bits);
                c[i] = nir_fmax(&b_, nir_fmul_imm(&b_, nir_i2f32(&b_, v), i < 3u ? 1.0 / 511.0 : 1.0), nir_imm_float(&b_, -1.0f));
            }
            return fresult(nir_vec(&b_, c, 4));
        }
        if (is("air.pack.snorm.rgb10a2.") && arg(0) && arg(0)->num_components == 4u) {
            nir_def *v = to32(arg(0)), *r = nir_imm_int(&b_, 0);
            for (unsigned i = 0; i < 4u; ++i) {
                nir_def *x = nir_fclamp(&b_, nir_channel(&b_, v, i), nir_imm_float(&b_, -1.0f), nir_imm_float(&b_, 1.0f));
                nir_def *n = nir_f2i32(&b_, nir_fround_even(&b_, nir_fmul_imm(&b_, x, i < 3u ? 511.0 : 1.0)));
                r = nir_ior(&b_, r, nir_ishl_imm(&b_, nir_iand_imm(&b_, n, i < 3u ? 0x3ff : 3), i * 10u));
            }
            return yes(r);
        }
        if (is("air.unpack.unorm.rg11b10f.") && arg(0)) {
            nir_def *u = as_u32(arg(0));
            auto half = [&](nir_def *h) { return nir_f2f32(&b_, nir_u2u16(&b_, h)); };
            return fresult(nir_vec3(&b_, half(nir_ishl_imm(&b_, field(u, 0, 11), 4)), half(nir_ishl_imm(&b_, field(u, 11, 11), 4)), half(nir_ishl_imm(&b_, field(u, 22, 10), 5))));
        }
        if (is("air.unpack.unorm.rgb9e5.") && arg(0)) {
            nir_def *u = as_u32(arg(0)), *scale = nir_ishl_imm(&b_, nir_iadd_imm(&b_, field(u, 27, 5), 127 - 24), 23);   // 2^(e - 15 - 9)
            nir_def *c[3];
            for (unsigned i = 0; i < 3u; ++i) c[i] = nir_fmul(&b_, nir_u2f32(&b_, field(u, i * 9u, 9)), scale);
            return fresult(nir_vec(&b_, c, 3));
        }
        return lower_group_builtins(op, inst, args, out, handled);
    }

    // bfloat conversions and multiply-add: the same operation in 32 bits (every bfloat is a float), then rounded to bfloat
    bool lower_bf16_through_f32(const std::string &name, const AirInst &inst, const std::vector<AirVal> &args, AirVal &out) {
        std::vector<nir_def *> v;
        if (args.empty()) return false;
        for (const AirVal &a : args) v.push_back(a.ssa && is_bf16_type(a.type_id) ? bf16_to_f32(a.ssa) : a.ssa);
        nir_def *r = nullptr;
        if (starts_with(name, "air.convert.") && !v.empty() && v[0]) {
            std::string wide = name;
            for (size_t at; (at = wide.find("bf16")) != std::string::npos;) wide.replace(at, 4, "f32");
            const bool from_half = v[0]->bit_size == 16 && is_fp_type(args[0].type_id);
            r = from_half ? exact_f2f32(v[0]) : lower_air_convert(wide, v[0]);
        } else if ((starts_with(name, "llvm.fmuladd.") || starts_with(name, "llvm.fma.") || starts_with(name, "air.fma.") || starts_with(name, "air.fast_fma.")) && v.size() >= 3 && v[0] && v[1] && v[2]) {
            r = nir_ffma_weak(&b_, v[0], v[1], v[2]);
        } else if (starts_with(name, "llvm.fabs.") && v[0]) {
            r = nir_fabs(&b_, v[0]);
        } else if (v.size() >= 2 && v[0] && v[1]) {
            if (starts_with(name, "llvm.minnum.")) r = nir_fmin(&b_, v[0], v[1]);
            if (starts_with(name, "llvm.maxnum.")) r = nir_fmax(&b_, v[0], v[1]);
            if (starts_with(name, "llvm.copysign.")) r = nir_ior(&b_, nir_iand_imm(&b_, v[0], 0x7fffffff), nir_iand_imm(&b_, v[1], 0x80000000));
        }
        if (!r) return false;
        out.type_id = inst.type_id;
        out.ssa = is_bf16_type(inst.type_id) ? f32_to_bf16(r) : r;
        return true;
    }

    // An argument buffer is bound as a constant buffer. When the shader writes into it, lower_air_to_nir starts again with its address instead.
    uint32_t argbuf_writes_ = 0;
    void note_argbuf_write(const PointerRef &p, int depth = 0) {
        if (p.kind == PtrKind::ArgumentBuffer && p.address_space == 1u && p.metal_index < 31u) argbuf_writes_ |= 1u << p.metal_index;
        if (p.kind != PtrKind::Selected || depth > 32) return;
        if (p.sel_true) note_argbuf_write(*p.sel_true, depth + 1);
        if (p.sel_false) note_argbuf_write(*p.sel_false, depth + 1);
    }

    bool uses_texture_fence() const {
        for (const auto &f : cur_mod_->functions) if (starts_with(f.name, "air.fence_texture_")) return true;
        return false;
    }

    // Half to float that Mesa may not drop together with a conversion to half before it
    nir_def *exact_f2f32(nir_def *v) {
        const auto old = b_.fp_math_ctrl;
        b_.fp_math_ctrl = nir_fp_no_fast_math;
        nir_def *r = nir_f2f32(&b_, v);
        b_.fp_math_ctrl = old;
        return r;
    }

    // (i, j) of this pixel: 'p' centre, 'c' centroid, 's' this sample, 'n' sample number `at`, 'o' offset `at` from the centre
    nir_def *barycentric_at(bool linear, char where, nir_def *at) {
        const unsigned mode = linear ? INTERP_MODE_NOPERSPECTIVE : INTERP_MODE_SMOOTH;
        struct _nir_load_barycentric_centroid_indices c{}; c.interp_mode = mode;
        struct _nir_load_barycentric_sample_indices s{}; s.interp_mode = mode;
        struct _nir_load_barycentric_at_sample_indices n{}; n.interp_mode = mode;
        struct _nir_load_barycentric_at_offset_indices o{}; o.interp_mode = mode;
        struct _nir_load_barycentric_pixel_indices p{}; p.interp_mode = mode;
        if (where == 'c') return _nir_build_load_barycentric_centroid(&b_, 32, c);
        if (where == 's') return _nir_build_load_barycentric_sample(&b_, 32, s);
        if (where == 'n' && !opts_.single_sample) return _nir_build_load_barycentric_at_sample(&b_, 32, at, n);
        if (where == 'o') return _nir_build_load_barycentric_at_offset(&b_, 32, at, o);
        return _nir_build_load_barycentric_pixel(&b_, 32, p);
    }

    bool lower_group_builtins(const std::string &op, const AirInst &inst, const std::vector<AirVal> &args, AirVal &out, bool &handled) {
        auto arg = [&](size_t i) -> nir_def * { return i < args.size() ? args[i].ssa : nullptr; };
        auto is = [&](const char *n) { return starts_with(op, n); };
        auto yes = [&](nir_def *r) { out.ssa = r; handled = true; return true; };
        auto as_bool = [&](nir_def *c) { return c->bit_size == 1 ? c : nir_ine_imm(&b_, c, 0); };
        auto sized = [&](nir_def *r) { return cast_sysval_to_type(r, inst.type_id); };

        // Thread, SIMD group and quad positions asked for outside the entry function's arguments: the same values.
        static const struct { const char *name; AirArgKind kind; } kGet[] = {
            {"air.get_thread_index_in_simdgroup.", AirArgKind::ThreadIndexInSimdgroup}, {"air.get_simdgroup_index_in_threadgroup.", AirArgKind::SimdgroupIndexInThreadgroup}, {"air.get_simdgroups_per_threadgroup.", AirArgKind::SimdgroupsPerThreadgroup},
            {"air.get_thread_index_in_quadgroup.", AirArgKind::ThreadIndexInQuadgroup}, {"air.get_quadgroup_index_in_threadgroup.", AirArgKind::QuadgroupIndexInThreadgroup}, {"air.get_quadgroups_per_threadgroup.", AirArgKind::QuadgroupsPerThreadgroup}};
        for (const auto &g : kGet) {
            if (!is(g.name)) continue;
            AirArgMeta m; m.kind = g.kind;
            std::unordered_set<uint32_t> none; uint32_t frag = 0, attr = 0; AirVal v;
            handled = true;
            if (!bind_single_entry_arg(m, inst.type_id, none, frag, attr, v)) return false;
            out.ssa = v.ssa;
            return true;
        }
        if (is("air.get_dispatch_simdgroups_per_threadgroup.") || is("air.get_dispatch_quadgroups_per_threadgroup."))
            return lower_group_builtins(contains(op, "quadgroups") ? "air.get_quadgroups_per_threadgroup.x" : "air.get_simdgroups_per_threadgroup.x", inst, args, out, handled);
        if (is("air.get_dispatch_threads_per_threadgroup.") && arg(0)) return yes(sized(nir_vector_extract(&b_, nir_load_workgroup_size(&b_), nir_umin(&b_, as_u32(arg(0)), nir_imm_int(&b_, 2)))));

        // Rate maps: this driver offers none (supportsRasterizationRateMapWithLayerCount: is NO), so screen and physical positions are the same.
        if ((is("air.map_screen_to_physical_coordinates.") || is("air.map_physical_to_screen_coordinates.")) && arg(0)) return yes(arg(0));

        // simd_vote::all / any on a mask the shader already has
        if ((is("air.simd_vote_all") || is("air.simd_vote_any")) && arg(0)) {
            if (func_uses_sgm_) return true;
            meta_.uses_subgroups = true;
            nir_def *run = _nir_build_ballot(&b_, 1, 64, nir_imm_true(&b_)), *m = arg(0)->bit_size == 64 ? arg(0) : nir_u2u64(&b_, arg(0));
            nir_def *hit = nir_iand(&b_, m, run);
            return yes(is("air.simd_vote_all") ? nir_ieq(&b_, hit, run) : nir_ine_imm(&b_, hit, 0));
        }
        if (!is("air.quad_")) return true;
        meta_.uses_subgroups = true;
        nir_def *lane = nir_iand_imm(&b_, nir_load_subgroup_invocation(&b_), 3);
        if (op == "air.quad_all" && arg(0)) return yes(nir_ieq_imm(&b_, quad_ballot(nir_inot(&b_, as_bool(arg(0)))), 0));
        if (op == "air.quad_any" && arg(0)) return yes(nir_ine_imm(&b_, quad_ballot(as_bool(arg(0))), 0));
        if (is("air.quad_ballot") && arg(0)) return yes(sized(quad_ballot(as_bool(arg(0)))));
        if (is("air.quad_active_threads_mask")) return yes(sized(quad_active()));
        if (is("air.quad_is_first")) return yes(nir_ieq(&b_, lane, nir_find_lsb(&b_, quad_active())));
        if ((is("air.quad_vote_all") || is("air.quad_vote_any")) && arg(0)) {
            nir_def *run = quad_active(), *hit = nir_iand(&b_, as_u32(arg(0)), run);
            return yes(is("air.quad_vote_all") ? nir_ieq(&b_, hit, run) : nir_ine_imm(&b_, hit, 0));
        }
        if (is("air.quad_is_helper_thread")) {
            nir_def *h = entry_.stage == AirStage::Fragment ? nir_is_helper_invocation(&b_, 1) : nir_imm_false(&b_);
            return yes(h);
        }
        if (is("air.quad_broadcast_first.") && arg(0)) return yes(quad_read(arg(0), nir_find_lsb(&b_, quad_active())));
        if ((is("air.quad_shuffle_rotate_down.") || is("air.quad_shuffle_rotate_up.")) && arg(0) && arg(1)) {
            nir_def *by = as_u32(arg(1));
            return yes(quad_read(arg(0), nir_iand_imm(&b_, is("air.quad_shuffle_rotate_down.") ? nir_iadd(&b_, lane, by) : nir_isub(&b_, lane, by), 3)));
        }
        if ((is("air.quad_shuffle_and_fill_down.") || is("air.quad_shuffle_and_fill_up.")) && arg(0) && arg(1) && arg(2) && arg(3)) {
            // (data, fill, delta, modulo), as in the SIMD-group form
            nir_def *by = as_u32(arg(2)), *width = as_u32(arg(3)), *mask = nir_iadd_imm(&b_, width, -1), *in = nir_iand(&b_, lane, mask);
            nir_def *pos = is("air.quad_shuffle_and_fill_down.") ? nir_iadd(&b_, in, by) : nir_isub(&b_, in, by);
            nir_def *from = nir_ior(&b_, nir_iand(&b_, lane, nir_inot(&b_, mask)), nir_iand(&b_, pos, mask));
            return yes(nir_bcsel(&b_, nir_ult(&b_, pos, width), quad_read(arg(0), from), quad_read(arg(1), from)));
        }
        if ((is("air.quad_prefix_inclusive_") || is("air.quad_prefix_exclusive_")) && arg(0)) {
            const bool fp = contains(op, "f32") || contains(op, "f16"), product = contains(op, "_product."), inclusive = is("air.quad_prefix_inclusive_");
            nir_def *run = quad_active();
            return yes(each_component(arg(0), [&](nir_def *c) {
                nir_def *none = fp ? nir_imm_floatN_t(&b_, product ? 1.0 : 0.0, c->bit_size) : nir_imm_intN_t(&b_, product ? 1 : 0, c->bit_size), *r = none;
                for (int i = 0; i < (inclusive ? 4 : 3); ++i) {
                    nir_def *use = nir_iand(&b_, nir_ine_imm(&b_, nir_iand_imm(&b_, run, 1 << i), 0), inclusive ? nir_uge(&b_, lane, nir_imm_int(&b_, i)) : nir_ult(&b_, nir_imm_int(&b_, i), lane));
                    nir_def *v = nir_bcsel(&b_, use, _nir_build_quad_broadcast(&b_, c, nir_imm_int(&b_, i)), none);
                    r = product ? (fp ? nir_fmul(&b_, r, v) : nir_imul(&b_, r, v)) : (fp ? nir_fadd(&b_, r, v) : nir_iadd(&b_, r, v));
                }
                return r;
            }));
        }
        return true;
    }
