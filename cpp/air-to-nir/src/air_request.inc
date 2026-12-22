// Recorded compile requests: what an app asked the compiler for, in a file, so that the same shaders can be compiled again
// elsewhere (to build the shader pack of a new driver, or to test a compiler change with the shaders apps really use).
// DIR/<key>.nmreq holds the request, DIR/<sha256>.nmlib the library it needs (once per library).

static constexpr char kReqMagic[8] = {'N', 'M', 'R', 'E', 'Q', '0', '0', '1'};

static bool write_new_file(const std::string &path, const uint8_t *data, size_t n) {
    if (access(path.c_str(), F_OK) == 0) return true;
    const std::string tmp = path + ".tmp." + std::to_string(getpid());
    const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    const bool ok = write_all(fd, data, n);
    close(fd);
    if (ok && rename(tmp.c_str(), path.c_str()) == 0) return true;
    unlink(tmp.c_str());
    return false;
}

NmAirCacheStatus nm_air_request_save(const char *dir, uint32_t chip_id, const NmAirCacheKey *key,
                                     const NmAirCompileRequest *req) {
    if (!dir || !valid_hex_key(key) || !req) return NM_AIR_CACHE_ERR_INVALID;
    // Requests that refer to other functions are not recorded.
    if (req->linked_function_count || req->visible_function_table_count || req->stitched_function_count ||
        req->missing_linked_function_count) {
        return NM_AIR_CACHE_MISS;
    }
    const bool raw = req->bitcode_bytes != nullptr;
    const uint8_t *lib = raw ? req->bitcode_bytes : req->metallib_bytes;
    const size_t lib_size = raw ? req->bitcode_size : req->metallib_size;
    if (!lib || !lib_size) return NM_AIR_CACHE_ERR_INVALID;
    const std::string path = std::string(dir) + "/" + key->hex + ".nmreq";
    if (access(path.c_str(), F_OK) == 0) return NM_AIR_CACHE_HIT;

    uint8_t sha[32];
    nm::air::sha256_bytes(lib, lib_size, sha);
    char hex[65];
    for (int i = 0; i < 32; ++i) std::snprintf(hex + 2 * i, 3, "%02x", sha[i]);
    if (!write_new_file(std::string(dir) + "/" + hex + ".nmlib", lib, lib_size)) return NM_AIR_CACHE_ERR_IO;

    std::vector<uint8_t> b;
    put_bytes(b, kReqMagic, sizeof(kReqMagic));
    put_u32(b, chip_id);
    put_u32(b, raw ? 1u : 0u);
    put_bytes(b, sha, 32);
    put_lstr(b, req->function_name ? req->function_name : "");
    put_u32(b, req->flags);
    for (uint32_t v : req->local_size_override) put_u32(b, v);
    put_u32(b, req->global_addr_buffer_mask);
    put_u32(b, req->ubo_spec_count);
    for (uint32_t i = 0; i < req->ubo_spec_count; ++i) {
        put_u32(b, req->ubo_spec_slots[i]);
        put_u32(b, req->ubo_spec_offsets[i]);
        put_u32(b, req->ubo_spec_values[i]);
    }
    put_u32(b, req->func_constant_count);
    for (uint32_t i = 0; i < req->func_constant_count; ++i) {
        put_u32(b, req->func_constants[i].index);
        put_u32(b, req->func_constants[i].type);
        put_u32(b, req->func_constants[i].size);
        put_bytes(b, req->func_constants[i].data, sizeof(req->func_constants[i].data));
    }
    put_u32(b, req->stage_in ? (uint32_t)sizeof(*req->stage_in) : 0u);
    if (req->stage_in) put_bytes(b, req->stage_in, sizeof(*req->stage_in));
    return write_new_file(path, b.data(), b.size()) ? NM_AIR_CACHE_STORED : NM_AIR_CACHE_ERR_IO;
}
