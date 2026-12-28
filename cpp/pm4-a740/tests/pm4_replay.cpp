// SPDX-License-Identifier: BSD-2-Clause-Patent
// Replays jobs recorded with NM_EMIT_RECORD: pm4_replay ROUNDS FILE... prints one line per job with the size and a hash of everything
// the emitter returned, then the mean time per job. Two emitters are equal if their lines are.
#include "pm4_a740/pm4_a740_cabi.h"
extern "C" const char *nm_pm4_a740_last_error_detail(void);
#include <chrono>
#include <algorithm>
#include <thread>
#ifdef __APPLE__
#include <pthread.h>
#include <pthread/qos.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct Job {
    std::string name;
    NmPm4EmitConfig config{};
    NmPm4LrzTracker tracker{};
    NmPm4OqConfig oq{};
    bool has_tracker = false, has_oq = false;
    uint64_t generation = 0;
    int verify = 0;
    std::vector<uint8_t> batch;
};

static uint64_t hash(uint64_t h, const void *data, size_t n) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 0x100000001b3ull;
    return h;
}

static bool load(const char *path, Job &j) {
    FILE *f = std::fopen(path, "rb");
    uint32_t head[8];
    if (!f || std::fread(head, sizeof(head), 1, f) != 1 || head[0] != 0x43524d4eu || head[1] != 1u) return false;
    const char *slash = std::strrchr(path, '/');
    j.name = slash ? slash + 1 : path;
    j.generation = head[2] | (uint64_t)head[3] << 32;
    j.verify = (int)head[4];
    j.has_tracker = head[5] != 0;
    j.has_oq = head[6] != 0;
    bool ok = std::fread(&j.config, sizeof(j.config), 1, f) == 1;
    if (j.has_tracker) ok = ok && std::fread(&j.tracker, sizeof(j.tracker), 1, f) == 1;
    if (j.has_oq) ok = ok && std::fread(&j.oq, sizeof(j.oq), 1, f) == 1;
    j.batch.resize(head[7]);
    ok = ok && std::fread(j.batch.data(), j.batch.size(), 1, f) == 1;
    std::fclose(f);
    return ok;
}

static NmEmitStatus emit(const Job &j, NmPm4LrzTracker &tracker, NmPm4SegmentedResult &r) {
    NmPm4EmitConfig config = j.config;
    tracker = j.tracker;
    config.lrz_tracker = j.has_tracker ? &tracker : nullptr;
    return nm_pm4_a740_emit_batch_inprocess_borrowed_with_oq(j.batch.data(), j.batch.size(), j.generation, &config,
                                                             j.has_oq ? &j.oq : nullptr, &r);
}

// DIRECT=1: emits the job a second time as the driver does, from its parts and straight into a window of the ring, and compares: the
// words must be those of the first way, and where the first way leaves an address open, the address must lead to the same block.
struct Direct {
    const NmPm4SegmentedResult &want;
    const uint8_t *ring;
    uint64_t iova;
    uint32_t used;
    int wrong = 0;

    // `at`: where the block is in the ring; `base`: its first word in ib2_words (or in words, with `bit` 0)
    void block(const uint32_t *words, uint32_t base, uint32_t count, uint32_t at, uint32_t bit) {
        std::vector<bool> open(count);
        for (uint32_t i = 0; i < want.ib2_patch_count; ++i) {
            const NmPm4Ib2Patch &p = want.ib2_patches[i];
            const uint32_t w = p.ib1_word_offset & 0x7FFFFFFFu;
            if ((p.ib1_word_offset & 0x80000000u) != bit || w < base || w + 2u > base + count) continue;
            uint64_t va;
            std::memcpy(&va, ring + at + (w - base) * 4u, 8);
            open[w - base] = open[w - base + 1u] = true;
            if (va < iova || (va & 3u) || va + p.ib2_word_count * 4ull > iova + used || (!bit && (va & 63u))) { wrong++; continue; }
            block(want.ib2_words + p.ib2_word_offset, p.ib2_word_offset, p.ib2_word_count, (uint32_t)(va - iova), 0x80000000u);
        }
        for (uint32_t i = 0; i < count; ++i) wrong += !open[i] && std::memcmp(words + i, ring + at + i * 4u, 4) != 0;
    }
};

static NmEmitStatus emit_direct(const Job &j, NmPm4LrzTracker &tracker, NmPm4DirectRingTarget &ring, NmPm4SegmentedResult &r) {
    NmCommandBatchHeader h;
    std::memcpy(&h, j.batch.data(), sizeof(h));
    const uint8_t *const b = j.batch.data();
    const NmCommandBatchView v{h.feature_bits, h.address_space_generation, h.batch_id, h.backend_kind, h.flags, NM_PM4_VIEW_FLAG_TRUSTED_INPROCESS,
        h.command_count, h.resource_count, h.reloc_count, h.fence_count, h.payload_bytes, (const NmCommandRecord *)(b + h.commands_offset),
        (const NmResourceDescriptor *)(b + h.resources_offset), (const NmRelocEntry *)(b + h.relocs_offset), (const NmFenceDependency *)(b + h.fences_offset), b + h.payload_offset};
    NmPm4EmitConfig config = j.config;
    tracker = j.tracker;
    config.lrz_tracker = j.has_tracker ? &tracker : nullptr;
    return nm_pm4_a740_emit_batch_view_inprocess_borrowed_with_oq(&v, j.generation, &config, j.has_oq ? &j.oq : nullptr, &ring, &r);
}

static std::vector<uint8_t> ring_memory;
static NmPm4DirectRingTarget ring_target() {
    if (ring_memory.empty()) ring_memory.resize((8u << 20) + 64u);
    NmPm4DirectRingTarget ring{};
    ring.ring_cpu_ptr = (uint8_t *)(((uintptr_t)ring_memory.data() + 63u) & ~(uintptr_t)63u);
    ring.ring_gpu_iova = 0x5000000000ull;
    ring.ring_capacity_bytes = 8u << 20;
    return ring;
}

static int compare_direct(const Job &j) {
    static NmPm4LrzTracker tracker;
    NmPm4SegmentedResult want, r;
    if (emit(j, tracker, want) != NM_EMIT_OK) return 0;
    // The second emission uses the memory of the first.
    std::vector<uint32_t> words(want.words, want.words + want.word_count), ib2(want.ib2_words, want.ib2_words + want.ib2_word_count);
    std::vector<NmPm4Ib2Patch> patches(want.ib2_patches, want.ib2_patches + want.ib2_patch_count);
    want.words = words.data(); want.ib2_words = ib2.data(); want.ib2_patches = patches.data();
    const uint32_t segments = want.segment_count, flags = segments ? want.segments[0].flags : 0u;
    nm_pm4_a740_release_borrowed();
    NmPm4DirectRingTarget ring = ring_target();
    const NmEmitStatus st = emit_direct(j, tracker, ring, r);
    if (st != NM_EMIT_OK) { std::printf("%s DIRECT: status %d\n", j.name.c_str(), (int)st); return 1; }
    if (!ring.out_direct_used) {
        const bool same = r.word_count == words.size() && std::memcmp(r.words, words.data(), words.size() * 4u) == 0 && segments > 1u;
        std::printf("%s DIRECT: not used, %u segments, %s\n", j.name.c_str(), segments, same ? "same words" : "WRONG");
        nm_pm4_a740_release_borrowed();
        return !same;
    }
    Direct d{want, ring.ring_cpu_ptr, ring.ring_gpu_iova, ring.out_used_bytes};
    d.wrong += segments != 1u || ring.out_seg_flags != flags || ring.out_ib1_bytes != words.size() * 4u;
    if (!d.wrong) d.block(words.data(), 0u, (uint32_t)words.size(), 0u, 0u);
    std::printf("%s DIRECT: %u bytes, %zu addresses, %s\n", j.name.c_str(), ring.out_used_bytes, patches.size(), d.wrong ? "WRONG" : "same");
    return d.wrong != 0;
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const int rounds = std::atoi(argv[1]);
    std::vector<Job> jobs;
    for (int i = 2; i < argc; ++i) {
        Job j;
        if (!load(argv[i], j)) { std::fprintf(stderr, "%s: not a recorded job\n", argv[i]); return 1; }
        jobs.push_back(std::move(j));
    }
    static NmPm4LrzTracker tracker;
    int bad = 0;
    const bool direct = std::getenv("DIRECT") != nullptr;
    if (direct) for (const Job &j : jobs) bad += compare_direct(j);
    for (const Job &j : jobs) {
        NmPm4SegmentedResult r;
        const NmEmitStatus st = emit(j, tracker, r);
        uint64_t h = 0xcbf29ce484222325ull;
        if (st == NM_EMIT_OK) {
            h = hash(h, r.words, r.word_count * 4ull);
            h = hash(h, r.segments, r.segment_count * sizeof(*r.segments));
            h = hash(h, r.bo_refs, r.bo_ref_count * sizeof(*r.bo_refs));
            h = hash(h, r.relocs, r.reloc_count * sizeof(*r.relocs));
            h = hash(h, r.fences, r.fence_count * sizeof(*r.fences));
            h = hash(h, r.ib2_words, r.ib2_word_count * 4ull);
            h = hash(h, r.ib2_patches, r.ib2_patch_count * sizeof(*r.ib2_patches));
            if (j.has_tracker) h = hash(h, &tracker, sizeof(tracker));
        } else {
            bad++;
        }
        std::printf("%s status=%d batch=%zu words=%u ib2=%u segs=%u %016llx%s%s\n", j.name.c_str(), (int)st, j.batch.size(), r.word_count,
                    r.ib2_word_count, r.segment_count, (unsigned long long)h, st == NM_EMIT_OK ? "" : " ",
                    st == NM_EMIT_OK ? "" : nm_pm4_a740_last_error_detail());
        if (st == NM_EMIT_OK) nm_pm4_a740_release_borrowed();
    }
    if (rounds > 0) {
        // COLD=MB: between two jobs that much other memory is touched, as an application would. Only the emitter is timed.
        // PACE=us: one job every so many microseconds, as on a display. RT=1: user-interactive thread.
        const char *cold = std::getenv("COLD"), *pace = std::getenv("PACE");
#ifdef __APPLE__
        if (std::getenv("RT")) pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
        std::vector<double> all;
        auto next = std::chrono::steady_clock::now();
        std::vector<uint8_t> other(cold ? (size_t)std::atoi(cold) << 20 : 0);
        double us = 0;
        for (int n = 0; n < rounds; ++n)
            for (const Job &j : jobs) {
                NmPm4SegmentedResult r;
                for (size_t i = 0; i < other.size(); i += 64) other[i]++;
                if (pace) { next += std::chrono::microseconds(std::atoi(pace)); std::this_thread::sleep_until(next); }
                const auto t0 = std::chrono::steady_clock::now();
                NmPm4DirectRingTarget ring = direct ? ring_target() : NmPm4DirectRingTarget{};
                const NmEmitStatus st = direct ? emit_direct(j, tracker, ring, r) : emit(j, tracker, r);
                const double d = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                us += d;
                all.push_back(d);
                if (st == NM_EMIT_OK) nm_pm4_a740_release_borrowed();
            }
        std::sort(all.begin(), all.end());
        std::fprintf(stderr, "%.1f us per job, median %.1f, 95%% %.1f\n", us / rounds / (double)jobs.size(), all[all.size() / 2], all[all.size() * 95 / 100]);
    }
    return bad != 0;
}
