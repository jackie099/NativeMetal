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
                const NmEmitStatus st = emit(j, tracker, r);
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
