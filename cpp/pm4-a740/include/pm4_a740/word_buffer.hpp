// SPDX-License-Identifier: BSD-2-Clause-Patent
// Growable array of PM4 words. Unlike std::vector it hands out new words uninitialised, so a packet
// costs one check and is then written through a pointer. The check can cover a budget as well: the
// owner sets how many more words are welcome (set_room), take() then needs nothing else.
#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

namespace nm::pm4 {

class WordBuffer {
public:
    using value_type = uint32_t;

    WordBuffer() = default;
    WordBuffer(const WordBuffer &o) { append(o.begin_, o.size()); }
    WordBuffer(WordBuffer &&o) noexcept { swap(o); }
    WordBuffer &operator=(WordBuffer o) noexcept {
        swap(o);
        return *this;
    }
    ~WordBuffer() {
        give_back();
        if (begin_) std::allocator<uint32_t>().deallocate(begin_, capacity());
    }

    // Storage the caller lends (a window of the GPU ring): words go there until it is full, then they move home to
    // the heap by themselves. The heap storage of before is kept for that.
    void lend(uint32_t *words, size_t capacity_words) {
        give_back();
        own_ = begin_;
        own_limit_ = limit_;
        begin_ = end_ = room_ = words;
        limit_ = words + capacity_words;
        lent_ = true;
    }
    [[nodiscard]] bool lent() const { return lent_; }
    // Back to the heap storage: with the words, or empty.
    void take_home() {
        if (lent_) reallocate(capacity());
    }
    void give_back() {
        if (!lent_) return;
        begin_ = end_ = room_ = own_;
        limit_ = own_limit_;
        own_ = own_limit_ = nullptr;
        lent_ = false;
    }

    [[nodiscard]] size_t size() const { return static_cast<size_t>(end_ - begin_); }
    [[nodiscard]] size_t capacity() const { return static_cast<size_t>(limit_ - begin_); }
    [[nodiscard]] bool empty() const { return end_ == begin_; }
    [[nodiscard]] uint32_t *data() { return begin_; }
    [[nodiscard]] const uint32_t *data() const { return begin_; }
    [[nodiscard]] uint32_t *begin() { return begin_; }
    [[nodiscard]] const uint32_t *begin() const { return begin_; }
    [[nodiscard]] uint32_t *end() { return end_; }
    [[nodiscard]] const uint32_t *end() const { return end_; }
    uint32_t &operator[](size_t i) { return begin_[i]; }
    const uint32_t &operator[](size_t i) const { return begin_[i]; }

    void clear() { room_ = end_ = begin_; }
    // At least doubles the capacity until `count` more words fit.
    void reserve_more(size_t count) {
        if (static_cast<size_t>(limit_ - end_) < count) grow(count);
    }
    void reserve(size_t n) {
        if (n > capacity()) reallocate(n);
    }
    void swap(WordBuffer &o) noexcept {
        std::swap(begin_, o.begin_);
        std::swap(end_, o.end_);
        std::swap(room_, o.room_);
        std::swap(limit_, o.limit_);
        std::swap(own_, o.own_);
        std::swap(own_limit_, o.own_limit_);
        std::swap(lent_, o.lent_);
    }

    // Adds `count` words and returns where the caller must write all of them.
    [[nodiscard]] uint32_t *extend(size_t count) {
        if (__builtin_expect(static_cast<size_t>(limit_ - end_) < count, 0)) grow(count);
        uint32_t *const p = end_;
        room_ = end_ += count;
        return p;
    }
    // Room for words added with take(): what the owner allows, at most the capacity. None after any
    // other change of the size or the storage, until the owner sets it again.
    void set_room(size_t count) { room_ = end_ + std::min(count, static_cast<size_t>(limit_ - end_)); }
    [[nodiscard]] bool has_room(size_t count) const { return static_cast<size_t>(room_ - end_) >= count; }
    // Like extend(), for a caller that has asked has_room().
    [[nodiscard]] uint32_t *take(size_t count) {
        assert(has_room(count));
        uint32_t *const p = end_;
        end_ += count;
        return p;
    }
    void append(const uint32_t *words, size_t count) {
        if (count != 0u) std::memcpy(extend(count), words, count * sizeof(uint32_t));
    }
    template <class It>
    void assign(It first, It last) {
        clear();
        append(first, static_cast<size_t>(last - first));
    }

    operator std::vector<uint32_t>() const { return {begin_, end_}; }
    friend bool operator==(const WordBuffer &a, const std::vector<uint32_t> &b) {
        return a.size() == b.size() && (b.empty() || std::memcmp(a.begin_, b.data(), b.size() * sizeof(uint32_t)) == 0);
    }

private:
    __attribute__((noinline)) void grow(size_t count) {
        size_t next = begin_ ? capacity() * 2u : 4096u;
        while (next < size() + count) next *= 2u;
        reallocate(next);
    }
    void reallocate(size_t n) {
        const size_t used = size();
        if (lent_) {
            const uint32_t *const words = begin_;
            give_back();
            if (capacity() < n) reallocate(n);
            if (used != 0u) std::memcpy(begin_, words, used * sizeof(uint32_t));
            room_ = end_ = begin_ + used;
            return;
        }
        uint32_t *const p = std::allocator<uint32_t>().allocate(n);
        if (used != 0u) std::memcpy(p, begin_, used * sizeof(uint32_t));
        if (begin_) std::allocator<uint32_t>().deallocate(begin_, capacity());
        begin_ = p;
        room_ = end_ = p + used;
        limit_ = p + n;
    }

    uint32_t *begin_ = nullptr;
    uint32_t *end_ = nullptr;
    uint32_t *room_ = nullptr; // end_ <= room_ <= limit_
    uint32_t *limit_ = nullptr;
    uint32_t *own_ = nullptr; // the heap storage while another one is lent
    uint32_t *own_limit_ = nullptr;
    bool lent_ = false;
};

} // namespace nm::pm4
