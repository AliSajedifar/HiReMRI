// Source-equivalent inverse of the pinned project Python rANS decoder.
// Borrowed bounded buffers only. No allocation, threads, float arithmetic,
// external codec, host-specific ISA, or persistent stream state.
#include <cstdint>
#include <cstddef>
#include <climits>
static_assert(CHAR_BIT == 8 && sizeof(int32_t) == 4 && sizeof(uint64_t) == 8);
struct Receipt {
    uint64_t payload, tails, state, completed, work, comparisons, shifts, escapes;
};
static uint32_t le32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
extern "C" int side2_rans_v1(
    const uint8_t* payload, uint64_t plen, const uint8_t* tails, uint64_t tlen,
    const int64_t* indexes, uint64_t count, const uint32_t* cdf, uint64_t entries,
    const uint64_t* starts, const uint32_t* lengths, const int32_t* offsets,
    uint64_t rows, int32_t* output, uint64_t capacity,
    uint64_t work, uint64_t work_limit, uint64_t search_limit,
    uint64_t refill_limit, Receipt* r) {
    if (!r) return 100;
    *r = {4, 0, 0, 0, work, 0, 0, 0};
    if (!payload || plen < 4 || count > 1048576 || capacity < count ||
        plen > 4 + 2 * count || tlen % 4 || tlen > 4 * count ||
        (tlen && !tails) || (count && (!indexes || !output)) ||
        !cdf || !starts || !lengths || !offsets || !rows || rows > 128)
        return 100;
    uint64_t state = le32(payload);
    r->state = state;
    if (state < 8388608 || state >= 2147483648ULL) return 1;
    for (uint64_t i = 0; i < count; ++i) {
        const int64_t index = indexes[i];
        if (index < 0 || uint64_t(index) >= rows) return 2;
        const uint64_t start = starts[index], length = lengths[index];
        if (length < 3 || start > entries || length > entries - start) return 100;
        const uint32_t* row = cdf + start;
        const uint64_t slot = state & 65535;
        uint64_t low = 0, high = length - 1, comparisons = 0, shifts = 0;
        while (low + 1 < high) {
            const uint64_t middle = (low + high) / 2;
            if (row[middle] <= slot) low = middle; else high = middle;
            ++comparisons;
            if (comparisons > search_limit) return 3;
        }
        // Validated CDFs guarantee a positive interval containing slot.
        if (row[low + 1] <= row[low] || row[low] > slot || slot >= row[low + 1]) return 100;
        const uint64_t frequency = uint64_t(row[low + 1]) - row[low];
        state = frequency * (state >> 16) + slot - row[low];
        r->state = state;
        while (state < 8388608) {
            if (r->payload >= plen) return 4;
            state = (state << 8) | payload[r->payload++];
            r->state = state;
            if (++shifts > refill_limit) return 5;
        }
        int64_t relative = int64_t(low);
        if (low == length - 2) {
            if (r->tails > tlen || tlen - r->tails < 4) return 6;
            const uint64_t raw = le32(tails + r->tails);
            r->tails += 4;
            relative = (raw & 1) ? -int64_t(raw / 2) - 1 : int64_t(raw / 2 + length - 2);
            ++r->escapes;
        }
        const int64_t symbol = relative + int64_t(offsets[index]);
        if (symbol < INT32_MIN || symbol > INT32_MAX) return 7;
        output[i] = int32_t(symbol);  // Conversion is now representable.
        const uint64_t charge = comparisons + shifts + 5;
        if (charge > work_limit || r->work > work_limit - charge) return 8;
        r->work += charge;
        r->comparisons += comparisons;
        r->shifts += shifts;
        ++r->completed;
    }
    if (state != 8388608) return 9;
    if (r->payload != plen) return 10;
    if (r->tails != tlen) return 11;
    return 0;
}
