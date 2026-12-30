// The database stores earlier bases in higher bits. Byte loads work at
// arbitrary alignments, including contigs starting in a partial byte.
static __device__ __forceinline__ unsigned int seed_read_be32(const unsigned char* p)
{
    return ((unsigned int)p[0] << 24) | ((unsigned int)p[1] << 16)
         | ((unsigned int)p[2] << 8) | p[3];
}

// One thread per subject position, one dictionary lookup for ALL query words.
// Both passes use the same word extraction, masking and contig boundaries.
template<bool COUNT>
static __device__ __forceinline__ void visit_seed(
    const unsigned char* packed,
    const unsigned char* ambiguity,
    unsigned long long subject_offset,
    unsigned long long subject_length,
    const unsigned long long* keys,
    const unsigned int* directory,
    unsigned int suffix_bits,
    unsigned int word_size,
    unsigned long long tile_start,
    unsigned int positions,
    unsigned long long* out_matches,
    unsigned int* out_count)
{
    const unsigned long long thread =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (thread >= positions || word_size == 0 || word_size > 32) return;
    const unsigned long long local = tile_start + thread;
    if (subject_length < word_size || local > subject_length - word_size) return;
    const unsigned long long global = subject_offset + local;
    unsigned long long key = 0;
    if (subject_length - local >= 33) {
        // The buffers contain at least the byte holding global + 32.
        // The fifth mask byte or ninth sequence byte completes a window
        // starting partway through a byte. No 32- or 64-bit shift by width.
        const unsigned char* a = ambiguity + global / 8;
        const unsigned int bit = (unsigned int)(global % 8);
        unsigned int masked = seed_read_be32(a) << bit;
        if (word_size > 25) masked |= (unsigned int)a[4] >> (8 - bit);
        if (masked >> (32 - word_size)) return;
        const unsigned char* p = packed + global / 4;
        const unsigned int shift = 2 * (unsigned int)(global % 4);
        const unsigned int high = seed_read_be32(p);
        if (word_size <= 13) {
            key = (high << shift) >> (32 - 2 * word_size);
        } else {
            key = (((unsigned long long)high << 32) | seed_read_be32(p + 4)) << shift;
            if (word_size > 29) key |= (unsigned int)p[8] >> (8 - shift);
            key >>= 64 - 2 * word_size;
        }
    } else {
        // No guard bytes are required at the end of the database.
        for (unsigned int i = 0; i < word_size; ++i) {
            const unsigned long long pos = global + i;
            if ((ambiguity[pos / 8] >> (7 - pos % 8)) & 1) return;
            key = (key << 2) | ((packed[pos / 4] >> (6 - 2 * (pos % 4))) & 3);
        }
    }
    const unsigned int prefix = (unsigned int)(key >> suffix_bits);
    unsigned int lo = directory[prefix], hi = directory[prefix + 1];
    if (lo == hi) return;
    while (hi - lo > 1) {
        const unsigned int mid = lo + (hi - lo) / 2;
        if (keys[mid] <= key) lo = mid;
        else hi = mid;
    }
    if (keys[lo] != key) return;
    if (COUNT) {
        atomicAdd(out_matches + lo, 1ULL);
        return;
    }
    const unsigned int slot = atomicAdd(out_count, 1u);
    // Host guarantees one zeroed counter and capacity >= positions per launch.
    if (slot < positions) {
        out_matches[slot] = ((unsigned long long)lo << 32) | thread;
    }
}

// Each position emits at most one (unique-word-id, position) pair.
extern "C" __global__ void exact_seed_scan(
    const unsigned char* packed, const unsigned char* ambiguity,
    unsigned long long subject_offset, unsigned long long subject_length,
    const unsigned long long* keys, const unsigned int* directory,
    unsigned int suffix_bits, unsigned int word_size,
    unsigned long long tile_start, unsigned int positions,
    unsigned long long* out_matches, unsigned int* out_count)
{
    visit_seed<false>(packed, ambiguity, subject_offset, subject_length, keys,
        directory, suffix_bits, word_size, tile_start, positions, out_matches, out_count);
}

// One counter per dictionary word, shared by all tiles and subjects.
extern "C" __global__ void exact_seed_count(
    const unsigned char* packed, const unsigned char* ambiguity,
    unsigned long long subject_offset, unsigned long long subject_length,
    const unsigned long long* keys, const unsigned int* directory,
    unsigned int suffix_bits, unsigned int word_size,
    unsigned long long tile_start, unsigned int positions,
    unsigned long long* counts)
{
    visit_seed<true>(packed, ambiguity, subject_offset, subject_length, keys,
        directory, suffix_bits, word_size, tile_start, positions, counts, nullptr);
}

// One thread per diagonal walks its seeds in query order. Atomic output
// order is immaterial: the host sorts by pair, score and coordinates.
typedef unsigned long long u64;
typedef long long i64;
typedef unsigned int u32;
typedef unsigned char u8;

struct AnchorRow {
    u64 subject, q0, s0;
};

static __device__ __forceinline__ AnchorRow anchor_row(
    const u64* rows, u32 i, u32 compact)
{
    if (compact) {
        const u64 word = rows[i];
        const u64 q0 = word & 65535ULL;
        const u64 biased = (u32)(word >> 16) + q0;
        // A negative subject coordinate cannot name a valid seed.
        return {word >> 48, q0, biased < 65535 ? ~0ULL : biased - 65535};
    }
    return {rows[3 * i], rows[3 * i + 1], rows[3 * i + 2]};
}

static __device__ __forceinline__ bool same_diagonal(AnchorRow a, AnchorRow b)
{
    return a.subject == b.subject && a.q0 <= b.q0 && a.s0 <= b.s0
        && b.q0 - a.q0 == b.s0 - a.s0;
}

// The first maximum wins a tie. A drop exactly at the threshold continues.
template<bool RIGHT>
static __device__ __forceinline__ i64 anchor_xdrop(
    const u8* packed, const u8* ambiguity, const u8* query,
    u64 q, u64 s, u64 limit, i64 reward, i64 penalty, i64 x_drop, u64& extent)
{
    i64 score = 0, best = 0;
    extent = 0;
    for (u64 i = 0; i < limit; ++i) {
        const u64 pos = RIGHT ? s + i : s - 1 - i;
        const u8 a = query[RIGHT ? q + i : q - 1 - i];
        const u8 b = (packed[pos / 4] >> (6 - 2 * (pos % 4))) & 3;
        const bool known = ((ambiguity[pos / 8] >> (7 - pos % 8)) & 1) == 0;
        score += known && a == b ? reward : -penalty;
        if (score > best) {
            best = score;
            extent = i + 1;
        }
        if (best - score > x_drop) break;
    }
    return best;
}

extern "C" __global__ void select_anchors(
    const u8* packed, const u8* ambiguity, u64 total_bases,
    const u64* subjects, u64 subject_count, const u8* queries, u64 query_bytes,
    const u64* blocks, const u64* rows, u32 count, u32 compact, u32 k,
    i64 reward, i64 penalty, i64 x_drop, u64 flank, i64 trigger,
    u64* output, u32* written)
{
    const u64* desc = blocks + 5ULL * blockIdx.x;
    const u64 start = desc[0], first = desc[1], end = desc[2];
    const u64 offset = desc[3], length = desc[4];
    // With the validated scoring range, length * 1,000,000 bounds both
    // any score and the drop from any previous maximum in signed 64 bits.
    if (blockDim.x != 256 || count > 1048576 || compact > 1 ||
        first > start || start >= end || end > count ||
        offset > query_bytes || length > query_bytes - offset ||
        k < 1 || k > 32 || length < k || length > 9223372036854ULL ||
        reward < 1 || reward > 1000000 || penalty < 1 || penalty > 1000000 ||
        x_drop < 0 || x_drop > 1000000 || trigger < 0 || flank == 0) {
        atomicOr(written, 0x80000000u);
        return;
    }
    u32 i = (u32)start + threadIdx.x;
    if (i >= end) return;
    // The upper 48 bits in CompactSeed are exactly (subject, biased diagonal).
    if (compact && i > first && (rows[i] >> 16) == (rows[i - 1] >> 16)) return;
    AnchorRow row = anchor_row(rows, i, compact);
    if (!compact && i > first && same_diagonal(anchor_row(rows, i - 1, 0), row)) return;
    if (row.subject >= subject_count || row.subject >= (1ULL << 60)) {
        atomicOr(written, 0x80000000u);
        return;
    }
    const u64 base = subjects[2 * row.subject], size = subjects[2 * row.subject + 1];
    if (base > total_bases || size > total_bases - base || size < k) {
        atomicOr(written, 0x80000000u);
        return;
    }
    const u8* query = queries + offset;
    for (;;) {
        if (row.q0 > length - k || row.s0 > size - k) {
            atomicOr(written, 0x80000000u);
            return;
        }
        const u64 left = row.q0 < row.s0 ? row.q0 : row.s0;
        const u64 qrem = length - row.q0 - k, srem = size - row.s0 - k;
        const u64 right = qrem < srem ? qrem : srem;
        u64 extent;
        i64 score = k * reward;
        score += anchor_xdrop<false>(packed, ambiguity, query, row.q0, base + row.s0,
            left, reward, penalty, x_drop, extent);
        score += anchor_xdrop<true>(packed, ambiguity, query, row.q0 + k, base + row.s0 + k,
            right, reward, penalty, x_drop, extent);
        if (score >= trigger) {
            const u32 slot = atomicAdd(written, 1u);
            // This also rejects slots after any thread set the error bit.
            if (slot >= count) {
                atomicOr(written, 0x80000000u);
                return;
            }
            output[2 * slot] = i;
            output[2 * slot + 1] = (u64)score;
        }
        // Even a rejected anchor suppresses covered seeds. Search for the
        // first uncovered row, without stepping through a long exact match.
        if (++i >= end) return;
        const u64 last = row.q0 + (extent < flank ? extent : flank);
        AnchorRow next = anchor_row(rows, i, compact);
        if (!same_diagonal(row, next)) return;
        if (next.q0 <= last) {
            u32 lo = i + 1, hi = (u32)end;
            while (lo < hi) {
                const u32 mid = lo + (hi - lo) / 2;
                const AnchorRow probe = anchor_row(rows, mid, compact);
                if (same_diagonal(row, probe) && probe.q0 <= last) lo = mid + 1;
                else hi = mid;
            }
            if (lo == end) return;
            i = lo;
            next = anchor_row(rows, i, compact);
            if (!same_diagonal(row, next)) return;
        }
        row = next;
    }
}
