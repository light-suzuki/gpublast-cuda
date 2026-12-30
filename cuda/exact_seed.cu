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
