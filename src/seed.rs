use crate::fasta::{encode_base, FastaRecord};
use anyhow::{bail, Result};
use clap::ValueEnum;
use rayon::prelude::*;
use std::ops::Range;

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Strand {
    Plus,
    Minus,
    Both,
}

#[derive(Debug)]
pub struct OrientedQuery {
    pub query: usize,
    pub reverse: bool,
    pub bases: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct WordRef {
    pub oriented: usize,
    pub q0: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Seed {
    pub oriented: usize,
    pub subject: usize,
    pub q0: usize,
    pub s0: u64,
}

/// All query words of all queries/strands, in compressed sparse-row form:
/// occurrences of `keys[i]` are `refs[starts[i]..starts[i + 1]]`, ordered by
/// (oriented query, query position).
pub struct QueryIndex {
    pub oriented: Vec<OrientedQuery>,
    /// Sorted, unique packed words (the CUDA kernel binary-searches this).
    pub keys: Vec<u64>,
    pub starts: Vec<usize>,
    pub refs: Vec<WordRef>,
    pub k: usize,
}

const PAR_MIN: usize = 1 << 16;

pub fn word_mask(k: usize) -> u64 {
    if k == 32 {
        u64::MAX
    } else {
        (1u64 << (2 * k)) - 1
    }
}

#[derive(Debug)]
pub struct SeedLimit(pub(crate) String);

impl std::fmt::Display for SeedLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SeedLimit {}

pub fn seed_limit_error(limit: usize) -> anyhow::Error {
    SeedLimit(format!(
        "seed limit ({limit}) exceeded; no complete result is available. Increase --max-seeds or word size"
    )).into()
}

/// DUST-style score on every 64-base window of each unambiguous run (or
/// the whole run when shorter). Count equal triplet pairs incrementally.
pub(crate) fn dust_mask(raw: &[u8]) -> Vec<bool> {
    let mut mask = vec![false; raw.len()];
    let mut offset = 0;
    for run in raw.split(|&b| encode_base(b).is_none()) {
        let width = run.len().min(64);
        if width >= 8 {
            let triplet = |i: usize| {
                run[i..i + 3]
                    .iter()
                    .fold(0usize, |key, &b| key * 4 + encode_base(b).unwrap() as usize)
            };
            let mut counts = [0usize; 64];
            let mut pairs = 0;
            let words = width - 2;
            let mut marked = 0;
            for i in 0..run.len() - 2 {
                if i >= words {
                    let old = triplet(i - words);
                    counts[old] -= 1;
                    pairs -= counts[old];
                }
                let key = triplet(i);
                pairs += counts[key];
                counts[key] += 1;
                if i + 1 >= words && 10 * pairs > 20 * words {
                    let end = i + 3;
                    let start = (end - width).max(marked);
                    mask[offset + start..offset + end].fill(true);
                    marked = end;
                }
            }
        }
        offset += run.len() + 1;
    }
    mask
}

fn orient(query: usize, record: &FastaRecord, reverse: bool) -> (OrientedQuery, Vec<bool>) {
    let mut raw = record.sequence.clone();
    if reverse {
        raw.reverse();
    }
    let bases = raw
        .iter()
        .map(|&b| {
            encode_base(b)
                .map(|c| if reverse { 3 - c } else { c })
                .unwrap_or(4)
        })
        .collect();
    let lowercase = raw.iter().map(u8::is_ascii_lowercase).collect();
    (
        OrientedQuery {
            query,
            reverse,
            bases,
        },
        lowercase,
    )
}

impl QueryIndex {
    pub fn new(
        queries: &[FastaRecord],
        k: usize,
        strand: Strand,
        mask_lowercase: bool,
    ) -> Result<Self> {
        Self::with_masks(queries, k, strand, mask_lowercase, None)
    }

    pub(crate) fn with_masks(
        queries: &[FastaRecord],
        k: usize,
        strand: Strand,
        mask_lowercase: bool,
        dust: Option<&[Vec<bool>]>,
    ) -> Result<Self> {
        if !(1..=32).contains(&k) {
            bail!("word size must be between 1 and 32");
        }
        let directions: &[bool] = match strand {
            Strand::Plus => &[false],
            Strand::Minus => &[true],
            Strand::Both => &[false, true],
        };
        let mask = word_mask(k);
        // Oriented index = query * directions.len() + direction, identical to
        // the historical sequential numbering.
        let built: Vec<(OrientedQuery, Vec<(u64, WordRef)>)> = queries
            .par_iter()
            .enumerate()
            .flat_map_iter(|(query, record)| {
                directions.iter().enumerate().map(move |(d, &reverse)| {
                    let oi = query * directions.len() + d;
                    let (oriented, lowercase) = orient(query, record, reverse);
                    let mut words = Vec::new();
                    let mut key = 0u64;
                    let mut valid = 0usize;
                    for (i, &code) in oriented.bases.iter().enumerate() {
                        let masked = dust.is_some_and(|m| {
                            m[query][if reverse {
                                record.sequence.len() - 1 - i
                            } else {
                                i
                            }]
                        });
                        if code > 3 || masked || (mask_lowercase && lowercase[i]) {
                            key = 0;
                            valid = 0;
                            continue;
                        }
                        key = ((key << 2) | u64::from(code)) & mask;
                        valid = (valid + 1).min(k);
                        if valid == k {
                            words.push((
                                key,
                                WordRef {
                                    oriented: oi,
                                    q0: i + 1 - k,
                                },
                            ));
                        }
                    }
                    (oriented, words)
                })
            })
            .collect();
        let (oriented, words): (Vec<OrientedQuery>, Vec<Vec<(u64, WordRef)>>) =
            built.into_iter().unzip();
        let sizes: Vec<usize> = words.iter().map(Vec::len).collect();
        let mut pairs = fill_parallel(&words, &sizes, |w, out| {
            for (slot, &p) in out.iter_mut().zip(w) {
                slot.write(p);
            }
            w.len()
        });
        drop(words);
        pairs.par_sort_unstable();
        let mut starts: Vec<usize> = (0..pairs.len())
            .into_par_iter()
            .with_min_len(PAR_MIN)
            .filter(|&i| i == 0 || pairs[i].0 != pairs[i - 1].0)
            .collect();
        let keys: Vec<u64> = starts
            .par_iter()
            .with_min_len(PAR_MIN)
            .map(|&i| pairs[i].0)
            .collect();
        starts.push(pairs.len());
        let refs: Vec<WordRef> = pairs
            .into_par_iter()
            .with_min_len(PAR_MIN)
            .map(|(_, r)| r)
            .collect();
        if keys.len() >= u32::MAX as usize {
            bail!("too many distinct query words");
        }
        Ok(Self {
            oriented,
            keys,
            starts,
            refs,
            k,
        })
    }

    pub fn words(&self, key_id: usize) -> &[WordRef] {
        &self.refs[self.starts[key_id]..self.starts[key_id + 1]]
    }

    /// Drop every word for which `keep(key_id)` is false, preserving the
    /// order of the remaining keys and occurrences. Returns the number of
    /// removed keys and removed query-word occurrences.
    pub fn retain_keys(&mut self, keep: impl Fn(usize) -> bool) -> (usize, usize) {
        // A device count pass often leaves most keys intact. Compact
        // the sorted rows in place, never writing past the current row.
        let (mut kept, mut dest) = (0, 0);
        for id in 0..self.keys.len() {
            if keep(id) {
                let (from, end) = (self.starts[id], self.starts[id + 1]);
                if kept != id {
                    self.keys[kept] = self.keys[id];
                    self.starts[kept] = dest;
                    self.refs.copy_within(from..end, dest);
                }
                kept += 1;
                dest += end - from;
            }
        }
        let removed = (self.keys.len() - kept, self.refs.len() - dest);
        self.keys.truncate(kept);
        self.starts.truncate(kept + 1);
        self.starts[kept] = dest;
        self.refs.truncate(dest);
        removed
    }
}

/// The seeds of word matches (key id, subject, word start), expanded over
/// every query occurrence of each word, in parallel and in unspecified
/// order. Fails if more than `limit` seeds would be generated.
pub fn expand(index: &QueryIndex, matches: &[(u32, u32, u64)], limit: usize) -> Result<Vec<Seed>> {
    let block = matches
        .len()
        .div_ceil(8 * rayon::current_num_threads())
        .max(1);
    let blocks: Vec<&[(u32, u32, u64)]> = matches.chunks(block).collect();
    let counts: Vec<usize> = blocks
        .par_iter()
        .map(|b| {
            b.iter()
                .map(|&(id, _, _)| index.words(id as usize).len())
                .sum()
        })
        .collect();
    if counts.iter().sum::<usize>() > limit {
        return Err(seed_limit_error(limit));
    }
    Ok(fill_parallel(&blocks, &counts, |b, out| {
        let mut at = 0;
        for &(id, subject, s0) in *b {
            for r in index.words(id as usize) {
                out[at].write(Seed {
                    oriented: r.oriented,
                    subject: subject as usize,
                    q0: r.q0,
                    s0,
                });
                at += 1;
            }
        }
        at
    }))
}

/// One vector of `counts[i]` items written by `write(&sources[i], slice)`
/// for each i, in order and in parallel. `write` must initialize the whole
/// slice it is given and return its length; anything else panics.
fn fill_parallel<S: Sync, T: Send>(
    sources: &[S],
    counts: &[usize],
    write: impl Fn(&S, &mut [std::mem::MaybeUninit<T>]) -> usize + Sync,
) -> Vec<T> {
    let total: usize = counts.iter().sum();
    let mut out: Vec<T> = Vec::with_capacity(total);
    let mut rest = &mut out.spare_capacity_mut()[..total];
    let mut slices = Vec::with_capacity(counts.len());
    for &n in counts {
        let (head, tail) = rest.split_at_mut(n);
        slices.push(head);
        rest = tail;
    }
    let fill = |(slice, source): (&mut [std::mem::MaybeUninit<T>], &S)| {
        let n = slice.len();
        assert_eq!(write(source, slice), n, "fill_parallel: slice not filled");
    };
    if total < PAR_MIN {
        slices.into_iter().zip(sources).for_each(fill);
    } else {
        slices
            .into_par_iter()
            .zip(sources.par_iter())
            .for_each(fill);
    }
    // SAFETY: every slot of out[..total] was written above (a short write
    // panics before this point).
    unsafe { out.set_len(total) };
    out
}

/// A word match from a scan: (key id, subject, word start).
pub type RawMatch = (u32, u32, u64);

/// Word matches grouped by index key: `hits[starts[id]..starts[id + 1]]` are
/// the reference occurrences (subject, word start) of key `id`.
pub struct Matches {
    starts: Vec<usize>,
    hits: Vec<(u32, u64)>,
    compact: bool,
}

// Bias every diagonal by the largest allowed query position. The resulting
// nonnegative value fits 32 bits for every valid pair in the compact sort.
const DIAGONAL_BIAS: u64 = u16::MAX as u64;
const COMPACT_MAX_S0: u64 = u32::MAX as u64 - DIAGONAL_BIAS;

/// One oriented query's (subject, biased diagonal, q0) in sort order.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct CompactSeed(pub(crate) u64);

impl CompactSeed {
    pub(crate) fn same_diagonal(&self, other: &Self) -> bool {
        self.0 >> 16 == other.0 >> 16
    }

    pub(crate) fn unpack(self, oriented: usize) -> Seed {
        let q0 = self.0 as u16;
        Seed {
            oriented,
            subject: (self.0 >> 48) as usize,
            q0: q0 as usize,
            s0: u64::from((self.0 >> 16) as u32) + u64::from(q0) - DIAGONAL_BIAS,
        }
    }
}

/// A pointer written at disjoint indices from several threads.
struct SharedSlice<T>(*mut T);
// SAFETY: users write each index from exactly one thread (see `Matches::group`).
unsafe impl<T: Send> Sync for SharedSlice<T> {}

impl<T> SharedSlice<T> {
    /// # Safety
    /// `at` must be inside the allocation, and no other thread may access it.
    unsafe fn write(&self, at: usize, value: T) {
        // SAFETY: as documented above.
        unsafe { self.0.add(at).write(value) }
    }
}

impl Matches {
    /// Groups scan matches by key and sorts each group. The input order is
    /// irrelevant. Key ids must be below `keys` (scans validate them).
    pub fn new(keys: usize, raw: &[RawMatch]) -> Self {
        let mut grouped = Self::group::<false>(keys, raw);
        let mut parts = Vec::with_capacity(keys);
        let mut rest = &mut grouped.hits[..];
        for w in grouped.starts.windows(2) {
            let (head, tail) = rest.split_at_mut(w[1] - w[0]);
            parts.push(head);
            rest = tail;
        }
        // Pieces of at least PAR_MIN matches.
        let per_piece = (keys * PAR_MIN / raw.len().max(1)).max(1);
        parts
            .into_par_iter()
            .with_min_len(per_piece)
            .for_each(|p| p.sort_unstable());
        grouped
    }

    /// Only for callers that impose a final order in `QueryWords::seeds`.
    /// Avoid sorting the same hits once per key and again per query.
    pub(crate) fn for_expansion(keys: usize, raw: &[RawMatch]) -> Self {
        Self::group::<true>(keys, raw)
    }

    fn group<const CHECK_COMPACT: bool>(keys: usize, raw: &[RawMatch]) -> Self {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let counts: Vec<AtomicUsize> = (0..keys).map(|_| AtomicUsize::new(0)).collect();
        // A non-short-circuiting reduction validates bounds while counting
        // every hit, even after a large coordinate has disabled packing.
        let compact = raw
            .par_iter()
            .with_min_len(PAR_MIN)
            .map(|&(id, subject, s0)| {
                counts[id as usize].fetch_add(1, Ordering::Relaxed);
                CHECK_COMPACT && subject <= u16::MAX as u32 && s0 <= COMPACT_MAX_S0
            })
            .reduce(|| CHECK_COMPACT, |a, b| a & b);
        let mut starts = Vec::with_capacity(keys + 1);
        let mut total = 0usize;
        starts.push(0);
        // Reused as the next free slot of each key.
        for c in &counts {
            let n = c.swap(total, Ordering::Relaxed);
            total += n;
            starts.push(total);
        }
        let mut hits: Vec<(u32, u64)> = Vec::with_capacity(total);
        let out = SharedSlice(hits.as_mut_ptr());
        raw.par_iter()
            .with_min_len(PAR_MIN)
            .for_each(|&(id, subject, s0)| {
                let at = counts[id as usize].fetch_add(1, Ordering::Relaxed);
                // SAFETY: `at` is a distinct slot below `total` for every match:
                // key `id` owns starts[id]..starts[id + 1], and its counter hands
                // out each of those slots once.
                unsafe { out.write(at, (subject, s0)) };
            });
        // SAFETY: every slot below `total` was written exactly once above.
        unsafe { hits.set_len(total) };
        Self {
            starts,
            hits,
            compact,
        }
    }

    pub fn of(&self, key_id: usize) -> &[(u32, u64)] {
        &self.hits[self.starts[key_id]..self.starts[key_id + 1]]
    }

    /// Reference occurrences per key.
    pub fn counts(&self) -> Vec<u64> {
        self.starts
            .windows(2)
            .map(|w| (w[1] - w[0]) as u64)
            .collect()
    }
}

/// Every query word occurrence as (q0, key id), grouped by oriented query.
pub struct QueryWords {
    starts: Vec<usize>,
    words: Vec<(usize, u32)>,
    compact: bool,
}

impl QueryWords {
    pub fn new(index: &QueryIndex) -> Self {
        let mut counts = vec![0usize; index.oriented.len() + 1];
        let mut compact = true;
        for r in &index.refs {
            counts[r.oriented + 1] += 1;
            compact &= r.q0 <= u16::MAX as usize;
        }
        for o in 0..index.oriented.len() {
            counts[o + 1] += counts[o];
        }
        let mut next = counts.clone();
        let mut words = vec![(0usize, 0u32); index.refs.len()];
        for id in 0..index.keys.len() {
            for r in index.words(id) {
                words[next[r.oriented]] = (r.q0, id as u32);
                next[r.oriented] += 1;
            }
        }
        Self {
            starts: counts,
            words,
            compact,
        }
    }

    fn of(&self, oriented: usize) -> &[(usize, u32)] {
        &self.words[self.starts[oriented]..self.starts[oriented + 1]]
    }

    /// Seeds of each oriented query.
    pub fn seed_counts(&self, matches: &Matches) -> Vec<usize> {
        (0..self.starts.len() - 1)
            .into_par_iter()
            .map(|o| {
                self.of(o).iter().fold(0usize, |n, &(_, id)| {
                    n.saturating_add(matches.of(id as usize).len())
                })
            })
            .collect()
    }

    pub(crate) fn can_compact(&self, matches: &Matches, sizes: &[usize]) -> bool {
        self.compact && matches.compact && sizes.iter().sum::<usize>() >= PAR_MIN
    }

    fn sorted_compact(&self, matches: &Matches, o: usize, n: usize) -> Vec<CompactSeed> {
        let mut packed = Vec::with_capacity(n);
        for &(q0, id) in self.of(o) {
            let bias = DIAGONAL_BIAS - q0 as u64;
            for &(subject, s0) in matches.of(id as usize) {
                packed.push(CompactSeed(
                    (u64::from(subject) << 48) | ((s0 + bias) << 16) | q0 as u64,
                ));
            }
        }
        if n > 1 << 20 {
            packed.par_sort_unstable();
        } else {
            packed.sort_unstable();
        }
        packed
    }

    /// Keep the sorted words packed until the ungapped pre-pass consumes them.
    pub(crate) fn compact_seeds(
        &self,
        matches: &Matches,
        counts: &[usize],
        range: Range<usize>,
    ) -> Option<Vec<(usize, Vec<CompactSeed>)>> {
        self.can_compact(matches, &counts[range.clone()]).then(|| {
            range
                .into_par_iter()
                .filter(|&o| counts[o] != 0)
                .map(|o| (o, self.sorted_compact(matches, o, counts[o])))
                .collect()
        })
    }

    /// The seeds of oriented queries `range`, ordered by oriented query,
    /// subject, diagonal (s0 - q0) and q0: the order in which extension
    /// visits them. `counts` are `seed_counts`.
    pub fn seeds(&self, matches: &Matches, counts: &[usize], range: Range<usize>) -> Vec<Seed> {
        let queries: Vec<usize> = range.collect();
        let sizes: Vec<usize> = queries.iter().map(|&o| counts[o]).collect();
        if sizes.iter().all(|&n| n <= 1 << 20) && self.can_compact(matches, &sizes) {
            // Sort 8 bytes per hit instead of a full Seed. Each active
            // query needs at most 8 MiB of temporary host memory.
            return fill_parallel(&queries, &sizes, |&o, out| {
                let packed = self.sorted_compact(matches, o, out.len());
                let n = packed.len();
                for (slot, item) in out.iter_mut().zip(packed) {
                    slot.write(item.unpack(o));
                }
                n
            });
        }
        let mut seeds = fill_parallel(&queries, &sizes, |&o, out| {
            let mut at = 0;
            for &(q0, id) in self.of(o) {
                for &(subject, s0) in matches.of(id as usize) {
                    out[at].write(Seed {
                        oriented: o,
                        subject: subject as usize,
                        q0,
                        s0,
                    });
                    at += 1;
                }
            }
            at
        });
        let small = seeds.len() < PAR_MIN;
        let mut parts = Vec::with_capacity(sizes.len());
        let mut rest = &mut seeds[..];
        for &n in &sizes {
            let (head, tail) = rest.split_at_mut(n);
            parts.push(head);
            rest = tail;
        }
        let key = |s: &Seed| (s.subject, i128::from(s.s0) - s.q0 as i128, s.q0);
        if small {
            parts.into_iter().for_each(|p| p.sort_unstable_by_key(key));
            return seeds;
        }
        parts.into_par_iter().for_each(|p| {
            if p.len() > 1 << 20 {
                p.par_sort_unstable_by_key(key);
            } else {
                p.sort_unstable_by_key(key);
            }
        });
        seeds
    }
}

/// What `mask_frequent` removed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Masking {
    /// Distinct words removed from the index.
    pub words: usize,
    /// Query-word occurrences (query position x strand) removed.
    pub occurrences: usize,
}

/// Remove words that occur at more than `max` reference positions. Such
/// words are repeats: seeding from them multiplies work without locating the
/// query, while other words of the same query still seed its true locus.
pub fn mask_frequent(index: &mut QueryIndex, counts: &[u64], max: u64) -> Masking {
    let (words, occurrences) = index.retain_keys(|id| counts[id] <= max);
    Masking { words, occurrences }
}

#[cfg(test)]
mod dictionary_tests {
    use super::*;

    fn record(sequence: Vec<u8>) -> FastaRecord {
        FastaRecord {
            id: "q".to_owned(),
            description: String::new(),
            sequence,
        }
    }

    #[test]
    fn cuda_dictionary_retains_rows_after_repeat_masking() {
        let mut seq = b"ACGTaaGNNNTGCAACGT".to_vec();
        seq.extend([b'T'; 35]);
        seq.extend(b"GATCACGTACGT");
        let mut dust = vec![false; seq.len()];
        dust[11] = true;
        let queries = [record(seq)];
        let masks = [dust];
        for k in [1, 3, 11, 32] {
            let mut index =
                QueryIndex::with_masks(&queries, k, Strand::Both, true, Some(&masks)).unwrap();
            for step in 0..5 {
                let keep = |id: usize| match step {
                    0 => true,
                    1 => id % 3 != 1,
                    2 => id != 0,
                    _ => false,
                };
                let old_keys = index.keys.clone();
                let old_refs = index.refs.len();
                let kept: Vec<_> = old_keys
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| keep(*i))
                    .map(|(i, &key)| (key, index.words(i).to_owned()))
                    .collect();
                let removed = index.retain_keys(keep);
                assert_eq!(
                    removed,
                    (old_keys.len() - kept.len(), old_refs - index.refs.len())
                );
                assert_eq!(index.keys.len(), kept.len());
                assert_eq!(index.starts.len(), kept.len() + 1);
                for (i, (key, words)) in kept.iter().enumerate() {
                    assert_eq!(index.keys[i], *key);
                    assert_eq!(index.words(i), words);
                }
            }
        }
    }

    #[test]
    fn grouped_hits_expand_in_identical_order_at_compact_limits() {
        let mut seq = vec![b'N'; u16::MAX as usize + 1];
        seq[0] = b'A';
        seq[1] = b'C';
        seq[u16::MAX as usize] = b'C';
        let queries = [record(seq), record(b"CA".to_vec())];
        let index = QueryIndex::with_masks(&queries, 1, Strand::Plus, false, None).unwrap();
        let words = QueryWords::new(&index);
        assert!(words.compact);
        let mut raw = vec![(0, 0, COMPACT_MAX_S0), (1, u16::MAX as u32, 0)];
        raw.extend((0..2 * PAR_MIN).rev().map(|i| {
            let subject = ((i / 7) % 11) as u32;
            ((i % 2) as u32, subject, (i % 1024) as u64)
        }));
        let grouped = Matches::for_expansion(2, &raw);
        let sorted = Matches::new(2, &raw);
        assert!(grouped.compact && !sorted.compact);
        assert!(words.can_compact(&grouped, &[(1 << 20) + 1]));
        assert!(sorted.of(0).is_sorted() && sorted.of(1).is_sorted());
        assert_eq!(grouped.counts(), sorted.counts());
        let counts = words.seed_counts(&grouped);
        for range in [0..2, 1..2] {
            let expected = words.seeds(&sorted, &counts, range.clone());
            let packed = words
                .compact_seeds(&grouped, &counts, range.clone())
                .unwrap();
            let mut expanded = Vec::new();
            for (o, items) in packed {
                for pair in items.windows(2) {
                    let key = |s: Seed| (s.subject, i128::from(s.s0) - s.q0 as i128);
                    assert_eq!(
                        pair[0].same_diagonal(&pair[1]),
                        key(pair[0].unpack(o)) == key(pair[1].unpack(o))
                    );
                }
                expanded.extend(items.into_iter().map(|s| s.unpack(o)));
            }
            assert_eq!(expanded, expected);
            assert_eq!(words.seeds(&grouped, &counts, range), expected);
        }
    }

    #[test]
    fn wide_coordinates_keep_all_bits_and_count_after_the_first_wide_hit() {
        let mut seq = vec![b'N'; u16::MAX as usize + 2];
        seq[u16::MAX as usize + 1] = b'A';
        let index = QueryIndex::with_masks(&[record(seq)], 1, Strand::Plus, false, None).unwrap();
        let words = QueryWords::new(&index);
        assert!(!words.compact);
        for (subject, s0) in [
            (u16::MAX as u32 + 1, 0),
            (0, COMPACT_MAX_S0 + 1),
            (u32::MAX, u64::MAX),
        ] {
            let grouped = Matches::for_expansion(1, &[(0, subject, s0), (0, 0, 0)]);
            assert!(!grouped.compact);
            let counts = words.seed_counts(&grouped);
            assert_eq!(counts, [2]);
            let seeds = words.seeds(&grouped, &counts, 0..1);
            assert_eq!(seeds[1].subject, subject as usize);
            assert_eq!(seeds[1].s0, s0);
            assert_eq!(seeds[1].q0, u16::MAX as usize + 1);
        }
    }
}
