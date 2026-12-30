//! Ungapped X-drop for sorted, oriented seeds. Keep only complete diagonals in
//! a tile so that suppression is identical at tile and thread-block boundaries.
use super::{
    CudaFunction, CudaSlice, CudaStream, GpuScanner, LaunchConfig, PushKernelArg, QueryIndex, Seed,
};
use crate::{
    search::{CudaExtensionLimit, Options},
    seed::CompactSeed,
};
use anyhow::{ensure, Result};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

const TILE: usize = 1 << 20;
const BLOCK: usize = 256;

pub(crate) enum Input<'a> {
    Compact(&'a [(usize, Vec<CompactSeed>)]),
    Wide(&'a [Seed]),
}

pub(crate) fn workspace(index: &QueryIndex, subjects: usize, options: &Options) -> u64 {
    // One active tile, even while DP consumes a previous batch. Include a
    // separate copy of the queries and a partially filled block per strand.
    let n = TILE.min(options.max_seeds).min(options.seed_batch);
    let blocks = n.min(n.div_ceil(BLOCK) + index.oriented.len());
    let query = index
        .oriented
        .iter()
        .map(|o| o.bases.len() as u64)
        .sum::<u64>();
    query
        .saturating_add((subjects as u64).saturating_mul(16))
        .saturating_add(((n * 5 + blocks * 5) * 8 + 4) as u64)
}

#[derive(Default)]
struct Tile {
    words: Vec<u64>,
    blocks: Vec<u64>,
    strands: Vec<(usize, usize)>,
    n: usize,
}

impl Tile {
    fn add(&mut self, oriented: usize, offset: u64, length: usize, count: usize) {
        let end = self.n + count;
        for row in (self.n..end).step_by(BLOCK) {
            self.blocks.extend_from_slice(&[
                row as u64,
                self.n as u64,
                end as u64,
                offset,
                length as u64,
            ]);
        }
        self.strands.push((end, oriented));
        self.n = end;
    }

    fn seed(&self, row: usize, compact: bool) -> Seed {
        let strand = self.strands.partition_point(|&(end, _)| end <= row);
        let oriented = self.strands[strand].1;
        if compact {
            CompactSeed(self.words[row]).unpack(oriented)
        } else {
            Seed {
                oriented,
                subject: self.words[row * 3] as usize,
                q0: self.words[row * 3 + 1] as usize,
                s0: self.words[row * 3 + 2],
            }
        }
    }

    fn clear(&mut self) {
        self.words.clear();
        self.blocks.clear();
        self.strands.clear();
        self.n = 0;
    }
}

fn compact_prefix(rows: &[CompactSeed], space: usize) -> usize {
    let Some(next) = rows.get(space) else {
        return rows.len();
    };
    // All occurrences on the next diagonal form a suffix of the sorted prefix.
    rows[..space].partition_point(|s| !s.same_diagonal(next))
}

fn wide_prefix(rows: &[Seed], space: usize) -> usize {
    if rows.len() <= space {
        return rows.len();
    }
    let mut end = space;
    let b = rows[end];
    while end > 0 {
        let a = rows[end - 1];
        if a.subject != b.subject
            || i128::from(a.s0) - a.q0 as i128 != i128::from(b.s0) - b.q0 as i128
        {
            break;
        }
        end -= 1;
    }
    end
}

/// The search owns one copy for every batch of sorted seeds. Only a search
/// with more than one batch needs a separate stream to overlap with DP.
pub(crate) struct Tables {
    stream: Arc<CudaStream>,
    kernel: CudaFunction,
    offsets: Vec<(u64, usize)>,
    queries: CudaSlice<u8>,
    subjects: CudaSlice<u64>,
    transferred: AtomicU64,
    k: u32,
}

impl Tables {
    pub(crate) fn new(scanner: &GpuScanner, index: &QueryIndex, parallel: bool) -> Result<Self> {
        scanner.context.bind_to_thread()?;
        let kernel = scanner.seed_module.load_function("select_anchors")?;
        let stream = if parallel {
            scanner.stream.fork()?
        } else {
            scanner.stream.clone()
        };
        let mut bases = Vec::new();
        let mut offsets = Vec::with_capacity(index.oriented.len());
        for q in &index.oriented {
            offsets.push((bases.len() as u64, q.bases.len()));
            bases.extend_from_slice(&q.bases);
        }
        let mut meta = Vec::with_capacity(scanner.subjects.len() * 2);
        for seq in &scanner.subjects {
            meta.extend_from_slice(&[seq.offset, seq.length]);
        }
        ensure!(
            !bases.is_empty() && !meta.is_empty(),
            "empty CUDA anchor tables"
        );
        let queries = stream.clone_htod(&bases)?;
        let subjects = stream.clone_htod(&meta)?;
        Ok(Self {
            stream,
            kernel,
            offsets,
            queries,
            subjects,
            transferred: AtomicU64::new((bases.len() + meta.len() * 8) as u64),
            k: index.k as u32,
        })
    }

    pub(crate) fn h2d_bytes(&self) -> u64 {
        self.transferred.load(Ordering::Relaxed)
    }
}

pub(crate) fn select(
    scanner: &GpuScanner,
    data: &Tables,
    options: &Options,
    input: Input<'_>,
    mut accept: impl FnMut(Seed, i64),
) -> Result<()> {
    scanner.context.bind_to_thread()?;
    let stream = &data.stream;
    let subject_count = (data.subjects.len() / 2) as u64;
    let query_bytes = data.queries.len() as u64;
    let compact = u32::from(matches!(input, Input::Compact(_)));
    let flank = options.gapped.flank as u64;
    let mut flush = |tile: &mut Tile| -> Result<()> {
        if tile.n == 0 {
            return Ok(());
        }
        let n = tile.n as u32;
        let blocks = stream.clone_htod(&tile.blocks)?;
        let seeds = stream.clone_htod(&tile.words)?;
        data.transferred.fetch_add(
            ((tile.blocks.len() + tile.words.len()) * 8) as u64,
            Ordering::Relaxed,
        );
        let mut written = stream.alloc_zeros::<u32>(1)?;
        let mut output = stream.alloc_zeros::<u64>(tile.n * 2)?;
        let mut launch = stream.launch_builder(&data.kernel);
        launch.arg(&scanner.packed);
        launch.arg(&scanner.ambiguity);
        launch.arg(&scanner.total_bases);
        launch.arg(&data.subjects);
        launch.arg(&subject_count);
        launch.arg(&data.queries);
        launch.arg(&query_bytes);
        launch.arg(&blocks);
        launch.arg(&seeds);
        launch.arg(&n);
        launch.arg(&compact);
        launch.arg(&data.k);
        launch.arg(&options.scoring.reward);
        launch.arg(&options.scoring.penalty);
        launch.arg(&options.scoring.x_drop);
        launch.arg(&flank);
        launch.arg(&options.gapped_trigger);
        launch.arg(&mut output);
        launch.arg(&mut written);
        let cfg = LaunchConfig {
            grid_dim: ((tile.blocks.len() / 5) as u32, 1, 1),
            block_dim: (BLOCK as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Each five-word descriptor covers <= BLOCK rows on one
        // strand. The kernel bounds-checks coordinates and emits <= n pairs.
        // The scanner validated both packed buffers at construction.
        unsafe { launch.launch(cfg) }?;
        let count = stream.clone_dtoh(&written)?;
        stream.synchronize()?;
        let used = count[0] as usize;
        ensure!(used <= tile.n, "invalid CUDA anchor tile");
        if used > 0 {
            let hits = stream.clone_dtoh(&output.slice(..2 * used))?;
            stream.synchronize()?;
            for &[index, score] in hits.as_chunks::<2>().0 {
                ensure!(
                    index < tile.n as u64 && score <= i64::MAX as u64,
                    "invalid CUDA anchor result"
                );
                let seed = tile.seed(index as usize, compact != 0);
                accept(seed, score as i64);
            }
        }
        tile.clear();
        Ok(())
    };
    let mut tile = Tile::default();
    match input {
        Input::Compact(groups) => {
            for (o, group) in groups {
                let (offset, length) = data.offsets[*o];
                let mut rows = group.as_slice();
                while !rows.is_empty() {
                    let take = compact_prefix(rows, TILE - tile.n);
                    if take == 0 {
                        ensure!(tile.n > 0, CudaExtensionLimit);
                        flush(&mut tile)?;
                        continue;
                    }
                    tile.add(*o, offset, length, take);
                    tile.words.extend(rows[..take].iter().map(|r| r.0));
                    rows = &rows[take..];
                }
            }
        }
        Input::Wide(rows) => {
            for mut group in rows.chunk_by(|a, b| a.oriented == b.oriented) {
                let o = group[0].oriented;
                while !group.is_empty() {
                    let take = wide_prefix(group, TILE - tile.n);
                    if take == 0 {
                        ensure!(tile.n > 0, CudaExtensionLimit);
                        flush(&mut tile)?;
                        continue;
                    }
                    let (offset, length) = data.offsets[o];
                    tile.add(o, offset, length, take);
                    tile.words.reserve(take * 3);
                    for seed in &group[..take] {
                        tile.words.extend_from_slice(&[
                            seed.subject as u64,
                            seed.q0 as u64,
                            seed.s0,
                        ]);
                    }
                    group = &group[take..];
                }
            }
        }
    }
    flush(&mut tile)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA"]
    fn device_anchor_boundaries_and_suppression() {
        use crate::{db, fasta::FastaRecord, seed::Strand};
        let temp = tempfile::tempdir().unwrap();
        let fa = temp.path().join("source.fa");
        let db_dir = temp.path().join("test.db");
        std::fs::write(
            &fa,
            format!(
                ">pad\nNNN\n>long\n{}\n>split\nAAAAANAAAAA\n",
                "A".repeat(600)
            ),
        )
        .unwrap();
        db::build(&fa, &db_dir).unwrap();
        let database = db::load(&db_dir).unwrap();
        let scanner = GpuScanner::new(&database, 0, 4096).unwrap();
        let q = [600, 11].map(|len| FastaRecord {
            id: format!("q{len}"),
            description: String::new(),
            sequence: vec![b'A'; len],
        });
        let index = QueryIndex::new(&q, 3, Strand::Plus, false).unwrap();
        let data = Tables::new(&scanner, &index, true).unwrap();
        let mut options = Options {
            word_size: 3,
            gapped_trigger: 0,
            ..Options::default()
        };
        options.gapped.flank = 256;
        let mut wide = Vec::new();
        let mut compact = Vec::new();
        for (oriented, starts) in [
            (0, (0..598).collect::<Vec<_>>()),
            (1, vec![0, 1, 2, 6, 7, 8]),
        ] {
            let subject = oriented + 1;
            let mut group = Vec::new();
            for q0 in starts {
                wide.push(Seed {
                    oriented,
                    subject,
                    q0,
                    s0: q0 as u64,
                });
                group.push(CompactSeed(
                    ((subject as u64) << 48) | (65535 << 16) | q0 as u64,
                ));
            }
            compact.push((oriented, group));
        }
        for (drop, threshold, short) in [
            (3, 0, vec![(1, 0, 17)]),
            (2, 10, vec![(1, 0, 10), (1, 6, 10)]),
            (2, 11, vec![]),
        ] {
            options.scoring.x_drop = drop;
            options.gapped_trigger = threshold;
            let mut expected = vec![(0, 0, 1200), (0, 257, 1200), (0, 514, 1200)];
            expected.extend(short);
            for input in [Input::Compact(&compact), Input::Wide(&wide)] {
                let mut got = Vec::new();
                select(&scanner, &data, &options, input, |s, score| {
                    got.push((s.oriented, s.q0, score))
                })
                .unwrap();
                got.sort();
                assert_eq!(got, expected);
            }
        }
        // 611 query bases, three subject descriptors and four block descriptors per launch.
        assert_eq!(
            data.h2d_bytes(),
            611 + 3 * 16 + 3 * (604 * (8 + 24) + 8 * 40)
        );
        // Several orientations may fill a tile. One large orientation must
        // also split without running its final diagonal more than once.
        let first = (1u64 << 48) | (65535 << 16);
        let mut large = vec![CompactSeed(first); TILE - 1];
        large.extend([CompactSeed(first + (1 << 16)); 2]);
        let mut seen = Vec::new();
        select(
            &scanner,
            &data,
            &options,
            Input::Compact(&[(0, large)]),
            |s, score| seen.push((s.s0, score)),
        )
        .unwrap();
        seen.sort();
        assert_eq!(seen, [(0, 1200), (1, 1198)]);
        let invalid = [Seed {
            oriented: 0,
            subject: 1,
            q0: 0,
            s0: u64::MAX,
        }];
        let err = select(
            &scanner,
            &data,
            &options,
            Input::Wide(&invalid),
            |_, _| unreachable!(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("invalid CUDA anchor tile"));
    }

    #[test]
    fn split_before_the_entire_next_diagonal() {
        let compact = [4u64, 7, 7, 7, 8].map(|d| CompactSeed(d << 16));
        for (space, want) in [0, 1, 1, 1, 4, 5, 5].into_iter().enumerate() {
            assert_eq!(compact_prefix(&compact, space), want);
        }
        let rows = [4, 8, 9, 10, 0].map(|s0| Seed {
            oriented: 0,
            subject: 1,
            q0: 0,
            s0,
        });
        let mut rows = rows;
        for (i, seed) in rows.iter_mut().enumerate() {
            seed.q0 = i;
        }
        for (space, want) in [0, 1, 1, 1, 4, 5].into_iter().enumerate() {
            assert_eq!(wide_prefix(&rows, space), want);
        }
        rows[2].subject += 1;
        assert_eq!(wide_prefix(&rows, 2), 2);
    }

    #[test]
    fn blocks_keep_each_query_and_coordinate_separate() {
        let mut t = Tile::default();
        t.add(9, 50, 1000, BLOCK + 1);
        t.add(10, 1050, 120, 1);
        assert_eq!(
            t.blocks,
            [0, 0, 257, 50, 1000, 256, 0, 257, 50, 1000, 257, 257, 258, 1050, 120]
        );
        let word = (4u64 << 48) | ((u16::MAX as u64 + 19) << 16) | 11;
        t.words.resize(t.n, word);
        assert_eq!(
            t.seed(BLOCK, true),
            Seed {
                oriented: 9,
                subject: 4,
                q0: 11,
                s0: 30
            }
        );
        assert_eq!(t.seed(BLOCK + 1, true).oriented, 10);
        t.clear();
        t.add(20, 0, 4, 1);
        t.words.extend_from_slice(&[78654, 10, 1 << 35]);
        assert_eq!(
            t.seed(0, false),
            Seed {
                oriented: 20,
                subject: 78654,
                q0: 10,
                s0: 1 << 35
            }
        );
    }
}
