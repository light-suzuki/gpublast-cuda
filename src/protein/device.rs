//! Device allocations are bounded per batch. Queries and subjects stay on
//! the selected device for the duration of this invocation.
use super::sequence::{Catalog, Frame, MATRIX};
use anyhow::{ensure, Context, Result};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use gpublast_cuda::evalue::Estimate;
use std::{sync::Arc, time::Instant};

const MAX_PAIRS: usize = 131_072;
const MAX_CELLS_PER_PAIR: usize = 1 << 27;
const PANEL: usize = 256;
const TRIPLETS: usize = 20 * 20 * 20;
const FRAME_INFO: usize = TRIPLETS + 1;

const fn word_header(slots: usize) -> usize {
    FRAME_INFO + 2 * slots
}

fn triplets(seq: &[u8]) -> impl Iterator<Item = (usize, usize)> + '_ {
    seq.windows(3)
        .enumerate()
        .filter(|(_, w)| w.iter().all(|&x| x < 20))
        .map(|(i, w)| {
            let key = (w[0] as usize * 20 + w[1] as usize) * 20 + w[2] as usize;
            (key, i)
        })
}

/// Store each word's occurrences contiguously, in the previous newest-first order.
fn word_index(encoded: &[u8], frames: &[Frame]) -> Result<(Vec<i32>, u32)> {
    ensure!(
        (1..=32).contains(&frames.len()),
        "invalid protein mask size"
    );
    let residues = frames.iter().map(|f| f.len).sum::<usize>();
    ensure!(
        residues < 1 << 26,
        "frames too large for packed word positions"
    );
    let mut short = 0u32;
    let header = word_header(frames.len());
    let mut index = vec![0i32; header];
    let mut words = 0usize;
    for (slot, f) in frames.iter().enumerate() {
        if f.len < 14 {
            short |= 1 << slot;
            continue;
        }
        index[FRAME_INFO + 2 * slot] = i32::try_from(f.offset)?;
        index[FRAME_INFO + 2 * slot + 1] = f.len as i32;
        for (key, _) in triplets(&encoded[f.offset..f.offset + f.len]) {
            index[key] += 1;
            words += 1;
        }
    }
    let mut end = header as i32;
    for n in &mut index[..TRIPLETS] {
        end += *n;
        *n = end;
    }
    index[TRIPLETS] = end;
    index.resize(header + words, 0);
    for (slot, f) in frames.iter().enumerate().filter(|(_, f)| f.len >= 14) {
        for (key, pos) in triplets(&encoded[f.offset..f.offset + f.len]) {
            index[key] -= 1;
            let at = index[key] as usize;
            index[at] = ((pos << 5) | slot) as i32;
        }
    }
    Ok((index, short))
}

#[cfg(test)]
#[test]
fn packed_tripeptides_cover_end_keys_long_offsets_and_bit_31() {
    const WORD_HEADER: usize = word_header(32);
    let mut seq = vec![19; 14];
    seq.extend(vec![24; 32_769]);
    seq.extend([0; 4]);
    let frame = |offset, len| Frame {
        offset,
        len,
        frame: 0,
        record: 0,
    };
    let mut frames = [frame(0, 13); 32];
    frames[0] = frame(0, 14);
    frames[31] = frame(14, 32_773);
    let (table, short) = word_index(&seq, &frames).unwrap();
    assert_eq!(short, 0x7fff_fffe);
    assert_eq!(table.len(), WORD_HEADER + 14);
    assert_eq!(table[0] as usize, WORD_HEADER);
    assert!(table[1..TRIPLETS]
        .iter()
        .all(|&v| v as usize == WORD_HEADER + 2));
    assert_eq!(table[TRIPLETS] as usize, table.len());
    assert_eq!(
        table[WORD_HEADER..WORD_HEADER + 2],
        [32_770 << 5 | 31, 32_769 << 5 | 31]
    );
    assert_eq!(table[FRAME_INFO + 62..WORD_HEADER], [14, 32_773]);
    assert!(table[WORD_HEADER + 2..]
        .iter()
        .copied()
        .eq((0..12).rev().map(|i| i << 5)));
    assert!(word_index(&seq, &[]).is_err());
    assert!(word_index(&seq, &[frame(0, 14); 33]).is_err());
    assert!(word_index(&seq, &[frame(0, 1 << 26)]).is_err());
    let (tiny, short) = word_index(&seq, &[frame(0, 1)]).unwrap();
    assert_eq!(short, 1);
    assert_eq!(tiny.len(), 8003);
    assert!(tiny[..FRAME_INFO].iter().all(|&n| n == 8003));
}

#[derive(Debug)]
pub(crate) struct PairLimit {
    n: usize,
    m: usize,
}

impl std::fmt::Display for PairLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "one pair has {} x {} residues. For more than {MAX_CELLS_PER_PAIR} cells, use shorter regions", self.n, self.m)
    }
}

impl std::error::Error for PairLimit {}

#[derive(Clone, Copy)]
pub(super) struct Pair {
    pub q: Frame,
    pub s: Frame,
}

pub(super) struct Trace {
    pub score: i32,
    pub q0: usize,
    pub q1: usize,
    pub s0: usize,
    pub s1: usize,
    pub ops: Vec<u8>,
}

pub(super) struct Device {
    stream: Arc<CudaStream>,
    scores: CudaFunction,
    filter: CudaFunction,
    ranges: Option<CudaSlice<i32>>,
    trace: CudaFunction,
    stats: CudaFunction,
    matrix: CudaSlice<i8>,
    queries: CudaSlice<u8>,
    subjects: CudaSlice<u8>,
    fixed: usize,
    buffer: usize,
    pub peak: usize,
    pub cells: u64,
    pub pairs: u64,
    pub scored_batches: usize,
    pub tracebacks: usize,
    pub gpu_estimates: usize,
    pub rust_estimates: usize,
    pub score_seconds: f64,
    pub prefilter_seconds: f64,
    pub trace_seconds: f64,
    pub estimate_seconds: f64,
}

impl Device {
    pub fn new(
        ctx: Arc<CudaContext>,
        queries: &Catalog,
        subjects: &Catalog,
        limit: Option<u32>,
        fast: bool,
    ) -> Result<Self> {
        ctx.bind_to_thread()?;
        ctx.set_blocking_synchronize()?;
        let module = ctx.load_module(gpublast_cuda::cuda::protein_ptx()?)?;
        let stream = ctx.default_stream();
        ensure!(
            !fast || subjects.frames.len() <= (1 << 26),
            "split the database for --fast"
        );
        let fixed = queries.encoded.len()
            + subjects.encoded.len()
            + MATRIX.len()
            + if fast { subjects.frames.len() * 8 } else { 0 };
        let free = ctx.mem_get_info()?.0;
        let available = free
            .saturating_sub(free.min(128 << 20) / 2)
            .min(limit.map_or(usize::MAX, |m| (m as usize).saturating_mul(1 << 20)));
        ensure!(
            available > fixed,
            "protein inputs need {fixed} GPU bytes before scratch, {available} available"
        );
        let buffer = (available - fixed).min(256 << 20);
        let mut d = Self {
            scores: module.load_function("protein_scores")?,
            filter: module.load_function("protein_candidates")?,
            ranges: if fast {
                let offsets: Vec<_> = subjects
                    .frames
                    .iter()
                    .flat_map(|f| [f.offset as i32, f.len as i32])
                    .collect();
                Some(stream.clone_htod(&offsets)?)
            } else {
                None
            },
            trace: module.load_function("protein_trace")?,
            stats: module.load_function("protein_estimates")?,
            matrix: stream.clone_htod(&MATRIX)?,
            queries: stream.clone_htod(&queries.encoded)?,
            subjects: stream.clone_htod(&subjects.encoded)?,
            stream,
            fixed,
            buffer,
            peak: fixed,
            cells: 0,
            pairs: 0,
            scored_batches: 0,
            tracebacks: 0,
            gpu_estimates: 0,
            rust_estimates: 0,
            score_seconds: 0.,
            prefilter_seconds: 0.,
            trace_seconds: 0.,
            estimate_seconds: 0.,
        };
        d.stream.synchronize()?;
        d.account(0)?;
        Ok(d)
    }

    fn account(&mut self, needed: usize) -> Result<()> {
        ensure!(needed<=self.buffer, "CUDA batch needs {needed} scratch bytes, {} available; use a smaller input or raise --vram-mib",self.buffer);
        self.peak = self.peak.max(self.fixed + needed);
        Ok(())
    }

    pub fn candidates(
        &mut self,
        q: &Catalog,
        frames: &[Frame],
        cutoff: i32,
    ) -> Result<(usize, Vec<u32>)> {
        let start = Instant::now();
        let count = self
            .ranges
            .as_ref()
            .context("missing subject offsets")?
            .len()
            / 2;
        let mut slots = 0;
        let mut lengths = 0usize;
        for f in frames.iter().take(32) {
            let total = lengths + f.len;
            let needed = 4 * (count + word_header(slots + 1) + total);
            if slots != 0 && (needed > self.buffer || total > 32768) {
                break;
            }
            self.account(needed)?;
            lengths = total;
            slots += 1;
        }
        ensure!(slots > 0, "empty prefilter batch");
        let (links, short) = word_index(&q.encoded, &frames[..slots])?;
        let keys = self.stream.clone_htod(&links)?;
        let mut mask = self.stream.alloc_zeros::<u32>(count)?;
        let (n, active) = (count as i32, u32::MAX >> (32 - slots));
        let mut launch = self.stream.launch_builder(&self.filter);
        launch
            .arg(&self.queries)
            .arg(&self.subjects)
            .arg(self.ranges.as_ref().unwrap())
            .arg(&self.matrix)
            .arg(&n)
            .arg(&active)
            .arg(&short)
            .arg(&keys)
            .arg(&cutoff)
            .arg(&mut mask);
        // SAFETY: one warp per subject, two checked offsets and one u32
        // per frame. Each offset pair bounds a list in the <=256 MiB index.
        // The low 5 bits select a frame. The high bits locate a complete word.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: ((count as u32).div_ceil(4), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        let selected = self.stream.clone_dtoh(&mask)?;
        self.stream.synchronize()?;
        self.prefilter_seconds += start.elapsed().as_secs_f64();
        Ok((slots, selected))
    }

    fn process(
        &mut self,
        pairs: &[Pair],
        trace: bool,
        mut emit: impl FnMut(usize, i32, Option<Trace>) -> Result<()>,
    ) -> Result<()> {
        let mut start = 0usize;
        while start < pairs.len() {
            let mut tasks = Vec::<i32>::with_capacity((pairs.len() - start).min(MAX_PAIRS) * 7);
            let (mut edge, mut directions, mut ops, mut cells) = (0usize, 0usize, 0usize, 0usize);
            let mut bytes = 0;
            for (i, p) in pairs[start..].iter().take(MAX_PAIRS).enumerate() {
                let (n, m) = (p.q.len, p.s.len);
                let total = n
                    .checked_mul(m)
                    .filter(|&cells| cells <= MAX_CELLS_PER_PAIR)
                    .ok_or(PairLimit { n, m })?;
                let next_edge = edge + if n > PANEL { m } else { 0 };
                let next_dirs = directions + if trace { total } else { 0 };
                let next_ops = ops + if trace { n + m } else { 0 };
                let next_bytes = (i + 1) * (7 + if trace { 6 } else { 1 }) * 4
                    + next_edge.max(1) * 8
                    + next_dirs
                    + next_ops;
                if i > 0 && (next_bytes > self.buffer || cells + total > 8_000_000_000u64 as usize)
                {
                    break;
                }
                self.account(next_bytes)?;
                bytes = next_bytes;
                tasks.extend_from_slice(&[
                    p.q.offset as i32,
                    p.s.offset as i32,
                    n as i32,
                    m as i32,
                    edge as i32,
                    directions as i32,
                    ops as i32,
                ]);
                (edge, directions, ops) = (next_edge, next_dirs, next_ops);
                cells += total;
            }
            let count = tasks.len() / 7;
            ensure!(count > 0 && bytes > 0, "empty CUDA work batch");
            let input = self.stream.clone_htod(&tasks)?;
            let mut borders = self.stream.alloc_zeros::<i64>(edge.max(1))?;
            let mut out = self
                .stream
                .alloc_zeros::<i32>(count * if trace { 6 } else { 1 })?;
            let mut paths = if trace {
                Some(self.stream.alloc_zeros::<u8>(directions)?)
            } else {
                None
            };
            let mut operations = if trace {
                Some(self.stream.alloc_zeros::<u8>(ops)?)
            } else {
                None
            };
            let len = count as i32;
            let mut launch =
                self.stream
                    .launch_builder(if trace { &self.trace } else { &self.scores });
            launch
                .arg(&self.queries)
                .arg(&self.subjects)
                .arg(&input)
                .arg(&self.matrix)
                .arg(&len)
                .arg(&mut borders)
                .arg(&mut out);
            if let (Some(paths), Some(ops)) = (&mut paths, &mut operations) {
                launch.arg(paths).arg(ops);
            }
            let config = LaunchConfig {
                grid_dim: ((count as u32).div_ceil(4), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: one warp per task. Frame offsets and lengths describe
            // contiguous slices of the two uploads. All nonempty frames fit
            // i32. Disjoint prefixes allocate m aligned int2s when n>256,
            // n*m traceback bytes, and n+m operations for each traced pair.
            // MAX_PAIRS and the 256 MiB batch cap also bound kernel indices.
            unsafe {
                launch.launch(config)?;
            }
            let result = self.stream.clone_dtoh(&out)?;
            let ops = operations
                .as_ref()
                .map(|a| self.stream.clone_dtoh(a))
                .transpose()?
                .unwrap_or_default();
            self.stream.synchronize()?;
            if trace {
                self.tracebacks += count;
                for (i, r) in result.as_chunks::<6>().0.iter().enumerate() {
                    let p = pairs[start + i];
                    ensure!(
                        r[0] >= 0
                            && r[1] >= 0
                            && r[1] <= r[2]
                            && r[2] as usize <= p.q.len
                            && r[3] >= 0
                            && r[3] <= r[4]
                            && r[4] as usize <= p.s.len
                            && r[5] >= 0
                            && r[5] as usize <= p.q.len + p.s.len,
                        "invalid CUDA traceback"
                    );
                    let off = tasks[i * 7 + 6] as usize;
                    let mut path = ops[off..off + r[5] as usize].to_vec();
                    path.reverse();
                    emit(
                        start + i,
                        r[0],
                        Some(Trace {
                            score: r[0],
                            q0: r[1] as usize,
                            q1: r[2] as usize,
                            s0: r[3] as usize,
                            s1: r[4] as usize,
                            ops: path,
                        }),
                    )?;
                }
            } else {
                self.scored_batches += 1;
                self.cells = self
                    .cells
                    .checked_add(cells as u64)
                    .context("protein cell counter overflow")?;
                self.pairs += count as u64;
                for (i, &score) in result.iter().enumerate() {
                    emit(start + i, score, None)?;
                }
            }
            start += count;
        }
        Ok(())
    }

    pub fn scores(&mut self, pairs: &[Pair]) -> Result<Vec<i32>> {
        let start = Instant::now();
        let mut scores = Vec::with_capacity(pairs.len());
        self.process(pairs, false, |_, score, _| {
            scores.push(score);
            Ok(())
        })?;
        self.score_seconds += start.elapsed().as_secs_f64();
        Ok(scores)
    }

    pub fn trace(&mut self, pairs: &[Pair]) -> Result<Vec<Trace>> {
        let start = Instant::now();
        let mut traces = Vec::with_capacity(pairs.len());
        self.process(pairs, true, |_, _, t| {
            traces.push(t.context("missing CUDA traceback")?);
            Ok(())
        })?;
        self.trace_seconds += start.elapsed().as_secs_f64();
        Ok(traces)
    }

    pub fn estimates(&mut self, rows: &[[i32; 3]], db: u64, force: bool) -> Result<Vec<Estimate>> {
        let t = Instant::now();
        let mut estimates = Vec::with_capacity(rows.len());
        if !force && rows.len() < 2048 {
            self.rust_estimates += rows.len();
            estimates.extend(rows.iter().map(|r| {
                gpublast_cuda::evalue::blosum62(r[0] as i64, r[1] as usize, r[2] as usize, db)
            }));
        } else {
            self.gpu_estimates += rows.len();
            let db = db as f64;
            for group in rows.chunks((self.buffer / 36).clamp(1, MAX_PAIRS)) {
                self.account(group.len() * 36)?;
                let input = self.stream.clone_htod(group.as_flattened())?;
                let count = group.len() as i32;
                let mut out = self.stream.alloc_zeros::<f64>(3 * group.len())?;
                let mut launch = self.stream.launch_builder(&self.stats);
                launch.arg(&input).arg(&count).arg(&db).arg(&mut out);
                // SAFETY: exactly three inputs and three f64 outputs per thread.
                unsafe {
                    launch.launch(LaunchConfig::for_num_elems(count as u32))?;
                }
                let values = self.stream.clone_dtoh(&out)?;
                self.stream.synchronize()?;
                for &[bitscore, evalue, log10_evalue] in values.as_chunks::<3>().0 {
                    ensure!(
                        bitscore.is_finite() && evalue.is_finite() && log10_evalue.is_finite(),
                        "CUDA statistics out of range"
                    );
                    estimates.push(Estimate {
                        bitscore,
                        evalue,
                        log10_evalue,
                    });
                }
            }
        }
        self.estimate_seconds += t.elapsed().as_secs_f64();
        Ok(estimates)
    }
}
