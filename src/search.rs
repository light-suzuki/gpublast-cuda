use crate::{
    align::{self, Alignment, GappedOptions, Scoring, Side, SideResults},
    db::Database,
    fasta::FastaRecord,
    seed::{self, QueryIndex, Seed, Strand},
};
use anyhow::{bail, Result};
use rayon::prelude::*;
use serde::Serialize;
use std::{cmp::Ordering, ops::Range, time::Instant};

/// Default gapped X-drop in raw score units.
pub const DEFAULT_GAPPED_X_DROP: i64 = 200;

/// Keep the previous minimum flank for custom DP limits. The default budget
/// admits 16 KiB on both sides at band 32, including row zero.
pub fn default_gapped_flank(band: usize, max_cells: usize) -> usize {
    let width = band.saturating_mul(2).saturating_add(1);
    (max_cells / width).saturating_sub(1).clamp(2048, 16_384)
}

/// Minimum ungapped score for blastn to start a gapped extension. Zero extends every HSP.
pub const DEFAULT_GAPPED_TRIGGER: i64 = 30;

#[derive(Debug, Clone)]
pub struct Options {
    pub strand: Strand,
    pub word_size: usize,
    pub mask_lowercase: bool,
    pub dust: bool,
    pub mask_subject_lowercase: bool,
    pub max_seeds: usize,
    /// Hard limit per extension batch. A strand cannot be split without
    /// changing containment semantics.
    pub seed_batch: usize,
    pub vram_bytes: Option<u64>,
    pub max_hits: usize,
    pub min_score: i64,
    pub min_identity: f64,
    pub min_coverage: f64,
    pub scoring: Scoring,
    pub gapped: GappedOptions,
    /// Gapped mode with containment: minimum ungapped raw score of an HSP for
    /// it to start a gapped extension (0 = every HSP).
    pub gapped_trigger: i64,
    /// Do not seed from words occurring at more than this many reference
    /// positions (repeat masking by word frequency). None = every word seeds.
    pub max_word_occurrences: Option<u64>,
    pub device: usize,
    pub scan_tile: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            strand: Strand::Both,
            word_size: 11,
            mask_lowercase: false,
            dust: false,
            mask_subject_lowercase: false,
            max_seeds: 1_000_000,
            seed_batch: SEED_BATCH,
            vram_bytes: None,
            max_hits: 10_000,
            min_score: 20,
            min_identity: 0.0,
            min_coverage: 0.0,
            scoring: Scoring::default(),
            gapped: GappedOptions {
                band: 32,
                flank: default_gapped_flank(32, 2_000_000),
                max_cells: 2_000_000,
                x_drop: Some(DEFAULT_GAPPED_X_DROP),
            },
            gapped_trigger: DEFAULT_GAPPED_TRIGGER,
            max_word_occurrences: None,
            device: 0,
            scan_tile: 4_194_304,
        }
    }
}

impl Options {
    pub fn validate(&self) -> Result<()> {
        self.scoring.validate()?;
        if !(1..=32).contains(&self.word_size) {
            bail!("word size must be in 1..=32");
        }
        if self.max_seeds == 0
            || self.seed_batch == 0
            || self.max_hits == 0
            || self.max_word_occurrences == Some(0)
        {
            bail!("hit and seed limits must be positive");
        }
        if self.min_score < 0 {
            bail!("minimum score cannot be negative");
        }
        for value in [self.min_identity, self.min_coverage] {
            if !value.is_finite() || !(0.0..=100.0).contains(&value) {
                bail!("identity and coverage must be finite percentages in 0..=100");
            }
        }
        if !(1..=16_777_216).contains(&self.scan_tile) {
            bail!("scan tile must be in 1..=16777216 positions");
        }
        if self.gapped.flank == 0 || self.gapped.max_cells == 0 {
            bail!("gapped flank and DP budget must be positive");
        }
        if self
            .gapped
            .x_drop
            .is_some_and(|x| !(0..=1_000_000_000).contains(&x))
        {
            bail!("gapped x-drop must be in 0..=1000000000");
        }
        if self.gapped_trigger < 0 {
            bail!("gapped trigger cannot be negative");
        }
        if self.gapped.band > 255 {
            bail!("--band-width exceeds the CUDA limit of 255");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Hit {
    pub query_id: String,
    pub subject_id: String,
    pub pident: f64,
    pub length: usize,
    pub mismatch: usize,
    pub gapopen: usize,
    pub qstart: usize,
    pub qend: usize,
    pub sstart: u64,
    pub send: u64,
    pub strand: char,
    pub score: i64,
    pub qcov: f64,
    pub cigar: String,
}

#[derive(Debug, Serialize)]
pub struct Stats {
    pub query_count: usize,
    pub gapped_flank: usize,
    pub query_lowercase_bases: Option<usize>,
    pub query_dust_bases: Option<usize>,
    pub subject_masked_bases: Option<u64>,
    pub unique_words: usize,
    /// With `--max-word-occurrences`: distinct words, and query-word
    /// occurrences, that were not used as seeds because they are too frequent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub masked_words: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub masked_word_occurrences: Option<usize>,
    pub seed_count: usize,
    pub largest_seed_batch: usize,
    pub estimated_seed_buffer_bytes: usize,
    pub candidate_record_bytes: usize,
    pub memory: crate::memory::MemoryPlan,
    pub extensions: usize,
    pub total_hits: usize,
    pub emitted_hits: usize,
    pub truncated: bool,
    pub threads: usize,
    pub index_seconds: f64,
    /// Includes `device_init_seconds` for the CUDA backend.
    pub seed_seconds: f64,
    /// CUDA only: context creation, NVRTC compilation and DB upload.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_init_seconds: Option<f64>,
    pub extension_seconds: f64,
    /// Includes speculative sides later suppressed by a better alignment.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dp_runs: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dp_waves: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dp_cpu_fallback: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dp_init_seconds: Option<f64>,
    /// Seconds in the wave DP calls (device DP, download and unpacking;
    /// part of `extension_seconds`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dp_seconds: Option<f64>,
    /// Seconds the search thread waited for DP results (the rest of
    /// `dp_seconds` overlapped CPU work).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dp_wait_seconds: Option<f64>,
    /// Global sort, deduplication, truncation and string materialization.
    pub finalize_seconds: f64,
}

#[derive(Debug, Serialize)]
pub struct SearchResult {
    pub hits: Vec<Hit>,
    pub stats: Stats,
}

/// A filtered alignment awaiting global ordering, kept compact because
/// repetitive genomes can produce tens of millions of them. Identifiers are
/// indices plus lexical ranks; strings and percentages are materialized only
/// for emitted hits (`run` guarantees every index/coordinate fits in u32).
struct Candidate {
    query: u32,
    query_rank: u32,
    subject: u32,
    subject_rank: u32,
    score: i64,
    sstart: u64,
    send: u64,
    qstart: u32,
    qend: u32,
    length: u32,
    matches: u32,
    mismatch: u32,
    gapopen: u32,
    strand: u8,
    cigar: Box<str>,
}

impl Candidate {
    /// Same total order as 0.2: query ID, descending score, subject ID,
    /// coordinates/strand ('+' < '-'), CIGAR. Every other field is derived
    /// from these, so `Equal` means an identical output row.
    fn order(&self, other: &Self) -> Ordering {
        self.query_rank
            .cmp(&other.query_rank)
            .then_with(|| other.score.cmp(&self.score))
            .then_with(|| self.subject_rank.cmp(&other.subject_rank))
            .then_with(|| {
                (self.qstart, self.qend, self.sstart, self.send, self.strand).cmp(&(
                    other.qstart,
                    other.qend,
                    other.sstart,
                    other.send,
                    other.strand,
                ))
            })
            .then_with(|| self.cigar.cmp(&other.cigar))
    }
}

fn percent(part: usize, whole: usize) -> f64 {
    100.0 * part as f64 / whole as f64
}

/// Lexical rank of each identifier; equal identifiers share a rank.
fn ranks<'a>(ids: impl Iterator<Item = &'a str>) -> Vec<u32> {
    let ids: Vec<&str> = ids.collect();
    let mut sorted = ids.clone();
    sorted.sort_unstable();
    sorted.dedup();
    ids.iter()
        .map(|id| sorted.binary_search(id).expect("identifier present") as u32)
        .collect()
}

fn cigar(ops: &[u8]) -> String {
    let mut result = String::new();
    let mut at = 0;
    while at < ops.len() {
        let op = ops[at];
        let mut end = at + 1;
        while end < ops.len() && ops[end] == op {
            end += 1;
        }
        result.push_str(&(end - at).to_string());
        result.push(op as char);
        at = end;
    }
    result
}

struct Context<'a> {
    db: &'a Database,
    queries: &'a [FastaRecord],
    index: &'a QueryIndex,
    options: &'a Options,
    query_ranks: Vec<u32>,
    subject_ranks: Vec<u32>,
}

impl Context<'_> {
    /// Converts an oriented alignment into original-query coordinates and
    /// applies the score/identity/coverage filters before building strings.
    fn candidate(&self, mut a: Alignment, seed: &Seed) -> Option<Candidate> {
        let oriented = &self.index.oriented[seed.oriented];
        let query_len = self.queries[oriented.query].sequence.len();
        if a.score < self.options.min_score
            || percent(a.q1 - a.q0, query_len) < self.options.min_coverage
        {
            return None;
        }
        let matches = a.ops.iter().filter(|&&b| b == b'=').count();
        if percent(matches, a.ops.len()) < self.options.min_identity {
            return None;
        }
        let (mismatch, gapopen) = if is_gapless(&a) {
            (a.ops.len() - matches, 0)
        } else {
            let mismatch = a.ops.iter().filter(|&&b| b == b'X').count();
            let gapopen = a
                .ops
                .iter()
                .enumerate()
                .filter(|&(i, &op)| (op == b'I' || op == b'D') && (i == 0 || a.ops[i - 1] != op))
                .count();
            (mismatch, gapopen)
        };
        let (qstart, qend, sstart, send) = if oriented.reverse {
            a.ops.reverse();
            (query_len - a.q1 + 1, query_len - a.q0, a.s1, a.s0 + 1)
        } else {
            (a.q0 + 1, a.q1, a.s0 + 1, a.s1)
        };
        Some(Candidate {
            query: oriented.query as u32,
            query_rank: self.query_ranks[oriented.query],
            subject: seed.subject as u32,
            subject_rank: self.subject_ranks[seed.subject],
            score: a.score,
            sstart,
            send,
            qstart: qstart as u32,
            qend: qend as u32,
            length: a.ops.len() as u32,
            matches: matches as u32,
            mismatch: mismatch as u32,
            gapopen: gapopen as u32,
            strand: if oriented.reverse { b'-' } else { b'+' },
            cigar: cigar(&a.ops).into_boxed_str(),
        })
    }

    fn materialize(&self, c: Candidate) -> Hit {
        let query = &self.queries[c.query as usize];
        Hit {
            query_id: query.id.clone(),
            subject_id: self.db.manifest.sequences[c.subject as usize].id.clone(),
            pident: percent(c.matches as usize, c.length as usize),
            length: c.length as usize,
            mismatch: c.mismatch as usize,
            gapopen: c.gapopen as usize,
            qstart: c.qstart as usize,
            qend: c.qend as usize,
            sstart: c.sstart,
            send: c.send,
            strand: c.strand as char,
            score: c.score,
            qcov: percent((c.qend - c.qstart + 1) as usize, query.sequence.len()),
            cigar: c.cigar.into(),
        }
    }
}

fn diagonal(seed: &Seed) -> (usize, usize, i128) {
    (
        seed.oriented,
        seed.subject,
        i128::from(seed.s0) - seed.q0 as i128,
    )
}

type Partial = (Vec<Candidate>, usize);

/// Ungapped HSP from the gapped-mode pre-pass: its seed and raw score.
#[derive(Clone, Copy)]
struct Anchor {
    seed: Seed,
    score: i64,
}

/// Area of a gapped alignment in oriented-query/subject coordinates and the
/// range of diagonals (s - q) its path visits.
struct Region {
    q0: usize,
    q1: usize,
    s0: u64,
    s1: u64,
    dmin: i128,
    dmax: i128,
}

// Only I and D consume a position from just one of the two sequences.
fn is_gapless(a: &Alignment) -> bool {
    a.q1 - a.q0 == a.ops.len() && a.s1 - a.s0 == a.ops.len() as u64
}

impl Region {
    fn of(a: &Alignment) -> Self {
        let mut d = i128::from(a.s0) - a.q0 as i128;
        let (mut dmin, mut dmax) = (d, d);
        if !is_gapless(a) {
            for &op in &a.ops {
                match op {
                    b'I' => {
                        d -= 1;
                        dmin = dmin.min(d);
                    }
                    b'D' => {
                        d += 1;
                        dmax = dmax.max(d);
                    }
                    _ => {}
                }
            }
        }
        Self {
            q0: a.q0,
            q1: a.q1,
            s0: a.s0,
            s1: a.s1,
            dmin,
            dmax,
        }
    }

    /// The whole seed word lies inside the alignment box, within `slack`
    /// diagonals of the path. A seed-anchored DP forced through such a seed can
    /// only re-derive this alignment with a detour (same ends, lower score);
    /// tandem copies offset by more than the band remain separate anchors.
    fn contains(&self, seed: &Seed, k: usize, slack: i128) -> bool {
        let d = i128::from(seed.s0) - seed.q0 as i128;
        self.q0 <= seed.q0
            && seed.q0 + k <= self.q1
            && self.s0 <= seed.s0
            && seed.s0 + k as u64 <= self.s1
            && (self.dmin - slack..=self.dmax + slack).contains(&d)
    }
}

/// Regions of one (oriented query, subject) pair, ordered by subject start
/// (a tree, so that a pair with tens of thousands of alignments in a repeat
/// does not pay a linear insertion each time).
#[derive(Default)]
struct Regions {
    sorted: std::collections::BTreeMap<(u64, u64), Region>,
    max_span: u64,
}

impl Regions {
    fn covers(&self, seed: &Seed, k: usize, slack: i128) -> bool {
        self.sorted
            .range(..=(seed.s0, u64::MAX))
            .rev()
            .take_while(|(_, r)| r.s0 + self.max_span >= seed.s0)
            .any(|(_, r)| r.contains(seed, k, slack))
    }

    fn insert(&mut self, region: Region) {
        self.max_span = self.max_span.max(region.s1 - region.s0);
        let key = (region.s0, self.sorted.len() as u64);
        self.sorted.insert(key, region);
    }
}

fn pair_key(seed: &Seed) -> (usize, usize) {
    (seed.oriented, seed.subject)
}

/// Consecutive runs of `items` with equal `key`.
fn runs<T, K: PartialEq>(items: &[T], key: impl Fn(&T) -> K) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let mut start = 0;
    for i in 1..=items.len() {
        if i == items.len() || key(&items[i]) != key(&items[start]) {
            ranges.push(start..i);
            start = i;
        }
    }
    ranges
}

/// The search thread can queue the next batch while the GPU processes the current one.
struct Waves {
    dp: DeviceSideDp,
    stats: WaveStats,
}

#[derive(Default)]
struct WaveStats {
    runs: usize,
    waves: usize,
    seconds: f64,
    wait_seconds: f64,
}

/// `SideDp` on a device thread that owns the `GpuDp`.
struct DeviceSideDp {
    tasks: std::sync::mpsc::Sender<Vec<(usize, Side)>>,
    results: std::sync::mpsc::Receiver<(Result<SideResults>, f64)>,
}

impl DeviceSideDp {
    fn submit(&mut self, tasks: Vec<(usize, Side)>) -> Result<()> {
        self.tasks
            .send(tasks)
            .map_err(|_| anyhow::anyhow!("CUDA DP thread stopped"))
    }

    fn receive(&mut self) -> Result<(SideResults, f64)> {
        let (result, seconds) = self
            .results
            .recv()
            .map_err(|_| anyhow::anyhow!("CUDA DP thread stopped"))?;
        Ok((result?, seconds))
    }
}

/// Seeds selected per wave, at most.
const WAVE_ITEMS: usize = 1 << 15;
/// Speculation depth per group, at most.
const MAX_DEPTH: usize = 1 << 12;
/// Seeds per wave, at least, while enough remain.
const MIN_WAVE: usize = 2048;

struct WaveGroup<S> {
    seeds: Range<usize>,
    next: usize,
    depth: usize,
    state: S,
    /// Selected seeds and their left and right extensions.
    spec: Vec<usize>,
    plans: Vec<Result<[Side; 2]>>,
    /// Index of the group's first result in the wave's DP batch.
    first_result: usize,
    hits: Vec<Candidate>,
    extensions: usize,
}

/// Each group of `seeds` (a range, in processing order) is a sequential
/// suppression unit: a seed is extended iff `covered` is false for the state
/// built by `accept` (from `prepare` of each alignment) for every seed
/// extended before it. Groups are independent, so the next few uncovered
/// seeds of many groups form one batch for `waves.dp`. A speculative seed
/// that an alignment earlier in the same batch turns out to cover is
/// discarded at acceptance, exactly where the sequential loop would have
/// skipped it. Seeds skipped at selection are covered for good: states only
/// grow. Hits and the extension count are therefore those of the sequential
/// loop, for any batching. A group's depth doubles after a wave with at most
/// a quarter discarded and halves after one with more than half.
///
/// The groups are dealt into two pools whose waves alternate: while the DP
/// of one pool's wave runs, the CPU accepts the other pool's previous wave
/// and selects its next one. Each step is one parallel pass over the wave's
/// groups: a parallel call has a fixed cost of milliseconds here, which
/// several passes per wave would multiply.
#[allow(clippy::too_many_arguments)]
fn extend_in_waves<S: Send, P: Send>(
    ctx: &Context,
    seeds: &[Seed],
    groups: Vec<Range<usize>>,
    init: impl Fn() -> S,
    covered: impl Fn(&S, &Seed) -> bool + Sync,
    prepare: impl Fn(&Alignment, &Seed) -> P + Sync,
    accept: impl Fn(&mut S, P) + Sync,
    waves: &mut Waves,
) -> Result<Partial> {
    let mut pools: [Vec<WaveGroup<S>>; 2] = [Vec::new(), Vec::new()];
    for (n, seeds) in groups.into_iter().enumerate() {
        pools[n % 2].push(WaveGroup {
            next: seeds.start,
            seeds,
            depth: 1,
            state: init(),
            spec: Vec::new(),
            plans: Vec::new(),
            first_result: 0,
            hits: Vec::new(),
            extensions: 0,
        });
    }
    let mut done: Partial = (Vec::new(), 0);
    // A pool's wave whose DP has been submitted, and its number of sides.
    let mut staged: [Option<(Vec<WaveGroup<S>>, usize)>; 2] = [None, None];
    let mut failure = None;
    'outer: loop {
        for p in 0..2 {
            if let Some((wave, sides)) = staged[p].take() {
                let wait = Instant::now();
                let received = waves.dp.receive();
                waves.stats.wait_seconds += wait.elapsed().as_secs_f64();
                let finished = received.and_then(|(device, seconds)| {
                    waves.stats.seconds += seconds;
                    if device.len() != sides {
                        bail!("DP returned {} results for {} sides", device.len(), sides);
                    }
                    finish_wave(ctx, seeds, wave, &device, &covered, &prepare, &accept)
                });
                match finished {
                    Ok(wave) => {
                        for g in wave {
                            if g.next >= g.seeds.end {
                                done.0.extend(g.hits);
                                done.1 += g.extensions;
                            } else {
                                pools[p].push(g);
                            }
                        }
                    }
                    Err(e) => {
                        failure = Some(e);
                        break 'outer;
                    }
                }
            }
            if !pools[p].is_empty() {
                let (wave, tasks) = stage_wave(ctx, seeds, &mut pools[p], &covered, waves);
                let sides = tasks.len();
                if let Err(e) = waves.dp.submit(tasks) {
                    failure = Some(e);
                    break 'outer;
                }
                staged[p] = Some((wave, sides));
            }
        }
        if staged.iter().all(Option::is_none) {
            break;
        }
    }
    if let Some(e) = failure {
        // Drain what is still outstanding so a device thread is idle again.
        for _ in staged.iter().flatten() {
            let _ = waves.dp.receive();
        }
        return Err(e);
    }
    Ok(done)
}

/// Selects the next wave of `pool` (its last groups within the budget),
/// plans its sides, and returns it with the sides for `waves.dp`.
fn stage_wave<S: Send>(
    ctx: &Context,
    seeds: &[Seed],
    pool: &mut Vec<WaveGroup<S>>,
    covered: &(impl Fn(&S, &Seed) -> bool + Sync),
    waves: &mut Waves,
) -> (Vec<WaveGroup<S>>, Vec<(usize, Side)>) {
    let k = ctx.index.k;
    // Taken from the end, so moving them costs only their count.
    let mut budget = 0usize;
    let mut window = 0;
    while window < pool.len() && (window == 0 || budget < WAVE_ITEMS) {
        budget += pool[pool.len() - 1 - window].depth;
        window += 1;
    }
    let mut wave = pool.split_off(pool.len() - window);
    // A wave has a fixed cost (a launch, a few parallel passes), so a
    // small wave speculates deeper: discarded DP is cheaper than waves.
    let floor = if budget < MIN_WAVE {
        (MIN_WAVE / window).min(MAX_DEPTH)
    } else {
        1
    };
    wave.par_iter_mut().for_each(|g| {
        g.spec.clear();
        g.plans.clear();
        let depth = g.depth.max(floor);
        while g.next < g.seeds.end && g.spec.len() < depth {
            let seed = seeds[g.next];
            if !covered(&g.state, &seed) {
                let q_len = ctx.index.oriented[seed.oriented].bases.len();
                let plan = align::gapped_sides(ctx.db, q_len, seed, k, ctx.options.gapped)
                    .and_then(|sides| check_sides(sides, ctx.options.scoring));
                g.plans.push(plan);
                g.spec.push(g.next);
            }
            g.next += 1;
        }
    });
    let mut tasks = Vec::new();
    for g in &mut wave {
        g.first_result = tasks.len();
        for (plan, &i) in g.plans.iter().zip(&g.spec) {
            if let Ok(sides) = plan {
                tasks.extend(
                    sides
                        .iter()
                        .filter(|s| !s.is_empty())
                        .map(|s| (seeds[i].oriented, *s)),
                );
            }
        }
        waves.stats.runs += g.spec.len();
    }
    waves.stats.waves += 1;
    (wave, tasks)
}

// Never run an unsupported extension on the CPU. A speculative error only
// matters if the corresponding seed is still needed when results arrive.
fn check_sides(sides: [Side; 2], scoring: Scoring) -> Result<[Side; 2]> {
    for s in sides {
        if !s.is_empty()
            && (s.width() > crate::cuda::DP_MAX_WIDTH
                || !s.fits_i32(scoring)
                || s.n > u32::MAX as usize
                || s.m > u32::MAX as usize)
        {
            bail!("gapped extension exceeds the CUDA band or score range");
        }
    }
    Ok(sides)
}

/// Accepts a wave's seeds in each group's order: a seed still uncovered is
/// joined from its DP results into an alignment and accepted.
fn finish_wave<S: Send, P: Send>(
    ctx: &Context,
    seeds: &[Seed],
    mut wave: Vec<WaveGroup<S>>,
    device: &SideResults,
    covered: &(impl Fn(&S, &Seed) -> bool + Sync),
    prepare: &(impl Fn(&Alignment, &Seed) -> P + Sync),
    accept: &(impl Fn(&mut S, P) + Sync),
) -> Result<Vec<WaveGroup<S>>> {
    let k = ctx.index.k;
    wave.par_iter_mut().try_for_each(|g| -> Result<()> {
        let mut next_result = g.first_result;
        let mut discarded = 0;
        let n = g.spec.len();
        for (plan, &i) in g.plans.drain(..).zip(&g.spec) {
            // Device result indices of this seed's sides, in batch order.
            let mut index = [None, None];
            if let Ok(sides) = &plan {
                for (h, side) in sides.iter().enumerate() {
                    if !side.is_empty() {
                        index[h] = Some(next_result);
                        next_result += 1;
                    }
                }
            }
            let seed = seeds[i];
            if covered(&g.state, &seed) {
                discarded += 1;
                continue;
            }
            plan?;
            // Empty flanks require no DP task and contribute zero to the score.
            let view = |r: Option<usize>| r.map_or_else(align::SideView::empty, |v| device.view(v));
            let alignment =
                align::join_views(seed, k, ctx.options.scoring, view(index[0]), view(index[1]));
            let prepared = prepare(&alignment, &seed);
            g.extensions += 1;
            accept(&mut g.state, prepared);
            g.hits.extend(ctx.candidate(alignment, &seed));
        }
        g.depth = if discarded * 4 <= n {
            (g.depth * 2).min(MAX_DEPTH)
        } else if discarded * 2 > n {
            (g.depth / 2).max(1)
        } else {
            g.depth
        };
        Ok(())
    })?;
    Ok(wave)
}

/// Gapped mode with containment (default). Pass 1 builds ungapped HSPs with
/// the per-diagonal suppression of ungapped mode. Pass 2
/// (`extend_gapped_contained`) visits the HSPs of each (oriented query,
/// subject) pair from the highest ungapped score down and runs gapped DP only
/// for anchors not already inside a gapped alignment of that pair. Both passes
/// have a fixed order, so output is thread-independent. Returns the anchors'
/// seeds in pass 2 order.
fn anchors(ctx: &Context, seeds: &[Seed]) -> Vec<Seed> {
    debug_assert!(seeds.is_sorted_by_key(|s| (diagonal(s), s.q0)));
    let anchors = seeds
        .par_chunk_by(|a, b| diagonal(a) == diagonal(b))
        .flat_map_iter(|group| {
            let mut out = Vec::new();
            append_diagonal(ctx, group.iter().copied(), &mut out);
            out
        })
        .collect();
    order_anchors(anchors)
}

fn compact_anchors(ctx: &Context, packed: &[(usize, Vec<seed::CompactSeed>)]) -> Vec<Seed> {
    let anchors = packed
        .par_iter()
        .flat_map(|(o, items)| {
            items
                .par_chunk_by(seed::CompactSeed::same_diagonal)
                .fold(Vec::new, move |mut out, group| {
                    append_diagonal(ctx, group.iter().map(|item| item.unpack(*o)), &mut out);
                    out
                })
                .flatten_iter()
        })
        .collect();
    order_anchors(anchors)
}

fn append_diagonal(ctx: &Context, group: impl Iterator<Item = Seed>, out: &mut Vec<Anchor>) {
    let k = ctx.index.k;
    let mut covered_end = 0;
    for seed in group {
        if seed.q0 + k <= covered_end {
            continue;
        }
        let (_, q1, score) = align::ungapped_bounds(
            ctx.db,
            &ctx.index.oriented[seed.oriented].bases,
            seed,
            k,
            ctx.options.scoring,
        );
        // Even an HSP below the trigger suppresses later seeds up to the flank.
        covered_end = q1.min((seed.q0 + k).saturating_add(ctx.options.gapped.flank));
        if score >= ctx.options.gapped_trigger {
            out.push(Anchor { seed, score });
        }
    }
}

fn order_anchors(mut anchors: Vec<Anchor>) -> Vec<Seed> {
    anchors.par_sort_unstable_by_key(|a| {
        (
            pair_key(&a.seed),
            std::cmp::Reverse(a.score),
            a.seed.q0,
            a.seed.s0,
        )
    });
    anchors.into_iter().map(|a| a.seed).collect()
}

fn extend_gapped_contained(ctx: &Context, anchors: &[Seed], waves: &mut Waves) -> Result<Partial> {
    let k = ctx.index.k;
    let slack = ctx.options.gapped.band as i128;
    extend_in_waves(
        ctx,
        anchors,
        runs(anchors, pair_key),
        Regions::default,
        |regions, seed| regions.covers(seed, k, slack),
        |alignment, _| Region::of(alignment),
        Regions::insert,
        waves,
    )
}

/// Thread pools of the extension loop when gapped DP runs in waves. The wave
/// loop makes two short parallel passes per wave, thousands per search, whose
/// own work is small; the next batch's preparation (seed generation and the
/// ungapped pass) is long and parallel. On one pool the two take each other's
/// workers: on TAIR10 q2000 w11 the wave passes spent nine tenths of their
/// time waiting, not computing. So the wave loop runs on a pool of a third of
/// the threads and the preparation on one of the rest. A pool's threads only
/// run while it has work; outside the loop the global pool is used.
struct LoopPools {
    waves: rayon::ThreadPool,
    prep: Option<rayon::ThreadPool>,
}

fn loop_pools(threads: usize, prep: bool) -> Result<LoopPools> {
    let wave_threads = (threads / 3).max(1);
    let build = |n: usize, name: &'static str| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(move |i| format!("gpublast-{name}-{i}"))
            .build()
    };
    Ok(LoopPools {
        waves: build(wave_threads, "wave")?,
        prep: if prep {
            Some(build(threads.saturating_sub(wave_threads).max(1), "prep")?)
        } else {
            None
        },
    })
}

pub const SEED_BATCH: usize = 1 << 26;

/// Contiguous ranges of oriented queries with at most `budget` seeds each
/// (or a single query).
fn seed_batches(per_query: &[usize], budget: usize) -> Vec<Range<usize>> {
    let mut batches = Vec::new();
    let (mut start, mut sum) = (0, 0usize);
    for (o, &n) in per_query.iter().enumerate() {
        if o > start && n > budget - sum {
            batches.push(start..o);
            (start, sum) = (o, 0);
        }
        sum += n;
    }
    if start < per_query.len() {
        batches.push(start..per_query.len());
    }
    batches
}

fn dp_max_width(options: &Options) -> usize {
    (2 * options
        .gapped
        .band
        .min(options.gapped.flank)
        .min(crate::cuda::DP_MAX_WIDTH)
        + 1)
    .min(crate::cuda::DP_MAX_WIDTH)
}

type ContextHandle = std::thread::JoinHandle<Option<std::sync::Arc<cudarc::driver::CudaContext>>>;

/// Device initialization started ahead of a search by `warm_up`.
#[derive(Default)]
pub struct Warm {
    handle: std::cell::Cell<Option<ContextHandle>>,
}

impl Drop for Warm {
    fn drop(&mut self) {
        // Even error paths must finish driver initialization before exit.
        if let Some(worker) = self.handle.take() {
            let _ = worker.join();
        }
    }
}

/// Start CUDA initialization while the host is loading the reference.
pub fn warm_up(options: &Options) -> Warm {
    let width = dp_max_width(options);
    let device = options.device;
    Warm {
        handle: std::cell::Cell::new(Some(std::thread::spawn(move || {
            crate::cuda::warm_up(device, Some(width))
        }))),
    }
}

/// Runs on the current rayon pool; output is independent of its thread count.
pub fn run(db: &Database, queries: &[FastaRecord], options: &Options) -> Result<SearchResult> {
    run_warm(db, queries, options, &Warm::default())
}

/// `run`, using the device initialization `warm` started (see `warm_up`).
pub fn run_warm(
    db: &Database,
    queries: &[FastaRecord],
    options: &Options,
    warm: &Warm,
) -> Result<SearchResult> {
    options.validate()?;
    // Keep all raw-score arithmetic comfortably within i64, even for long queries.
    if queries
        .iter()
        .any(|q| q.sequence.len() as u128 > (i64::MAX as u128 / 4_000_000))
    {
        bail!("query too long for the scoring representation");
    }
    // Compact hit records use 32-bit query coordinates and identifiers.
    if queries.len() > u32::MAX as usize
        || db.manifest.sequences.len() > u32::MAX as usize
        || queries.iter().any(|q| q.sequence.len() > u32::MAX as usize)
    {
        bail!("query or subject count/length exceeds the 32-bit hit representation");
    }
    let start = Instant::now();
    let dust: Option<Vec<_>> = options.dust.then(|| {
        queries
            .par_iter()
            .map(|q| seed::dust_mask(&q.sequence))
            .collect()
    });
    let query_dust_bases = dust
        .as_ref()
        .map(|m| m.iter().flatten().filter(|&&b| b).count());
    let query_lowercase_bases = options.mask_lowercase.then(|| {
        queries
            .iter()
            .flat_map(|q| &q.sequence)
            .filter(|b| b.is_ascii_lowercase())
            .count()
    });
    let mut index = QueryIndex::with_masks(
        queries,
        options.word_size,
        options.strand,
        options.mask_lowercase,
        dust.as_deref(),
    )?;
    drop(dust);
    let (seed_mask, subject_masked_bases) = if options.mask_subject_lowercase {
        let Some(bits) = &db.lowercase else {
            bail!("subject lowercase masking requires a v2 DB rebuilt from the original FASTA");
        };
        if bits.len() != db.ambiguity.len() {
            bail!("invalid subject mask length");
        }
        let n = bits.iter().map(|b| u64::from(b.count_ones())).sum();
        let union: Vec<u8> = bits.iter().zip(&db.ambiguity).map(|(a, b)| a | b).collect();
        (Some(union), Some(n))
    } else {
        (None, None)
    };
    let unique_words = index.keys.len();
    let index_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut memory = crate::memory::MemoryPlan::search(
        db,
        options.scan_tile,
        unique_words,
        index.oriented.iter().map(|o| o.bases.len()).sum(),
        true,
        options.vram_bytes,
    );
    if options.mask_subject_lowercase {
        memory.database_bytes += db.ambiguity.len() as u64;
    }
    if memory.traceback_bytes > 0
        && options.gapped.max_cells > crate::cuda::DP_TRACE_TARGET
        && index.oriented.iter().any(|o| {
            o.bases
                .len()
                .saturating_sub(options.word_size)
                .min(options.gapped.flank)
                .saturating_add(1)
                .saturating_mul(dp_max_width(options))
                > crate::cuda::DP_TRACE_TARGET
        })
    {
        // A single exceptional side can consume the entire trace allowance.
        memory.traceback_bytes += crate::cuda::DP_AUX_BYTES as u64;
    }
    memory.admit()?;
    let ctx = match warm.handle.take() {
        Some(handle) => handle.join().ok().flatten(),
        None => crate::cuda::warm_up(options.device, None),
    }
    .ok_or_else(|| anyhow::anyhow!("CUDA device {} initialization failed", options.device))?;
    if ctx.ordinal() != options.device {
        bail!("CUDA initialization and search must use the same device");
    }
    memory.check_device(&ctx)?;
    let mut scanner = crate::cuda::GpuScanner::with_seed_mask(
        db,
        options.device,
        options.scan_tile,
        seed_mask.as_deref(),
    )?;
    drop(seed_mask);
    let device_init_seconds = Some(start.elapsed().as_secs_f64());
    let mut masking = seed::Masking::default();
    if let Some(max) = options.max_word_occurrences {
        let counts = scanner.count(&index)?;
        masking = seed::mask_frequent(&mut index, &counts, max);
    }
    let raw = scanner.scan_matches(&index, options.max_seeds)?;
    let matches = seed::Matches::for_expansion(index.keys.len(), &raw);
    drop(raw);
    let query_words = seed::QueryWords::new(&index);
    let per_query = query_words.seed_counts(&matches);
    let seed_count = per_query
        .iter()
        .try_fold(0usize, |sum, &n| sum.checked_add(n))
        .ok_or_else(|| seed::seed_limit_error(options.max_seeds))?;
    if seed_count > options.max_seeds {
        return Err(seed::seed_limit_error(options.max_seeds));
    }
    if let Some((i, n)) = per_query
        .iter()
        .enumerate()
        .find(|(_, n)| **n > options.seed_batch)
    {
        return Err(seed::SeedLimit(format!("query {} needs {n} seeds on one strand ({} bytes of seed records); --seed-batch is {}. Increase --seed-batch only if memory permits or split the input; no partial output",
            index.oriented[i].query + 1, n.saturating_mul(std::mem::size_of::<Seed>()), options.seed_batch)).into());
    }
    let batches = seed_batches(&per_query, options.seed_batch);
    let largest_seed_batch = batches
        .iter()
        .map(|r| per_query[r.clone()].iter().sum::<usize>())
        .max()
        .unwrap_or(0);
    let estimated_seed_buffer_bytes = batches
        .iter()
        .map(|r| {
            let sizes = &per_query[r.clone()];
            let count = sizes.iter().sum::<usize>();
            if query_words.can_compact(&matches, sizes) {
                let groups = sizes.iter().filter(|&&n| n != 0).count();
                let group_bytes = std::mem::size_of::<(usize, Vec<seed::CompactSeed>)>();
                count
                    .saturating_mul(std::mem::size_of::<seed::CompactSeed>())
                    .saturating_add(groups.saturating_mul(group_bytes))
            } else {
                count.saturating_mul(std::mem::size_of::<Seed>())
            }
        })
        .max()
        .unwrap_or(0)
        .saturating_mul(batches.len().min(2));
    let mut seed_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let ctx = Context {
        db,
        queries,
        index: &index,
        options,
        query_ranks: ranks(queries.iter().map(|q| q.id.as_str())),
        subject_ranks: ranks(db.manifest.sequences.iter().map(|s| s.id.as_str())),
    };
    // Batches are extended in order; while one is, the next one's seeds are
    // generated and prepared on another thread. Only the first batch's
    // generation delays extension: it counts as seeding.
    let prep = |range: Range<usize>| {
        let t = Instant::now();
        if let Some(packed) = query_words.compact_seeds(&matches, &per_query, range.clone()) {
            let generation = t.elapsed().as_secs_f64();
            return (compact_anchors(&ctx, &packed), generation);
        }
        let seeds = query_words.seeds(&matches, &per_query, range);
        let generation = t.elapsed().as_secs_f64();
        (anchors(&ctx, &seeds), generation)
    };
    let mut batches = batches.into_iter();
    let first = batches.next().map(prep);
    let generation = first.as_ref().map_or(0.0, |n| n.1);
    // The GPU worker borrows the uploaded reference for the entire search.
    let (mut candidates, extensions, wave_stats, dp_init_seconds) =
        std::thread::scope(|scope| -> Result<_> {
            let init = Instant::now();
            let mut offsets = Vec::with_capacity(index.oriented.len());
            let mut concatenated = Vec::new();
            for o in &index.oriented {
                offsets.push(concatenated.len() as u64);
                concatenated.extend_from_slice(&o.bases);
            }
            let max_width = dp_max_width(options);
            let mut gpu = crate::cuda::GpuDp::new(
                &scanner,
                &concatenated,
                max_width,
                options.scoring,
                options.gapped.x_drop,
            )?;
            let dp_init_seconds = Some(init.elapsed().as_secs_f64());
            let (task_tx, task_rx) = std::sync::mpsc::channel::<Vec<(usize, Side)>>();
            let (result_tx, result_rx) = std::sync::mpsc::channel();
            scope.spawn(move || {
                for tasks in task_rx {
                    let start = Instant::now();
                    let tasks: Vec<crate::cuda::DpTask> = tasks
                        .iter()
                        .map(|&(o, s)| crate::cuda::DpTask {
                            q_first: offsets[o] + s.q_first as u64,
                            s_first: s.s_first,
                            n: s.n as u32,
                            m: s.m as u32,
                            radius: s.radius as u32,
                            forward: s.forward,
                        })
                        .collect();
                    let result = gpu.run(&tasks);
                    if result_tx
                        .send((result, start.elapsed().as_secs_f64()))
                        .is_err()
                    {
                        break;
                    }
                }
            });
            let mut waves = Waves {
                dp: DeviceSideDp {
                    tasks: task_tx,
                    results: result_rx,
                },
                stats: WaveStats::default(),
            };
            let (mut candidates, mut extensions) = (Vec::new(), 0);
            let pools = loop_pools(rayon::current_num_threads(), batches.len() > 0)?;
            let prep_pool = pools.prep.as_ref();
            let mut next = first;
            while let Some((prepared, _)) = next.take() {
                let (extended, following) = std::thread::scope(|inner| {
                    let following = batches.next().map(|r| {
                        inner.spawn(move || match prep_pool {
                            Some(pool) => pool.install(|| prep(r)),
                            None => prep(r),
                        })
                    });
                    let extended = pools
                        .waves
                        .install(|| extend_gapped_contained(&ctx, &prepared, &mut waves));
                    (extended, following.map(|h| h.join()))
                });
                let (c, e) = extended?;
                candidates.extend(c);
                extensions += e;
                next = match following {
                    Some(Ok(n)) => Some(n),
                    Some(Err(panic)) => std::panic::resume_unwind(panic),
                    None => None,
                };
            }
            Ok((candidates, extensions, waves.stats, dp_init_seconds))
        })?;
    // Seed generation ran inside the extension loop; report it as seeding.
    seed_seconds += generation;
    let extension_seconds = start.elapsed().as_secs_f64() - generation;
    let start = Instant::now();
    let candidate_record_bytes = candidates
        .capacity()
        .saturating_mul(std::mem::size_of::<Candidate>())
        .saturating_add(candidates.iter().map(|c| c.cigar.len()).sum::<usize>());
    candidates.par_sort_unstable_by(Candidate::order);
    candidates.dedup_by(|a, b| a.order(b) == Ordering::Equal);
    let total_hits = candidates.len();
    if total_hits > options.max_hits {
        bail!("hit limit exceeded, increase --max-hits or restrict the search");
    }
    let hits: Vec<Hit> = candidates
        .into_par_iter()
        .map(|c| ctx.materialize(c))
        .collect();
    let stats = Stats {
        query_count: queries.len(),
        gapped_flank: options.gapped.flank,
        query_lowercase_bases,
        query_dust_bases,
        subject_masked_bases,
        unique_words,
        masked_words: options.max_word_occurrences.map(|_| masking.words),
        masked_word_occurrences: options.max_word_occurrences.map(|_| masking.occurrences),
        seed_count,
        largest_seed_batch,
        estimated_seed_buffer_bytes,
        candidate_record_bytes,
        memory,
        extensions,
        total_hits,
        emitted_hits: hits.len(),
        truncated: false,
        threads: rayon::current_num_threads(),
        index_seconds,
        seed_seconds,
        device_init_seconds,
        extension_seconds,
        dp_runs: Some(wave_stats.runs),
        dp_waves: Some(wave_stats.waves),
        dp_cpu_fallback: Some(0),
        dp_init_seconds,
        dp_seconds: Some(wave_stats.seconds),
        dp_wait_seconds: Some(wave_stats.wait_seconds),
        finalize_seconds: start.elapsed().as_secs_f64(),
    };
    Ok(SearchResult { hits, stats })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_cuda_extensions_fail_without_host_retries() {
        let side = Side {
            q_first: 0,
            s_first: 0,
            forward: true,
            n: 300,
            m: 300,
            radius: 255,
        };
        let scoring = Scoring::default();
        assert!(check_sides([side; 2], scoring).is_ok());
        let too_wide = Side {
            radius: 256,
            ..side
        };
        assert!(check_sides([side, too_wide], scoring).is_err());
        let too_long = Side {
            n: u32::MAX as usize,
            ..side
        };
        assert!(check_sides([too_long, side], scoring).is_err());
        let empty = Side { n: 0, ..too_wide };
        assert!(check_sides([empty, side], scoring).is_ok());
    }

    #[test]
    fn empty_flanks_contribute_only_the_seed() {
        let seed = Seed {
            oriented: 0,
            subject: 0,
            q0: 3,
            s0: 7,
        };
        let scoring = Scoring::default();
        let blank = align::SideView::empty();
        let hit = align::join_views(seed, 11, scoring, blank, blank);
        assert_eq!(hit.ops, vec![b'='; 11]);
        assert_eq!((hit.q0, hit.q1, hit.s0, hit.s1), (3, 14, 7, 18));
        assert_eq!(hit.score, 11 * scoring.reward);
    }

    #[test]
    fn packed_tracebacks_read_in_opposite_directions() {
        let seed = Seed {
            oriented: 1,
            subject: 0,
            q0: 6,
            s0: 8,
        };
        let scoring = Scoring::default();
        let side = align::PackedSide {
            q: 3,
            s: 3,
            score: 1,
            start: 0,
            len: 4,
        };
        let packed = SideResults {
            sides: vec![side],
            bits: vec![0b11_10_01_00],
        };
        let hit = align::join_views(seed, 3, scoring, packed.view(0), packed.view(0));
        assert_eq!(hit.ops, b"=XID===DIX=");
        assert_eq!((hit.q0, hit.q1, hit.s0, hit.s1), (3, 12, 5, 14));
        assert_eq!(hit.score, 3 * scoring.reward + 2);
    }
}
