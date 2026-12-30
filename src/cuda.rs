use crate::{
    align::{PackedSide, Scoring, SideResults},
    db::{Database, SequenceMeta},
    kernels::{Program, MAX_CHUNKS},
    seed::{QueryIndex, Seed},
};
use anyhow::{bail, Context, Result};
use cudarc::{
    driver::{
        CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig,
        PinnedHostSlice, PushKernelArg,
    },
    nvrtc::Ptx,
};
use rayon::slice::ParallelSliceMut;
use std::sync::{Arc, OnceLock};

#[path = "cuda_anchors.rs"]
pub(crate) mod anchors;

pub fn check_runtime() -> Result<()> {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    // SAFETY: probe the same driver and compiler libraries that cudarc
    // would dynamically load. No pointers outlive the probe.
    if !*AVAILABLE.get_or_init(|| unsafe {
        cudarc::driver::sys::is_culib_present()
            && (cfg!(embedded_ptx) || cudarc::nvrtc::sys::is_culib_present())
    }) {
        if cfg!(embedded_ptx) {
            bail!("CUDA driver unavailable");
        }
        bail!("CUDA driver or NVRTC library unavailable (use an embedded PTX build to run without NVRTC)");
    }
    Ok(())
}

#[cfg(embedded_ptx)]
fn compiled(program: Program) -> Result<Ptx> {
    const PTX: &[&str] = include!(concat!(env!("OUT_DIR"), "/ptx.rs"));
    let index = crate::kernels::all()
        .position(|k| k == program)
        .context("no embedded PTX for kernel")?;
    Ok(Ptx::from_src(PTX[index]))
}

#[cfg(not(embedded_ptx))]
fn compiled(program: Program) -> Result<Ptx> {
    use std::sync::Mutex;
    debug_assert!(crate::kernels::all().any(|k| k == program));
    static CACHE: Mutex<Vec<(Program, Ptx)>> = Mutex::new(Vec::new());
    // Held while compiling, so a caller waits for a compilation in progress.
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, ptx)) = cache.iter().find(|(s, _)| *s == program) {
        return Ok(ptx.clone());
    }
    let ptx = cudarc::nvrtc::compile_ptx(program.source())?;
    cache.push((program, ptx.clone()));
    Ok(ptx)
}

pub fn protein_ptx() -> Result<Ptx> {
    check_runtime()?;
    compiled(Program::Protein).context("CUDA protein kernels unavailable")
}

fn dp_program(max_width: usize) -> Program {
    Program::Banded(max_width.div_ceil(32))
}

/// Initializes the CUDA driver and `device`'s primary context and compiles
/// the search kernels (the DP kernel for `dp_max_width`, if any), so that a
/// search started meanwhile finds them ready. This takes a few hundred
/// milliseconds, mostly the context; run it alongside loading the database.
/// The returned context keeps the primary context alive: hold it until the
/// search has created its own. Errors are left to the search to report.
pub fn warm_up(device: usize, dp_max_width: Option<usize>) -> Option<Arc<CudaContext>> {
    check_runtime().ok()?;
    let context = CudaContext::new(device).ok()?;
    if cfg!(embedded_ptx) {
        return Some(context);
    }
    let _ = compiled(Program::Seed);
    if let Some(width) = dp_max_width.filter(|w| (1..=DP_MAX_WIDTH).contains(w)) {
        let _ = compiled(dp_program(width));
    }
    Some(context)
}

/// Bound the device binary search to keys sharing the same leading bits.
/// Empty prefixes have identical offsets. Validate the public keys here,
/// before the kernel uses these offsets to index device memory.
fn prefix_directory(keys: &[u64], k: usize) -> Result<(Vec<u32>, u32)> {
    if keys.is_empty() || keys.len() > u32::MAX as usize || !(1..=32).contains(&k) {
        bail!("invalid CUDA seed dictionary dimensions");
    }
    let entries = crate::memory::prefix_entries(keys.len());
    let shift = (2 * k as u32).saturating_sub((entries - 1).trailing_zeros());
    let mut starts = vec![keys.len() as u32; entries];
    let mut next = 0;
    let mask = crate::seed::word_mask(k);
    for (id, &key) in keys.iter().enumerate() {
        if key > mask || (id != 0 && key <= keys[id - 1]) {
            bail!("CUDA seed dictionary must contain sorted unique words of the given size");
        }
        let prefix = (key >> shift) as usize;
        if prefix >= next {
            starts[next..=prefix].fill(id as u32);
            next = prefix + 1;
        }
    }
    Ok((starts, shift))
}

#[test]
fn seed_directory_ranges_and_limits() {
    use crate::memory::{prefix_entries, scan_scratch_bytes};
    assert_eq!(prefix_entries(0), 0);
    assert_eq!(prefix_entries(usize::MAX), (1 << 20) + 1);
    assert_eq!(scan_scratch_bytes(1 << 22), (1 << 25) + 4);
    for (k, words) in [
        (1, &[0, 1, 2, 3][..]),
        (11, &[0, 1, 2, (1 << 22) - 1][..]),
        (32, &[0, 1, 2, 1 << 63, u64::MAX - 1, u64::MAX][..]),
    ] {
        let (directory, shift) = prefix_directory(words, k).unwrap();
        for (prefix, &start) in directory.iter().enumerate() {
            assert_eq!(
                start as usize,
                words.partition_point(|&word| (word >> shift) < prefix as u64)
            );
        }
    }
    for words in [&[2, 1][..], &[0, 0], &[16], &[]] {
        assert!(prefix_directory(words, 2).is_err());
    }
}

/// Reusable DB-resident scanner; allocation/initialization is explicit, not an
/// automatic memory policy. `GpuDp` runs gapped DP against the same DB copy.
pub struct GpuScanner {
    context: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    total_bases: u64,
    kernel: CudaFunction,
    seed_module: Arc<CudaModule>,
    packed: CudaSlice<u8>,
    ambiguity: CudaSlice<u8>,
    seed_mask: Option<CudaSlice<u8>>,
    subjects: Vec<SequenceMeta>,
    out_matches: CudaSlice<u64>,
    count: CudaSlice<u32>,
    tile: usize,
}

impl GpuScanner {
    pub fn new(db: &Database, device: usize, tile: usize) -> Result<Self> {
        Self::with_seed_mask(db, device, tile, None)
    }

    pub(crate) fn with_seed_mask(
        db: &Database,
        device: usize,
        tile: usize,
        mask: Option<&[u8]>,
    ) -> Result<Self> {
        check_runtime()?;
        if !(1..=16_777_216).contains(&tile) {
            bail!("invalid CUDA scan tile size");
        }
        // Database fields are public: revalidate even for callers that did not
        // construct the object via db::load, before any unsafe device access.
        crate::db::validate_manifest(&db.manifest)?;
        if db.packed.len() as u64 != db.manifest.total_bases.div_ceil(4)
            || db.ambiguity.len() as u64 != db.manifest.total_bases.div_ceil(8)
            || mask.is_some_and(|bits| bits.len() != db.ambiguity.len())
        {
            bail!("invalid packed database buffer lengths");
        }
        let context = CudaContext::new(device)
            .context("CUDA device initialization failed; no CPU fallback")?;
        // Waiting threads sleep instead of polling the device: polling
        // slowed every parallel CPU pass running at the same time.
        context.set_blocking_synchronize()?;
        let stream = context.default_stream();
        let ptx = compiled(Program::Seed).context("CUDA seed kernel unavailable")?;
        let module = context.load_module(ptx)?;
        let kernel = module.load_function("exact_seed_scan")?;
        let packed = stream
            .clone_htod(&db.packed)
            .context("database does not fit device memory or transfer failed")?;
        let ambiguity = stream.clone_htod(&db.ambiguity)?;
        let seed_mask = mask.map(|bits| stream.clone_htod(bits)).transpose()?;
        let out_matches = stream.alloc_zeros::<u64>(tile)?;
        let count = stream.alloc_zeros::<u32>(1)?;
        Ok(Self {
            context,
            stream,
            total_bases: db.manifest.total_bases,
            kernel,
            seed_module: module,
            packed,
            ambiguity,
            seed_mask,
            subjects: db.manifest.sequences.clone(),
            out_matches,
            count,
            tile,
        })
    }

    pub fn scan(&mut self, index: &QueryIndex, limit: usize) -> Result<Vec<Seed>> {
        let mut seeds = self.scan_unsorted(index, limit)?;
        // Restore deterministic order across CUDA blocks.
        seeds.par_sort_unstable();
        Ok(seeds)
    }

    /// `scan` without the final sort (the same seeds, in unspecified order).
    pub fn scan_unsorted(&mut self, index: &QueryIndex, limit: usize) -> Result<Vec<Seed>> {
        let matches = self.scan_matches(index, limit)?;
        crate::seed::expand(index, &matches, limit)
    }

    /// The word matches of `scan`, in
    /// unspecified order. Fails when the seeds they expand to would exceed
    /// `limit` (every match yields at least one).
    pub fn scan_matches(
        &mut self,
        index: &QueryIndex,
        limit: usize,
    ) -> Result<Vec<crate::seed::RawMatch>> {
        if index.keys.len() > u32::MAX as usize || self.subjects.len() > u32::MAX as usize {
            bail!("too many query words or subjects for 32-bit match records");
        }
        let mut matches: Vec<(u32, u32, u64)> = Vec::new();
        // Per-tile work stays serial: rayon calls between kernel launches
        // contend with the driver's synchronization and cost far more than
        // they save. Every match yields >= 1 seed, so this bound fails early;
        // `expand` checks the exact seed count.
        self.for_each_tile(index, |subject, start, rows| {
            if rows.len() > limit.saturating_sub(matches.len()) {
                return Err(crate::seed::seed_limit_error(limit));
            }
            matches.extend(rows.iter().map(|&row| {
                (
                    (row >> 32) as u32,
                    subject as u32,
                    start + u64::from(row as u32),
                )
            }));
            Ok(())
        })?;
        Ok(matches)
    }

    /// Reference occurrence count of every index word.
    pub fn count(&mut self, index: &QueryIndex) -> Result<Vec<u64>> {
        if index.keys.len() > u32::MAX as usize {
            bail!("too many query words for 32-bit match records");
        }
        if !index.keys.is_empty() && index.keys.len() <= self.out_matches.len() {
            return self.count_on_device(index);
        }
        // Keep the original GPU scan for dictionaries larger than the tile.
        // It fits the same VRAM limit without rescanning once per key batch.
        let mut counts = vec![0u64; index.keys.len()];
        self.for_each_tile(index, |_, _, rows| {
            for &row in rows {
                counts[(row >> 32) as usize] += 1;
            }
            Ok(())
        })?;
        Ok(counts)
    }

    fn count_on_device(&mut self, index: &QueryIndex) -> Result<Vec<u64>> {
        let (offsets, shift) = prefix_directory(&index.keys, index.k)?;
        let directory = self.stream.clone_htod(&offsets)?;
        let keys = self.stream.clone_htod(&index.keys)?;
        let word_size = index.k as u32;
        let kernel = self.seed_module.load_function("exact_seed_count")?;
        // Counting and collecting positions never overlap. Reuse the existing
        // output tile and queue all updates on one stream before downloading.
        let mut histogram = self.out_matches.slice_mut(..index.keys.len());
        self.stream.memset_zeros(&mut histogram)?;
        let mut possible = 0u64;
        for meta in &self.subjects {
            let total = meta.length.saturating_sub(u64::from(word_size) - 1);
            possible += total;
            let mut start = 0u64;
            while start < total {
                let positions = (total - start).min(self.tile as u64) as u32;
                let mut launch = self.stream.launch_builder(&kernel);
                launch.arg(&self.packed);
                launch.arg(self.seed_mask.as_ref().unwrap_or(&self.ambiguity));
                launch.arg(&meta.offset);
                launch.arg(&meta.length);
                launch.arg(&keys);
                launch.arg(&directory);
                launch.arg(&shift);
                launch.arg(&word_size);
                launch.arg(&start);
                launch.arg(&positions);
                launch.arg(&mut histogram);
                // SAFETY: prefix_directory bounds each lookup by keys.len().
                // One u64 counter per key covers all positions in the validated
                // DB. Each start position increments at most one counter once.
                unsafe { launch.launch(LaunchConfig::for_num_elems(positions)) }?;
                start += u64::from(positions);
            }
        }
        let counts = self.stream.clone_dtoh(&histogram)?;
        self.stream.synchronize()?;
        for &n in &counts {
            possible = possible
                .checked_sub(n)
                .context("CUDA word counts exceed the number of subject positions")?;
        }
        Ok(counts)
    }

    /// Run the kernel over every subject and pass the validated matches of
    /// each tile to `visit(subject, tile start, rows)`. The high 32 bits of
    /// each row store the dictionary id and the low bits the tile-relative
    /// position. Absolute coordinates remain 64-bit on the host and device.
    fn for_each_tile(
        &mut self,
        index: &QueryIndex,
        mut visit: impl FnMut(usize, u64, &[u64]) -> Result<()>,
    ) -> Result<()> {
        if !(1..=32).contains(&index.k) {
            bail!("invalid query word size");
        }
        if index.keys.is_empty() {
            return Ok(());
        }
        let (offsets, shift) = prefix_directory(&index.keys, index.k)?;
        let directory = self.stream.clone_htod(&offsets)?;
        let keys = self.stream.clone_htod(&index.keys)?;
        let key_count = index.keys.len() as u64;
        let word_size = index.k as u32;
        for (subject, meta) in self.subjects.iter().enumerate() {
            if meta.length < index.k as u64 {
                continue;
            }
            let total = meta.length - index.k as u64 + 1;
            let mut start = 0u64;
            while start < total {
                let positions = (total - start).min(self.tile as u64) as u32;
                self.stream.memset_zeros(&mut self.count)?;
                let mut launch = self.stream.launch_builder(&self.kernel);
                launch.arg(&self.packed);
                launch.arg(self.seed_mask.as_ref().unwrap_or(&self.ambiguity));
                launch.arg(&meta.offset);
                launch.arg(&meta.length);
                launch.arg(&keys);
                launch.arg(&directory);
                launch.arg(&shift);
                launch.arg(&word_size);
                launch.arg(&start);
                launch.arg(&positions);
                launch.arg(&mut self.out_matches);
                launch.arg(&mut self.count);
                // SAFETY: scalar ABI matches exact_seed.cu; DB bounds were
                // validated on load. Directory offsets are in 0..=keys.len().
                // Each thread emits <=1 row into capacity tile >= positions. All
                // buffers outlive the launch and use the same CUDA stream.
                unsafe { launch.launch(LaunchConfig::for_num_elems(positions)) }?;
                let downloaded = self.stream.clone_dtoh(&self.count)?;
                self.stream.synchronize()?;
                let count = downloaded[0] as usize;
                if count > positions as usize {
                    bail!("CUDA output count exceeded capacity; result discarded");
                }
                if count > 0 {
                    let rows = self.stream.clone_dtoh(&self.out_matches.slice(..count))?;
                    self.stream.synchronize()?;
                    let bad = rows
                        .iter()
                        .any(|&row| (row >> 32) >= key_count || row as u32 >= positions);
                    if bad {
                        bail!("invalid CUDA candidate; result discarded");
                    }
                    visit(subject, start, &rows)?;
                }
                start += u64::from(positions);
            }
        }
        Ok(())
    }
}

/// Widest supported CUDA DP band (2 * radius + 1).
pub const DP_MAX_WIDTH: usize = MAX_CHUNKS * 32;

/// Trace bytes (one per band cell) per kernel launch.
const DP_TRACE_BUDGET: usize = 1 << 30;

// Limit page-locked staging to 32 MiB even on very narrow DP bands.
const DP_RESULT_WORDS: usize = 1 << 23;
const DP_BATCH: usize = 1 << 16;
// The admission plan budgets 1 GiB for DP. Leave enough room for both
// grow-only buffers, even if their peak sizes come from different waves.
pub const DP_AUX_BYTES: usize = 4 * DP_RESULT_WORDS + 32 * DP_BATCH;
pub const DP_TRACE_TARGET: usize = DP_TRACE_BUDGET - DP_AUX_BYTES;

/// One gapped-DP side for the device (see `align::Side`). `q_first` indexes
/// the concatenated oriented queries given to `GpuDp::new`; `s_first` is a
/// DB position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DpTask {
    pub q_first: u64,
    pub s_first: u64,
    pub n: u32,
    pub m: u32,
    pub radius: u32,
    pub forward: bool,
}

/// Banded affine DP with traceback on the device, against the DB copy of a
/// `GpuScanner`.
pub struct GpuDp<'a> {
    scanner: &'a GpuScanner,
    kernel: CudaFunction,
    queries: CudaSlice<u8>,
    query_len: u64,
    max_width: usize,
    scoring: Scoring,
    x_drop: Option<i64>,
    trace: Option<CudaSlice<u8>>,
    jobs: Option<CudaSlice<u64>>,
    output: Option<CudaSlice<u32>>,
    host_jobs: Vec<u64>,
    host_output: Option<PinnedHostSlice<u32>>,
}

impl<'a> GpuDp<'a> {
    /// `queries`: base codes 0..=4 of every oriented query, concatenated.
    /// `max_width`: the widest band any task will use (compiled into the
    /// kernel, at most `DP_MAX_WIDTH`).
    pub fn new(
        scanner: &'a GpuScanner,
        queries: &[u8],
        max_width: usize,
        scoring: Scoring,
        x_drop: Option<i64>,
    ) -> Result<Self> {
        scoring.validate()?;
        if !(1..=DP_MAX_WIDTH).contains(&max_width) {
            bail!("CUDA DP band width must be in 1..={DP_MAX_WIDTH}");
        }
        if x_drop.is_some_and(|x| !(0..=1_000_000_000).contains(&x)) {
            bail!("gapped x-drop must be in 0..=1000000000");
        }
        if queries.iter().any(|&b| b > 4) {
            bail!("query base codes must be 0..=4");
        }
        let ptx = compiled(dp_program(max_width)).context("CUDA DP kernel unavailable")?;
        let module = scanner.context.load_module(ptx)?;
        let kernel = module.load_function("banded_extend")?;
        // Zero-length device buffers are not allowed.
        let device_queries = scanner.stream.clone_htod(if queries.is_empty() {
            &[4u8][..]
        } else {
            queries
        })?;
        Ok(Self {
            scanner,
            kernel,
            queries: device_queries,
            query_len: queries.len() as u64,
            max_width,
            scoring,
            x_drop,
            trace: None,
            jobs: None,
            output: None,
            host_jobs: Vec::new(),
            host_output: None,
        })
    }

    pub fn max_width(&self) -> usize {
        self.max_width
    }

    fn check(&self, t: &DpTask) -> Result<usize> {
        let (n, m, r) = (t.n as u64, t.m as u64, t.radius as u64);
        let width = 2 * r + 1;
        let in_range = |first: u64, len: u64, total: u64| {
            if t.forward {
                first.checked_add(len).is_some_and(|end| end <= total)
            } else {
                first < total && first + 1 >= len
            }
        };
        if n == 0
            || m == 0
            || r > n.max(m)
            || width > self.max_width as u64
            || !crate::align::fits_i32(t.n as usize, t.m as usize, self.scoring)
            || !in_range(t.q_first, n, self.query_len)
            || !in_range(t.s_first, m, self.scanner.total_bases)
        {
            bail!("invalid CUDA DP task {t:?}");
        }
        let cells = (n + 1) * width;
        if cells > DP_TRACE_BUDGET as u64 {
            bail!("CUDA DP task exceeds the trace budget");
        }
        Ok(cells as usize)
    }

    /// DP of every task, in order (`SideResults`).
    pub fn run(&mut self, tasks: &[DpTask]) -> Result<SideResults> {
        let mut bits = Vec::new();
        let mut sides = Vec::with_capacity(tasks.len());
        let mut start = 0;
        while start < tasks.len() {
            self.host_jobs.clear();
            let mut trace_total = 0;
            let mut words = 1;
            let mut end = start;
            for t in tasks[start..].iter().take(DP_BATCH) {
                let cells = self.check(t)?;
                // At the best cell j <= min(m, n+r). Each operation
                // consumes at least one base, and each packed word holds 16.
                let n = t.n as usize;
                let steps = n + (t.m as usize).min(n + t.radius as usize);
                let extra = 5 + if steps > 16 { steps.div_ceil(16) } else { 0 };
                if (end > start && trace_total + cells > DP_TRACE_TARGET)
                    || words + extra > DP_RESULT_WORDS
                {
                    break;
                }
                self.host_jobs.extend([
                    t.q_first,
                    t.s_first,
                    u64::from(t.n) | (u64::from(t.m) << 32),
                    trace_total as u64 | (u64::from(t.radius) << 32) | (u64::from(t.forward) << 40),
                ]);
                trace_total += cells;
                words += extra;
                end += 1;
            }
            if start == end {
                bail!("CUDA DP task cannot fit the staging budget");
            }
            self.batch(
                &tasks[start..end],
                trace_total,
                words,
                &mut bits,
                &mut sides,
            )?;
            start = end;
        }
        Ok(SideResults { bits, sides })
    }

    fn batch(
        &mut self,
        tasks: &[DpTask],
        trace_total: usize,
        words: usize,
        bits: &mut Vec<u8>,
        sides: &mut Vec<PackedSide>,
    ) -> Result<()> {
        let scanner = self.scanner;
        let stream = &scanner.stream;
        fn grow<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
            stream: &Arc<CudaStream>,
            buffer: &mut Option<CudaSlice<T>>,
            need: usize,
        ) -> Result<()> {
            if buffer.as_ref().is_none_or(|b| b.len() < need) {
                *buffer = None;
                *buffer = Some(stream.alloc_zeros(need.next_power_of_two())?);
            }
            Ok(())
        }
        if self.trace.as_ref().is_none_or(|x| x.len() < trace_total) {
            self.trace = None;
            let capacity = trace_total
                .next_power_of_two()
                .min(DP_TRACE_TARGET)
                .max(trace_total);
            self.trace = Some(stream.alloc_zeros(capacity)?);
        }
        grow(stream, &mut self.jobs, self.host_jobs.len())?;
        grow(stream, &mut self.output, words)?;
        if self.host_output.as_ref().is_none_or(|h| h.len() < words) {
            self.host_output = None;
            let capacity = words.next_power_of_two();
            // SAFETY: initialize the entire allocation before creating a
            // typed slice. Downloads are synchronized before reading it.
            self.host_output = Some(unsafe {
                let mut pinned = scanner
                    .context
                    .alloc_pinned_with_flags::<u32>(capacity, 0)?;
                pinned.as_mut_ptr()?.write_bytes(0, capacity);
                pinned
            });
        }
        let jobs = self.jobs.as_mut().unwrap();
        let out = self.output.as_mut().unwrap();
        stream.memcpy_htod(&self.host_jobs, jobs)?;
        stream.memset_zeros(&mut out.slice_mut(..1))?;
        let ntask = tasks.len() as u32;
        let (reward, mismatch) = (self.scoring.reward as i32, -self.scoring.penalty as i32);
        let (go, ge) = (self.scoring.gap_open as i32, self.scoring.gap_extend as i32);
        let has_x = i32::from(self.x_drop.is_some());
        let x_drop = self.x_drop.unwrap_or(0);
        let mut launch = stream.launch_builder(&self.kernel);
        launch.arg(&scanner.packed);
        launch.arg(&scanner.ambiguity);
        launch.arg(&scanner.total_bases);
        launch.arg(&self.queries);
        launch.arg(&*jobs);
        launch.arg(&ntask);
        launch.arg(&reward);
        launch.arg(&mismatch);
        launch.arg(&go);
        launch.arg(&ge);
        launch.arg(&has_x);
        launch.arg(&x_drop);
        launch.arg(self.trace.as_mut().unwrap());
        launch.arg(&mut *out);
        const WARPS: u32 = 4;
        let config = LaunchConfig {
            grid_dim: (ntask.div_ceil(WARPS), 1, 1),
            block_dim: (32 * WARPS, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `check` bounds each side and the DP score arithmetic.
        // The trace offsets fit 30 bits and radii 8 bits. Each task
        // atomically reserves at most ceil((n+min(m,n+r))/16) tail words.
        // The sum plus the fixed result headers fits DP_RESULT_WORDS.
        unsafe { launch.launch(config) }?;
        let host = self.host_output.as_mut().unwrap().as_mut_slice()?;
        let header = 1 + 5 * tasks.len();
        // Prefetch a little tail data with the headers. Most short waves
        // finish with one download. Unusually long paths need the suffix.
        let first = words.min(header + 2 * tasks.len() + 128);
        stream.memcpy_dtoh(&out.slice(..first), &mut host[..first])?;
        stream.synchronize()?;
        let used = host[0] as usize;
        if used > words - header {
            bail!("invalid CUDA DP tail count; result discarded");
        }
        let end = header + used;
        if first < end {
            stream.memcpy_dtoh(&out.slice(first..end), &mut host[first..end])?;
            stream.synchronize()?;
        }
        unpack_sides(
            tasks,
            &host[1..header],
            &host[header..end],
            reward,
            bits,
            sides,
        )
    }
}

// Preserve deterministic, task-ordered payloads even when warps reserve
// device tail storage in a different order. Count gaps in the actual packed
// words to verify both spans without a second kernel and offset upload.
fn unpack_sides(
    tasks: &[DpTask],
    rows: &[u32],
    tail: &[u32],
    reward: i32,
    bits: &mut Vec<u8>,
    sides: &mut Vec<PackedSide>,
) -> Result<()> {
    if rows.len() != tasks.len() * 5 {
        bail!("invalid CUDA DP result count");
    }
    for (t, &[score, i, j, len, code]) in tasks.iter().zip(rows.as_chunks::<5>().0) {
        let (q, s, len) = (i as usize, j as usize, len as usize);
        if i > t.n
            || j > t.m
            || i.abs_diff(j) > t.radius
            || len < q.max(s)
            || len > q + s
            || u64::from(score) > u64::from(i.min(j)) * reward as u64
        {
            bail!("invalid CUDA DP result; result discarded");
        }
        let base = bits.len();
        if len > 16 && code == u32::MAX {
            if len != q || q != s || q != t.n.min(t.m) as usize || score != i * reward as u32 {
                bail!("invalid perfect CUDA extension; result discarded");
            }
            bits.resize(base + len.div_ceil(4), 0);
        } else if len != 0 {
            let ops = if len <= 16 {
                std::slice::from_ref(&code)
            } else {
                let start = code as usize;
                tail.get(start..)
                    .and_then(|s| s.get(..len.div_ceil(16)))
                    .context("invalid CUDA DP traceback offset")?
            };
            let (mut del, mut ins) = (0usize, 0usize);
            for &word in ops {
                let gap = (word >> 1) & 0x55555555;
                del += (gap & word).count_ones() as usize;
                ins += (gap & !word).count_ones() as usize;
                bits.extend_from_slice(&word.to_le_bytes());
            }
            if q + del != len || s + ins != len {
                bail!("inconsistent CUDA DP traceback; result discarded");
            }
            bits.truncate(base + len.div_ceil(4));
        }
        sides.push(PackedSide {
            q,
            s,
            score: i64::from(score),
            start: 4 * base,
            len,
        });
    }
    Ok(())
}

#[test]
fn dp_trace_offsets_and_bounds() {
    let task = DpTask {
        q_first: 0,
        s_first: 0,
        n: 64,
        m: 64,
        radius: 8,
        forward: true,
    };
    let unpack = |rows: &[u32], tail: &[u32]| {
        let mut bits = Vec::new();
        let mut sides = Vec::new();
        unpack_sides(&[task; 4], rows, tail, 2, &mut bits, &mut sides).map(|_| (bits, sides))
    };
    // A long tail in either warp order, 16 inline ops, and an implicit
    // equal run. Unused space in the tail may contain arbitrary words.
    let mut rows = [
        27,
        17,
        16,
        17,
        0,
        57,
        31,
        32,
        32,
        3,
        32,
        16,
        16,
        16,
        0,
        128,
        64,
        64,
        64,
        u32::MAX,
    ];
    let forward = unpack(&rows, &[0, 2, 0xdeadbeef, 3, 0]).unwrap();
    rows[4] = 2;
    rows[9] = 0;
    let reordered = unpack(&rows, &[3, 0, 0, 2]).unwrap();
    assert_eq!(forward, reordered);
    let (bits, sides) = reordered;
    assert_eq!(bits.len(), 33);
    assert_eq!((bits[4], bits[5]), (2, 3));
    assert_eq!(
        sides.iter().map(|s| s.start).collect::<Vec<_>>(),
        [0, 20, 52, 68]
    );
    assert!(unpack(&rows, &[3, 0, 0]).is_err());
    assert!(unpack(&rows, &[3, 0, 0, 3]).is_err());
    assert!(unpack(&rows[..19], &[3, 0, 0, 2]).is_err());
    for (index, invalid) in [
        (0, 33),
        (1, 65),
        (3, u32::MAX),
        (4, u32::MAX - 1),
        (15, 127),
    ] {
        let mut bad = rows;
        bad[index] = invalid;
        assert!(unpack(&bad, &[3, 0, 0, 2]).is_err());
    }
}
