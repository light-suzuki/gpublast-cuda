//! CUDA task presets with score-calibrated nucleotide statistics.
use crate::local::{self, Row};
use anyhow::{ensure, Result};
use gpublast_cuda::{
    align::Side,
    db,
    evalue::{Estimate, Nucleotide},
    fasta,
    search::{self, Options},
    seed::Strand,
    significance::Preset,
};
use std::{collections::HashMap, time::Instant};

#[derive(clap::Args, Debug)]
#[command(
    after_help = "Build a reference with: gpublast-cuda db build -i reference.fa -o genome.db\nUse -q queries.fa -d genome.db -e 1e-5 --outfmt 6. For exact NCBI E-values run BLAST+ separately."
)]
pub(crate) struct Args {
    #[command(flatten)]
    io: local::Args,
    /// Query orientations.
    #[arg(long, value_enum, default_value = "both", help_heading = "Alignment")]
    strand: Strand,
    /// Exact seed length. Defaults are blastn 11, megablast 28, blastn-short 7.
    #[arg(short = 'k', long, help_heading = "Alignment")]
    word_size: Option<usize>,
    /// Limit alignments per query/subject pair. 0 keeps all.
    #[arg(long, default_value_t = 0, help_heading = "Filters")]
    max_hsps: usize,
    /// Soft-mask low-complexity query words with the GPUBLAST DUST policy.
    #[arg(long, help_heading = "Alignment")]
    dust: bool,
    /// Exact seed frequency cap. 0 disables masking.
    #[arg(long, default_value_t = 0, help_heading = "Alignment")]
    max_word_occurrences: u64,
    /// Radius of the gapped extension in bases. Maximum 255.
    #[arg(long, default_value_t = 32, help_heading = "Alignment")]
    band_width: usize,
    /// Maximum bases on either side of a seed. Default 16384, adjusted for DP budget.
    #[arg(long, help_heading = "Alignment")]
    gapped_flank: Option<usize>,
    /// Minimum ungapped score to start extension. Use 0 for all anchors.
    #[arg(long, help_heading = "Alignment")]
    gapped_trigger: Option<i64>,
    /// Fail on more seeds before extension.
    #[arg(long, default_value_t = 200_000_000, help_heading = "Limits")]
    max_seeds: usize,
    /// Maximum seeds per extension batch.
    #[arg(long,default_value_t=search::SEED_BATCH,help_heading="Limits")]
    seed_batch: usize,
    /// Maximum DP cells per side of a seed.
    #[arg(long, default_value_t = 2_000_000, help_heading = "Limits")]
    max_dp_cells: usize,
}

impl Args {
    fn options(&self, task: Preset) -> Result<Options> {
        let short = matches!(task, Preset::BlastnShort);
        let mut o = Options {
            strand: self.strand,
            dust: self.dust,
            max_seeds: self.max_seeds,
            seed_batch: self.seed_batch,
            max_hits: self.io.max_hits,
            min_score: self.io.min_score.unwrap_or(if short { 9 } else { 20 }),
            min_identity: self.io.min_identity,
            min_coverage: self.io.min_coverage,
            gapped_trigger: self.gapped_trigger.unwrap_or(match task {
                Preset::Blastn => search::DEFAULT_GAPPED_TRIGGER,
                Preset::BlastnShort => 9,
                Preset::Megablast => 28,
            }),
            max_word_occurrences: (self.max_word_occurrences > 0)
                .then_some(self.max_word_occurrences),
            device: self.io.device,
            vram_bytes: self.io.vram_mib.map(|n| u64::from(n) << 20),
            ..Options::default()
        };
        task.apply(&mut o);
        o.word_size = self.word_size.unwrap_or(o.word_size);
        ensure!(
            self.band_width <= 255,
            "--band-width exceeds the CUDA limit of 255"
        );
        o.gapped.band = self.band_width;
        o.gapped.max_cells = self.max_dp_cells;
        o.gapped.flank = self
            .gapped_flank
            .unwrap_or_else(|| search::default_gapped_flank(self.band_width, self.max_dp_cells));
        let side = Side {
            q_first: 0,
            s_first: 0,
            forward: true,
            n: o.gapped.flank,
            m: o.gapped.flank,
            radius: self.band_width,
        };
        ensure!(
            side.fits_i32(o.scoring),
            "--gapped-flank exceeds the CUDA score range"
        );
        o.validate()?;
        Ok(o)
    }
}

// Sorted, adjacent scores frequently repeat. Reuse a dense table only if the
// interval is small compared with the number of hits that need statistics.
struct Estimates {
    model: Nucleotide,
    first: i64,
    values: Vec<Estimate>,
}

impl Estimates {
    fn new(model: Nucleotide, hits: &[search::Hit]) -> Self {
        let mut values = Vec::new();
        let first = hits.last().map_or(0, |h| h.score);
        if let Some(h) = hits.first() {
            let width = h.score - first + 1;
            if hits.len() >= 128 && width <= 4096 && width as usize <= hits.len() / 2 {
                values.extend((first..=h.score).map(|score| model.estimate(score)));
            }
        }
        Self {
            model,
            first,
            values,
        }
    }
    fn get(&self, score: i64) -> Estimate {
        self.values
            .get((score - self.first) as usize)
            .copied()
            .unwrap_or_else(|| self.model.estimate(score))
    }
}

pub(crate) fn run(a: Args, task: Preset) -> Result<()> {
    let start = Instant::now();
    a.io.check()?;
    let mut options = a.options(task)?;
    let warm = search::warm_up(&options);
    let db = db::load(&a.io.db)?;
    let queries = if a.io.query == std::path::Path::new("-") {
        let mut records = Vec::new();
        fasta::parse(std::io::stdin().lock(), |r| {
            records.push(r);
            Ok(())
        })?;
        records
    } else {
        fasta::read_all(&a.io.query)?
    };
    let max_span = options
        .gapped
        .flank
        .saturating_mul(2)
        .saturating_add(options.word_size);
    let out_of_range = queries
        .iter()
        .filter(|q| {
            q.sequence.len() < options.word_size
                || 100.0 * (max_span as f64) / (q.sequence.len() as f64) < options.min_coverage
        })
        .count();
    if out_of_range > 0 {
        eprintln!("warning: {out_of_range} queries cannot meet the seed or coverage requirement. Check -k, --gapped-flank and --min-coverage.");
    }
    let mut by_length = HashMap::new();
    let mut parameters = HashMap::with_capacity(queries.len());
    let mut least = i64::MAX;
    for q in &queries {
        let len = q.sequence.len();
        use std::collections::hash_map::Entry;
        let p = match by_length.entry(len) {
            Entry::Occupied(x) => *x.get(),
            Entry::Vacant(x) => {
                let model = Nucleotide::new(
                    options.scoring,
                    true,
                    len,
                    db.manifest.total_bases,
                    db.manifest.sequences.len(),
                )?;
                let cutoff =
                    a.io.evalue
                        .map(|e| model.min_score(e))
                        .transpose()?
                        .unwrap_or(0)
                        .max(options.min_score);
                *x.insert((model, cutoff))
            }
        };
        least = least.min(p.1);
        parameters.insert(q.id.as_str(), p);
    }
    // Prune before hit allocation. Per-query cutoffs below still apply to mixed lengths.
    options.min_score = least;
    let setup_seconds = start.elapsed().as_secs_f64();
    let mut result = search::run_warm(&db, &queries, &options, &warm)?;
    ensure!(
        result.stats.device_init_seconds.is_some()
            && result.stats.anchor_backend == "cuda"
            && result.stats.dp_cpu_fallback == Some(0),
        "CUDA scan, anchor selection and extension required"
    );
    ensure!(
        !result.stats.truncated,
        "hit limit exceeded, increase --max-hits or restrict the search"
    );
    let post = Instant::now();
    let mut rows = Vec::new();
    let mut table_hits = 0usize;
    let mut suppressed = 0usize;
    for group in result.hits.chunk_by_mut(|l, r| l.query_id == r.query_id) {
        let (model, min) = parameters[group[0].query_id.as_str()];
        let count = group.partition_point(|h| h.score >= min);
        let hits = &mut group[..count];
        let stats = Estimates::new(model, hits);
        let mut subjects = HashMap::<String, usize>::new();
        for h in hits {
            if a.io.max_target_seqs > 0
                && subjects.len() >= a.io.max_target_seqs
                && !subjects.contains_key(h.subject_id.as_str())
            {
                suppressed += 1;
                continue;
            }
            if a.io.max_target_seqs > 0 || a.max_hsps > 0 {
                if let Some(count) = subjects.get_mut(&h.subject_id) {
                    if a.max_hsps > 0 && *count >= a.max_hsps {
                        suppressed += 1;
                        continue;
                    }
                    *count += 1;
                } else {
                    subjects.insert(h.subject_id.clone(), 1);
                }
            }
            table_hits += usize::from(!stats.values.is_empty());
            rows.push(Row {
                qseqid: std::mem::take(&mut h.query_id),
                sseqid: std::mem::take(&mut h.subject_id),
                pident: h.pident,
                length: h.length,
                mismatch: h.mismatch,
                gapopen: h.gapopen,
                qstart: h.qstart,
                qend: h.qend,
                sstart: h.sstart,
                send: h.send,
                estimate: stats.get(h.score),
                score: h.score,
                qframe: 1,
                sframe: if h.strand == '+' { 1 } else { -1 },
                qcovhsp: h.qcov,
                cigar: std::mem::take(&mut h.cigar),
            });
        }
    }
    let name = match task {
        Preset::Blastn => "blastn",
        Preset::BlastnShort => "blastn-short",
        Preset::Megablast => "megablast",
    };
    let report = serde_json::json!({
        "task":name, "word_size":options.word_size,"min_score":options.min_score,"gapped_trigger":options.gapped_trigger,
        "model":"nucleotide-gapped","evalue_backend":"rust","evalue_table_hits":table_hits,
        "queries_out_of_range":out_of_range,
        "max_hsps":a.max_hsps,"suppressed_by_limits":suppressed,
        "setup_seconds":setup_seconds, "postprocess_seconds":post.elapsed().as_secs_f64(),"search":result.stats,
    });
    a.io.save(&rows, report, start)
}
