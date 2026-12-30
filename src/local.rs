//! Shared input, filtering and output contract for the named CUDA searches.
use anyhow::{ensure, Result};
use gpublast_cuda::evalue::Estimate;
use serde::Serialize;
use std::{
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(clap::Args, Debug)]
#[group(id = "SearchIo")]
pub(crate) struct Args {
    /// Query FASTA, optionally gzip compressed.
    #[arg(short, long, value_name = "FASTA")]
    pub query: PathBuf,
    /// GPUBLAST database. Protein searches also accept subject FASTA directly.
    #[arg(short, long, visible_alias = "subject")]
    pub db: PathBuf,
    /// New output path. Omit or use - for stdout.
    #[arg(short, long)]
    pub out: Option<PathBuf>,
    /// tsv includes a header and extra columns. 6 gives twelve columns without a header.
    #[arg(long, visible_alias = "format", value_enum, default_value = "tsv")]
    pub outfmt: Format,
    /// Write timing, counts and GPU information to a new JSON file.
    #[arg(long)]
    pub stats: Option<PathBuf>,

    /// Maximum E-value, inclusive. Omit to keep all hits passing the other filters.
    #[arg(
        short = 'e',
        long,
        visible_alias = "max-evalue",
        help_heading = "Filters"
    )]
    pub evalue: Option<f64>,
    /// Minimum raw alignment score. Defaults depend on the task.
    #[arg(long, help_heading = "Filters")]
    pub min_score: Option<i64>,
    /// Minimum percent identity in the alignment.
    #[arg(long, default_value_t = 0.0, help_heading = "Filters")]
    pub min_identity: f64,
    /// Minimum percent of the original query covered by one alignment.
    #[arg(long, default_value_t = 0.0, help_heading = "Filters")]
    pub min_coverage: f64,
    /// Maximum distinct subjects per query, ranked by raw score. 0 means all.
    #[arg(short = 'N', long, default_value_t = 50, help_heading = "Filters")]
    pub max_target_seqs: usize,
    /// Fail if more than this many hits are materialized. Never truncate silently.
    #[arg(long, default_value_t = 1_000_000, help_heading = "Limits")]
    pub max_hits: usize,
    /// CUDA device ordinal. Search requires CUDA.
    #[arg(long, default_value_t = 0, help_heading = "Resources")]
    pub device: usize,
    /// Limit estimated GPU buffer use in MiB.
    #[arg(long, help_heading = "Resources")]
    pub vram_mib: Option<u32>,
    /// Threads for preparation and output. 0 uses the available processors.
    #[arg(short = 't', long, default_value_t = 0, help_heading = "Resources")]
    pub threads: usize,
}

#[derive(Debug, Clone, Copy, clap::ValueEnum)]
pub(crate) enum Format {
    Tsv,
    #[value(name = "6")]
    Six,
    Json,
}

#[derive(Debug, Serialize)]
pub(crate) struct Row {
    pub qseqid: String,
    pub sseqid: String,
    pub pident: f64,
    pub length: usize,
    pub mismatch: usize,
    pub gapopen: usize,
    pub qstart: usize,
    pub qend: usize,
    pub sstart: u64,
    pub send: u64,
    #[serde(flatten)]
    pub estimate: Estimate,
    pub score: i64,
    pub qframe: i8,
    pub sframe: i8,
    pub qcovhsp: f64,
    pub cigar: String,
}

impl Args {
    pub fn check(&self) -> Result<()> {
        ensure!(
            self.evalue.is_none_or(|x| x.is_finite() && x > 0.),
            "--evalue must be finite and positive"
        );
        ensure!(
            self.min_score.is_none_or(|x| x >= 0),
            "--min-score cannot be negative"
        );
        ensure!(
            (0.0..=100.0).contains(&self.min_identity),
            "--min-identity must be in 0..=100"
        );
        ensure!(
            (0.0..=100.0).contains(&self.min_coverage),
            "--min-coverage must be in 0..=100"
        );
        ensure!(self.max_hits > 0, "--max-hits must be positive");
        ensure!(self.vram_mib != Some(0), "--vram-mib must be positive");
        ensure!(
            self.stats.as_deref() != Some(Path::new("-")),
            "--stats needs a new file path"
        );
        let out = self.out.clone().filter(|p| p != Path::new("-"));
        crate::validate_outputs([&out, &self.stats])?;
        rayon::ThreadPoolBuilder::new()
            .num_threads(self.threads)
            .build_global()?;
        Ok(())
    }

    pub fn save(&self, rows: &[Row], mut stats: serde_json::Value, start: Instant) -> Result<()> {
        ensure!(
            rows.len() <= self.max_hits,
            "too many alignments for --max-hits"
        );
        let write_rows = |out: &mut dyn Write| -> Result<()> {
            if matches!(self.outfmt, Format::Json) {
                serde_json::to_writer(&mut *out, rows)?;
                writeln!(out)?;
                return Ok(());
            }
            if matches!(self.outfmt, Format::Tsv) {
                writeln!(out,"qseqid\tsseqid\tpident\tlength\tmismatch\tgapopen\tqstart\tqend\tsstart\tsend\tevalue\tbitscore\tscore\tqframe\tsframe\tqcovhsp\tcigar\tlog10_evalue")?;
            }
            for h in rows {
                write!(
                    out,
                    "{}\t{}\t{:.6}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.10e}\t{:.8}",
                    h.qseqid,
                    h.sseqid,
                    h.pident,
                    h.length,
                    h.mismatch,
                    h.gapopen,
                    h.qstart,
                    h.qend,
                    h.sstart,
                    h.send,
                    h.estimate.evalue,
                    h.estimate.bitscore
                )?;
                if matches!(self.outfmt, Format::Tsv) {
                    write!(
                        out,
                        "\t{}\t{}\t{}\t{:.6}\t{}\t{:.10}",
                        h.score, h.qframe, h.sframe, h.qcovhsp, h.cigar, h.estimate.log10_evalue
                    )?;
                }
                writeln!(out)?;
            }
            Ok(())
        };
        match self.out.as_deref() {
            Some(path) if path != Path::new("-") => crate::write_new(path, write_rows)?,
            _ => {
                let mut out = BufWriter::new(io::stdout().lock());
                write_rows(&mut out)?;
                out.flush()?;
            }
        }
        if let Some(path) = &self.stats {
            stats["version"] = env!("CARGO_PKG_VERSION").into();
            stats["backend"] = "cuda".into();
            stats["device"] = self.device.into();
            stats["embedded_ptx"] = cfg!(embedded_ptx).into();
            stats["emitted_hits"] = rows.len().into();
            stats["total_seconds"] = start.elapsed().as_secs_f64().into();
            stats["max_target_seqs"] = self.max_target_seqs.into();
            stats["max_evalue"] = self.evalue.into();
            crate::write_new(path, |out| Ok(serde_json::to_writer_pretty(out, &stats)?))?;
        }
        Ok(())
    }
}
