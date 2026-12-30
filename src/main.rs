mod doctor;
mod local;
mod nucleotide;
mod protein;
use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use gpublast_cuda::{db, significance::Preset};
use std::{
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
};

#[derive(Parser, Debug)]
#[command(
    name = "gpublast-cuda",
    version,
    about = "Nucleotide, protein and translated searches on NVIDIA GPUs"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Build or inspect nucleotide, protein and pretranslated databases.
    Db(DbArgs),
    /// CUDA local nucleotide search with 11-base seeds and gapped statistics.
    Blastn(Box<nucleotide::Args>),
    /// CUDA search for highly similar DNA, with 28-base seeds.
    Megablast(Box<nucleotide::Args>),
    /// CUDA search for short DNA, with 7-base seeds.
    BlastnShort(Box<nucleotide::Args>),
    /// Align protein queries to a protein FASTA with CUDA Smith-Waterman.
    Blastp(Box<protein::Args>),
    /// Translate DNA queries in six frames and search a protein FASTA.
    Blastx(Box<protein::Args>),
    /// Search translated nucleotide subjects with protein queries.
    Tblastn(Box<protein::Args>),
    /// Search all translated query and subject frame pairs on CUDA.
    Tblastx(Box<protein::Args>),
    /// Check the CUDA driver, GPU memory and PCIe link, optionally time a transfer.
    Doctor(doctor::Args),
}

#[derive(Args, Debug)]
struct DbArgs {
    #[command(subcommand)]
    command: DbCommand,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum DbType {
    #[value(alias = "nucl", alias = "nuc")]
    Nucleotide,
    #[value(alias = "prot")]
    Protein,
    Translated,
}

#[derive(Subcommand, Debug)]
enum DbCommand {
    /// Pack nucleotide FASTA, encode proteins or translate DNA in six frames.
    Build {
        /// Protein and translated databases are single files. Nucleotide uses a directory.
        #[arg(long = "type", value_enum, default_value = "nucleotide")]
        kind: DbType,
        #[arg(short, long)]
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
    },
    Info {
        #[arg(short, long)]
        db: PathBuf,
    },
    /// Validate sequence boundaries, payload sizes, and available BLAKE3 checksums.
    Verify {
        #[arg(short, long)]
        db: PathBuf,
    },
    /// Export a packed nucleotide database as FASTA.
    ExportFasta {
        #[arg(short, long)]
        db: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value_t = 80)]
        line_width: usize,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Db(args) => run_db(args.command),
        Command::Blastn(args) => nucleotide::run(*args, Preset::Blastn),
        Command::Megablast(args) => nucleotide::run(*args, Preset::Megablast),
        Command::BlastnShort(args) => nucleotide::run(*args, Preset::BlastnShort),
        Command::Blastp(args) => protein::run(*args, protein::Task::Blastp),
        Command::Blastx(args) => protein::run(*args, protein::Task::Blastx),
        Command::Tblastn(args) => protein::run(*args, protein::Task::Tblastn),
        Command::Tblastx(args) => protein::run(*args, protein::Task::Tblastx),
        Command::Doctor(args) => doctor::run(args),
    }
}

fn run_db(command: DbCommand) -> Result<()> {
    match command {
        DbCommand::Build {
            kind,
            input,
            output,
        } => {
            if !matches!(kind, DbType::Nucleotide) {
                return protein::build(&input, &output, matches!(kind, DbType::Translated));
            }
            let m = db::build(&input, &output)?;
            println!(
                "built {}: {} sequences, {} bases",
                output.display(),
                m.sequence_count,
                m.total_bases
            );
        }
        DbCommand::Info { db: root } | DbCommand::Verify { db: root } => {
            if protein::info(&root)? {
                return Ok(());
            }
            let d = db::load(&root)?;
            println!(
                "format: {} v{}\nsequences: {}\nbases: {}\n2-bit bytes: {}\nambiguity bytes: {}",
                d.manifest.format,
                d.manifest.version,
                d.manifest.sequence_count,
                d.manifest.total_bases,
                d.packed.len(),
                d.ambiguity.len()
            );
            if let Some(bits) = &d.lowercase {
                println!("lowercase bytes: {}", bits.len());
            }
            println!(
                "integrity: structure OK; checksums {}",
                if d.manifest.checksums.is_some() {
                    "verified"
                } else {
                    "not present (legacy v1 DB)"
                }
            );
        }
        DbCommand::ExportFasta {
            db,
            output,
            line_width,
        } => db::export_fasta(&db, &output, line_width)?,
    }
    Ok(())
}

fn output_parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn validate_outputs<const N: usize>(outputs: [&Option<PathBuf>; N]) -> Result<()> {
    let mut seen = Vec::new();
    for path in outputs.into_iter().flatten() {
        match path.symlink_metadata() {
            Ok(_) => bail!("output already exists: {}", path.display()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).with_context(|| format!("invalid output: {}", path.display())),
        }
        let parent = output_parent(path)
            .canonicalize()
            .with_context(|| format!("invalid output directory for {}", path.display()))?;
        let name = path.file_name().context("output file name required")?;
        let dest = parent.join(name);
        #[cfg(windows)]
        let dest = dest.as_os_str().to_ascii_lowercase();
        if seen.contains(&dest) {
            bail!("output files must be different: {}", path.display());
        }
        seen.push(dest);
    }
    Ok(())
}

fn write_new<F: FnOnce(&mut dyn Write) -> Result<()>>(path: &Path, f: F) -> Result<()> {
    let mut tmp = tempfile::NamedTempFile::new_in(output_parent(path))?;
    {
        let mut out = BufWriter::new(tmp.as_file_mut());
        f(&mut out)?;
        out.flush()?;
    }
    tmp.persist_noclobber(path).map_err(|e| e.error)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn only_diagnostics_databases_and_cuda_tasks_are_exposed() {
        let app = Cli::command();
        app.clone().debug_assert();
        let names: Vec<_> = app.get_subcommands().map(|cmd| cmd.get_name()).collect();
        assert_eq!(
            names,
            [
                "db",
                "blastn",
                "megablast",
                "blastn-short",
                "blastp",
                "blastx",
                "tblastn",
                "tblastx",
                "doctor"
            ]
        );
        for task in names[1..8].iter().copied() {
            let args = [
                "gpublast-cuda",
                task,
                "-q",
                "q.fa",
                "-d",
                "ref",
                "--outfmt",
                "6",
            ];
            Cli::try_parse_from(args).unwrap();
            for flags in [["--backend", "cpu"], ["--gapped-dp", "cpu"]] {
                assert!(Cli::try_parse_from(args.into_iter().chain(flags)).is_err());
            }
        }
    }

    #[test]
    fn new_outputs_must_be_distinct_and_unused() {
        let dir = tempfile::tempdir().unwrap();
        let out = Some(dir.path().join("results.tsv"));
        let stats = Some(dir.path().join("stats.json"));
        validate_outputs([&out, &stats]).unwrap();
        assert!(validate_outputs([&out, &out]).is_err());
        let path = out.as_deref().unwrap();
        write_new(path, |w| Ok(w.write_all(b"original")?)).unwrap();
        assert!(validate_outputs([&out, &stats]).is_err());
        assert!(write_new(path, |w| Ok(w.write_all(b"new")?)).is_err());
        assert_eq!(std::fs::read(path).unwrap(), b"original");
    }
}
