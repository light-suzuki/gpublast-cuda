use crate::fasta::{encode_base, for_each_record};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashSet,
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
};

pub const FORMAT_NAME: &str = "gpublast-db";
pub const FORMAT_VERSION: u32 = 2;
const MANIFEST: &str = "manifest.json";
const SEQ2: &str = "sequences.2bit";
const AMB: &str = "ambiguity.bitset";
const SOFT: &str = "lowercase.bitset";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SequenceMeta {
    pub id: String,
    pub description: String,
    pub offset: u64,
    pub length: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Checksums {
    pub sequences_blake3: String,
    pub ambiguity_blake3: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lowercase_blake3: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub format: String,
    pub version: u32,
    pub total_bases: u64,
    pub sequence_count: usize,
    pub sequences: Vec<SequenceMeta>,
    #[serde(default)]
    pub notes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checksums: Option<Checksums>,
}

#[derive(Debug)]
pub struct Database {
    pub manifest: Manifest,
    pub packed: Vec<u8>,
    pub ambiguity: Vec<u8>,
    /// None on v1, whose input case was discarded.
    pub lowercase: Option<Vec<u8>>,
}

struct PackedWriters {
    seq: BufWriter<File>,
    amb: BufWriter<File>,
    soft: BufWriter<File>,
    seq_byte: u8,
    amb_byte: u8,
    soft_byte: u8,
    total: u64,
}

impl PackedWriters {
    fn push(&mut self, raw: u8) -> Result<()> {
        let code = encode_base(raw);
        self.seq_byte |= code.unwrap_or(0) << (6 - 2 * (self.total % 4));
        if code.is_none() {
            self.amb_byte |= 1 << (7 - (self.total % 8));
        }
        if raw.is_ascii_lowercase() {
            self.soft_byte |= 1 << (7 - (self.total % 8));
        }
        self.total = self
            .total
            .checked_add(1)
            .context("database length overflow")?;
        if self.total.is_multiple_of(4) {
            self.seq.write_all(&[self.seq_byte])?;
            self.seq_byte = 0;
        }
        if self.total.is_multiple_of(8) {
            self.amb.write_all(&[self.amb_byte])?;
            self.amb_byte = 0;
            self.soft.write_all(&[self.soft_byte])?;
            self.soft_byte = 0;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<u64> {
        if !self.total.is_multiple_of(4) {
            self.seq.write_all(&[self.seq_byte])?;
        }
        if !self.total.is_multiple_of(8) {
            self.amb.write_all(&[self.amb_byte])?;
            self.soft.write_all(&[self.soft_byte])?;
        }
        self.seq.flush()?;
        self.amb.flush()?;
        self.soft.flush()?;
        self.seq.get_ref().sync_all()?;
        self.amb.get_ref().sync_all()?;
        self.soft.get_ref().sync_all()?;
        Ok(self.total)
    }
}

fn hash_file(path: &Path) -> Result<String> {
    let mut input = BufReader::new(File::open(path)?);
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = input.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().to_hex().to_string())
}

/// Claims a new directory without overwriting, and publishes the manifest last.
/// Failed builds remove only the directory successfully created by this call.
pub fn build(input: &Path, output: &Path) -> Result<Manifest> {
    fs::create_dir(output)
        .with_context(|| format!("cannot create new DB directory {}", output.display()))?;
    let result = build_inner(input, output);
    if result.is_err() {
        let _ = fs::remove_dir_all(output);
    }
    result
}

fn build_inner(input: &Path, output: &Path) -> Result<Manifest> {
    let mut writers = PackedWriters {
        seq: BufWriter::new(File::create(output.join(SEQ2))?),
        amb: BufWriter::new(File::create(output.join(AMB))?),
        soft: BufWriter::new(File::create(output.join(SOFT))?),
        seq_byte: 0,
        amb_byte: 0,
        soft_byte: 0,
        total: 0,
    };
    let mut sequences = Vec::new();
    for_each_record(input, |record| {
        let offset = writers.total;
        let length = record.sequence.len() as u64;
        for base in record.sequence {
            writers.push(base)?;
        }
        sequences.push(SequenceMeta {
            id: record.id,
            description: record.description,
            offset,
            length,
        });
        Ok(())
    })?;
    let total_bases = writers.finish()?;
    let manifest = Manifest {
        format: FORMAT_NAME.into(),
        version: FORMAT_VERSION,
        total_bases,
        sequence_count: sequences.len(),
        sequences,
        notes: vec![
            "Case retained. U normalizes to T, ambiguity is non-seeding and exports as N.".into(),
        ],
        checksums: Some(Checksums {
            sequences_blake3: hash_file(&output.join(SEQ2))?,
            ambiguity_blake3: hash_file(&output.join(AMB))?,
            lowercase_blake3: Some(hash_file(&output.join(SOFT))?),
        }),
    };
    let mut file = BufWriter::new(File::create(output.join("manifest.json.tmp"))?);
    serde_json::to_writer_pretty(&mut file, &manifest)?;
    file.write_all(b"\n")?;
    file.flush()?;
    file.get_ref().sync_all()?;
    drop(file);
    fs::rename(output.join("manifest.json.tmp"), output.join(MANIFEST))?;
    Ok(manifest)
}

pub fn validate_manifest(m: &Manifest) -> Result<()> {
    if m.format != FORMAT_NAME || !matches!(m.version, 1 | FORMAT_VERSION) {
        bail!("unsupported database format: {} v{}", m.format, m.version);
    }
    if m.version == 2
        && m.checksums
            .as_ref()
            .and_then(|c| c.lowercase_blake3.as_ref())
            .is_none()
    {
        bail!("missing v2 lowercase checksum");
    }
    if m.total_bases == 0 || m.sequences.is_empty() || m.sequence_count != m.sequences.len() {
        bail!("invalid sequence count or empty database");
    }
    let mut next = 0u64;
    let mut ids = HashSet::new();
    for s in &m.sequences {
        if s.id.is_empty() || s.id.chars().any(char::is_whitespace) || !ids.insert(&s.id) {
            bail!("invalid or duplicate sequence identifier");
        }
        if (s.description.contains('\n') || s.description.contains('\r'))
            || s.length == 0
            || s.offset != next
        {
            bail!("invalid sequence boundary or description for {}", s.id);
        }
        next = next
            .checked_add(s.length)
            .context("sequence coordinate overflow")?;
    }
    if next != m.total_bases {
        bail!("sequence lengths do not match total_bases");
    }
    Ok(())
}

/// The validated manifest of the DB at `root`, without its sequences.
pub fn load_manifest(root: &Path) -> Result<Manifest> {
    let file = File::open(root.join(MANIFEST)).context("missing DB manifest; incomplete build?")?;
    let manifest: Manifest = serde_json::from_reader(BufReader::new(file))?;
    validate_manifest(&manifest)?;
    Ok(manifest)
}

pub fn load(root: &Path) -> Result<Database> {
    let manifest = load_manifest(root)?;
    let expected_seq = manifest.total_bases.div_ceil(4);
    let expected_amb = manifest.total_bases.div_ceil(8);
    if fs::metadata(root.join(SEQ2))?.len() != expected_seq
        || fs::metadata(root.join(AMB))?.len() != expected_amb
        || (manifest.version == 2 && fs::metadata(root.join(SOFT))?.len() != expected_amb)
    {
        bail!("database payload size does not match manifest");
    }
    usize::try_from(expected_seq).context("database exceeds host address space")?;
    let packed = fs::read(root.join(SEQ2))?;
    let ambiguity = fs::read(root.join(AMB))?;
    let lowercase = (manifest.version == 2)
        .then(|| fs::read(root.join(SOFT)))
        .transpose()?;
    if let Some(c) = &manifest.checksums {
        if blake3::hash(&packed).to_hex().as_str() != c.sequences_blake3
            || blake3::hash(&ambiguity).to_hex().as_str() != c.ambiguity_blake3
            || lowercase.as_ref().is_some_and(|bits| {
                Some(blake3::hash(bits).to_hex().as_str()) != c.lowercase_blake3.as_deref()
            })
        {
            bail!("database checksum mismatch; rebuild or restore the database");
        }
    }
    Ok(Database {
        manifest,
        packed,
        ambiguity,
        lowercase,
    })
}

pub fn decode_base(db: &Database, pos: u64) -> Option<u8> {
    decode_with_mask(db, pos, &db.ambiguity)
}

pub(crate) fn decode_with_mask(db: &Database, pos: u64, mask: &[u8]) -> Option<u8> {
    if pos >= db.manifest.total_bases || bit_set(mask, pos) {
        return None;
    }
    db.packed
        .get((pos / 4) as usize)
        .map(|b| (b >> (6 - 2 * (pos % 4))) & 3)
}

pub fn is_ambiguous(db: &Database, pos: u64) -> bool {
    bit_set(&db.ambiguity, pos)
}

fn bit_set(bits: &[u8], pos: u64) -> bool {
    bits.get((pos / 8) as usize)
        .is_none_or(|b| ((b >> (7 - pos % 8)) & 1) != 0)
}

pub fn export_fasta(root: &Path, output: &Path, width: usize) -> Result<()> {
    if width == 0 {
        bail!("line width must be greater than zero");
    }
    let db = load(root)?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    {
        let mut out = BufWriter::new(tmp.as_file_mut());
        for s in &db.manifest.sequences {
            writeln!(
                out,
                ">{}{}{}",
                s.id,
                if s.description.is_empty() { "" } else { " " },
                s.description
            )?;
            for i in 0..s.length {
                let pos = s.offset + i;
                let mut base = b"ACGTN"[decode_base(&db, pos).unwrap_or(4) as usize];
                if db.lowercase.as_ref().is_some_and(|bits| bit_set(bits, pos)) {
                    base.make_ascii_lowercase();
                }
                out.write_all(&[base])?;
                if (i + 1).is_multiple_of(width as u64) {
                    out.write_all(b"\n")?;
                }
            }
            if !s.length.is_multiple_of(width as u64) {
                out.write_all(b"\n")?;
            }
        }
        out.flush()?;
    }
    tmp.persist_noclobber(output).map_err(|e| e.error)?;
    Ok(())
}
