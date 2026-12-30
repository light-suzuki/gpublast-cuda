//! GPBLAA01 stores CUDA residue bytes followed by a compact record index.
//! Frame boundaries are derived from input lengths, never read as pointers.
use super::sequence::{self, Catalog, Frame, SYMBOLS};
use anyhow::{ensure, Context, Result};
use gpublast_cuda::seed::Strand;
use std::{
    collections::HashSet,
    fs::File,
    io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};

const MAGIC: &[u8; 8] = b"GPBLAA01";
const HEADER: usize = 96;
const MAX_INDEX: usize = 256 << 20;
const MAX_ID: usize = 1 << 20;
const MAX_RECORDS: usize = 1 << 23;
const MAX_FRAMES: usize = 1 << 24;
const MAX_RESIDUES: usize = i32::MAX as usize;

fn kind(dna: bool) -> &'static str {
    if dna {
        "translated"
    } else {
        "protein"
    }
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= MAX_ID && !id.chars().any(|c| c.is_control() || c.is_whitespace())
}

fn index_hash(header: &[u8; HEADER], index: &[u8]) -> blake3::Hash {
    blake3::Hasher::new()
        .update(&header[..64])
        .update(index)
        .finalize()
}

fn number(bytes: &[u8]) -> usize {
    u32::from_le_bytes(bytes[..4].try_into().expect("four-byte field")) as usize
}

#[derive(Default, Debug)]
struct Layout {
    dna: bool,
    records: usize,
    index_len: usize,
    residues: usize,
    frames: usize,
}

impl Layout {
    fn header(&self, index: &[u8], payload_hash: blake3::Hash) -> [u8; HEADER] {
        let mut header = [0; HEADER];
        header[..8].copy_from_slice(MAGIC);
        for (slot, value) in header[8..28].as_chunks_mut::<4>().0.iter_mut().zip([
            if self.dna { 2 } else { 1 },
            self.records,
            self.index_len,
            self.residues,
            self.frames,
        ]) {
            *slot = (value as u32).to_le_bytes();
        }
        header[32..64].copy_from_slice(payload_hash.as_bytes());
        let digest = index_hash(&header, index);
        header[64..].copy_from_slice(digest.as_bytes());
        header
    }

    fn parse(header: &[u8; HEADER], file_len: u64) -> Result<Self> {
        ensure!(
            &header[..8] == MAGIC,
            "unsupported GPUBLAST protein DB format or version"
        );
        let db_type = number(&header[8..]);
        ensure!(
            matches!(db_type, 1 | 2) && number(&header[28..]) == 0,
            "invalid GPUBLAST protein DB type or flags"
        );
        let layout = Self {
            dna: db_type == 2,
            records: number(&header[12..]),
            index_len: number(&header[16..]),
            residues: number(&header[20..]),
            frames: number(&header[24..]),
        };
        ensure!(
            (1..=MAX_RECORDS).contains(&layout.records)
                && (layout.records..=MAX_FRAMES).contains(&layout.frames)
                && (layout.frames..=MAX_RESIDUES).contains(&layout.residues)
                && (9 * layout.records..=MAX_INDEX).contains(&layout.index_len),
            "invalid or oversized protein DB dimensions"
        );
        ensure!(
            file_len == HEADER as u64 + layout.residues as u64 + layout.index_len as u64,
            "protein DB size does not match header"
        );
        Ok(layout)
    }
}

/// Stream one frame at a time. A failed build cannot replace an existing DB.
pub(crate) fn build(input: &Path, output: &Path, translated: bool) -> Result<()> {
    crate::validate_outputs([&Some(output.to_owned())])?;
    ensure!(
        open_packed(input)?.is_none(),
        "db build expects a FASTA input, received a prebuilt database"
    );
    let mut tmp = tempfile::NamedTempFile::new_in(crate::output_parent(output))?;
    let mut layout = Layout {
        dna: translated,
        ..Default::default()
    };
    let mut index = Vec::new();
    let mut payload_hash = blake3::Hasher::new();
    let mut scratch = Vec::new();
    let all = sequence::frames(translated, Strand::Both)?;
    {
        let mut out = BufWriter::with_capacity(256 << 10, tmp.as_file_mut());
        out.write_all(&[0; HEADER])?;
        sequence::visit(input, translated, |record| {
            let id = record.id;
            ensure!(valid_id(&id), "invalid or oversized protein DB identifier");
            let len = record.sequence.len();
            ensure!(
                len <= u32::MAX as usize,
                "record too long for the protein DB"
            );
            let bytes = id.len() + 8;
            ensure!(
                layout.records < MAX_RECORDS && bytes <= MAX_INDEX - index.len(),
                "protein DB index too large, split the input"
            );
            index.try_reserve(bytes)?;
            index.extend_from_slice(&(len as u32).to_le_bytes());
            index.extend_from_slice(&(id.len() as u32).to_le_bytes());
            index.extend_from_slice(id.as_bytes());
            layout.records += 1;
            for &frame in all {
                let n = sequence::frame_len(len, frame);
                if n == 0 {
                    continue;
                }
                ensure!(
                    layout.frames < MAX_FRAMES && n <= MAX_RESIDUES - layout.residues,
                    "protein DB exceeds the frame or CUDA residue limit, split the input"
                );
                scratch.clear();
                sequence::encode(&record.sequence, frame, &mut scratch)?;
                out.write_all(&scratch)?;
                payload_hash.update(&scratch);
                layout.frames += 1;
                layout.residues += n;
            }
            Ok(())
        })?;
        layout.index_len = index.len();
        out.write_all(&index)?;
        out.flush()?;
    }
    tmp.rewind()?;
    tmp.write_all(&layout.header(&index, payload_hash.finalize()))?;
    tmp.as_file().sync_all()?;
    tmp.persist_noclobber(output).map_err(|e| e.error)?;
    println!(
        "built {}: {} DB, {} sequences, {} frames, {} encoded residues",
        output.display(),
        kind(translated),
        layout.records,
        layout.frames,
        layout.residues
    );
    Ok(())
}

fn decode_index(index: &[u8], layout: &Layout, strand: Strand, keep: bool) -> Result<Catalog> {
    let all = sequence::frames(layout.dna, Strand::Both)?;
    let selected = sequence::frames(layout.dna, strand)?;
    let mut catalog = Catalog::default();
    let mut names = HashSet::new();
    let mut input = index;
    let (mut frames, mut residues, mut offset) = (0usize, 0usize, 0usize);
    for record in 0..layout.records {
        let (fields, tail) = input
            .split_at_checked(8)
            .context("truncated protein DB record")?;
        let len = number(fields);
        let (id, rest) = tail
            .split_at_checked(number(&fields[4..]))
            .context("invalid protein DB ID length")?;
        let id = std::str::from_utf8(id).context("invalid protein DB identifier encoding")?;
        names.try_reserve(1)?;
        ensure!(
            valid_id(id) && names.insert(id),
            "invalid or duplicate protein DB identifier"
        );
        ensure!(
            len >= if layout.dna { 3 } else { 1 },
            "invalid protein DB record length"
        );
        input = rest;
        catalog.aa += len as u64;
        if keep {
            catalog.names.try_reserve(1)?;
            catalog.lengths.try_reserve(1)?;
            catalog.names.push(id.to_owned());
            catalog.lengths.push(len);
        }
        for &frame in all {
            let n = sequence::frame_len(len, frame);
            if n == 0 {
                continue;
            }
            ensure!(
                frames < layout.frames && n <= layout.residues - residues,
                "invalid protein DB frame boundary"
            );
            frames += 1;
            residues += n;
            if keep && selected.contains(&frame) {
                catalog.frames.try_reserve(1)?;
                catalog.frames.push(Frame {
                    record,
                    offset,
                    len: n,
                    frame,
                });
                offset += n;
            }
        }
    }
    ensure!(
        input.is_empty() && frames == layout.frames && residues == layout.residues,
        "protein DB index and encoded frame lengths disagree"
    );
    if layout.dna {
        catalog.aa /= 3;
    }
    Ok(catalog)
}

// The verifier and the search reader validate the same bytes, including the
// unselected strand. Only a search retains a copy of the selected frames.
fn load(mut file: File, expected: Option<bool>, strand: Strand) -> Result<(Layout, Catalog)> {
    let mut header = [0u8; HEADER];
    file.read_exact(&mut header)
        .context("incomplete protein DB header")?;
    let layout = Layout::parse(&header, file.metadata()?.len())?;
    if let Some(dna) = expected {
        ensure!(
            layout.dna == dna,
            "expected a {} DB, received a {} DB",
            kind(dna),
            kind(layout.dna)
        );
    }
    let mut catalog = {
        file.seek(SeekFrom::Start(HEADER as u64 + layout.residues as u64))?;
        let mut index = Vec::new();
        index.try_reserve_exact(layout.index_len)?;
        (&mut file)
            .take(layout.index_len as u64)
            .read_to_end(&mut index)?;
        ensure!(
            index.len() == layout.index_len
                && index_hash(&header, &index).as_bytes() == &header[64..],
            "protein DB index checksum mismatch"
        );
        decode_index(&index, &layout, strand, expected.is_some())?
    };
    file.seek(SeekFrom::Start(HEADER as u64))?;
    let mut input = BufReader::with_capacity(1 << 20, file);
    let mut hash = blake3::Hasher::new();
    let selected = catalog.frames.iter().map(|f| f.len).sum::<usize>();
    catalog.encoded.try_reserve_exact(selected)?;
    let mut read = |mut n: usize, retain: bool| -> Result<()> {
        while n > 0 {
            let available = input.fill_buf()?;
            ensure!(!available.is_empty(), "truncated protein DB payload");
            let block = &available[..available.len().min(n)];
            ensure!(
                block.iter().all(|&code| (code as usize) < SYMBOLS.len()
                    && (!layout.dna || !matches!(code, 20..=22))),
                "invalid protein DB residue code"
            );
            hash.update(block);
            if retain {
                catalog.encoded.extend_from_slice(block);
            }
            let count = block.len();
            n -= count;
            input.consume(count);
        }
        Ok(())
    };
    if expected.is_none() || matches!(strand, Strand::Both) {
        read(layout.residues, expected.is_some())?;
    } else {
        let plus = matches!(strand, Strand::Plus);
        for &len in &catalog.lengths {
            // Across three frames, a strand contains one residue per codon start.
            read(len - 2, plus)?;
            read(len - 2, !plus)?;
        }
    }
    ensure!(
        catalog.encoded.len() == selected && hash.finalize().as_bytes() == &header[32..64],
        "protein DB payload checksum mismatch"
    );
    Ok((layout, catalog))
}

pub(super) fn load_subjects(file: File, dna: bool, strand: Strand) -> Result<Catalog> {
    Ok(load(file, Some(dna), strand)?.1)
}

pub(super) fn open_packed(path: &Path) -> Result<Option<File>> {
    let meta = path
        .metadata()
        .with_context(|| format!("cannot open {}", path.display()))?;
    ensure!(
        !meta.is_dir(),
        "expected a FASTA or GPUBLAST protein DB file, received a directory"
    );
    // Only inspect seekable inputs. Leave a stream untouched for the FASTA reader.
    if !meta.is_file() {
        return Ok(None);
    }
    let mut file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut prefix = [0u8; 8];
    let mut n = 0;
    while n < prefix.len() {
        let read = file.read(&mut prefix[n..])?;
        if read == 0 {
            break;
        }
        n += read;
    }
    if &prefix == MAGIC {
        file.rewind()?;
        return Ok(Some(file));
    }
    let prefix = &prefix[..n];
    ensure!(
        prefix.starts_with(&[0x1f, 0x8b])
            || prefix.starts_with(b"\xef\xbb\xbf")
            || prefix
                .iter()
                .copied()
                .find(|b| !b.is_ascii_whitespace())
                .is_none_or(|b| b == b'>'),
        "expected FASTA, gzip FASTA or a GPUBLAST protein or translated DB file"
    );
    Ok(None)
}

/// The existing nucleotide DB directory handler remains responsible for directories.
pub(crate) fn info(path: &Path) -> Result<bool> {
    if path.is_dir() {
        return Ok(false);
    }
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let (layout, catalog) = load(file, None, Strand::Both)?;
    println!("format: gpublast-protein-db v1\ntype: {}\nsequences: {}\nframes: {}\nencoded residues: {}\ndatabase aa: {}\nintegrity: structure OK; checksums verified",
        kind(layout.dna), layout.records, layout.frames, layout.residues, catalog.aa);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::{write::GzEncoder, Compression};
    use std::fs;

    fn compare(input: &[u8], dna: bool) {
        let dir = tempfile::tempdir().unwrap();
        let raw = dir.path().join("subject.fa");
        let gzip = dir.path().join("compressed");
        let pack = dir.path().join("subject.gp");
        fs::write(&raw, input).unwrap();
        let mut compressed = Vec::new();
        for part in input.chunks(input.len().div_ceil(2)) {
            let mut encoder = GzEncoder::new(&mut compressed, Compression::fast());
            encoder.write_all(part).unwrap();
            encoder.finish().unwrap();
        }
        fs::write(&gzip, compressed).unwrap();
        build(&gzip, &pack, dna).unwrap();
        assert!(info(&pack).unwrap());
        assert!(!info(dir.path()).unwrap());
        assert!(Catalog::read(&pack, dna, Strand::Both).is_err());
        assert!(Catalog::read_subjects(&pack, !dna, Strand::Both).is_err());
        for strand in [Strand::Both, Strand::Plus, Strand::Minus] {
            if !dna && !matches!(strand, Strand::Both) {
                assert!(Catalog::read_subjects(&pack, dna, strand).is_err());
                continue;
            }
            let expected = Catalog::read(&raw, dna, strand).unwrap();
            for path in [&gzip, &pack] {
                let actual = Catalog::read_subjects(path, dna, strand).unwrap();
                assert_eq!(actual.names, expected.names);
                assert_eq!(actual.lengths, expected.lengths);
                assert_eq!(actual.frames, expected.frames);
                assert_eq!(actual.encoded, expected.encoded);
                assert_eq!(actual.aa, expected.aa);
                let mut end = 0;
                for frame in &actual.frames {
                    assert_eq!(frame.offset, end);
                    assert!(frame.len > 0);
                    let len = actual.lengths[frame.record];
                    let (a, b) = frame.coords(len, 0, frame.len);
                    assert!(a.min(b) >= 1 && a.max(b) <= len);
                    end += frame.len;
                }
                assert_eq!(end, actual.encoded.len());
            }
        }
    }

    #[test]
    fn protein_round_trip() {
        compare(
            ">p2 with description\nabcdefghijklmnoPQRSTUVWXYZ*\n>p_β\nM\n".as_bytes(),
            false,
        );
    }

    #[test]
    fn all_frame_offsets_including_short_and_ambiguous_records() {
        let mut dna = String::new();
        for n in 3..=17 {
            dna.push_str(&format!(">r{n}\n{}\n", &"aCgTUryNATGTAgCTC"[..n]));
        }
        compare(dna.as_bytes(), true);
    }

    #[test]
    fn selected_strands_across_buffer_boundaries() {
        let dna = format!(">a\n{}\n>b\nATGCTA\n", "ACGTN".repeat(105_001));
        compare(dna.as_bytes(), true);
    }

    // Construct checksummed files independently of FASTA validation. Invalid
    // identifiers, dimensions and symbols must fail even with valid hashes.
    fn image(dna: bool, records: &[(u32, &[u8])], frames: usize, residues: &[u8]) -> File {
        let mut index = Vec::new();
        for &(len, id) in records {
            index.extend_from_slice(&len.to_le_bytes());
            index.extend_from_slice(&(id.len() as u32).to_le_bytes());
            index.extend_from_slice(id);
        }
        let layout = Layout {
            dna,
            records: records.len(),
            index_len: index.len(),
            residues: residues.len(),
            frames,
        };
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(&layout.header(&index, blake3::hash(residues)))
            .unwrap();
        file.write_all(residues).unwrap();
        file.write_all(&index).unwrap();
        file.rewind().unwrap();
        file
    }

    #[test]
    fn invalid_ids_records_and_symbols_are_rejected_with_valid_checksums() {
        for id in [&b""[..], b"a", b"X Y", b"x\x00", b"\xff"] {
            let file = image(false, &[(1, b"a"), (1, id)], 2, &[1, 2]);
            assert!(load(file, Some(false), Strand::Both).is_err());
        }
        for len in [0, 1, 3, u32::MAX] {
            let file = image(false, &[(len, b"a")], 1, &[1, 2]);
            assert!(load(file, Some(false), Strand::Both).is_err());
        }
        for code in [25, 255] {
            let file = image(false, &[(1, b"a")], 1, &[code]);
            assert!(load(file, None, Strand::Both).is_err());
        }
        let file = image(true, &[(3, b"a")], 2, &[1, 20]);
        assert!(load(file, Some(true), Strand::Plus).is_err());
        let file = image(true, &[(4, b"a")], 3, &[1; 4]);
        assert!(load(file, Some(true), Strand::Minus).is_err());
        let file = image(true, &[(3, b"a")], 2, &[1; 4]);
        assert!(load(file, None, Strand::Both).is_err());
    }

    #[test]
    fn impossible_headers_fail_before_index_allocations() {
        let good = Layout {
            dna: false,
            records: 1,
            index_len: 9,
            residues: 1,
            frames: 1,
        };
        let size = (HEADER + 10) as u64;
        let header = good.header(&[0; 9], blake3::hash(&[0]));
        assert!(Layout::parse(&header, size).is_ok());
        for offset in [8, 12, 16, 20, 24, 28] {
            let mut corrupt = header;
            corrupt[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            let fake_size =
                HEADER as u64 + number(&corrupt[16..]) as u64 + number(&corrupt[20..]) as u64;
            assert!(Layout::parse(&corrupt, fake_size).is_err());
        }
        assert!(Layout::parse(&header, size + 1).is_err());
    }
}
