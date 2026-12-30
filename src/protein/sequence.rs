//! BLOSUM62 data from NCBI BLAST+ 2.12.0, data/BLOSUM62 (half-bit scale).
use anyhow::{ensure, Context, Result};
use gpublast_cuda::{
    fasta::{self, Alphabet, FastaRecord},
    seed::Strand,
};
use std::path::Path;

pub(super) const SYMBOLS: &[u8; 25] = b"ARNDCQEGHILKMFPSTWYVBJZX*";
#[rustfmt::skip]
pub(super) const MATRIX:[i8;625]=[
     4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0, -2, -1, -1, -1, -4,
    -1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3, -1, -2,  0, -1, -4,
    -2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3,  4, -3,  0, -1, -4,
    -2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3,  4, -3,  1, -1, -4,
     0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1, -3, -1, -3, -1, -4,
    -1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2,  0, -2,  4, -1, -4,
    -1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2,  1, -3,  4, -1, -4,
     0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3, -1, -4, -2, -1, -4,
    -2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3,  0, -3,  0, -1, -4,
    -1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3, -3,  3, -3, -1, -4,
    -1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1, -4,  3, -3, -1, -4,
    -1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2,  0, -3,  1, -1, -4,
    -1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1, -3,  2, -1, -1, -4,
    -2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1, -3,  0, -3, -1, -4,
    -1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2, -2, -3, -1, -1, -4,
     1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2,  0, -2,  0, -1, -4,
     0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0, -1, -1, -1, -1, -4,
    -3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3, -4, -2, -2, -1, -4,
    -2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1, -3, -1, -2, -1, -4,
     0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4, -3,  2, -2, -1, -4,
    -2, -1,  4,  4, -3,  0,  1, -1,  0, -3, -4,  0, -3, -3, -2,  0, -1, -4, -3, -3,  4, -3,  0, -1, -4,
    -1, -2, -3, -3, -1, -2, -3, -4, -3,  3,  3, -3,  2,  0, -3, -2, -1, -2, -1,  2, -3,  3, -3, -1, -4,
    -1,  0,  0,  1, -3,  4,  4, -2,  0, -3, -3,  1, -1, -3, -1,  0, -1, -2, -2, -2,  0, -3,  4, -1, -4,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -4,
    -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4,  1,
];

const fn indices() -> [u8; 256] {
    let mut table = [23; 256];
    let mut i = 0;
    while i < 25 {
        table[SYMBOLS[i] as usize] = i as u8;
        i += 1;
    }
    table
}

const CODE: [u8; 256] = indices();
// NCBI translation table 1, with codons ordered T,C,A,G.
const TRANSLATION: &[u8; 64] = b"FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG";

fn translate(dna: &[u8], frame: i8, out: &mut Vec<u8>) {
    let start = (frame.unsigned_abs() - 1) as usize;
    let base = |i: usize| {
        let b = if frame > 0 {
            dna[i]
        } else {
            dna[dna.len() - 1 - i]
        };
        let v = match b.to_ascii_uppercase() {
            b'T' | b'U' => 0,
            b'C' => 1,
            b'A' => 2,
            b'G' => 3,
            _ => return 4,
        };
        if frame < 0 {
            v ^ 2
        } else {
            v
        }
    };
    for i in (start..dna.len().saturating_sub(2)).step_by(3) {
        let (x, y, z) = (base(i), base(i + 1), base(i + 2));
        let aa = if x | y | z < 4 {
            TRANSLATION[x * 16 + y * 4 + z]
        } else {
            b'X'
        };
        out.push(CODE[aa as usize]);
    }
}

pub(super) fn frames(dna: bool, strand: Strand) -> Result<&'static [i8]> {
    Ok(match (dna, strand) {
        (false, Strand::Both) => &[0],
        (false, _) => anyhow::bail!("strand selection requires a translated nucleotide input"),
        (true, Strand::Plus) => &[1, 2, 3],
        (true, Strand::Minus) => &[-1, -2, -3],
        (true, Strand::Both) => &[1, 2, 3, -1, -2, -3],
    })
}

pub(super) fn frame_len(len: usize, frame: i8) -> usize {
    if frame == 0 {
        len
    } else {
        len.saturating_sub(frame.unsigned_abs() as usize - 1) / 3
    }
}

fn check_length(r: &FastaRecord, dna: bool) -> Result<()> {
    ensure!(
        !dna || r.sequence.len() >= 3,
        "{} needs at least one complete codon",
        r.id
    );
    Ok(())
}

pub(super) fn visit(
    path: &Path,
    dna: bool,
    mut accept: impl FnMut(FastaRecord) -> Result<()>,
) -> Result<()> {
    let alphabet = if dna {
        Alphabet::Nucleotide
    } else {
        Alphabet::Protein
    };
    fasta::for_each_sequence(path, alphabet, |r| {
        check_length(&r, dna)?;
        accept(r)
    })
}

pub(super) fn encode(seq: &[u8], frame: i8, out: &mut Vec<u8>) -> Result<()> {
    let n = frame_len(seq.len(), frame);
    let end = out.len().checked_add(n).context("residue count overflow")?;
    ensure!(
        end <= i32::MAX as usize,
        "encoded FASTA exceeds 2^31-1 residues; split the input"
    );
    out.try_reserve(n)
        .context("not enough memory for encoded residues")?;
    if frame == 0 {
        out.extend(seq.iter().map(|a| CODE[a.to_ascii_uppercase() as usize]));
    } else {
        translate(seq, frame, out);
    }
    ensure!(out.len() == end, "encoded frame length mismatch");
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Frame {
    pub record: usize,
    pub offset: usize,
    pub len: usize,
    pub frame: i8,
}

impl Frame {
    /// Half-open amino-acid interval to one-based inclusive input coordinates.
    pub fn coords(self, len: usize, start: usize, end: usize) -> (usize, usize) {
        let offset = self.frame.unsigned_abs().saturating_sub(1) as usize;
        match self.frame {
            0 => (start + 1, end),
            f if f > 0 => (offset + start * 3 + 1, offset + end * 3),
            _ => (len - offset - start * 3, len - offset - end * 3 + 1),
        }
    }
}

#[derive(Default)]
pub(super) struct Catalog {
    pub names: Vec<String>,
    pub lengths: Vec<usize>,
    pub frames: Vec<Frame>,
    pub encoded: Vec<u8>,
    pub aa: u64,
}

impl Catalog {
    pub fn read_subjects(path: &Path, dna: bool, strand: Strand) -> Result<Self> {
        match super::database::open_packed(path)? {
            Some(file) => super::database::load_subjects(file, dna, strand),
            None => Self::read_fasta(path, dna, strand),
        }
    }

    pub fn read(path: &Path, dna: bool, strand: Strand) -> Result<Self> {
        ensure!(
            super::database::open_packed(path)?.is_none(),
            "prebuilt databases are supported only for -d, use FASTA for -q"
        );
        Self::read_fasta(path, dna, strand)
    }

    fn read_fasta(path: &Path, dna: bool, strand: Strand) -> Result<Self> {
        let mut c = Self::default();
        let frames = frames(dna, strand)?;
        visit(path, dna, |r| c.push(r.id, &r.sequence, frames))?;
        Ok(c.finish(dna))
    }

    fn push(&mut self, id: String, sequence: &[u8], frames: &[i8]) -> Result<()> {
        let record = self.names.len();
        self.names.push(id);
        self.lengths.push(sequence.len());
        for &frame in frames {
            let offset = self.encoded.len();
            encode(sequence, frame, &mut self.encoded)?;
            let len = self.encoded.len() - offset;
            if len > 0 {
                self.frames.push(Frame {
                    record,
                    offset,
                    len,
                    frame,
                });
            }
        }
        Ok(())
    }

    fn finish(mut self, dna: bool) -> Self {
        self.aa = self.lengths.iter().map(|&l| l as u64).sum::<u64>() / if dna { 3 } else { 1 };
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_table_and_coordinates() {
        let mut data = vec![];
        translate(b"ATGGACTAANNT", 1, &mut data);
        translate(b"TTAGTCCAT", -1, &mut data);
        assert_eq!(
            data.iter()
                .map(|&a| SYMBOLS[a as usize])
                .collect::<Vec<_>>(),
            b"MD*XMD*"
        );
        let mut f = Frame {
            record: 0,
            offset: 0,
            len: 10,
            frame: 2,
        };
        assert_eq!(f.coords(33, 2, 7), (8, 22));
        f.frame = -2;
        assert_eq!(f.coords(33, 2, 7), (26, 12));
    }
}
