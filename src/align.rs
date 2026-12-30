use crate::{
    db::{decode_base, Database},
    seed::Seed,
};
use anyhow::{bail, Context, Result};

#[derive(Debug, Clone, Copy)]
pub struct Scoring {
    pub reward: i64,
    pub penalty: i64,
    pub gap_open: i64,
    pub gap_extend: i64,
    pub x_drop: i64,
}

impl Default for Scoring {
    fn default() -> Self {
        Self {
            reward: 2,
            penalty: 3,
            gap_open: 5,
            gap_extend: 2,
            x_drop: 20,
        }
    }
}

impl Scoring {
    pub fn validate(self) -> Result<()> {
        for value in [self.reward, self.penalty, self.gap_open, self.gap_extend] {
            if !(1..=1_000_000).contains(&value) {
                bail!("scoring magnitudes must be in 1..=1000000");
            }
        }
        if !(0..=1_000_000).contains(&self.x_drop) {
            bail!("x-drop must be in 0..=1000000");
        }
        Ok(())
    }

    fn pair(self, a: u8, b: u8) -> i64 {
        if a < 4 && a == b {
            self.reward
        } else {
            -self.penalty
        }
    }
}

#[derive(Debug, Clone)]
pub struct Alignment {
    pub q0: usize,
    pub q1: usize,
    pub s0: u64,
    pub s1: u64,
    pub score: i64,
    /// Extended CIGAR operations in oriented-query order. I consumes query.
    pub ops: Vec<u8>,
}

fn xdrop<I: Iterator<Item = (u8, u8)>>(pairs: I, scoring: Scoring) -> (usize, i64) {
    let mut score = 0i64;
    let mut best = 0i64;
    let mut length = 0usize;
    for (i, (a, b)) in pairs.enumerate() {
        score += scoring.pair(a, b);
        if score > best {
            best = score;
            length = i + 1;
        }
        if best - score > scoring.x_drop {
            break;
        }
    }
    (length, best)
}

/// The seed is an exact match. The gapped prefilter needs neither an edit
/// script nor a second pass over the matched bases.
pub(crate) fn ungapped_bounds(
    db: &Database,
    q: &[u8],
    seed: Seed,
    k: usize,
    scoring: Scoring,
) -> (usize, usize, i64) {
    let s = &db.manifest.sequences[seed.subject];
    let left_n = seed.q0.min(seed.s0.min(usize::MAX as u64) as usize);
    let (left, left_score) = xdrop(
        (0..left_n).map(|i| {
            (
                q[seed.q0 - i - 1],
                decode_base(db, s.offset + seed.s0 - i as u64 - 1).unwrap_or(4),
            )
        }),
        scoring,
    );
    let right_n = (q.len() - seed.q0 - k)
        .min((s.length - seed.s0 - k as u64).min(usize::MAX as u64) as usize);
    let (right, right_score) = xdrop(
        (0..right_n).map(|i| {
            (
                q[seed.q0 + k + i],
                decode_base(db, s.offset + seed.s0 + k as u64 + i as u64).unwrap_or(4),
            )
        }),
        scoring,
    );
    (
        seed.q0 - left,
        seed.q0 + k + right,
        left_score + k as i64 * scoring.reward + right_score,
    )
}

/// Every stored DP value is a real score or NEG plus/minus a drift, both
/// bounded in magnitude by B = (rows + columns + 2) x the largest unit score;
/// the deletion scan's intermediates add at most 2B more. In i32 the sentinel
/// is -2^30; requiring B < 2^23 keeps every sentinel-derived stored value
/// below -2^30 + 2^23 < -10^9 (so it never wins a comparison with a real
/// value and never passes the X-drop test, whose threshold is >= -10^9) and
/// every intermediate far from overflow, exactly as in i64.
pub(crate) fn fits_i32(n: usize, m: usize, scoring: Scoring) -> bool {
    let unit = scoring
        .reward
        .max(scoring.penalty)
        .max(scoring.gap_open)
        .max(scoring.gap_extend);
    (n as i128 + m as i128 + 2) * i128::from(unit) < (1 << 23)
}

#[derive(Debug, Clone, Copy)]
pub struct GappedOptions {
    pub band: usize,
    pub flank: usize,
    pub max_cells: usize,
    /// Stop a DP side once a full row is more than this below its best score.
    /// `None` computes the whole flank (the 0.2 behaviour).
    pub x_drop: Option<i64>,
}

/// One side of a seed-anchored gapped extension, read outward from the seed:
/// query base `t` (0-based) is oriented-query position `q_first ± t` and
/// subject base `t` is DB position `s_first ± t` (`+` when `forward`). An
/// empty side (`n == 0` or `m == 0`) extends by nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Side {
    pub q_first: usize,
    pub s_first: u64,
    pub forward: bool,
    /// Query and subject bases available to this side.
    pub n: usize,
    pub m: usize,
    /// Band radius, clipped to max(n, m); clipping never changes the result
    /// because |i - j| <= max(n, m) holds for every cell.
    pub radius: usize,
}

impl Side {
    pub fn is_empty(&self) -> bool {
        self.n == 0 || self.m == 0
    }

    pub fn width(&self) -> usize {
        2 * self.radius + 1
    }

    /// Whether the DP runs in i32 (see `fits_i32`); the CUDA kernel only
    /// implements that path.
    pub fn fits_i32(&self, scoring: Scoring) -> bool {
        fits_i32(self.n, self.m, scoring)
    }
}

/// Select both flanks of a seed after checking the DP cell budget.
pub fn gapped_sides(
    db: &Database,
    q_len: usize,
    seed: Seed,
    k: usize,
    options: GappedOptions,
) -> Result<[Side; 2]> {
    let s = &db.manifest.sequences[seed.subject];
    let left_query_len = seed.q0.min(options.flank);
    let right_query_len = (q_len - seed.q0 - k).min(options.flank);
    let radius = options.band.min(options.flank);
    let max_rows = left_query_len
        .max(right_query_len)
        .checked_add(1)
        .context("DP rows overflow")?;
    let width = radius
        .checked_mul(2)
        .and_then(|x| x.checked_add(1))
        .context("DP band overflow")?;
    if max_rows
        .checked_mul(width)
        .is_none_or(|cells| cells > options.max_cells)
    {
        bail!("gapped extension exceeds --max-dp-cells before allocation");
    }
    let left_m =
        seed.s0
            .min(options.flank.min(left_query_len.saturating_add(radius)) as u64) as usize;
    let right_m = (s.length - seed.s0 - k as u64)
        .min(options.flank.min(right_query_len.saturating_add(radius)) as u64)
        as usize;
    let side = |q_first, s_first, forward, n: usize, m: usize| Side {
        q_first,
        s_first,
        forward,
        n,
        m,
        radius: radius.min(n.max(m)),
    };
    Ok([
        side(
            seed.q0.saturating_sub(1),
            (s.offset + seed.s0).saturating_sub(1),
            false,
            left_query_len,
            left_m,
        ),
        side(
            seed.q0 + k,
            s.offset + seed.s0 + k as u64,
            true,
            right_query_len,
            right_m,
        ),
    ])
}

/// One flank returned by CUDA, with the operations stored in traceback order.
#[derive(Debug, Clone, Copy)]
pub struct SideView<'a> {
    pub q: usize,
    pub s: usize,
    pub score: i64,
    bits: &'a [u8],
    start: usize,
    len: usize,
}

impl SideView<'_> {
    pub(crate) fn empty() -> Self {
        Self {
            q: 0,
            s: 0,
            score: 0,
            bits: &[],
            start: 0,
            len: 0,
        }
    }
    fn append_to(self, out: &mut Vec<u8>, reversed: bool) {
        const CODES: &[u8; 4] = b"=XID";
        let at = |x: usize| {
            let x = self.start + x;
            CODES[((self.bits[x / 4] >> (2 * (x % 4))) & 3) as usize]
        };
        if reversed {
            out.extend((0..self.len).rev().map(at));
        } else {
            out.extend((0..self.len).map(at));
        }
    }
}

/// A side result inside `SideResults`: `len` 2-bit codes from code
/// `start` of `bits`, inward.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedSide {
    pub q: usize,
    pub s: usize,
    pub score: i64,
    pub start: usize,
    pub len: usize,
}

/// Packed traceback data for a single CUDA batch, in task order.
#[derive(Debug)]
pub struct SideResults {
    pub(crate) bits: Vec<u8>,
    pub(crate) sides: Vec<PackedSide>,
}

impl SideResults {
    pub fn len(&self) -> usize {
        self.sides.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sides.is_empty()
    }

    pub fn view(&self, i: usize) -> SideView<'_> {
        let p = self.sides[i];
        SideView {
            q: p.q,
            s: p.s,
            score: p.score,
            bits: &self.bits,
            start: p.start,
            len: p.len,
        }
    }
}

/// The alignment made of a left side, the seed word and a right side.
pub fn join_views(
    seed: Seed,
    k: usize,
    scoring: Scoring,
    left: SideView,
    right: SideView,
) -> Alignment {
    let score = left.score + right.score + k as i64 * scoring.reward;
    let mut ops = Vec::with_capacity(left.len + k + right.len);
    // CUDA traceback runs from the end of each flank back to its seed.
    left.append_to(&mut ops, false);
    ops.extend(std::iter::repeat_n(b'=', k));
    right.append_to(&mut ops, true);
    Alignment {
        q0: seed.q0 - left.q,
        q1: seed.q0 + k + right.q,
        s0: seed.s0 - left.s as u64,
        s1: seed.s0 + k as u64 + right.s as u64,
        score,
        ops,
    }
}
