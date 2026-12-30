//! Per-hit statistics for a fixed set of scoring systems.
//! Parameter tables and equations from NCBI BLAST (Tom Madden and colleagues,
//! public domain). These estimates do not imply that two searches find the same hits.
use crate::align::Scoring;
use anyhow::{bail, ensure, Result};
use std::f64::consts::{LOG10_E, LOG2_E};

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Estimate {
    pub bitscore: f64,
    pub evalue: f64,
    /// Remains finite for strong alignments whose E-value underflows.
    pub log10_evalue: f64,
}

impl Estimate {
    #[inline]
    fn new(nats: f64, log_e: f64) -> Self {
        Self {
            bitscore: nats * LOG2_E,
            evalue: log_e.exp(),
            log10_evalue: log_e * LOG10_E,
        }
    }
}

/// Build once per query length, then reuse for all matches on either strand.
#[derive(Clone, Copy, Debug)]
pub struct Nucleotide {
    lambda: f64,
    ln_k: f64,
    space: f64,
    log_scale: f64,
    mask: i64,
}

impl Nucleotide {
    /// Gap costs here are GPUBLAST's first-base and subsequent-base costs.
    pub fn new(
        scoring: Scoring,
        gapped: bool,
        query_len: usize,
        db_bases: u64,
        db_records: usize,
    ) -> Result<Self> {
        ensure!(
            query_len > 0 && db_records > 0 && db_bases >= db_records as u64,
            "E-values require a nonempty query and database"
        );
        let gaps = gapped.then_some((scoring.gap_open, scoring.gap_extend));
        // BLAST's 5+2*L and 2+L correspond to first-base charges of 7 and 3.
        let (lambda, k, slope, beta, even): (f64, f64, f64, f64, bool) =
            match (scoring.reward, scoring.penalty, gaps) {
                (2, 3, Some((7, 2))) => (0.625, 0.41, 0.8 / 0.625, -2.0, true),
                (1, 2, Some((3, 1))) => (1.29, 0.49, 1.4 / 1.29, -1.0, false),
                // NCBI uses ungapped parameters for these stringent gap costs.
                (1, 3, None | Some((7, 2))) => (
                    1.37406312246009,
                    0.710602795216363,
                    1.0 / 1.30724660390929,
                    0.0,
                    false,
                ),
                (2, 3, None) => (
                    0.633731443099174,
                    0.408145662544724,
                    1.0 / 0.91243839227971,
                    -2.0,
                    false,
                ),
                (1, 2, None) => (
                    1.33270576282382,
                    0.620991117264207,
                    1.0 / 1.12409184650115,
                    0.0,
                    false,
                ),
                _ => bail!("no E-value model for these scores; use a nucleotide task preset"),
            };
        let m = query_len as f64;
        let n = db_bases as f64;
        let count = db_records as f64;
        let offset = length_adjustment(m, n, count, k, slope, beta);
        let space = (m - offset) * (n - count * offset).max(1.0);
        let ln_k = k.ln();
        Ok(Self {
            lambda,
            ln_k,
            space,
            log_scale: space.ln() + ln_k,
            mask: if even { !1 } else { !0 },
        })
    }

    /// Return λ, ln(K) and whether to round scores down to even for E-values.
    pub fn parameters(self) -> (f64, f64, bool) {
        (self.lambda, self.ln_k, self.mask == !1)
    }

    pub fn effective_space(self) -> f64 {
        self.space
    }

    /// For +2/-3 gapped search only the E-value uses the even score.
    #[inline]
    pub fn estimate(self, score: i64) -> Estimate {
        Estimate::new(
            self.lambda * score as f64 - self.ln_k,
            self.log_scale - self.lambda * (score & self.mask) as f64,
        )
    }

    /// Smallest nonnegative raw score passing an inclusive E-value cutoff.
    /// Compute once per query so rejected hits need no exponentials.
    pub fn min_score(self, max_evalue: f64) -> Result<i64> {
        ensure!(
            max_evalue.is_finite() && max_evalue > 0.0,
            "maximum E-value must be finite and positive"
        );
        let step = if self.mask == !1 { 2 } else { 1 };
        let mut score =
            (((self.log_scale - max_evalue.ln()) / self.lambda).ceil() as i64).max(0) & self.mask;
        // Check the two neighbors against the same rounded f64 the caller gets.
        if self.estimate(score).evalue > max_evalue {
            score += step;
        } else if score >= step && self.estimate(score - step).evalue <= max_evalue {
            score -= step;
        }
        Ok(score)
    }
}

// BLAST_ComputeLengthAdjustment. Bound the fixed point by the database edge,
// then try its next integer to preserve BLAST's inclusive rounding convention.
fn length_adjustment(m: f64, n: f64, count: f64, k: f64, slope: f64, beta: f64) -> f64 {
    let c = n * m - m.max(n) / k;
    if c <= 0.0 {
        return 0.0;
    }
    let b = m * count + n;
    let mut hi = 2.0 * c / (b + (b * b - 4.0 * count * c).max(0.0).sqrt());
    let ln_k = k.ln();
    let update = |x: f64| slope * (ln_k + ((m - x) * (n - count * x)).ln()) + beta;
    let mut lo = 0.0;
    let mut x = 0.0;
    for i in 0..20 {
        let y = update(x);
        if y >= x {
            lo = x;
            if y - lo <= 1.0 {
                let next = lo.ceil();
                if next <= hi && update(next) >= next {
                    return next;
                }
                break;
            }
            if lo == hi {
                break;
            }
        } else {
            hi = x;
        }
        x = if (lo..=hi).contains(&y) {
            y
        } else if i == 0 {
            hi
        } else {
            0.5 * (lo + hi)
        };
    }
    lo.floor()
}

/// Spouge finite-size estimate for a single BLOSUM62 alignment costing 11+L
/// per gap. No composition adjustment, HSP linking or frame multiplicity factor.
/// Use the lengths of the compared frames. For a translated subject database
/// pass its total nucleotide length divided by three, rounded down.
///
/// # Panics
/// All three lengths must be positive.
pub fn blosum62(score: i64, query_aa: usize, subject_aa: usize, db_aa: u64) -> Estimate {
    assert!(query_aa != 0 && subject_aa != 0 && db_aa != 0);
    const LAMBDA: f64 = 0.267;
    const A: f64 = 1.9;
    const ALPHA: f64 = 42.6028;
    const SIGMA: f64 = 43.6362;
    const UNGAPPED_ALPHA: f64 = 4.96466;
    const TWO_G: f64 = 2.0 * (11.0 + 1.0);
    let y = score as f64;
    let mean = A * y + TWO_G * (0.7916 - A);
    let spread = |p: f64| (2.0 * p / LAMBDA).max(p * y + TWO_G * (UNGAPPED_ALPHA - p));
    let sd = spread(ALPHA).sqrt();
    let q = positive_part(query_aa as f64 - mean, sd);
    let s = if query_aa == subject_aa {
        q
    } else {
        positive_part(subject_aa as f64 - mean, sd)
    };
    let area = q.moment * s.moment + spread(SIGMA) * q.prob * s.prob;
    let nats = LAMBDA * y - 0.041_f64.ln();
    let log_e = (area * (db_aa as f64 / subject_aa as f64)).ln() + q.log_scale + s.log_scale - nats;
    Estimate::new(nats, log_e)
}

#[derive(Clone, Copy)]
struct PositivePart {
    prob: f64,
    moment: f64,
    log_scale: f64,
}

// For X ~ Normal(mean, sd²), return Pr(X>0) and E[max(X,0)]. Factor out
// the Gaussian density on the lower tail to avoid cancellation and underflow.
fn positive_part(mean: f64, sd: f64) -> PositivePart {
    let z = mean / sd;
    if z >= 8.3 {
        return PositivePart {
            prob: 1.0,
            moment: mean,
            log_scale: 0.0,
        };
    }
    let x = z.abs();
    let d = inverse_mills_correction(x);
    let log_pdf = -0.5 * x * x - 0.9189385332046728;
    if z < 0.0 {
        let prob = 1.0 / (x + d);
        PositivePart {
            prob,
            moment: sd * d * prob,
            log_scale: log_pdf,
        }
    } else {
        let pdf = log_pdf.exp();
        let prob = 1.0 - pdf / (x + d);
        PositivePart {
            prob,
            moment: mean * prob + sd * pdf,
            log_scale: 0.0,
        }
    }
}

// d(x) = φ(x)/Φ(-x) - x for x >= 0. Interpolate (3.5+x) d(x) at 25
// Chebyshev nodes after mapping [0,∞) to [1,-1). See scripts/test_evalue.py.
#[inline]
fn inverse_mills_correction(x: f64) -> f64 {
    const C: [f64; 25] = [
        1.759738854003898,
        1.02997838860964,
        0.21069624634471903,
        -0.15371368344046052,
        -0.10078958422629242,
        0.022180098764980533,
        0.03558751624229286,
        -0.0020298814592259345,
        -0.011862643731299742,
        -0.00027217041879341365,
        0.0038678025048975223,
        0.00020438887575739746,
        -0.0012316132803319325,
        -5.557632359379937e-05,
        0.00037620214935029327,
        4.402860429507267e-06,
        -0.00010708476428349528,
        3.5101896779162394e-06,
        2.7266847427647538e-05,
        -1.9286363957925366e-06,
        -5.821872955017586e-06,
        4.869914800107314e-07,
        9.20405180262174e-07,
        -5.460848199804058e-08,
        -7.921758935339038e-08,
    ];
    let scale = 1.0 / (3.5 + x);
    let t = (3.5 - x) * scale;
    let t2 = t * t;
    let mut even = C[24];
    let mut odd = 0.0;
    for i in (0..12).rev() {
        even = even * t2 + C[i * 2];
        odd = odd * t2 + C[i * 2 + 1];
    }
    (even + t * odd) * scale
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(task: &str, gapped: bool, query: usize, total: u64, count: usize) -> Nucleotide {
        let (reward, penalty, gap_open, gap_extend) = match task {
            "blastn" => (2, 3, 7, 2),
            "megablast" => (1, 2, 3, 1),
            "blastn-short" => (1, 3, 7, 2),
            _ => panic!("unexpected task {task}"),
        };
        let s = Scoring {
            reward,
            penalty,
            gap_open,
            gap_extend,
            x_drop: 20,
        };
        Nucleotide::new(s, gapped, query, total, count).unwrap()
    }

    fn compare(actual: Estimate, bits: f64, e: f64) {
        // BLAST+ JSON reports six significant digits and suppresses very small E.
        assert!(
            (actual.bitscore / bits - 1.0).abs() < 5.1e-6,
            "{actual:?} vs {bits}"
        );
        if e == 0.0 {
            assert!(actual.log10_evalue <= -180.0, "{actual:?} vs {e}");
        } else {
            assert!(
                (actual.evalue / e - 1.0).abs() < 5.1e-6,
                "{actual:?} vs {e}"
            );
        }
    }

    #[test]
    fn gap_charges_and_odd_scores() {
        let n = model("blastn", true, 78, 520, 4);
        assert_eq!(n.effective_space(), 32640.0);
        compare(n.estimate(95), 86.9463, 4.09009e-22);
        assert_eq!(n.estimate(94).evalue, n.estimate(95).evalue);
        assert_ne!(n.estimate(94).bitscore, n.estimate(95).bitscore);
        compare(
            model("blastn", false, 78, 520, 4).estimate(95),
            88.1496,
            9.95077e-23,
        );
        compare(
            model("megablast", true, 78, 520, 4).estimate(47),
            88.4997,
            7.63161e-23,
        );
        compare(
            model("blastn-short", true, 25, 520, 4).estimate(25),
            50.0517,
            8.07535e-12,
        );
    }

    #[test]
    fn rejects_invalid_models_lengths_and_cutoffs() {
        let s = Scoring::default();
        assert!(Nucleotide::new(s, true, 100, 1000, 5).is_err());
        for (m, n, count) in [(0, 2, 1), (2, 0, 1), (2, 10, 0), (2, 1, 2)] {
            assert!(Nucleotide::new(s, false, m, n, count).is_err());
        }
        let n = model("blastn", true, 1, 2, 2);
        assert_eq!(n.effective_space(), 2.0);
        for e in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
            assert!(n.min_score(e).is_err());
        }
    }

    #[test]
    fn inclusive_cutoffs_and_underflow() {
        for task in ["blastn", "megablast", "blastn-short"] {
            for gapped in [false, true] {
                let n = model(task, gapped, 3000, 119_667_750, 7);
                for score in 0..1500 {
                    let e = n.estimate(score).evalue;
                    if e == 0.0 {
                        break;
                    }
                    for cutoff in [e, e.next_up(), e.next_down()]
                        .into_iter()
                        .filter(|&x| x > 0.0)
                    {
                        let s = n.min_score(cutoff).unwrap();
                        assert!(n.estimate(s).evalue <= cutoff);
                        assert!(s == 0 || n.estimate(s - 1).evalue > cutoff);
                    }
                }
                let strong = n.estimate(10_000);
                assert_eq!(strong.evalue, 0.0);
                assert!(strong.log10_evalue.is_finite() && strong.log10_evalue < -300.0);
            }
        }
    }

    #[test]
    fn finite_size_and_database_scaling() {
        let short = blosum62(90, 16, 77, 680);
        let long = blosum62(90, 16, 234, 680);
        compare(short, 39.2762, 4.34269e-11);
        compare(long, 39.2762, 1.73715e-10);
        compare(blosum62(29, 84, 232, 680), 15.779, 0.606383);
        assert!((blosum62(90, 16, 77, 1360).evalue / short.evalue - 2.0).abs() < 1e-12);
        let strong = blosum62(100_000, 20_000, 20_000, 1_000_000);
        assert_eq!(strong.evalue, 0.0);
        assert!(strong.log10_evalue.is_finite() && strong.log10_evalue < -300.0);
    }
}
