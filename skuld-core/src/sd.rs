//! Shine-Dalgarno bins and finders (spec 03 §3.5-3.6) and the non-SD motif search (spec 03 §3.10).

use crate::node::Motif;
use crate::params::Params;
use crate::seq::word;

/// (motif label, spacer label) per bin, as printed.
pub const BIN_LABELS: [(&str, &str); 28] = [
    ("None", "None"),
    ("GGA/GAG/AGG", "3-4bp"),
    ("3Base/5BMM", "13-15bp"),
    ("4Base/6BMM", "13-15bp"),
    ("AGxAG", "11-12bp"),
    ("AGxAG", "3-4bp"),
    ("GGA/GAG/AGG", "11-12bp"),
    ("GGxGG", "11-12bp"),
    ("GGxGG", "3-4bp"),
    ("AGxAG", "5-10bp"),
    ("AGGAG(G)/GGAGG", "13-15bp"),
    ("AGGA/GGAG/GAGG", "3-4bp"),
    ("AGGA/GGAG/GAGG", "11-12bp"),
    ("GGA/GAG/AGG", "5-10bp"),
    ("GGxGG", "5-10bp"),
    ("AGGA", "5-10bp"),
    ("GGAG/GAGG", "5-10bp"),
    ("AGxAGG/AGGxGG", "11-12bp"),
    ("AGxAGG/AGGxGG", "3-4bp"),
    ("AGxAGG/AGGxGG", "5-10bp"),
    ("AGGAG/GGAGG", "11-12bp"),
    ("AGGAG", "3-4bp"),
    ("AGGAG", "5-10bp"),
    ("GGAGG", "3-4bp"),
    ("GGAGG", "5-10bp"),
    ("AGGAGG", "11-12bp"),
    ("AGGAGG", "3-4bp"),
    ("AGGAGG", "5-10bp"),
];

/// Template AGGAGG: true where the template expects A.
const TEMPLATE_A: [bool; 6] = [true, false, false, true, false, false];

fn exact_bin(cur: i32, class: u8) -> Option<usize> {
    Some(match (cur, class) {
        (6, 2) => 1,
        (6, 3) => 2,
        (8, 3) | (9, 3) => 3,
        (6, 1) => 6,
        (11, 3) | (12, 3) | (14, 3) => 10,
        (8, 2) | (9, 2) => 11,
        (8, 1) | (9, 1) => 12,
        (6, 0) => 13,
        (8, 0) => 15,
        (9, 0) => 16,
        (11, 2) | (12, 2) => 20,
        (11, 1) => 21,
        (11, 0) => 22,
        (12, 1) => 23,
        (12, 0) => 24,
        (14, 2) => 25,
        (14, 1) => 26,
        (14, 0) => 27,
        _ => return None,
    })
}

fn mismatch_bin(cur: i32, class: u8) -> Option<usize> {
    Some(match (cur, class) {
        (6, 3) | (7, 3) => 2,
        (9, 3) => 3,
        (6, 2) => 4,
        (6, 1) => 5,
        (6, 0) => 9,
        (7, 2) => 7,
        (7, 1) => 8,
        (7, 0) => 14,
        (9, 2) => 17,
        (9, 1) => 18,
        (9, 0) => 19,
        _ => return None,
    })
}

/// Pick between incumbent m and candidate c by (weight, bin) lexicographically.
#[inline]
fn better(rbs_wt: &[f64; 28], m: usize, c: usize) -> usize {
    if rbs_wt[c] < rbs_wt[m] || (rbs_wt[c] == rbs_wt[m] && c < m) { m } else { c }
}

/// The two finders at one window position. `s` is the start's own strand, `st` its start-codon
/// position there, `pos` the window position (may be negative on the reverse strand).
fn window(s: &[u8], st: i64, pos: i64, rbs_wt: &[f64; 28]) -> (usize, usize) {
    let (mut best_e, mut best_m) = (0usize, 0usize);
    window_bins(s, st, pos, |exact, bin| {
        if exact {
            best_e = better(rbs_wt, best_e, bin);
        } else {
            best_m = better(rbs_wt, best_m, bin);
        }
    });
    (best_e, best_m)
}

/// Every bin the two finders meet at one window position, in the order they meet them: `found(exact, bin)`.
#[inline(always)]
fn window_bins(s: &[u8], st: i64, pos: i64, mut found: impl FnMut(bool, usize)) {
    let limit = (st - 4 - pos).min(6);
    // each window base's score for the two finders; -10 past the window's end and before the sequence (defined
    // behaviour for offsets before the sequence, spec 03 §3.6, 07 §7.3)
    let (mut exact, mut mism) = ([0i32; 6], [0i32; 6]);
    for i in 0..6 {
        let p = pos + i as i64;
        if i as i64 >= limit || p < 0 {
            (exact[i], mism[i]) = (-10, -10);
            continue;
        }
        let b = s[p as usize];
        let ta = TEMPLATE_A[i];
        exact[i] = if ta && b == 0 { 2 } else if !ta && b == 1 { 3 } else { -10 };
        mism[i] = if ta { if b == 0 { 2 } else { -3 } } else if b == 1 { 3 } else { -2 };
    }
    // the exact finder needs 3 template matches in a row and the mismatch finder 4 of 5: with fewer than 3 matches in
    // the window neither finds anything (most windows)
    if exact.iter().filter(|&&v| v > 0).count() < 3 {
        return;
    }
    // exact finder
    let mut l = limit;
    while l >= 3 {
        for j in 0..=(limit - l) {
            let sub = &exact[j as usize..(j + l) as usize];
            if sub.iter().any(|&v| v < 0) {
                continue;
            }
            let cur = -2 + sub.iter().sum::<i32>();
            let rdis = st - (pos + j + l);
            let class = if rdis < 5 {
                if l < 5 { 2 } else { 1 }
            } else if rdis > 10 && rdis <= 12 {
                if l < 5 { 1 } else { 2 }
            } else if rdis >= 13 {
                3
            } else {
                0
            };
            if rdis > 15 || cur < 6 {
                continue;
            }
            if let Some(bin) = exact_bin(cur, class) {
                found(true, bin);
            }
        }
        l -= 1;
    }
    // mismatch finder
    let mut l = limit;
    while l >= 5 {
        for j in 0..=(limit - l) {
            let sub = &mism[j as usize..(j + l) as usize];
            let mut cur = -2 + sub.iter().sum::<i32>();
            let mut neg = 0;
            for (k, &v) in sub.iter().enumerate() {
                if v < 0 {
                    neg += 1;
                    if k < 2 || k as i64 >= l - 2 {
                        cur -= 10;
                    }
                }
            }
            if neg != 1 {
                continue;
            }
            let rdis = st - (pos + j + l);
            let class = if rdis < 5 {
                1
            } else if rdis > 10 && rdis <= 12 {
                2
            } else if rdis >= 13 {
                3
            } else {
                0
            };
            if rdis > 15 || cur < 6 {
                continue;
            }
            if let Some(bin) = mismatch_bin(cur, class) {
                found(false, bin);
            }
        }
        l -= 1;
    }
}

/// RBS bins [exact, mismatch] of a start: the largest bin index over window positions st-20..st-6.
pub fn rbs_bins(s: &[u8], st: i64, forward: bool, rbs_wt: &[f64; 28]) -> [usize; 2] {
    let mut r = [0usize; 2];
    for pos in (st - 20)..=(st - 6) {
        if forward && pos < 0 {
            continue;
        }
        let (e, m) = window(s, st, pos, rbs_wt);
        r[0] = r[0].max(e);
        r[1] = r[1].max(m);
    }
    r
}

/// The bins the finders meet at each window position of a start (st-20..st-6), as bit masks (exact, mismatch);
/// positions where they meet none are left out. This is the sequence-only part of `rbs_bins`: `rbs_from_masks` gives
/// its result for any weights.
pub fn rbs_masks(s: &[u8], st: i64, forward: bool, out: &mut Vec<(u32, u32)>) {
    for pos in (st - 20)..=(st - 6) {
        if forward && pos < 0 {
            continue;
        }
        let (mut e, mut m) = (0u32, 0u32);
        window_bins(s, st, pos, |exact, bin| {
            if exact {
                e |= 1 << bin;
            } else {
                m |= 1 << bin;
            }
        });
        if e != 0 || m != 0 {
            out.push((e, m));
        }
    }
}

/// `rbs_bins` from `rbs_masks`. Per position, `better` keeps the largest bin by (weight, index), which does not depend
/// on the order the finders met the bins (weights are finite: training clips them to [-4, 4]).
pub fn rbs_from_masks(masks: &[(u32, u32)], rbs_wt: &[f64; 28]) -> [usize; 2] {
    let best = |mut mask: u32| {
        let mut b = 0usize;
        while mask != 0 {
            b = better(rbs_wt, b, mask.trailing_zeros() as usize);
            mask &= mask - 1;
        }
        b
    };
    let mut r = [0usize; 2];
    for &(e, m) in masks {
        r[0] = r[0].max(best(e));
        r[1] = r[1].max(best(m));
    }
    r
}

pub fn spacer_class(spacer: i64) -> usize {
    if spacer >= 13 {
        3
    } else if spacer >= 11 {
        2
    } else if spacer <= 4 {
        1
    } else {
        0
    }
}

/// The 6-mers at positions st-21..=st-6 of a start's strand (0 before the sequence start). Every word the motif
/// search reads, of length l at position j, is the first l bases of the 6-mer at j: its index modulo 4^l.
pub fn motif_words(s: &[u8], st: i64) -> [u16; 16] {
    let mut w = [0u16; 16];
    for (k, j) in ((st - 21)..=(st - 6)).enumerate() {
        if j >= 0 {
            w[k] = word(s, j as usize, 6) as u16;
        }
    }
    w
}

/// Best motif upstream of a start (spec 03 §3.10), from its upstream words (`motif_words`). `stage2`: apply the no-motif
/// rule.
pub fn motif_from_words(w: &[u16; 16], st: i64, p: &Params, stage2: bool) -> Motif {
    let mut best = Motif { index: 0, len: 0, spacer: 0, class: 0, score: -100.0 };
    for l in (3..=6usize).rev() {
        let lambda = l - 3;
        let li = l as i64;
        let mask = (1usize << (2 * l)) - 1;
        for j in (st - 15 - li)..=(st - 3 - li) {
            if j < 0 {
                continue;
            }
            let spacer = st - j - li;
            let class = spacer_class(spacer);
            let idx = w[(j - (st - 21)) as usize] as usize & mask;
            let sc = p.mot(lambda, class, idx);
            if sc > best.score {
                best = Motif { index: idx as u16, len: l as u8, spacer: spacer as i8, class: class as u8, score: sc };
            }
        }
    }
    if stage2 && (best.score == -4.0 || best.score < p.no_mot + 0.69) {
        best = Motif { index: 0, len: 0, spacer: 0, class: 0, score: p.no_mot };
    }
    best
}

/// Letters of a word index (first base least significant).
pub fn word_text(mut idx: usize, len: usize) -> String {
    let mut out = String::with_capacity(len);
    for _ in 0..len {
        out.push(['A', 'G', 'C', 'T'][idx % 4]);
        idx /= 4;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worked_example_bin27() {
        // forward start at st = 100 with AGGAGG at 88..93 (spec 03 §3.6)
        let mut s = vec![3u8; 120];
        for (k, c) in [0u8, 1, 1, 0, 1, 1].iter().enumerate() {
            s[88 + k] = *c;
        }
        let r = rbs_bins(&s, 100, true, &[0.0; 28]);
        assert_eq!(r[0], 27);
    }
}
