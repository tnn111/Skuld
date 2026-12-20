//! Soft-EM re-estimation of the per-genome coding model.
//!
//! Prodigal trains its hexamer table once, from the genes of a first dynamic-programming pass scored
//! only by GC frame bias. GeneMarkS-2 instead iterates: predict, retrain on the predictions, predict
//! again. Here the iteration uses posterior-weighted counts: every candidate gene contributes its
//! in-frame hexamers in proportion to its posterior probability, so uncertain genes count partly
//! instead of all-or-nothing.

use crate::node::Node;
use crate::posterior::Posteriors;
use crate::seq::{word, Seq};

/// Re-estimate gene_dc from posterior-weighted candidate genes (same log-ratio rules as Prodigal's
/// table: background over both strands, clip to [-5, 5], the pair ending in the stop not counted).
pub fn reestimate_hexamers(seq: &Seq, nodes: &[Node], post: &Posteriors) -> Option<Vec<f64>> {
    let n = seq.len();
    // hexamers with an unknown letter or a record spacer are not counted (Seq::skip_prefix)
    let skip = seq.skip_prefix();
    let clean = |a: usize| skip[a + 6] == skip[a]; // forward positions a..a+5
    let mut bgc = vec![0.0f64; 4096];
    let mut bg_tot = 0.0f64;
    for i in 0..=(n - 6) {
        if clean(i) {
            bgc[word(&seq.fwd, i, 6)] += 1.0;
            bg_tot += 1.0;
        }
        // reverse positions i..i+5 are forward positions n-6-i..n-1-i
        if clean(n - 6 - i) {
            bgc[word(&seq.rev, i, 6)] += 1.0;
            bg_tot += 1.0;
        }
    }
    // group candidates by ORF (stop node); within an ORF, a hexamer at a position is counted by every
    // candidate whose start is at or upstream of it, so its weight is the cumulative posterior. The ORFs are
    // visited in stop-node order: the counts are floating-point sums, and a HashMap's per-process order would make the
    // table differ in its last bits from run to run
    let mut by_stop: std::collections::BTreeMap<usize, Vec<(i64, f64)>> = std::collections::BTreeMap::new();
    for (k, c) in post.cands.iter().enumerate() {
        let p = post.p_gene[k];
        if p < 1e-6 {
            continue;
        }
        let s = &nodes[c.start];
        // start position on its own strand
        let st = if s.fwd() { s.ndx } else { n as i64 - 1 - s.ndx };
        by_stop.entry(c.stop).or_default().push((st, p));
    }
    let mut gc = vec![0.0f64; 4096];
    let mut gtot = 0.0f64;
    for (stop, mut starts) in by_stop {
        let t = &nodes[stop];
        let (arr, stop_pos) = if t.fwd() { (&seq.fwd, t.ndx) } else { (&seq.rev, n as i64 - 1 - t.ndx) };
        starts.sort_by_key(|a| a.0);
        let mut cum = 0.0f64;
        let mut si = 0usize;
        let first = starts[0].0;
        let mut q = first;
        // hexamers at offsets start, start+3, ..., stop_pos - 6 (excludes the pair ending in the stop)
        while q + 6 <= stop_pos {
            while si < starts.len() && starts[si].0 <= q {
                cum += starts[si].1;
                si += 1;
            }
            let a = if t.fwd() { q as usize } else { n - 6 - q as usize };
            if cum > 0.0 && clean(a) {
                gc[word(arr, q as usize, 6)] += cum;
                gtot += cum;
            }
            q += 3;
        }
    }
    // no candidate with a posterior of at least 1e-6: no table (it would be NaN throughout)
    if gtot <= 0.0 {
        return None;
    }
    let mut dc = vec![0.0f64; 4096];
    for w in 0..4096 {
        let prob = gc[w] / gtot;
        let bg = bgc[w] / bg_tot;
        let v = if prob == 0.0 && bg != 0.0 {
            -5.0
        } else if bg == 0.0 {
            0.0
        } else {
            (prob / bg).ln()
        };
        dc[w] = v.clamp(-5.0, 5.0);
    }
    Some(dc)
}
