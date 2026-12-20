//! Start-context mixture model (initiation mechanisms as per-gene latent labels).
//!
//! Prodigal scores the sequence around a start with a Shine-Dalgarno bin finder (window -20..-6) and a
//! crude upstream composition at -1, -2 and -15..-44. A leaderless promoter box (about 6-12 nt
//! upstream in GeneMarkS-2's group C bacteria, about 22-26 nt in group D archaea), an A-rich non-SD
//! signal, or a downstream signature is invisible to it. This module adds a K-component mixture of
//! position-specific base models over a window around the start codon (offsets -40..-1 and +3..+17
//! relative to the first base of the start codon), each component a candidate "mechanism", scored as
//! a log-odds against the position-specific composition of all candidate starts:
//!
//!   ctx(s) = log sum_k pi_k prod_i P_k(i, x_i) / bg(i, x_i)
//!
//! The model is trained without labels by expectation-maximisation on starts weighted by their
//! posterior probability (soft EM), so every start contributes in proportion to how likely the model
//! thinks it is, and each start's responsibility is split across the K mechanisms.

use crate::node::Node;
use crate::seq::Seq;

pub const UP: i64 = 40;
pub const DOWN_FROM: i64 = 3;
pub const DOWN_TO: i64 = 17;
const PSEUDO: f64 = 0.5;

fn offsets() -> Vec<i64> {
    (-UP..=-1).chain(DOWN_FROM..=DOWN_TO).collect()
}

#[derive(Debug, Clone)]
pub struct ContextModel {
    pub k: usize,
    pub offsets: Vec<i64>,
    /// log(P_k(i, b) / bg(b)) for component k, window position i, base b
    pub lo: Vec<Vec<[f64; 4]>>,
    pub log_mix: Vec<f64>,
}

/// Bases of the window around a start on its own strand; None where outside the sequence.
fn window(seq: &Seq, nd: &Node, offs: &[i64]) -> Vec<Option<u8>> {
    let (s, st) = crate::score::strand_view(seq, nd);
    let n = s.len() as i64;
    offs.iter()
        .map(|&o| {
            let p = st + o;
            if p >= 0 && p < n { Some(s[p as usize]) } else { None }
        })
        .collect()
}

/// The background of the context score: position-specific base frequencies over the window (offsets -UP..-1,
/// DOWN_FROM..=DOWN_TO) of ALL candidate (non-edge) starts, so the score measures how much more a context looks like a
/// used start than like any candidate start (as Prodigal's RBS and start-type backgrounds do).
pub fn background(seq: &Seq, nodes: &[Node]) -> Vec<[f64; 4]> {
    let offs = offsets();
    let mut bgc = vec![[PSEUDO; 4]; offs.len()];
    for nd in nodes.iter().filter(|n| n.is_start() && !n.edge) {
        for (i, b) in window(seq, nd, &offs).iter().enumerate() {
            if let Some(b) = b {
                bgc[i][*b as usize] += 1.0;
            }
        }
    }
    bgc.iter()
        .map(|c| {
            let t: f64 = c.iter().sum();
            [c[0] / t, c[1] / t, c[2] / t, c[3] / t]
        })
        .collect()
}

fn lse(v: &[f64]) -> f64 {
    let m = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if m == f64::NEG_INFINITY {
        return m;
    }
    m + v.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
}

impl ContextModel {
    /// Text form (a metagenome-library sidecar next to a training file): header, K, offsets, mixing log-weights,
    /// then one line of four log-ratios per component and window position.
    pub fn to_text(&self) -> String {
        let mut out = format!("skuld-context 1\n{}\n", self.k);
        out += &self.offsets.iter().map(|o| o.to_string()).collect::<Vec<_>>().join(" ");
        out += "\n";
        out += &self.log_mix.iter().map(|x| format!("{x:e}")).collect::<Vec<_>>().join(" ");
        out += "\n";
        for c in &self.lo {
            for v in c {
                out += &format!("{:e} {:e} {:e} {:e}\n", v[0], v[1], v[2], v[3]);
            }
        }
        out
    }

    pub fn from_text(text: &str) -> Result<Self, String> {
        let mut lines = text.lines();
        if lines.next() != Some("skuld-context 1") {
            return Err("not a Skuld context model".to_string());
        }
        let bad = |e: &dyn std::fmt::Display| format!("context model: {e}");
        let k: usize = lines.next().ok_or("context model: truncated")?.trim().parse().map_err(|e| bad(&e))?;
        let offsets: Vec<i64> = lines.next().ok_or("context model: truncated")?.split_whitespace()
            .map(|x| x.parse().map_err(|e| bad(&e))).collect::<Result<_, _>>()?;
        let log_mix: Vec<f64> = lines.next().ok_or("context model: truncated")?.split_whitespace()
            .map(|x| x.parse().map_err(|e| bad(&e))).collect::<Result<_, _>>()?;
        // finite values only (a NaN in a sidecar would give 0 genes)
        if !log_mix.iter().all(|x: &f64| x.is_finite()) {
            return Err("context model: non-finite mixing weight".to_string());
        }
        let mut lo = vec![Vec::with_capacity(offsets.len()); k];
        for c in lo.iter_mut() {
            for _ in 0..offsets.len() {
                let v: Vec<f64> = lines.next().ok_or("context model: truncated")?.split_whitespace()
                    .map(|x| x.parse().map_err(|e| bad(&e))).collect::<Result<_, _>>()?;
                if v.len() != 4 {
                    return Err("context model: a position needs four values".to_string());
                }
                if !v.iter().all(|x: &f64| x.is_finite()) {
                    return Err("context model: non-finite value".to_string());
                }
                c.push([v[0], v[1], v[2], v[3]]);
            }
        }
        if log_mix.len() != k {
            return Err("context model: mixing weights do not match K".to_string());
        }
        // shapes that score (K = 0 would give NaN start scores, and a huge offset would overflow)
        if k == 0 || k > 64 || offsets.iter().any(|o| o.abs() > 1000) {
            return Err("context model: K must be 1 to 64 and offsets at most 1000 nt from the start".to_string());
        }
        Ok(ContextModel { k, offsets, lo, log_mix })
    }

    fn component_scores(&self, w: &[Option<u8>]) -> Vec<f64> {
        (0..self.k)
            .map(|c| {
                let mut s = self.log_mix[c];
                for (i, b) in w.iter().enumerate() {
                    if let Some(b) = b {
                        s += self.lo[c][i][*b as usize];
                    }
                }
                s
            })
            .collect()
    }

    pub fn score(&self, seq: &Seq, nd: &Node) -> f64 {
        if self.k > 8 {
            return lse(&self.component_scores(&window(seq, nd, &self.offsets)));
        }
        // as component_scores over the window, without building it: each component's sum receives the same terms in
        // the same order
        let (s, st) = crate::score::strand_view(seq, nd);
        let n = s.len() as i64;
        let mut cs = [0.0f64; 8];
        cs[..self.k].copy_from_slice(&self.log_mix[..self.k]);
        for (i, &o) in self.offsets.iter().enumerate() {
            let p = st + o;
            if p >= 0 && p < n {
                let b = s[p as usize] as usize;
                for (c, v) in cs[..self.k].iter_mut().enumerate() {
                    *v += self.lo[c][i][b];
                }
            }
        }
        lse(&cs[..self.k])
    }

    /// Train by EM on weighted starts. `weights[i]` is the weight of node i (0 for non-starts).
    /// Initial responsibilities: component 0 for starts with an SD bin, the rest spread over the
    /// others by position of the strongest upstream signal (deterministic).
    /// `prior_mean`: strength (in pseudo-starts) of the prior toward the pooled start context; 0 for none.
    pub fn train(seq: &Seq, nodes: &[Node], weights: &[f64], k: usize, iters: usize, prior_mean: f64) -> Self {
        let offs = offsets();
        let wlen = offs.len();
        let bg = background(seq, nodes);
        let items: Vec<(Vec<Option<u8>>, f64, bool)> = nodes
            .iter()
            .zip(weights)
            .filter(|(nd, w)| nd.is_start() && !nd.edge && **w > 1e-3)
            .map(|(nd, &w)| (window(seq, nd, &offs), w, nd.rbs[0].max(nd.rbs[1]) > 0))
            .collect();
        let mut resp: Vec<Vec<f64>> = items
            .iter()
            .enumerate()
            .map(|(j, (_, _, has_sd))| {
                let mut r = vec![0.0; k];
                if k == 1 || *has_sd {
                    r[0] = 1.0;
                } else {
                    r[1 + j % (k - 1)] = 1.0;
                }
                r
            })
            .collect();
        let mut model = ContextModel { k, offsets: offs.clone(), lo: vec![vec![[0.0; 4]; wlen]; k], log_mix: vec![0.0; k] };
        for it in 0..=iters {
            // M-step
            let mut counts = vec![vec![[PSEUDO; 4]; wlen]; k];
            let mut mix = vec![1e-6f64; k];
            for (j, (w, wt, _)) in items.iter().enumerate() {
                for c in 0..k {
                    let a = wt * resp[j][c];
                    if a == 0.0 {
                        continue;
                    }
                    mix[c] += a;
                    for (i, b) in w.iter().enumerate() {
                        if let Some(b) = b {
                            counts[c][i][*b as usize] += a;
                        }
                    }
                }
            }
            // prior: prior_mean pseudo-starts per component distributed as the genome's pooled start context (all
            // components together), so a component estimated from few starts is shrunk toward the genome mean
            // instead of carrying sampling noise; this halves the start changes between same-species genomes
            if prior_mean > 0.0 {
                for i in 0..wlen {
                    let pooled: [f64; 4] = std::array::from_fn(|b| (0..k).map(|c| counts[c][i][b]).sum::<f64>());
                    let t: f64 = pooled.iter().sum();
                    for c in 0..k {
                        for b in 0..4 {
                            counts[c][i][b] += prior_mean * pooled[b] / t;
                        }
                    }
                }
            }
            let mtot: f64 = mix.iter().sum();
            for c in 0..k {
                model.log_mix[c] = (mix[c] / mtot).ln();
                for i in 0..wlen {
                    let s: f64 = counts[c][i].iter().sum();
                    for b in 0..4 {
                        model.lo[c][i][b] = (counts[c][i][b] / s / bg[i][b]).ln();
                    }
                }
            }
            if it == iters {
                break;
            }
            // E-step, the starts side by side
            resp = crate::par::map(&items, |(w, _, _)| {
                let cs = model.component_scores(w);
                let z = lse(&cs);
                cs.iter().map(|x| (x - z).exp()).collect()
            });
        }
        model
    }
}

/// Add the context score to every non-edge start's sscore, normalised within each ORF so that the
/// best-scoring start of an ORF gets 0 and the others a negative amount: the model redistributes
/// among an ORF's starts and does not change how gene-like the ORF is. `orf_list`: the nodes' ORFs (score::orfs).
pub fn apply(model: &ContextModel, seq: &Seq, nodes: &mut [Node], orf_list: &[Vec<usize>], base: Option<&[f64]>, weight: f64) {
    // the context scores of every ORF's starts, side by side
    let all: Vec<Vec<Option<f64>>> = {
        let nodes: &[Node] = nodes;
        crate::par::map(orf_list, |orf| orf.iter().map(|&i| if nodes[i].edge { None } else { Some(model.score(seq, &nodes[i])) }).collect())
    };
    for (orf, scores) in orf_list.iter().zip(all) {
        let best = scores.iter().flatten().cloned().fold(f64::NEG_INFINITY, f64::max);
        for (&i, sc) in orf.iter().zip(scores) {
            if let Some(v) = sc {
                let b = base.map_or(nodes[i].sscore, |b| b[i]);
                nodes[i].sscore = b + weight * (v - best);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sidecar_shapes_checked() {
        // K = 0 would give NaN start scores
        assert!(ContextModel::from_text("skuld-context 1\n0\n-1 3\n\n").is_err());
        assert!(ContextModel::from_text("skuld-context 1\n1\n-5000\n0\n0 0 0 0\n").is_err());
        assert!(ContextModel::from_text("skuld-context 1\n1\n-1 3\n0\n0 0 0 0\n0 0 0 0\n").is_ok());
    }
}
