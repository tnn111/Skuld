//! Node scoring in the gene-finding phase (spec 04).

use crate::fp;
use crate::node::Node;
use crate::params::Params;
use crate::sd;
use crate::seq::{codon, word, Seq};
use crate::tables;
use crate::fasthash::{FastMap, FastSet};

pub const EDGE_BONUS: f64 = 0.74;
pub const EDGE_UPS: f64 = -1.00;

/// Start-node indices of each ORF, ordered from upstream to downstream.
pub fn orfs(nodes: &[Node]) -> Vec<Vec<usize>> {
    let mut map: FastMap<(i64, i8), Vec<usize>> = FastMap::default();
    for (i, n) in nodes.iter().enumerate() {
        if n.is_start() {
            map.entry((n.partner, n.strand)).or_default().push(i);
        }
    }
    let mut out: Vec<Vec<usize>> = map.into_values().collect();
    for v in out.iter_mut() {
        // node indices are in ndx order: forward upstream = low ndx; reverse upstream = high ndx
        if nodes[v[0]].strand == -1 {
            v.reverse();
        }
    }
    out.sort_by_key(|v| v[0]);
    out
}

/// A hexamer that adds nothing to the coding score (`orf_hexamers` with `neutral`: one with an unknown letter).
pub const NEUTRAL_HEX: u16 = u16::MAX;

/// Hexamer indices along each ORF's longest extent (the codons from the stop back to its most upstream start, in the
/// order the coding score reads them), per ORF of `orf_list`; with `neutral`, a hexamer with an unknown letter is
/// NEUTRAL_HEX.
pub fn orf_hexamers(nodes: &[Node], seq: &Seq, orf_list: &[Vec<usize>], neutral: bool) -> Vec<Vec<u16>> {
    let n = seq.len() as i64;
    // unknown letters among forward positions a..a+5 (only with `neutral`)
    let unk: Vec<u32> = if neutral && seq.unknown.iter().any(|&u| u) {
        let mut p = vec![0u32; seq.len() + 1];
        for i in 0..seq.len() {
            p[i + 1] = p[i] + seq.unknown[i] as u32;
        }
        p
    } else {
        Vec::new()
    };
    let clean = |a: i64| unk.is_empty() || unk[a as usize + 6] == unk[a as usize];
    // the ORFs side by side
    crate::par::map(orf_list, |orf| {
        let first = &nodes[orf[0]];
        let (p, s) = (first.partner, first.ndx);
        let mut v = Vec::with_capacity(((p - s).abs() / 3) as usize);
        if first.fwd() {
            let mut pos = p - 3;
            while pos >= s {
                v.push(if clean(pos) { word(&seq.fwd, pos as usize, 6) as u16 } else { NEUTRAL_HEX });
                pos -= 3;
            }
        } else {
            let mut j = p + 3;
            while j <= s {
                // reverse positions n-1-j..n+4-j are forward positions j-5..j
                v.push(if clean(j - 5) { word(&seq.rev, (n - 1 - j) as usize, 6) as u16 } else { NEUTRAL_HEX });
                j += 3;
            }
        }
        v
    })
}

/// Gene GC content of a start (spec 04 §4.3); `gc_pre[i]` is the number of G and C among the first i bases.
fn gene_gc(nd: &Node, gc_pre: &[u32]) -> f64 {
    // G and C among positions a..=b, positions outside the sequence counting as neither
    let count = |a: i64, b: i64| -> i64 {
        let n = gc_pre.len() as i64 - 1;
        let (a, b) = (a.max(0), b.min(n - 1));
        if a > b { 0 } else { (gc_pre[(b + 1) as usize] - gc_pre[a as usize]) as i64 }
    };
    let p = nd.partner;
    let l = (p - nd.ndx).abs() + 3;
    let c = if nd.fwd() { count(nd.ndx, p + 2) } else { count(p - 2, p) + count(p + 3, nd.ndx + 2) };
    c as f64 / l as f64
}

fn gc_prefix(seq: &Seq) -> Vec<u32> {
    let mut pre = Vec::with_capacity(seq.fwd.len() + 1);
    let mut c = 0u32;
    pre.push(0);
    for &b in &seq.fwd {
        c += (b == 1 || b == 2) as u32;
        pre.push(c);
    }
    pre
}

/// q = probability that a random codon is not a stop (spec 04 §4.2 pass 3).
pub fn no_stop_prob(gc: f64, table: u8) -> f64 {
    let a = 1.0 - gc;
    let a2 = a * a;
    if table == 11 {
        1.0 - (a2 * gc / 4.0 + a2 * a / 8.0)
    } else {
        1.0 - (a2 * gc / 8.0 + a2 * a / 8.0)
    }
}

/// Hexamer sums of every start of every ORF under one table (spec 04 §4.2 pass 1), from the ORFs' hexamer indices
/// (`orf_hexamers`, in the same order as `orf_list`).
fn hexamer_sums<'a>(nodes: &[Node], orf_list: &[Vec<usize>], hex: &[Vec<u16>], table_of: &dyn Fn(&[usize]) -> &'a [f64], raw: &mut [f64]) {
    for (orf, h) in orf_list.iter().zip(hex) {
        let dc = table_of(orf);
        let p = nodes[orf[0]].partner;
        let mut sum = 0.0f64;
        let mut k = 0usize;
        // codon k of the extent starts 3(k+1) bases upstream of the stop; a start includes the codons up to its own
        for &si in orf.iter().rev() {
            let reach = ((nodes[si].ndx - p).abs() / 3) as usize;
            while k < reach {
                if h[k] != NEUTRAL_HEX {
                    sum += dc[h[k] as usize];
                }
                k += 1;
            }
            raw[si] = sum;
        }
    }
}

/// Coding score of every start (spec 04 §4.2).
pub fn coding_scores(nodes: &mut [Node], seq: &Seq, gene_dc: &[f64], gc: f64, table: u8, orf_list: &[Vec<usize>]) {
    let hex = orf_hexamers(nodes, seq, orf_list, false);
    coding_scores_with(nodes, &hex, gene_dc, gc, table, orf_list, None, 1.0, 0.5)
}

/// Coding score of every start (spec 04 §4.2) from the ORFs' hexamer indices, optionally mixing in an atypical model.
pub fn coding_scores_with(nodes: &mut [Node], hex: &[Vec<u16>], gene_dc: &[f64], gc: f64, table: u8, orf_list: &[Vec<usize>], atyp: Option<&crate::atypical::Atypical>, trunc_scale: f64, long_floor: f64) {
    // pass 1: hexamer sums, from the stop toward the start, shared along the ORF
    let mut raw = vec![0.0f64; nodes.len()];
    hexamer_sums(nodes, orf_list, hex, &|_| gene_dc, &mut raw);
    if let Some(a) = atyp {
        let mut raw_a = vec![0.0f64; nodes.len()];
        // the ORF's GC is that of its longest candidate (the most upstream start)
        hexamer_sums(nodes, orf_list, hex, &|orf: &[usize]| a.table_for(nodes[orf[0]].gc_cont), &mut raw_a);
        for orf in orf_list {
            for &si in orf {
                let x = raw[si] + a.log_native;
                let y = raw_a[si] + a.log_prior;
                let m = x.max(y);
                raw[si] = m + ((x - m).exp() + (y - m).exp()).ln();
            }
        }
    }
    // pass 2: truncation penalty
    for orf in orf_list {
        let mut m = -10000.0f64;
        for &si in orf {
            let x = raw[si];
            if x > m {
                m = x;
            } else if trunc_scale == 1.0 {
                raw[si] = x - (m - x);
            } else {
                raw[si] = x - (m - x) * trunc_scale;
            }
        }
    }
    // pass 3: length term
    let q = no_stop_prob(gc, table);
    let h = |x: f64| {
        let qx = q.powf(x);
        ((1.0 - qx) / qx).ln()
    };
    let h80 = h(80.0);
    let h1000 = h(1000.0);
    for orf in orf_list {
        let mut lmax = -10000.0f64;
        for &si in orf {
            let nd = &nodes[si];
            let g = ((nd.partner - nd.ndx).abs() as f64 + 3.0) / 3.0;
            let mut lf = if g > 1000.0 { (h1000 - h80) * ((g - 80.0) / 920.0) } else { h(g) - h80 };
            if lf > lmax {
                lmax = lf;
            } else {
                lf -= (lmax - lf).min(lf).max(0.0);
            }
            let mut c = raw[si];
            if lf > 3.0 && c < long_floor * lf {
                c = long_floor * lf;
            }
            nodes[si].cscore = c + lf;
        }
    }
}

/// Strand array and start-codon position on that strand.
#[inline]
pub fn strand_view<'a>(seq: &'a Seq, nd: &Node) -> (&'a [u8], i64) {
    if nd.fwd() { (&seq.fwd, nd.ndx) } else { (&seq.rev, seq.len() as i64 - 1 - nd.ndx) }
}

/// Upstream composition score (spec 04 §4.5).
pub fn upstream_score(s: &[u8], st: i64, p: &Params) -> f64 {
    let f = p.ups_wt * p.st_wt;
    let mut u = 0.0f64;
    for (slot, off) in [1i64, 2].into_iter().chain(15..=44).enumerate() {
        let pos = st - off;
        if pos >= 0 {
            u = fp::madd(f, p.ups_comp[slot][s[pos as usize] as usize], u);
        }
    }
    u
}

fn real_stop_at_partner(seq: &Seq, nd: &Node, table: u8) -> bool {
    let n = seq.len() as i64;
    let p = nd.partner;
    if nd.fwd() {
        p >= 0 && p + 2 < n && tables::is_stop(table, codon(&seq.fwd, p as usize))
    } else {
        let r = n - 1 - p;
        r >= 0 && r + 2 < n && tables::is_stop(table, codon(&seq.rev, r as usize))
    }
}

/// Everything of spec 04 §4.1 steps 2-5 for one record.
pub fn score_record(nodes: &mut [Node], seq: &Seq, p: &Params, closed: bool) {
    score_record_with(nodes, seq, p, closed, None);
}

/// score_record with the atypical models. Returns the record's ORFs (`orfs`), for the steps after scoring: they do not
/// change once the nodes are made and the rescue has added its own, so the list is made once per record instead of in
/// each of about ten steps.
pub fn score_record_with(nodes: &mut [Node], seq: &Seq, p: &Params, closed: bool, atyp: Option<&crate::atypical::Atypical>) -> Vec<Vec<usize>> {
    let cache = RecordCache::new(nodes, seq, p.table, closed, p.neutral_unknown);
    score_record_cached(nodes, seq, p, atyp, &cache);
    cache.orf_list
}

const F_NO_STOP: u8 = 1; // the start's ORF has no real stop codon at its partner
const F_EDGE_UPS: u8 = 2; // an edge-start penalty applies to the upstream score
const F_CONVERT: u8 = 4; // a start this close to an open end is scored as an edge start

/// What scoring a record needs from its sequence, nodes and genetic code alone: ORFs and their hexamer indices, gene
/// GC, the RBS bins each window position finds, the motif words, and the edge rules of the start score. Built once, it
/// serves every parameter set (metagenome mode scores dozens per record); `score_record_cached` with it gives exactly
/// what scoring from the sequence gives. The nodes passed with it must be copies of those it was built from.
pub struct RecordCache {
    orf_list: Vec<Vec<usize>>,
    hex: Vec<Vec<u16>>,
    gc: Vec<f64>,
    flags: Vec<u8>,
    sd_at: Vec<u32>,
    sd: Vec<(u32, u32)>,
    words: std::sync::OnceLock<Vec<[u16; 16]>>,
}

impl RecordCache {
    /// `neutral`: hexamers with an unknown letter add 0 to the coding score (Params::neutral_unknown).
    pub fn new(nodes: &[Node], seq: &Seq, table: u8, closed: bool, neutral: bool) -> Self {
        let n = seq.len() as i64;
        let nn = nodes.len();
        let orf_list = orfs(nodes);
        let hex = orf_hexamers(nodes, seq, &orf_list, neutral);
        let gc_pre = gc_prefix(seq);
        let gc: Vec<f64> = nodes.iter().map(|nd| if nd.is_start() { gene_gc(nd, &gc_pre) } else { 0.0 }).collect();
        // RBS bins (native edge starts excluded), runs of nodes side by side and then joined in order
        let runs: Vec<std::ops::Range<usize>> = (0..nn).step_by(4096).map(|a| a..(a + 4096).min(nn)).collect();
        let parts = crate::par::map(&runs, |run| {
            let (mut at, mut masks) = (Vec::with_capacity(run.len()), Vec::new());
            for nd in &nodes[run.clone()] {
                at.push(masks.len() as u32);
                if nd.is_start() && !nd.edge {
                    let (s, st) = strand_view(seq, nd);
                    sd::rbs_masks(s, st, nd.fwd(), &mut masks);
                }
            }
            (at, masks)
        });
        let mut sd_at = Vec::with_capacity(nn + 1);
        let mut sd = Vec::new();
        for (at, masks) in parts {
            let base = sd.len() as u32;
            sd_at.extend(at.into_iter().map(|a| base + a));
            sd.extend(masks);
        }
        sd_at.push(sd.len() as u32);
        // the edge rules, as the start-score loop applies them in node order: a start of an open end is converted to an
        // edge start when its turn comes, so a later forward start sees earlier conversions and a reverse start sees
        // only the edge flags the later nodes had to begin with
        let at_open_end = |nd: &Node| !closed && ((nd.fwd() && nd.ndx <= 2) || (!nd.fwd() && nd.ndx >= n - 3));
        let mut flags = vec![0u8; nn];
        for (i, nd) in nodes.iter().enumerate() {
            if !nd.is_start() {
                continue;
            }
            if !real_stop_at_partner(seq, nd, table) {
                flags[i] |= F_NO_STOP;
            }
            if !nd.edge && at_open_end(nd) {
                flags[i] |= F_CONVERT | F_EDGE_UPS;
            }
        }
        let mut seen: std::collections::HashSet<i64> = std::collections::HashSet::new();
        for i in 0..nn.min(500) {
            let nd = &nodes[i];
            if nd.is_start() && !nd.edge && nd.fwd() && seen.contains(&nd.partner) {
                flags[i] |= F_EDGE_UPS;
            }
            if nd.edge || flags[i] & F_CONVERT != 0 {
                seen.insert(nd.partner);
            }
        }
        seen.clear();
        for i in (nn.saturating_sub(500)..nn).rev() {
            let nd = &nodes[i];
            // a forward start among the first 500 nodes takes the forward rule above instead
            if nd.is_start() && !nd.edge && !nd.fwd() && seen.contains(&nd.partner) {
                flags[i] |= F_EDGE_UPS;
            }
            if nd.edge {
                seen.insert(nd.partner);
            }
        }
        RecordCache { orf_list, hex, gc, flags, sd_at, sd, words: std::sync::OnceLock::new() }
    }

    /// ORFs of the record (start-node indices, upstream first) and their hexamer indices.
    pub fn orfs(&self) -> (&[Vec<usize>], &[Vec<u16>]) {
        (&self.orf_list, &self.hex)
    }

    fn words(&self, nodes: &[Node], seq: &Seq) -> &[[u16; 16]] {
        self.words.get_or_init(|| {
            nodes
                .iter()
                .map(|nd| {
                    if nd.is_start() && !nd.edge {
                        let (s, st) = strand_view(seq, nd);
                        sd::motif_words(s, st)
                    } else {
                        [0u16; 16]
                    }
                })
                .collect()
        })
    }
}

/// Everything of spec 04 §4.1 steps 2-5 for one record, with the sequence-only work taken from `cache`.
pub fn score_record_cached(nodes: &mut [Node], seq: &Seq, p: &Params, atyp: Option<&crate::atypical::Atypical>, cache: &RecordCache) {
    let st_wt = p.st_wt;
    for (nd, &g) in nodes.iter_mut().zip(&cache.gc) {
        if nd.is_start() {
            nd.gc_cont = g;
        }
    }
    coding_scores_with(nodes, &cache.hex, &p.gene_dc, p.gc, p.table, &cache.orf_list, atyp, p.trunc_scale, p.long_floor);
    // RBS bins or motif (native edge starts excluded)
    if p.uses_sd {
        for (i, nd) in nodes.iter_mut().enumerate() {
            if nd.is_start() && !nd.edge {
                let r = sd::rbs_from_masks(&cache.sd[cache.sd_at[i] as usize..cache.sd_at[i + 1] as usize], &p.rbs_wt);
                nd.rbs = [r[0] as u8, r[1] as u8];
            }
        }
    } else {
        let words = cache.words(nodes, seq);
        for (i, nd) in nodes.iter_mut().enumerate() {
            if nd.is_start() && !nd.edge {
                let (_, st) = strand_view(seq, nd);
                nd.mot = sd::motif_from_words(&words[i], st, p, true);
            }
        }
    }
    for i in 0..nodes.len() {
        if !nodes[i].is_start() {
            continue;
        }
        let f = cache.flags[i];
        let mut e = nodes[i].edge as i32 + (f & F_NO_STOP != 0) as i32;
        let (mut tscore, mut rscore, mut uscore);
        if nodes[i].edge {
            tscore = (EDGE_BONUS * st_wt) / e as f64;
            uscore = 0.0;
            rscore = 0.0;
        } else {
            let nd = &nodes[i];
            tscore = p.type_wt[nd.typ as usize] * st_wt;
            let sdv = p.rbs_wt[nd.rbs[0] as usize].max(p.rbs_wt[nd.rbs[1] as usize]) * st_wt;
            rscore = if p.uses_sd {
                sdv
            } else {
                let r = st_wt * nd.mot.score;
                if r < sdv && p.no_mot > -0.5 { sdv } else { r }
            };
            let (s, st) = strand_view(seq, nd);
            uscore = upstream_score(s, st, p);
            if f & F_EDGE_UPS != 0 {
                uscore += EDGE_UPS * st_wt;
            }
        }
        // (c) conversion of starts at the ends
        let nd = &mut nodes[i];
        if f & F_CONVERT != 0 {
            e += 1;
            nd.edge = true;
            tscore = 0.0;
            uscore = (EDGE_BONUS * st_wt) / e as f64;
            rscore = 0.0;
        }
        // (d) missing stop
        if !nd.edge && e == 1 {
            uscore = fp::madd(-0.37, st_wt, uscore);
        }
        // (e) short genes
        let d = (nd.ndx - nd.partner).abs();
        if e == 0 && (d as f64) < p.short_eq {
            let negf = p.short_eq / d as f64;
            let posf = d as f64 / p.short_eq;
            if rscore < 0.0 { rscore *= negf; }
            if uscore < 0.0 { uscore *= negf; }
            if tscore < 0.0 { tscore *= negf; }
            if rscore > 0.0 { rscore *= posf; }
            if uscore > 0.0 { uscore *= posf; }
            if tscore > 0.0 { tscore *= posf; }
        }
        // (f), (g)
        let mut sscore = (tscore + rscore) + uscore;
        if nd.cscore < 0.0 {
            if e > 0 && !nd.edge {
                sscore -= st_wt;
            } else {
                sscore -= 0.5;
            }
        }
        nd.tscore = tscore;
        nd.rscore = rscore;
        nd.uscore = uscore;
        nd.sscore = sscore;
    }
}

/// The ORF's start with the highest total score (the last of equals).
pub fn best_start(nodes: &[Node], orf: &[usize]) -> usize {
    *orf.iter().max_by(|&&a, &&b| (nodes[a].cscore + nodes[a].sscore).total_cmp(&(nodes[b].cscore + nodes[b].sscore))).unwrap()
}

/// Existence mix (the setting existence_mix; in Skuld's model its calls on the training sequence train the coding
/// statistic of imm.rs): each ORF's existence (its best start's total) becomes cscore + a x sscore + b x (context-model
/// score) of that start, plus `offset`. Every start of the ORF shifts alike, so start choice is unchanged; an ORF whose
/// best start is at an edge (no context score) is left alone. `orf_list`: the nodes' ORFs (`orfs`).
pub fn existence_mix(nodes: &mut [Node], orf_list: &[Vec<usize>], seq: &Seq, m: &crate::context::ContextModel, a: f64, b: f64, offset: f64) {
    for orf in orf_list {
        let best = best_start(nodes, orf);
        if nodes[best].edge {
            continue;
        }
        let shift = (a - 1.0) * nodes[best].sscore + b * m.score(seq, &nodes[best]) + offset;
        for &i in orf {
            nodes[i].sscore += shift;
        }
    }
}

/// Existence shift at calling (the setting existence_shift, X): every start of every ORF whose best start is not an edge
/// start gains `x` (open-ended ORFs included: the shift does not depend on length). Returns the number of ORFs moved.
/// `orf_list`: the nodes' ORFs (`orfs`).
pub fn existence_shift(nodes: &mut [Node], orf_list: &[Vec<usize>], x: f64) -> usize {
    let mut n = 0;
    for orf in orf_list {
        if nodes[best_start(nodes, orf)].edge {
            continue;
        }
        for &i in orf {
            nodes[i].sscore += x;
        }
        n += 1;
    }
    n
}

/// The stop nodes (ndx, strand) of ORFs that run off their record: no stop codon closes them (an open end).
pub fn open_stops(nodes: &[Node]) -> FastSet<(i64, i8)> {
    nodes.iter().filter(|n| n.is_stop() && n.edge).map(|n| (n.ndx, n.strand)).collect()
}

/// Long-ORF existence penalty (the setting long_penalty; part of Skuld's model): every start of an ORF whose best
/// start's gene is `len` nt or longer loses `d` score units; 5'-edge ORFs and ORFs that run off their record are left
/// alone. Returns the
/// number of ORFs lowered. `orf_list`: the nodes' ORFs (`orfs`).
pub fn long_penalty(nodes: &mut [Node], orf_list: &[Vec<usize>], d: f64, len: i64) -> usize {
    length_penalty(nodes, orf_list, d, |gene| gene >= len)
}

/// Every start of each ORF whose best start's gene length (nt, start codon to stop codon) passes `hit` loses `d` score
/// units (start choice unchanged). ORFs whose best start is at an edge are left alone, and so are ORFs that run off
/// their record. Returns the number of ORFs lowered.
fn length_penalty(nodes: &mut [Node], orf_list: &[Vec<usize>], d: f64, hit: impl Fn(i64) -> bool) -> usize {
    let mut n = 0;
    let open = open_stops(nodes);
    for orf in orf_list {
        let b = &nodes[best_start(nodes, orf)];
        // an ORF that runs off its record (no stop codon) has an unknown length: left alone, as a 5'-edge ORF is
        if b.edge || open.contains(&(b.partner, b.strand)) || !hit((b.partner - b.ndx).abs() + 3) {
            continue;
        }
        for &i in orf {
            nodes[i].sscore -= d;
        }
        n += 1;
    }
    n
}

/// The existence mix's offset for a genome (count matched): the shift that keeps the number of likely genes (ORFs
/// with P(ORF) > 0.5) under the mix, so the mix changes which ORFs are genes but not how many. Shifting an ORF by d
/// multiplies its posterior odds by exp(tau d) (exact for one ORF shifted alone), so an ORF stays a likely gene when
/// logit(P(ORF)) / tau + its mix change + offset > 0; the offset is set between the n-th and (n+1)-th ORF.
pub fn existence_mix_offset(
    nodes: &[Node],
    seq: &Seq,
    m: &crate::context::ContextModel,
    a: f64,
    b: f64,
    post: &crate::posterior::Posteriors,
    tau: f64,
) -> f64 {
    let mut p_orf: FastMap<(i64, i8), f64> = FastMap::default();
    for (k, c) in post.cands.iter().enumerate() {
        *p_orf.entry((nodes[c.stop].ndx, nodes[c.stop].strand)).or_insert(0.0) += post.p_gene[k];
    }
    let mut n = 0usize;
    let mut v: Vec<f64> = orfs(nodes)
        .iter()
        .map(|orf| {
            let p = p_orf.get(&(nodes[orf[0]].partner, nodes[orf[0]].strand)).copied().unwrap_or(0.0);
            n += (p > 0.5) as usize;
            let p = p.clamp(1e-300, 1.0 - 1e-15);
            let best = best_start(nodes, orf);
            let change = if nodes[best].edge { 0.0 } else { (a - 1.0) * nodes[best].sscore + b * m.score(seq, &nodes[best]) };
            // an ORF is a likely gene under the mix when the offset exceeds this
            -((p / (1.0 - p)).ln() / tau + change)
        })
        .collect();
    if n == 0 || n >= v.len() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    0.5 * (v[n - 1] + v[n])
}

/// The number of ORFs that are likely genes (P(ORF) > 0.5).
pub fn likely_genes(nodes: &[Node], post: &crate::posterior::Posteriors) -> usize {
    let mut p_orf: FastMap<(i64, i8), f64> = FastMap::default();
    for (k, c) in post.cands.iter().enumerate() {
        *p_orf.entry((nodes[c.stop].ndx, nodes[c.stop].strand)).or_insert(0.0) += post.p_gene[k];
    }
    p_orf.values().filter(|&&p| p > 0.5).count()
}

/// Each ORF's best total start score (cscore + sscore), keyed by (strand, stop node position). `orf_list`: the nodes'
/// ORFs (`orfs`).
pub fn orf_best_totals(nodes: &[Node], orf_list: &[Vec<usize>]) -> FastMap<(i8, i64), f64> {
    let mut out = FastMap::default();
    for orf in orf_list {
        let best = orf.iter().map(|&i| nodes[i].cscore + nodes[i].sscore).fold(f64::NEG_INFINITY, f64::max);
        out.insert((nodes[orf[0]].strand, nodes[orf[0]].partner), best);
    }
    out
}

/// Shift the sscore of every start of each ORF so that its best total score is what it was in `before`: terms that
/// say which start an ORF uses (context model, start evidence) then change start choice but not how gene-like the ORF
/// is. Their within-ORF normalisation (best start 0, others negative) otherwise only lowers ORFs whose best start
/// differs, which dropped marginal annotated genes on the development genomes. `orf_list`: the nodes' ORFs (`orfs`).
pub fn restore_orf_best(nodes: &mut [Node], orf_list: &[Vec<usize>], before: &FastMap<(i8, i64), f64>) {
    for orf in orf_list {
        let Some(&b) = before.get(&(nodes[orf[0]].strand, nodes[orf[0]].partner)) else {
            continue;
        };
        let now = orf.iter().map(|&i| nodes[i].cscore + nodes[i].sscore).fold(f64::NEG_INFINITY, f64::max);
        if now.is_finite() && b.is_finite() {
            for &i in orf {
                nodes[i].sscore += b - now;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::{Kind, Motif};

    fn start(strand: i8, ndx: i64, stop: i64, sscore: f64, edge: bool) -> Node {
        Node {
            kind: Kind::Start,
            typ: 0,
            strand,
            ndx,
            partner: stop,
            edge,
            gc_bias: 0,
            gc_score: [0.0; 3],
            cscore: 1.0,
            gc_cont: 0.5,
            rbs: [0, 0],
            mot: Motif::default(),
            uscore: 0.0,
            tscore: 0.0,
            rscore: 0.0,
            sscore,
            score: 0.0,
            traceb: None,
            ov_mark: None,
            star: [None; 3],
            elim: false,
        }
    }

    /// The long-ORF penalty is the short one's mirror: only ORFs whose best start's gene is at least the limit are
    /// lowered, all their starts alike; ORFs at an edge and ORFs that run off their record (an edge stop) are left alone.
    #[test]
    fn long_penalty_lowers_long_orfs_only() {
        let mut nodes = vec![
            // forward ORF, stop at 400: the best start (250) makes a 153-nt gene, the other (100) 303 nt
            start(1, 100, 400, 0.0, false),
            start(1, 250, 400, 2.0, false),
            // forward ORF, stop at 1000: the best start (600) makes a 403-nt gene
            start(1, 600, 1000, 3.0, false),
            start(1, 900, 1000, 1.0, false),
            // reverse ORF, stop at 1800: one start at 2200, a 403-nt gene
            start(-1, 2200, 1800, 1.0, false),
            // forward ORF at an edge: long, but left alone
            start(1, 3000, 3600, 5.0, true),
            // forward ORF that runs off the record (its stop node is an edge node): long, but left alone
            start(1, 4000, 4500, 1.0, false),
        ];
        let mut open_end = start(1, 4500, 4000, 0.0, true);
        open_end.kind = Kind::Stop;
        nodes.push(open_end);
        let before: Vec<f64> = nodes.iter().map(|n| n.sscore).collect();
        let o = orfs(&nodes);
        let best_before: Vec<usize> = o.iter().map(|o| best_start(&nodes, o)).collect();
        assert_eq!(long_penalty(&mut nodes, &o, 2.5, 300), 2);
        let delta: Vec<f64> = nodes.iter().zip(&before).map(|(n, b)| n.sscore - b).collect();
        assert_eq!(delta, vec![0.0, 0.0, -2.5, -2.5, -2.5, 0.0, 0.0, 0.0]);
        let best_after: Vec<usize> = orfs(&nodes).iter().map(|o| best_start(&nodes, o)).collect();
        assert_eq!(best_before, best_after);
        // a gene of exactly L nt is lowered; with L one nt longer it is not
        let mut again = nodes.clone();
        assert_eq!(long_penalty(&mut again, &o, 1.0, 403), 2);
        assert_eq!(long_penalty(&mut again, &o, 1.0, 404), 0);
        // D 0 changes no score
        let mut zero = nodes.clone();
        long_penalty(&mut zero, &o, 0.0, 300);
        assert!(zero.iter().zip(&nodes).all(|(a, b)| a.sscore.to_bits() == b.sscore.to_bits()));
    }
}
