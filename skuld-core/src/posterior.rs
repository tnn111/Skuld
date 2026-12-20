//! Posterior inference over candidate genes.
//!
//! A parse is a set of candidate genes (one per start node: start codon to its stop) ordered by
//! left coordinate, where consecutive genes obey the gene grammar (same-strand overlap up to
//! `max_same_ovlp`, tail-to-tail overlap up to `max_opp_ovlp`, no head-to-head overlap, no gene inside
//! another). Its score is the sum of gene scores w(g) = cscore + sscore (its start node's scores) plus
//! intergenic link scores igm(end of previous gene, begin of next gene). The probability of a parse
//! is proportional to exp(tau * score). Forward-backward over this segmental model gives, for every
//! candidate gene, the posterior probability that it is in the parse; summed over a stop's starts it
//! gives the probability that the ORF is a gene, and normalised within the stop, the start
//! distribution.
//!
//! These posteriors are the model's confidence in discrete hypotheses, not biological usage fractions.
//!
//! Complexity: far links have a constant score (distance > 180 or opposite strands), so their
//! contributions are prefix log-sum-exps kept in Fenwick trees; only links within ~185 bp are
//! enumerated.

use crate::node::Node;

const NEG_INF: f64 = f64::NEG_INFINITY;
/// Beyond this gap, same-strand links have the constant far score.
const NEAR: i64 = 185;

#[inline]
fn lse(a: f64, b: f64) -> f64 {
    if a == NEG_INF {
        return b;
    }
    if b == NEG_INF {
        return a;
    }
    // the larger term is exp(0) = 1 exactly: the same value as exp(a - m) + exp(b - m) with one exp fewer
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    // more than 40 below, the smaller term is lost to rounding: exp(-40) < 2^-53, so 1 + exp(lo - hi) is exactly 1 and
    // its ln exactly 0 (checked on macOS and Linux): the same value, hi + 0.0 (also for hi = -0.0), without exp and ln
    if lo - hi < -40.0 {
        return hi + 0.0;
    }
    hi + (1.0 + (lo - hi).exp()).ln()
}

/// Fenwick tree over log-sum-exp.
struct LseFenwick {
    t: Vec<f64>,
}

/// The last prefix sum read from a Fenwick tree, reused when the next read is of the same prefix. Exact, not an
/// approximation: the passes below read prefixes only over candidates already finished, and update only the candidate
/// just finished, which lies beyond every prefix read so far (its right end - left end in the backward pass - is past
/// the bound of every earlier read); a Fenwick update at index p touches no node a prefix read of index < p uses, so the
/// prefix read again has not changed.
struct LastRead {
    i: i64,
    v: f64,
}

impl LastRead {
    fn new() -> Self {
        LastRead { i: i64::MIN, v: NEG_INF }
    }
    fn prefix(&mut self, f: &LseFenwick, i: i64) -> f64 {
        if i != self.i {
            (self.i, self.v) = (i, f.prefix(i));
        }
        self.v
    }
}

impl LseFenwick {
    fn new(n: usize) -> Self {
        LseFenwick { t: vec![NEG_INF; n + 1] }
    }
    fn add(&mut self, i: usize, v: f64) {
        let mut k = i + 1;
        while k < self.t.len() {
            self.t[k] = lse(self.t[k], v);
            k += k.isolate_lowest_one();
        }
    }
    /// log-sum-exp of entries 0..=i (NEG_INF if i < 0).
    fn prefix(&self, i: i64) -> f64 {
        if i < 0 {
            return NEG_INF;
        }
        let mut k = (i + 1) as usize;
        let mut r = NEG_INF;
        while k > 0 {
            r = lse(r, self.t[k]);
            k -= k.isolate_lowest_one();
        }
        r
    }
}

#[derive(Debug, Clone)]
pub struct Cand {
    pub start: usize,
    pub stop: usize,
    pub left: i64,
    pub right: i64,
    pub fwd: bool,
    pub w: f64,
}

impl Cand {
    fn begin(&self) -> usize {
        if self.fwd { self.start } else { self.stop }
    }
    fn end(&self) -> usize {
        if self.fwd { self.stop } else { self.start }
    }
    /// The positions (ndx) of the begin and end nodes, from the candidate's ends (`candidates`).
    fn begin_ndx(&self) -> i64 {
        if self.fwd { self.left } else { self.left + 2 }
    }
    fn end_ndx(&self) -> i64 {
        if self.fwd { self.right - 2 } else { self.right }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Grammar {
    pub tau: f64,
    pub max_same_ovlp: i64,
    pub max_opp_ovlp: i64,
    /// a same-strand overlap beyond 63 nt costs `same_base` + `same_pen` per nt beyond 63 (gene finding's overlap
    /// rule, dp::Overlap; none by default)
    pub same_pen: f64,
    pub same_base: f64,
}

impl Default for Grammar {
    fn default() -> Self {
        Grammar { tau: 1.0, max_same_ovlp: 60, max_opp_ovlp: 200, same_pen: 0.0, same_base: 0.0 }
    }
}

impl Grammar {
    /// The cost of a link from g1 to g2 for their same-strand overlap.
    fn overlap_cost(&self, g1: &Cand, g2: &Cand) -> f64 {
        let ov = g1.right - g2.left + 1;
        if g1.fwd == g2.fwd && ov > 63 { self.same_base + self.same_pen * (ov - 63) as f64 } else { 0.0 }
    }
}

pub struct Posteriors {
    pub cands: Vec<Cand>,
    /// posterior probability that each candidate gene is in the parse
    pub p_gene: Vec<f64>,
    /// log partition function
    pub log_z: f64, // used for genetic-code selection
}

/// One candidate per start node, with its stop node.
pub fn candidates(nodes: &[Node]) -> Vec<Cand> {
    let mut stop_of = crate::fasthash::FastMap::default();
    for (i, n) in nodes.iter().enumerate() {
        if n.is_stop() {
            stop_of.insert((n.ndx, n.strand), i);
        }
    }
    let mut out = Vec::new();
    for (i, n) in nodes.iter().enumerate() {
        if !n.is_start() {
            continue;
        }
        let Some(&p) = stop_of.get(&(n.partner, n.strand)) else { continue };
        let (left, right) = if n.fwd() { (n.ndx, nodes[p].ndx + 2) } else { (nodes[p].ndx - 2, n.ndx) };
        out.push(Cand { start: i, stop: p, left, right, fwd: n.fwd(), w: n.cscore + n.sscore });
    }
    out.sort_by(|a, b| a.left.cmp(&b.left).then(a.right.cmp(&b.right)).then(a.start.cmp(&b.start)));
    out
}

/// Is g1 -> g2 allowed (g1 precedes g2 in left order)?
fn compatible(g1: &Cand, g2: &Cand, gr: &Grammar) -> bool {
    if !(g1.left < g2.left || (g1.left == g2.left && g1.right < g2.right)) || g1.right >= g2.right {
        return false;
    }
    // a shared left end is one reverse ORF (the same stop) or containment, on either strand; never two genes of a
    // parse. The overlap test alone would let two starts of one reverse ORF co-occur under a wide same-strand overlap
    // window, and a forward and a reverse edge gene at a record's left end co-occur; the DP never calls such pairs
    if g1.left == g2.left {
        return false;
    }
    let ov = g1.right - g2.left + 1;
    match (g1.fwd, g2.fwd) {
        (true, true) | (false, false) => ov <= gr.max_same_ovlp,
        (true, false) => ov < gr.max_opp_ovlp,
        (false, true) => ov <= 0,
    }
}

/// The candidate genes of a set of nodes and the orders the passes read them in. They depend on the nodes' positions
/// only, so one lattice serves every scoring of the same nodes, copies with other scores included: metagenome mode
/// scores dozens of models on a record's nodes, the offset searches one set of nodes again and again.
pub struct Lattice {
    /// one per start node (`w` as the nodes the lattice was made from scored them; a pass reads its own nodes' scores)
    cands: Vec<Cand>,
    /// per strand: the candidates by right end (then left), and each candidate's rank there
    by_right: [Vec<usize>; 2],
    rank_r: Vec<usize>,
    /// per strand: the candidates by left end (the candidates' own order), and each candidate's rank there
    by_left: [Vec<usize>; 2],
    rank_l: Vec<usize>,
}

impl Lattice {
    pub fn new(nodes: &[Node]) -> Lattice {
        let cands = candidates(nodes);
        let n = cands.len();
        let mut by_right: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        for (k, c) in cands.iter().enumerate() {
            by_right[c.fwd as usize].push(k);
        }
        for v in by_right.iter_mut() {
            v.sort_by_key(|&k| (cands[k].right, cands[k].left));
        }
        let mut rank_r = vec![0usize; n];
        for s in 0..2 {
            for (r, &k) in by_right[s].iter().enumerate() {
                rank_r[k] = r;
            }
        }
        // cands are already in left order, so by_left lists are sorted by (left, right, start)
        let mut by_left: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        for (k, c) in cands.iter().enumerate() {
            by_left[c.fwd as usize].push(k);
        }
        let mut rank_l = vec![0usize; n];
        for s in 0..2 {
            for (r, &k) in by_left[s].iter().enumerate() {
                rank_l[k] = r;
            }
        }
        Lattice { cands, by_right, rank_r, by_left, rank_l }
    }
}

pub fn infer(nodes: &[Node], st_wt: f64, gr: &Grammar) -> Posteriors {
    infer_on(&Lattice::new(nodes), nodes, st_wt, gr)
}

/// `infer` on a lattice made before, from these nodes or from nodes at the same positions.
pub fn infer_on(lattice: &Lattice, nodes: &[Node], st_wt: f64, gr: &Grammar) -> Posteriors {
    infer_with(lattice, nodes, st_wt, gr, true)
}

/// The log partition function alone (the forward pass; the same value `infer` reports), on a lattice made before from
/// these nodes or from nodes at the same positions. Unlike `infer` it does not stop on a value that is not finite: its
/// caller, metagenome model choice, ranks such a model last.
pub fn log_z_on(lattice: &Lattice, nodes: &[Node], st_wt: f64, gr: &Grammar) -> f64 {
    infer_with(lattice, nodes, st_wt, gr, false).log_z
}

/// `infer_on` with each candidate's score given by `total(its start node)` in place of the nodes' cscore + sscore (the
/// nodes still give the links, which read neither): for starts shifted per ORF without a copy of every node.
pub fn infer_on_totals(lattice: &Lattice, nodes: &[Node], st_wt: f64, gr: &Grammar, total: impl Fn(usize) -> f64) -> Posteriors {
    let w = lattice.cands.iter().map(|c| total(c.start)).collect();
    infer_w(lattice, nodes, w, st_wt, gr, true)
}

fn infer_with(lattice: &Lattice, nodes: &[Node], st_wt: f64, gr: &Grammar, backward: bool) -> Posteriors {
    // each candidate gene's score w(g) under these nodes' scores
    let w = lattice.cands.iter().map(|c| nodes[c.start].cscore + nodes[c.start].sscore).collect();
    infer_w(lattice, nodes, w, st_wt, gr, backward)
}

fn infer_w(lattice: &Lattice, nodes: &[Node], w: Vec<f64>, st_wt: f64, gr: &Grammar, backward: bool) -> Posteriors {
    let Lattice { cands, by_right, rank_r, by_left, rank_l } = lattice;
    let n = cands.len();
    let tau = gr.tau;
    let far = tau * (-0.15 * st_wt);
    // igm's positions from the candidates, its nodes' scores only where it reads them (adjacent genes): no node load per
    // near pair (the same value as igm on the nodes)
    let link = |a: &Cand, b: &Cand| {
        let scores = |i: usize| move || (nodes[i].rscore, nodes[i].uscore);
        let ig = crate::dp::igm_at(a.end_ndx(), a.fwd, b.begin_ndx(), b.fwd, scores(a.end()), scores(b.begin()), st_wt);
        tau * (ig - gr.overlap_cost(a, b))
    };

    // the two passes read only what is above, so they can run side by side
    // forward: alpha[k] = log sum over parses up to and including gene k
    let forward = || {
        let mut alpha = vec![NEG_INF; n];
        let mut fen = [LseFenwick::new(by_right[0].len()), LseFenwick::new(by_right[1].len())];
        // the last far-link read of each tree, per kind of read (same-strand and opposite-strand bounds)
        let mut far_same = [LastRead::new(), LastRead::new()];
        let mut far_opp = [LastRead::new(), LastRead::new()];
        // per strand, how many candidates (in right order) end before the current candidate's far bound (left - NEAR)
        // and before its left end: both only grow, as the candidates come in left order
        let mut end_before_far = [0usize; 2];
        let mut end_before_left = [0usize; 2];
        let advance = |count: &mut usize, s: usize, x: i64| {
            while *count < by_right[s].len() && cands[by_right[s][*count]].right <= x {
                *count += 1;
            }
        };
        for k in 0..n {
            let g = &cands[k];
            let gs = g.fwd as usize;
            let os = 1 - gs;
            for s in 0..2 {
                advance(&mut end_before_far[s], s, g.left - NEAR - 1);
                advance(&mut end_before_left[s], s, g.left - 1);
            }
            let mut acc = 0.0f64; // path may start here
            // same strand, far
            acc = lse(acc, far_same[gs].prefix(&fen[gs], end_before_far[gs] as i64 - 1) + far);
            // opposite strand: constant link; overlap only tail-to-tail (F then R)
            acc = lse(acc, far_opp[os].prefix(&fen[os], end_before_left[os] as i64 - 1) + far);
            // near and overlapping predecessors, enumerated: those the prefix sums do not cover
            let near_hi = g.left + gr.max_same_ovlp.max(gr.max_opp_ovlp);
            for s in 0..2 {
                let from = if s == gs { end_before_far[s] } else { end_before_left[s] };
                for &j in &by_right[s][from..] {
                    let c = &cands[j];
                    if c.right > near_hi {
                        break;
                    }
                    // the candidates are finished in index order: j is done if j < k
                    if j >= k || alpha[j] == NEG_INF {
                        continue;
                    }
                    if compatible(c, g, gr) {
                        acc = lse(acc, alpha[j] + link(c, g));
                    }
                }
            }
            alpha[k] = tau * w[k] + acc;
            fen[gs].add(rank_r[k], alpha[k]);
        }
        alpha
    };

    // backward: bwd[k] = log sum over continuations after gene k (including ending here)
    let backward_pass = || {
        // per candidate and strand, the candidates of that strand (in left order) its backward links can reach: from
        // the first starting at or after right - reach (they may overlap it) to the last starting at or before right +
        // NEAR (same strand) or right (opposite strand); beyond those the far links' suffix sums take over. Found in
        // one sweep per strand in right order, where these bounds only grow.
        let reach = gr.max_same_ovlp.max(gr.max_opp_ovlp);
        let mut near_from = vec![[0usize; 2]; n];
        let mut near_to = vec![[0usize; 2]; n];
        let starts_at_most = |count: &mut usize, s: usize, x: i64| {
            while *count < by_left[s].len() && cands[by_left[s][*count]].left <= x {
                *count += 1;
            }
        };
        for gs in 0..2 {
            let (mut from, mut to) = ([0usize; 2], [0usize; 2]);
            for &k in &by_right[gs] {
                let right = cands[k].right;
                for s in 0..2 {
                    starts_at_most(&mut from[s], s, right - reach - 1);
                    starts_at_most(&mut to[s], s, if s == gs { right + NEAR } else { right });
                }
                (near_from[k], near_to[k]) = (from, to);
            }
        }
        // suffix sums: Fenwick over reversed rank
        let mut bfen = [LseFenwick::new(by_left[0].len()), LseFenwick::new(by_left[1].len())];
        let suffix = |r: &mut LastRead, f: &LseFenwick, len: usize, from: usize| -> f64 {
            if from >= len { NEG_INF } else { r.prefix(f, (len - 1 - from) as i64) }
        };
        let mut bfar_same = [LastRead::new(), LastRead::new()];
        let mut bfar_opp = [LastRead::new(), LastRead::new()];
        let mut bwd = vec![NEG_INF; n];
        for k in (0..n).rev() {
            let g = &cands[k];
            let gs = g.fwd as usize;
            let os = 1 - gs;
            let mut acc = 0.0f64; // path may end here
            let lg = [by_left[0].len(), by_left[1].len()];
            acc = lse(acc, suffix(&mut bfar_same[gs], &bfen[gs], lg[gs], near_to[k][gs]) + far);
            acc = lse(acc, suffix(&mut bfar_opp[os], &bfen[os], lg[os], near_to[k][os]) + far);
            for s in 0..2 {
                for &j in &by_left[s][near_from[k][s]..near_to[k][s]] {
                    let c = &cands[j];
                    // finished in reverse index order: j is done if j > k
                    if j <= k {
                        continue;
                    }
                    if compatible(g, c, gr) {
                        acc = lse(acc, link(g, c) + tau * w[j] + bwd[j]);
                    }
                }
            }
            bwd[k] = acc;
            let len = lg[gs];
            bfen[gs].add(len - 1 - rank_l[k], tau * w[k] + bwd[k]);
        }
        bwd
    };

    if !backward {
        let alpha = forward();
        let mut log_z = 0.0f64; // empty parse
        for k in 0..n {
            log_z = lse(log_z, alpha[k]);
        }
        return Posteriors { cands: Vec::new(), p_gene: Vec::new(), log_z };
    }
    let (alpha, bwd) = crate::par::join(forward, backward_pass);
    let mut log_z = 0.0f64; // empty parse
    for k in 0..n {
        log_z = lse(log_z, alpha[k]);
    }
    // consistency: the same partition function from the backward pass
    let mut log_z_b = 0.0f64;
    for k in 0..n {
        log_z_b = lse(log_z_b, tau * w[k] + bwd[k]);
    }
    if (log_z - log_z_b).abs() > 1e-6 * log_z.abs().max(1.0) {
        eprintln!("Warning: forward/backward partition functions differ: {log_z} vs {log_z_b}");
    }
    // an error, not a warning, so that the run does not go on with NaN probabilities and exit 0; with every weight and
    // evidence score bounded it means a number out of range somewhere (through main's die, which removes the staged
    // outputs)
    if !log_z.is_finite() {
        crate::die(&format!("Error: the posterior's partition function is not finite ({log_z}): a score is out of range (an option or evidence value?)"), 8);
    }
    let p_gene = (0..n).map(|k| (alpha[k] + bwd[k] - log_z).exp()).collect();
    let cands = cands.iter().zip(w).map(|(c, w)| Cand { w, ..c.clone() }).collect();
    Posteriors { cands, p_gene, log_z }
}

/// Per-ORF summaries: (stop node, P(ORF is a gene), candidate indices of its starts).
pub fn orf_summaries(post: &Posteriors) -> Vec<(usize, f64, Vec<usize>)> {
    let mut by_stop: std::collections::BTreeMap<usize, (f64, Vec<usize>)> = std::collections::BTreeMap::new();
    for (k, c) in post.cands.iter().enumerate() {
        let e = by_stop.entry(c.stop).or_insert((0.0, Vec::new()));
        e.0 += post.p_gene[k];
        e.1.push(k);
    }
    by_stop.into_iter().map(|(s, (p, v))| (s, p, v)).collect()
}

/// Per called gene: (P(its ORF is a gene), P(its start | the ORF)) under the posterior model; 0 where the gene is not
/// among the candidates.
pub fn gene_probabilities(post: &Posteriors, genes: &[crate::dp::Gene]) -> Vec<(f64, f64)> {
    let mut p_orf: std::collections::HashMap<usize, f64> = std::collections::HashMap::new();
    let mut p_cand: std::collections::HashMap<(usize, usize), f64> = std::collections::HashMap::new();
    for (k, c) in post.cands.iter().enumerate() {
        *p_orf.entry(c.stop).or_insert(0.0) += post.p_gene[k];
        p_cand.insert((c.start, c.stop), post.p_gene[k]);
    }
    genes
        .iter()
        .map(|g| {
            let po = p_orf.get(&g.stop).copied().unwrap_or(0.0);
            let pg = p_cand.get(&(g.start, g.stop)).copied().unwrap_or(0.0);
            // a NaN stays NaN (min(1.0) would print it as 1.0000)
            if po.is_nan() || pg.is_nan() {
                (f64::NAN, f64::NAN)
            } else {
                (po.min(1.0), if po > 0.0 { (pg / po).min(1.0) } else { 0.0 })
            }
        })
        .collect()
}

pub fn write_table<W: std::io::Write>(w: &mut W, rec: &crate::seq::Record, rec_no: usize, nodes: &[Node], post: &Posteriors) -> std::io::Result<()> {
    for (_, p_orf, ks) in orf_summaries(post) {
        for &k in &ks {
            let c = &post.cands[k];
            let s = &nodes[c.start];
            let t = if s.edge { "Edge" } else { ["ATG", "GTG", "TTG"][s.typ as usize] };
            let pg = post.p_gene[k];
            let cond = if p_orf > 0.0 { pg / p_orf } else { 0.0 };
            writeln!(
                w,
                "{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.6e}\t{:.6e}\t{:.6e}",
                rec_no, rec.short_header, if c.fwd { '+' } else { '-' }, c.left + 1, c.right + 1, t, c.w, pg, p_orf, cond
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dp;
    use crate::seq::Seq;

    /// A linear congruential generator, for reproducible sequences and scores.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }

        fn unit(&mut self) -> f64 {
            (self.next() % 1_000_000) as f64 / 1_000_000.0
        }
    }

    /// The nodes of a random sequence, with random scores.
    fn random_nodes(rng: &mut Lcg, len: usize) -> Vec<Node> {
        let seq = Seq::from_codes((0..len).map(|_| (rng.next() % 4) as u8).collect());
        let mut nodes = crate::node::create_nodes(&seq, 11, false);
        for nd in nodes.iter_mut() {
            nd.cscore = -6.0 + 18.0 * rng.unit();
            nd.sscore = -4.0 + 8.0 * rng.unit();
            nd.rscore = -2.0 + 3.0 * rng.unit();
            nd.uscore = -2.0 + 3.0 * rng.unit();
        }
        nodes
    }

    /// Forward-backward by brute force, every compatible pair of candidates linked: P(gene) per candidate and log Z.
    fn brute(nodes: &[Node], st_wt: f64, gr: &Grammar) -> (Vec<f64>, f64) {
        let cands = candidates(nodes);
        let n = cands.len();
        let w: Vec<f64> = cands.iter().map(|c| nodes[c.start].cscore + nodes[c.start].sscore).collect();
        let link = |a: &Cand, b: &Cand| gr.tau * (dp::igm(&nodes[a.end()], &nodes[b.begin()], st_wt) - gr.overlap_cost(a, b));
        let mut alpha = vec![NEG_INF; n];
        for k in 0..n {
            let mut acc = 0.0;
            for j in 0..k {
                if compatible(&cands[j], &cands[k], gr) {
                    acc = lse(acc, alpha[j] + link(&cands[j], &cands[k]));
                }
            }
            alpha[k] = gr.tau * w[k] + acc;
        }
        let mut bwd = vec![NEG_INF; n];
        for k in (0..n).rev() {
            let mut acc = 0.0;
            for l in k + 1..n {
                if compatible(&cands[k], &cands[l], gr) {
                    acc = lse(acc, link(&cands[k], &cands[l]) + gr.tau * w[l] + bwd[l]);
                }
            }
            bwd[k] = acc;
        }
        let log_z = alpha.iter().fold(0.0, |z, &a| lse(z, a));
        ((0..n).map(|k| (alpha[k] + bwd[k] - log_z).exp()).collect(), log_z)
    }

    /// The candidates' begin and end positions are their nodes', and igm_at on them is igm on the nodes, bit for bit, for
    /// every pair of candidates within 400 nt (adjacent genes, overlaps and both strands included).
    #[test]
    fn links_read_from_candidates() {
        let mut rng = Lcg(5);
        let nodes = random_nodes(&mut rng, 20_000);
        let cands = candidates(&nodes);
        let mut adjacent = 0;
        for (k, a) in cands.iter().enumerate() {
            assert_eq!((a.begin_ndx(), a.end_ndx()), (nodes[a.begin()].ndx, nodes[a.end()].ndx));
            for b in cands[k + 1..].iter().take_while(|b| b.left <= a.right + 400) {
                for (x, y) in [(a, b), (b, a)] {
                    let (n1, n2) = (&nodes[x.end()], &nodes[y.begin()]);
                    let at = dp::igm_at(x.end_ndx(), x.fwd, y.begin_ndx(), y.fwd, || (n1.rscore, n1.uscore), || (n2.rscore, n2.uscore), 4.35);
                    assert_eq!(dp::igm(n1, n2, 4.35).to_bits(), at.to_bits());
                    adjacent += (n2.ndx == n1.ndx + 2 || n2.ndx == n1.ndx - 1) as usize;
                }
            }
        }
        assert!(adjacent > 0);
    }

    /// The posterior's prefix sums, near windows and far links give what linking every compatible pair gives (the check
    /// that both passes agree cannot see an error they share, such as a wrong NEAR).
    #[test]
    fn forward_backward_is_the_brute_force() {
        let mut rng = Lcg(7);
        let wide = Grammar { tau: 0.3, max_same_ovlp: 203, max_opp_ovlp: 200, same_pen: 0.05, same_base: 10.0 };
        for gr in [Grammar::default(), Grammar { tau: 0.3, ..Default::default() }, wide] {
            let nodes = random_nodes(&mut rng, 30_000);
            let p = infer(&nodes, 4.35, &gr);
            let (pb, zb) = brute(&nodes, 4.35, &gr);
            assert!(pb.len() > 500, "{} candidates", pb.len());
            assert!((p.log_z - zb).abs() <= 1e-9 * zb.abs().max(1.0), "log Z {} against {zb}", p.log_z);
            for (k, (a, b)) in p.p_gene.iter().zip(&pb).enumerate() {
                assert!((a - b).abs() < 1e-7, "candidate {k}: {a} against {b}");
            }
        }
    }

    /// The DP's calls after the start tweak, as the record loop makes them under Skuld's overlap rule (with the tweak's
    /// opposite-strand guard), are a parse of the calling grammar: consecutive calls compatible.
    #[test]
    fn calls_are_a_parse_of_the_calling_grammar() {
        let mut rng = Lcg(11);
        let ovl = dp::Overlap { max_same: 200, pen: 0.05, base: 10.0, opp_guard: true };
        let gr = Grammar { tau: 0.3, max_same_ovlp: ovl.max_same + 3, max_opp_ovlp: 200, same_pen: ovl.pen, same_base: ovl.base };
        let mut calls = 0;
        for _ in 0..4 {
            let mut nodes = random_nodes(&mut rng, 100_000);
            let chain = dp::dprog_with(&mut nodes, dp::Mode::Final, &[1.0; 3], 4.35, &ovl);
            dp::modifiers_and_elimination(&mut nodes, &chain, 4.35);
            let mut genes = dp::gene_list(&nodes, &chain);
            dp::tweak_starts_with(&nodes, &mut genes, 4.35, &ovl);
            let mut c: Vec<Cand> = genes
                .iter()
                .map(|g| Cand { start: g.start, stop: g.stop, left: g.begin - 1, right: g.end - 1, fwd: nodes[g.start].fwd(), w: 0.0 })
                .collect();
            c.sort_by_key(|x| (x.left, x.right));
            for w in c.windows(2) {
                assert!(compatible(&w[0], &w[1], &gr), "{:?} then {:?}", w[0], w[1]);
            }
            calls += c.len();
        }
        assert!(calls > 1000, "{calls} calls");
    }
}
