//! Initiation-mechanism mixture: an explicit leaderless mechanism beside the Shine-Dalgarno one.
//!
//! A leaderless mRNA starts at the start codon, so the biologically relevant upstream signal is a
//! promoter, not a ribosome-binding site. Prodigal's start score always charges a start for lacking an
//! SD motif, so a leaderless start loses to an upstream candidate that happens to have one. Here the RBS
//! term r_k of each candidate start is replaced by a two-mechanism mixture
//!
//!   log( (1 - pi) e^{r_k}  +  pi e^{b + w * llr_k} )
//!
//! where llr_k is the log-likelihood ratio of a promoter box upstream of the start against the
//! position-specific background of the 40 nt upstream of candidate starts. The box is a 6-nt motif at a
//! learned distance (spacer) from the start codon, the form GeneMarkS-2 uses: llr_k = log sum_s P(s)
//! prod_i P_i(x) / Q(x), spacers 3..14 nt for bacteria (the -10 box) and 18..29 nt for archaea (TATA).
//! A fixed-position window (bacteria -16..-4) learns a diffuse pattern with pi near 0.65 for every gene;
//! the spacer form learns a sharp TAnnnT box. pi is the leaderless mixing weight, separate for transcription-unit
//! heads (no same-strand gene within 100 bp upstream) and internal genes; it is fixed, not learned
//! (Settings::pi_fixed).
//! The promoter model is learned per genome without labels by EM on the posterior over starts of
//! called genes, seeded with the textbook box and held near it by a Dirichlet prior, because
//! unconstrained EM drifts to a second SD-like signal.
//! A genome-level gate switches the mechanism on only when at least `gate` of the transcription-unit
//! heads' called starts lack an SD (r < 0): GeneMarkS-2's genome groups play the same role.
//! The change is normalised within each ORF so that the ORF's best total gene score is unchanged: it
//! redistributes among an ORF's starts and changes neither gene-likeness nor which genes are called.
//! (Normalising instead so that the best-by-mechanism start gets 0 lowers some ORFs' best scores and drops marginal
//! genes, e.g. in M. tuberculosis.)

use crate::dp::Gene;
use crate::node::Node;
use crate::posterior::Posteriors;
use crate::seq::Seq;


#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Domain {
    Bacteria,
    Archaea,
}

impl Domain {
    /// distances (nt) between the box's last base and the start codon that the box may sit at
    fn spacers(self) -> std::ops::RangeInclusive<i64> {
        match self {
            Domain::Bacteria => 3..=14,
            Domain::Archaea => 18..=29,
        }
    }
    /// seed consensus of the box (N: uniform)
    fn seed(self) -> &'static [u8; BOX] {
        match self {
            Domain::Bacteria => b"TANNNT",
            Domain::Archaea => b"TTTANN",
        }
    }
}

/// width of the promoter box, and the upstream window (-40..-1) its background is measured over
const BOX: usize = 6;
const UPSTREAM: i64 = 40;

#[derive(Debug, Clone)]
pub struct Settings {
    pub domain: Domain,
    pub b: f64,
    pub w: f64,
    pub pi0: f64,
    pub alpha: f64,
    pub gate: f64,
    pub head_gap: i64,
    pub iters: usize,
    /// fixed mixing weights (transcription-unit heads, internal genes); None: learned by EM from pi0.
    /// EM is not a good judge of them: with w acting as a temperature it drives pi to ~0.6, which makes
    /// the leaderless alternative cheap and moves starts to weak boxes without a promoter.
    /// The values chosen are small, so log(1 - pi) ~ 0 and log pi + b acts as an offset in score units:
    /// the leaderless term c + w * llr must beat the SD term r
    pub pi_fixed: Option<(f64, f64)>,
}

impl Default for Settings {
    fn default() -> Self {
        // chosen leave one genome out on N-terminal, TSS-leaderless and Ribo-seq starts: offsets -9 (transcription-unit
        // heads) and -13 (internal genes), box weight 6
        Settings { domain: Domain::Bacteria, b: 0.0, w: 6.0, pi0: 0.05, alpha: 50.0, gate: 0.2, head_gap: 100, iters: 6,
                   pi_fixed: Some(((-9.0f64).exp(), (-13.0f64).exp())) }
    }
}

#[derive(Debug, Clone)]
pub struct Mechanism {
    pub on: bool,
    pub gate_stat: f64,
    pub spacers: Vec<i64>,
    /// log P(base | box position)
    pub motif: Vec<[f64; 4]>,
    /// log Q(base | position) over the upstream window -40..-1
    pub qlog: Vec<[f64; 4]>,
    /// log P(spacer)
    pub lsp: Vec<f64>,
    pub lpi_head: f64,
    pub lpi_int: f64,
    pub b: f64,
    pub w: f64,
}

impl Mechanism {
    /// Text form (a metagenome-library sidecar next to a training file).
    pub fn to_text(&self) -> String {
        let row = |v: &[f64]| v.iter().map(|x| format!("{x:e}")).collect::<Vec<_>>().join(" ");
        let mut out = format!("skuld-mechanism 1\n{} {:e} {:e} {:e} {:e} {:e}\n", self.on as u8, self.gate_stat, self.lpi_head,
                              self.lpi_int, self.b, self.w);
        out += &self.spacers.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ");
        out += "\n";
        out += &row(&self.lsp);
        out += &format!("\n{} {}\n", self.motif.len(), self.qlog.len());
        for r in self.motif.iter().chain(&self.qlog) {
            out += &row(r);
            out += "\n";
        }
        out
    }

    pub fn from_text(text: &str) -> Result<Self, String> {
        let mut lines = text.lines();
        if lines.next() != Some("skuld-mechanism 1") {
            return Err("not a Skuld mechanism model".to_string());
        }
        // finite values only
        let nums = |l: Option<&str>| -> Result<Vec<f64>, String> {
            l.ok_or("mechanism model: truncated")?
                .split_whitespace()
                .map(|x| x.parse::<f64>().map_err(|e| e.to_string()).and_then(|f| if f.is_finite() { Ok(f) } else { Err(format!("mechanism model: non-finite value {x}")) }))
                .collect()
        };
        let h = nums(lines.next())?;
        if h.len() != 6 {
            return Err("mechanism model: bad header".to_string());
        }
        let spacers = nums(lines.next())?;
        let lsp = nums(lines.next())?;
        let n = nums(lines.next())?;
        if n.len() != 2 || lsp.len() != spacers.len() {
            return Err("mechanism model: bad sizes".to_string());
        }
        // the shapes the model scores with (other counts or spacers would panic): BOX motif rows and UPSTREAM
        // background rows, and whole spacers that leave the box inside the window
        if n != [BOX as f64, UPSTREAM as f64] || !spacers.iter().all(|&s| s.fract() == 0.0 && (0.0..=(UPSTREAM - BOX as i64) as f64).contains(&s)) {
            return Err(format!("mechanism model: {BOX} motif and {UPSTREAM} background rows and whole spacers of 0 to {} nt needed", UPSTREAM - BOX as i64));
        }
        let spacers: Vec<i64> = spacers.into_iter().map(|x| x as i64).collect();
        let mut rows = Vec::new();
        for _ in 0..(n[0] as usize + n[1] as usize) {
            let r = nums(lines.next())?;
            if r.len() != 4 {
                return Err("mechanism model: a position needs four values".to_string());
            }
            rows.push([r[0], r[1], r[2], r[3]]);
        }
        let qlog = rows.split_off(n[0] as usize);
        Ok(Mechanism { on: h[0] != 0.0, gate_stat: h[1], spacers, motif: rows, qlog, lsp, lpi_head: h[2], lpi_int: h[3], b: h[4], w: h[5] })
    }
}

/// The 40 nt upstream of a start (positions -40..-1), None near a sequence end.
fn upstream(seq: &Seq, nd: &Node) -> Option<Vec<u8>> {
    let (s, st) = crate::score::strand_view(seq, nd);
    if st < UPSTREAM || st > s.len() as i64 {
        return None;
    }
    Some(s[(st - UPSTREAM) as usize..st as usize].to_vec())
}

/// Index of the box's first base in the upstream window for a spacer.
fn box_at(spacer: i64) -> usize {
    (UPSTREAM - spacer - BOX as i64) as usize
}

/// Per-spacer terms log P(s) + log prod_i P_i(x) / Q_i(x).
fn spacer_terms(motif: &[[f64; 4]], qlog: &[[f64; 4]], lsp: &[f64], spacers: &[i64], x: &[u8]) -> Vec<f64> {
    spacers.iter().zip(lsp).map(|(&s, &l)| {
        let a = box_at(s);
        l + (0..BOX).map(|i| motif[i][x[a + i] as usize] - qlog[a + i][x[a + i] as usize]).sum::<f64>()
    }).collect()
}

fn lae(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    if m == f64::NEG_INFINITY { m } else { m + ((a - m).exp() + (b - m).exp()).ln() }
}

fn lse(v: &[f64]) -> f64 {
    v.iter().fold(f64::NEG_INFINITY, |a, &b| lae(a, b))
}

fn normalise(row: &[f64; 4]) -> [f64; 4] {
    let t: f64 = row.iter().sum();
    [(row[0] / t).ln(), (row[1] / t).ln(), (row[2] / t).ln(), (row[3] / t).ln()]
}

/// For every start node: true when no same-strand called gene ends within `gap` bp upstream of it
/// (its own gene excluded), i.e. the start would head a transcription unit.
pub fn head_flags(nodes: &[Node], genes: &[Gene], gap: i64) -> Vec<bool> {
    // spans in strand-normalised coordinates (minus strand negated, so "upstream" is always lower)
    let mut spans: [Vec<(i64, i64)>; 2] = [Vec::new(), Vec::new()];
    for g in genes {
        let (a, z) = (nodes[g.start].ndx, nodes[g.stop].ndx);
        if nodes[g.start].fwd() {
            spans[0].push((a, z + 2));
        } else {
            spans[1].push((-a, -(z - 2)));
        }
    }
    for v in spans.iter_mut() {
        v.sort_by_key(|x| x.1);
    }
    nodes
        .iter()
        .map(|nd| {
            if !nd.is_start() {
                return false;
            }
            let (si, s, stop) = if nd.fwd() { (0, nd.ndx, nd.partner) } else { (1, -nd.ndx, -nd.partner) };
            let v = &spans[si];
            // genes ending before this ORF's stop, nearest end first, that begin upstream of the start
            let k = v.partition_point(|x| x.1 < stop);
            let nearest = v[..k].iter().rev().find(|x| x.0 < s);
            match nearest {
                Some(&(_, hi)) => s - hi - 1 > gap,
                None => true,
            }
        })
        .collect()
}

struct Item {
    lp: Vec<f64>,
    r: Vec<f64>,
    head: Vec<bool>,
    x: Vec<Option<Vec<u8>>>,
}

/// Learn the mechanism for a genome from its nodes (context model already applied), the posterior over
/// them, and transcription-unit head flags from a first decoding. `sd_r`: per node, the SD-bin RBS score to use
/// for the genome gate instead of the node's own RBS score (needed when the RBS term comes from the non-SD motif
/// model, whose score is never negative, so 'no SD' could not be seen: Skuld's model); None = the node's rscore
/// (Prodigal's SD-test RBS model, as in the gate's restart).
pub fn train(seq: &Seq, nodes: &[Node], post: &Posteriors, heads: &[bool], tau: f64, set: &Settings, sd_r: Option<&[f64]>) -> Mechanism {
    let spacers: Vec<i64> = set.domain.spacers().collect();
    let mut items = Vec::new();
    let mut q = vec![[0.5f64; 4]; UPSTREAM as usize];
    let (mut heads_n, mut heads_nosd) = (0usize, 0usize);
    for (_, p_orf, ks) in crate::posterior::orf_summaries(post) {
        if p_orf <= 0.5 {
            continue;
        }
        let ks: Vec<usize> = ks.into_iter().filter(|&k| !nodes[post.cands[k].start].edge).collect();
        if ks.is_empty() {
            continue;
        }
        let mut it = Item { lp: vec![], r: vec![], head: vec![], x: vec![] };
        for &k in &ks {
            let nd = &nodes[post.cands[k].start];
            it.lp.push((post.p_gene[k] / p_orf).max(1e-300).ln());
            it.r.push(nd.rscore);
            it.head.push(heads[post.cands[k].start]);
            let w = upstream(seq, nd);
            if let Some(w) = &w {
                for (i, &b) in w.iter().enumerate() {
                    q[i][b as usize] += 1.0;
                }
            }
            it.x.push(w);
        }
        let best = (0..it.lp.len()).max_by(|&a, &b| it.lp[a].total_cmp(&it.lp[b])).unwrap();
        if it.head[best] {
            heads_n += 1;
            let r_gate = match sd_r {
                Some(v) => v[post.cands[ks[best]].start],
                None => it.r[best],
            };
            heads_nosd += (r_gate < 0.0) as usize;
        }
        items.push(it);
    }
    let gate_stat = if heads_n > 0 { heads_nosd as f64 / heads_n as f64 } else { 0.0 };
    let qlog: Vec<[f64; 4]> = q.iter().map(normalise).collect();
    // seed: the textbook box (0.7 / 0.1 at its fixed bases, uniform at N); spacers uniform
    // letters in the base encoding's order (A0 G1 C2 T3, seq.rs)
    let p0: Vec<[f64; 4]> = set.domain.seed().iter().map(|&c| match b"AGCT".iter().position(|&x| x == c) {
        Some(b) => {
            let mut row = [0.1f64; 4];
            row[b] = 0.7;
            row
        }
        None => [0.25; 4],
    }).collect();
    let prior: Vec<[f64; 4]> = p0.iter().map(|row| row.map(|v| set.alpha * v)).collect();
    let mut motif: Vec<[f64; 4]> = p0.iter().map(|row| row.map(f64::ln)).collect();
    let mut lsp = vec![-(spacers.len() as f64).ln(); spacers.len()];
    let (mut lpi_h, mut lpi_i) = match set.pi_fixed {
        Some((h, i)) => (h.ln(), i.ln()),
        None => (set.pi0.ln(), (set.pi0 / 10.0).ln()),
    };
    for _ in 0..set.iters {
        let mut counts = prior.clone();
        let mut spc = vec![1.0f64; spacers.len()];
        let (mut rh, mut nh, mut ri, mut ni) = (0.0f64, 0usize, 0.0f64, 0usize);
        // each start's box terms under the current model, the ORFs side by side
        let all_terms: Vec<Vec<Option<Vec<f64>>>> =
            crate::par::map(&items, |it| it.x.iter().map(|x| x.as_ref().map(|x| spacer_terms(&motif, &qlog, &lsp, &spacers, x))).collect());
        for (it, terms) in items.iter().zip(all_terms) {
            let n = it.lp.len();
            let mut s_sd = vec![0.0; n];
            let mut s_ll = vec![0.0; n];
            let mut llr = vec![-50.0; n];
            let mut z = f64::NEG_INFINITY;
            for k in 0..n {
                if let Some(t) = &terms[k] {
                    llr[k] = lse(t);
                }
                let lpi = if it.head[k] { lpi_h } else { lpi_i };
                s_sd[k] = it.lp[k] + tau * (-lpi.exp()).ln_1p();
                s_ll[k] = it.lp[k] + tau * (lpi + set.b + set.w * llr[k] - it.r[k]);
                z = lae(z, lae(s_sd[k], s_ll[k]));
            }
            let mut tot = 0.0;
            let mut best = (f64::NEG_INFINITY, 0usize);
            for k in 0..n {
                if let (Some(t), Some(x)) = (&terms[k], &it.x[k]) {
                    let g = (s_ll[k] - z).exp();
                    tot += g;
                    // the leaderless responsibility is shared over spacers by their posterior
                    for (j, &s) in spacers.iter().enumerate() {
                        let wj = g * (t[j] - llr[k]).exp();
                        let a = box_at(s);
                        for i in 0..BOX {
                            counts[i][x[a + i] as usize] += wj;
                        }
                        spc[j] += wj;
                    }
                }
                let s = lae(s_sd[k], s_ll[k]);
                if s > best.0 {
                    best = (s, k);
                }
            }
            if it.head[best.1] { rh += tot; nh += 1; } else { ri += tot; ni += 1; }
        }
        motif = counts.iter().map(normalise).collect();
        let t: f64 = spc.iter().sum();
        lsp = spc.iter().map(|v| (v / t).ln()).collect();
        if set.pi_fixed.is_none() {
            lpi_h = (rh / nh.max(1) as f64).clamp(1e-4, 0.9).ln();
            lpi_i = (ri / ni.max(1) as f64).clamp(1e-4, 0.9).ln();
        }
    }
    Mechanism { on: gate_stat >= set.gate, gate_stat, spacers, motif, qlog, lsp, lpi_head: lpi_h, lpi_int: lpi_i, b: set.b, w: set.w }
}

/// Replace each non-edge start's RBS term by the mixture, normalised within each ORF.
/// `orf_list`: the nodes' ORFs (score::orfs).
pub fn apply(m: &Mechanism, seq: &Seq, nodes: &mut [Node], orf_list: &[Vec<usize>], heads: &[bool]) {
    if !m.on {
        return;
    }
    for orf in orf_list {
        let deltas: Vec<Option<f64>> = orf
            .iter()
            .map(|&i| {
                let nd = &nodes[i];
                if nd.edge {
                    return None;
                }
                let llr = match upstream(seq, nd) {
                    Some(x) => lse(&spacer_terms(&m.motif, &m.qlog, &m.lsp, &m.spacers, &x)),
                    None => -50.0,
                };
                let lpi = if heads[i] { m.lpi_head } else { m.lpi_int };
                Some(lae((-lpi.exp()).ln_1p() + nd.rscore, lpi + m.b + m.w * llr) - nd.rscore)
            })
            .collect();
        // shift so the ORF's best total gene score (cscore + sscore over its starts) is unchanged: the
        // mixture changes which start is best, never how gene-like the ORF is
        let total = |i: usize| nodes[i].cscore + nodes[i].sscore;
        let before = orf.iter().map(|&i| total(i)).fold(f64::NEG_INFINITY, f64::max);
        let after = orf.iter().zip(&deltas).map(|(&i, d)| total(i) + d.unwrap_or(0.0)).fold(f64::NEG_INFINITY, f64::max);
        let shift = after - before;
        for (&i, d) in orf.iter().zip(deltas) {
            if let Some(d) = d {
                nodes[i].sscore += d - shift;
            }
        }
    }
}

/// A short report: gate, leaderless offsets and weight, the learned box (upper case P >= 0.5, lower case >= 0.35) and
/// its most frequent spacers.
pub fn describe(m: &Mechanism) -> String {
    let cons: String = m.motif.iter().map(|row| {
        let (k, v) = row.iter().enumerate().fold((0, f64::NEG_INFINITY), |a, (k, &v)| if v > a.1 { (k, v) } else { a });
        let c = ['A', 'G', 'C', 'T'][k];
        if v.exp() >= 0.5 { c } else if v.exp() >= 0.35 { c.to_ascii_lowercase() } else { 'n' }
    }).collect();
    let mut sp: Vec<(i64, f64)> = m.spacers.iter().zip(&m.lsp).map(|(&s, &l)| (s, l.exp())).collect();
    sp.sort_by(|a, b| b.1.total_cmp(&a.1));
    // the most likely spacers (box to start codon), as a range
    let (lo, hi) = sp.iter().take(3).fold((i64::MAX, i64::MIN), |(a, b), (s, _)| (a.min(*s), b.max(*s)));
    if m.on {
        let at = if lo == hi { format!("{lo} bp") } else { format!("{lo} to {hi} bp") };
        format!("Start sites: leaderless genes, with the promoter box {cons} {at} before the start codon")
    } else {
        "Start sites: few leaderless genes".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sidecar_shapes_checked() {
        // other row counts, or spacers outside the window, are an error (they would panic when scored)
        let text = |spacer: &str, n: &str, rows: usize| {
            format!("skuld-mechanism 1\n1 0 0 0 0 0\n{spacer}\n0\n{n}\n{}", "0 0 0 0\n".repeat(rows))
        };
        assert!(Mechanism::from_text(&text("7", "6 40", 46)).is_ok());
        assert!(Mechanism::from_text(&text("7", "2 40", 42)).is_err());
        assert!(Mechanism::from_text(&text("35", "6 40", 46)).is_err());
        assert!(Mechanism::from_text(&text("-1", "6 40", 46)).is_err());
        assert!(Mechanism::from_text(&text("7.5", "6 40", 46)).is_err());
    }
}
