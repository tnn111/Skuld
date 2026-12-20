//! Training phase (spec 03): GC frame plot, frame bias, first DP pass, hexamer table,
//! SD start training, SD usage test and non-SD motif training.

use crate::dp::{self, Mode};
use crate::fp;
use crate::node::{self, Node};
use crate::params::Params;
use crate::score::{self, strand_view};
use crate::sd;
use crate::seq::{codon, word, TrainingInput};
use crate::tables;

fn argmax3(a: f64, b: f64, c: f64) -> usize {
    if a > b {
        if a > c { 0 } else { 2 }
    } else if b > c {
        1
    } else {
        2
    }
}

/// F(p): frame of the block containing p whose base has the most windowed G+C (spec 03 §3.1).
fn gc_frame_plot(s: &[u8]) -> Vec<u8> {
    let n = s.len();
    // prefix sums of G/C per residue class mod 3
    let mut pre = vec![[0u32; 3]; n + 1];
    for i in 0..n {
        pre[i + 1] = pre[i];
        if s[i] == 1 || s[i] == 2 {
            pre[i + 1][i % 3] += 1;
        }
    }
    let t = |i: usize| -> f64 {
        let lo = i.saturating_sub(57);
        let hi = (i + 57).min(n - 1);
        (pre[hi + 1][i % 3] - pre[lo][i % 3]) as f64
    };
    let mut f = vec![2u8; n];
    let mut b = 0usize;
    while b + 2 < n {
        let w = argmax3(t(b), t(b + 1), t(b + 2)) as u8;
        f[b] = w;
        f[b + 1] = w;
        f[b + 2] = w;
        b += 3;
    }
    f
}

/// Each start's frame-plot counts over its gene, from the start to the stop in steps of 3 (spec 03 §3.2). The starts of an
/// ORF share its stop and frame, so one walk outward from the stop counts for all of them, nearest first, in place of a
/// walk per start over its whole gene (that is quadratic in the ORF's length, seconds on giant ORFs; the counts are
/// integers, so the scores are the same).
fn frame_scores(nodes: &mut [Node], f: &[u8]) {
    let mut by_orf: crate::fasthash::FastMap<(i64, i8), Vec<usize>> = Default::default();
    for (i, nd) in nodes.iter().enumerate() {
        if nd.is_start() {
            by_orf.entry((nd.partner, nd.strand)).or_default().push(i);
        }
    }
    for ((p, _), mut starts) in by_orf {
        starts.sort_by_key(|&i| (nodes[i].ndx - p).abs());
        let mut ctr = [0i64; 3];
        // the next position to count, from the stop toward the starts
        let mut j = p;
        for &i in &starts {
            let nd = &mut nodes[i];
            let fr = nd.frame() as i64;
            let fwd = nd.fwd();
            while (fwd && j >= nd.ndx) || (!fwd && j <= nd.ndx) {
                let fj = f[j as usize] as i64;
                let c = if fwd { (fj - fr).rem_euclid(3) } else { (fr - fj).rem_euclid(3) };
                ctr[c as usize] += 1;
                j += if fwd { -3 } else { 3 };
            }
            let l = ((p - nd.ndx).abs() + 3) as f64;
            for c in 0..3 {
                nd.gc_score[c] = (3.0 * ctr[c] as f64) / l;
            }
            nd.gc_bias = argmax3(ctr[0] as f64, ctr[1] as f64, ctr[2] as f64) as u8;
        }
    }
}

fn frame_bias(nodes: &[Node]) -> [f64; 3] {
    let mut b = [0.0f64; 3];
    for nd in nodes.iter().filter(|x| x.is_start()) {
        let len = ((nd.partner - nd.ndx).abs() + 1) as f64;
        let k = nd.gc_bias as usize;
        b[k] += (nd.gc_score[k] * len) / 1000.0;
    }
    let tot = b[0] + b[1] + b[2];
    for v in b.iter_mut() {
        *v *= 3.0 / tot;
    }
    b
}

/// How tandem repeats in the training genes enter the hexamer (coding) table. In Patescibacteriota genomes, antisense
/// readings of GC-rich Gly-X-Y repeats are picked as training genes and their few repeated hexamers over thousands of
/// codons make themselves look coding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RepeatTraining {
    /// Prodigal: every in-frame hexamer of every training gene counts
    All,
    /// codons in tandem-repeat protein windows of the training genes (windows whose residues repeat at some period
    /// 1-12: tandem_repeats) are left out of the coding counts, and their positions out of the background counts
    Tandem,
}

const LC_WIN: usize = 30;

const TANDEM_PMAX: usize = 12;
const TANDEM_MIN: f64 = 0.5;

/// Residues of a protein inside a tandem repeat: a 30-residue window in which, for some period p = 1..12, at least
/// half of the residues equal the residue p positions on. Separates the repeat genes of Patescibacteriota (55-75% of
/// codons) from ordinary genes (0.1-1%, M. tuberculosis 3%), unlike a mask of all low-complexity windows.
pub fn tandem_repeats(prot: &[u8]) -> Vec<bool> {
    let n = prot.len();
    let mut m = vec![false; n];
    if n < LC_WIN + TANDEM_PMAX {
        return m;
    }
    let mut best = vec![0.0f64; n - LC_WIN + 1];
    for per in 1..=TANDEM_PMAX {
        let mut cs = vec![0u32; n + 1];
        for j in 0..n {
            cs[j + 1] = cs[j] + (j + per < n && prot[j] == prot[j + per]) as u32;
        }
        for (i, b) in best.iter_mut().enumerate() {
            let v = (cs[i + LC_WIN - per] - cs[i]) as f64 / (LC_WIN - per) as f64;
            if v > *b {
                *b = v;
            }
        }
    }
    for (i, &b) in best.iter().enumerate() {
        if b >= TANDEM_MIN {
            for x in m.iter_mut().skip(i).take(LC_WIN) {
                *x = true;
            }
        }
    }
    m
}

fn hexamer_table(nodes: &[Node], genes: &[dp::Gene], fwd: &[u8], rev: &[u8], table: u8, mode: RepeatTraining) -> Vec<f64> {
    let n = fwd.len();
    // each training gene: strand array, first codon, length with the stop codon
    let spans: Vec<(&[u8], i64, i64, bool)> = genes.iter().map(|g| {
        let (s, st) = (&nodes[g.start], &nodes[g.stop]);
        if s.fwd() {
            (fwd, s.ndx, st.ndx + 3 - s.ndx, true)
        } else {
            (rev, n as i64 - 1 - s.ndx, s.ndx - st.ndx + 3, false)
        }
    }).collect();
    // Tandem: the tandem-repeat codons per gene, and their genome positions (forward coordinates)
    let mut lc: Vec<Vec<bool>> = Vec::new();
    let mut masked_pos = vec![0u32; n + 1];
    let masking = mode == RepeatTraining::Tandem;
    if masking {
        for &(arr, from, len, is_fwd) in &spans {
            let ncod = (len / 3 - 1).max(0) as usize;
            let prot: Vec<u8> = (0..ncod).map(|i| tables::translate(table, codon(arr, from as usize + 3 * i), false)).collect();
            let m = tandem_repeats(&prot);
            for (i, &x) in m.iter().enumerate() {
                if x {
                    for k in 0..3 {
                        let r = from as usize + 3 * i + k;
                        let f = if is_fwd { r } else { n - 1 - r };
                        masked_pos[f + 1] = 1;
                    }
                }
            }
            lc.push(m);
        }
        for i in 1..=n {
            masked_pos[i] += masked_pos[i - 1];
        }
    }
    let any_masked = |a: usize, b: usize| masked_pos[b + 1] > masked_pos[a];
    let mut bgc = vec![0u64; 4096];
    let mut bg_tot = 0u64;
    for i in 0..=(n - 6) {
        if !masking || !any_masked(i, i + 5) {
            bgc[word(fwd, i, 6)] += 1;
            bg_tot += 1;
        }
        if !masking || !any_masked(n - 6 - i, n - 1 - i) {
            bgc[word(rev, i, 6)] += 1;
            bg_tot += 1;
        }
    }
    let bg_tot = bg_tot as f64;
    let mut gcount = vec![0u64; 4096];
    let mut gtot = 0u64;
    for (gi, &(arr, from, len, _)) in spans.iter().enumerate() {
        let mut off = 0i64;
        while off <= len - 9 {
            let w = word(arr, (from + off) as usize, 6);
            let i = (off / 3) as usize;
            let keep = match mode {
                RepeatTraining::All => true,
                RepeatTraining::Tandem => !lc[gi].get(i).copied().unwrap_or(false) && !lc[gi].get(i + 1).copied().unwrap_or(false),
            };
            if keep {
                gcount[w] += 1;
                gtot += 1;
            }
            off += 3;
        }
    }
    let mut dc = vec![0.0f64; 4096];
    for w in 0..4096 {
        let prob = gcount[w] as f64 / gtot as f64;
        let bg = bgc[w] as f64 / bg_tot;
        let v = if prob == 0.0 && bg != 0.0 {
            -5.0
        } else if bg == 0.0 {
            0.0
        } else {
            (prob / bg).ln()
        };
        dc[w] = v.clamp(-5.0, 5.0);
    }
    dc
}

fn clip(v: f64, lo: f64, hi: f64) -> f64 {
    if v > hi {
        hi
    } else if v < lo {
        lo
    } else {
        v
    }
}

fn chosen_bin(r: [u8; 2], w: &[f64; 28]) -> usize {
    let (r0, r1) = (r[0] as usize, r[1] as usize);
    if w[r0] > w[r1] + 1.0 || r1 == 0 {
        r0
    } else if w[r0] < w[r1] - 1.0 || r0 == 0 {
        r1
    } else {
        r0.max(r1)
    }
}

fn count_upstream(ups: &mut [[f64; 4]; 32], s: &[u8], st: i64) {
    for (slot, off) in [1i64, 2].into_iter().chain(15..=44).enumerate() {
        let pos = st - off;
        if pos >= 0 {
            ups[slot][s[pos as usize] as usize] += 1.0;
        }
    }
}

fn convert_upstream(ups: &mut [[f64; 4]; 32], gc: f64) {
    for slot in ups.iter_mut() {
        let s: f64 = slot.iter().sum();
        if s == 0.0 {
            *slot = [0.0; 4];
            continue;
        }
        for b in 0..4 {
            let p = slot[b] / s;
            let at = b == 0 || b == 3;
            let denom = if gc > 0.1 && gc < 0.9 {
                if at { 1.0 - gc } else { gc }
            } else if gc <= 0.1 {
                if at { 0.90 } else { 0.10 }
            } else if at {
                0.10
            } else {
                0.90
            };
            slot[b] = clip((p * 2.0 / denom).ln(), -4.0, 4.0);
        }
    }
}

/// The forward then reverse "best start per ORF" passes shared by SD and non-SD training.
/// `value(node)` gives a start's value; `observe(node_index)` is called for every ORF whose best
/// start reaches the threshold.
fn best_start_passes(nodes: &[Node], sthresh: f64, value: impl Fn(&Node) -> f64, mut observe: impl FnMut(usize)) {
    let n = nodes.len();
    for forward in [true, false] {
        let mut best = [0.0f64; 3];
        let mut best_node: [Option<usize>; 3] = [None; 3];
        // (generic, not dyn: value and observe inlined)
        for t in 0..n {
            let i = if forward { t } else { n - 1 - t };
            let nd = &nodes[i];
            if nd.fwd() != forward || (nd.is_start() && nd.edge) {
                continue;
            }
            let fr = nd.frame();
            if nd.is_start() {
                let v = value(nd);
                if v >= best[fr] {
                    best[fr] = v;
                    best_node[fr] = Some(i);
                }
            } else {
                if best[fr] >= sthresh
                    && let Some(b) = best_node[fr] {
                        observe(b);
                    }
                best[fr] = 0.0;
                best_node[fr] = None;
            }
        }
    }
}

fn type_background(nodes: &[Node]) -> [f64; 3] {
    let mut c = [0.0f64; 3];
    let mut tot = 0.0f64;
    for nd in nodes.iter().filter(|x| x.is_start()) {
        c[nd.typ as usize] += 1.0;
        tot += 1.0;
    }
    [c[0] / tot, c[1] / tot, c[2] / tot]
}

fn log_weights<const K: usize>(real: &[f64; K], bg: &[f64; K], out: &mut [f64; K]) {
    let sum: f64 = real.iter().sum();
    if sum == 0.0 {
        *out = [0.0; K];
        return;
    }
    for k in 0..K {
        let v = if bg[k] != 0.0 { ((real[k] / sum) / bg[k]).ln() } else { -4.0 };
        out[k] = clip(v, -4.0, 4.0);
    }
}

fn sd_training(nodes: &[Node], seq: &crate::seq::Seq, p: &mut Params) {
    let wt = p.st_wt;
    p.type_wt = [0.0; 3];
    p.rbs_wt = [0.0; 28];
    p.ups_comp = [[0.0; 4]; 32];
    let tbg = type_background(nodes);
    let mut sthresh = 35.0f64;
    let nn = nodes.len() as f64;
    for iter in 0..10 {
        let mut rbg = [0.0f64; 28];
        let mut rtot = 0.0f64;
        for nd in nodes.iter().filter(|x| x.is_start() && !x.edge) {
            rbg[chosen_bin(nd.rbs, &p.rbs_wt)] += 1.0;
            rtot += 1.0;
        }
        for v in rbg.iter_mut() {
            *v /= rtot;
        }
        let mut rreal = [0.0f64; 28];
        let mut treal = [0.0f64; 3];
        let rbs_wt = p.rbs_wt;
        let type_wt = p.type_wt;
        let mut ups = p.ups_comp;
        let last = iter == 9;
        {
            let value = |nd: &Node| {
                let c1 = fp::madd(wt, rbs_wt[chosen_bin(nd.rbs, &rbs_wt)], nd.cscore);
                fp::madd(wt, type_wt[nd.typ as usize], c1)
            };
            let mut observe = |b: usize| {
                let nd = &nodes[b];
                rreal[chosen_bin(nd.rbs, &rbs_wt)] += 1.0;
                treal[nd.typ as usize] += 1.0;
                if last {
                    let (s, st) = strand_view(seq, nd);
                    count_upstream(&mut ups, s, st);
                }
            };
            best_start_passes(nodes, sthresh, value, &mut observe);
        }
        p.ups_comp = ups;
        let tsum: f64 = treal.iter().sum();
        log_weights(&rreal, &rbg, &mut p.rbs_wt);
        log_weights(&treal, &tbg, &mut p.type_wt);
        if tsum <= nn / 2000.0 {
            sthresh /= 2.0;
        }
    }
    convert_upstream(&mut p.ups_comp, p.gc);
}

fn uses_sd(w: &[f64; 28]) -> bool {
    !(w[0] >= 0.0
        || (w[16] < 1.0 && w[13] < 1.0 && w[15] < 1.0 && (w[0] >= -0.5 || (w[22] < 2.0 && w[24] < 2.0 && w[27] < 2.0))))
}

const CELLS: usize = 4 * 4 * 4096;

#[inline]
fn cell(lambda: usize, class: usize, idx: usize) -> usize {
    (lambda * 4 + class) * 4096 + idx
}

/// Count a node's motif into a table (spec 03 §3.10), given its search result and stage; `w`: the start's upstream
/// words (`sd::motif_words`), of which the word of length l at position j is the first l bases of the 6-mer at j.
fn count_motif(m: &mut [f64], z: &mut f64, w: &[u16; 16], st: i64, nd: &Node, stage: u8) {
    let word = |j: i64, l: usize| w[(j - (st - 21)) as usize] as usize & ((1 << (2 * l)) - 1);
    let mot = nd.mot;
    if mot.len == 0 {
        *z += 1.0;
        return;
    }
    match stage {
        0 => {
            for l in (3..=6usize).rev() {
                let li = l as i64;
                for j in (st - 15 - li)..=(st - 3 - li) {
                    if j < 0 {
                        continue;
                    }
                    let idx = word(j, l);
                    for class in 0..4 {
                        m[cell(l - 3, class, idx)] += 1.0;
                    }
                }
            }
        }
        1 => {
            m[cell(mot.len as usize - 3, mot.class as usize, mot.index as usize)] += 1.0;
            let l = mot.len as i64;
            for lp in 3..mot.len as usize {
                let lpi = lp as i64;
                for j in (st - mot.spacer as i64 - l)..=(st - mot.spacer as i64 - lpi) {
                    if j < 0 {
                        continue;
                    }
                    let idx = word(j, lp);
                    let class = sd::spacer_class(st - j - lpi);
                    m[cell(lp - 3, class, idx)] += 1.0;
                }
            }
        }
        _ => {
            m[cell(mot.len as usize - 3, mot.class as usize, mot.index as usize)] += 1.0;
        }
    }
}

fn sub(w: usize, from: usize, k: usize) -> usize {
    (w >> (2 * from)) & ((1 << (2 * k)) - 1)
}

fn coverage_map(real: &[f64], ngenes: f64) -> Vec<u8> {
    let mut cov = vec![0u8; CELLS];
    // 3-mers: good in all four classes if good in any class
    for idx in 0..64 {
        let good = (0..4).any(|c| real[cell(0, c, idx)] / ngenes >= 0.2);
        if good {
            for c in 0..4 {
                cov[cell(0, c, idx)] = 1;
            }
        }
    }
    for c in 0..4 {
        let g3 = |w: usize| cov[cell(0, c, w)] == 1;
        // 4-mers
        let mut v4 = vec![0u8; 256];
        for w in 0..256 {
            if g3(sub(w, 0, 3)) && g3(sub(w, 1, 3)) {
                v4[w] = 1;
            }
        }
        // 5-mers
        let mut v5 = vec![0u8; 1024];
        for w in 0..1024 {
            if g3(sub(w, 0, 3)) && g3(sub(w, 1, 3)) && g3(sub(w, 2, 3)) {
                v5[w] = 1;
            }
        }
        let mut v5f = v5.clone();
        for w in 0..1024 {
            if v5[w] == 1 {
                continue;
            }
            let base = w & !(3 << 4);
            if (0..4).any(|b| v5[base | (b << 4)] == 1) {
                v5f[w] = 2;
            }
        }
        // 6-mers
        let mut v6 = vec![0u8; 4096];
        for w in 0..4096 {
            let (a, b) = (v5f[sub(w, 0, 5)], v5f[sub(w, 1, 5)]);
            v6[w] = if a == 0 || b == 0 { 0 } else if a == 1 && b == 1 { 1 } else { 2 };
        }
        for w in 0..256 {
            cov[cell(1, c, w)] = v4[w];
        }
        for w in 0..1024 {
            cov[cell(2, c, w)] = v5f[w];
        }
        for w in 0..4096 {
            cov[cell(3, c, w)] = v6[w];
        }
    }
    cov
}

fn nonsd_training(nodes: &mut [Node], seq: &crate::seq::Seq, p: &mut Params) {
    let wt = p.st_wt;
    p.ups_comp = [[0.0; 4]; 32];
    p.type_wt = [0.0; 3];
    p.mot_wt = vec![0.0; CELLS];
    p.no_mot = 0.0;
    let tbg = type_background(nodes);
    let mut sthresh = 35.0f64;
    let nn = nodes.len() as f64;
    let mut cov: Vec<u8> = vec![0; CELLS];
    // the upstream words of each start, which every iteration's motif search and counts read
    let words: Vec<[u16; 16]> = nodes
        .iter()
        .map(|nd| {
            if nd.is_start() && !nd.edge {
                let (s, st) = strand_view(seq, nd);
                sd::motif_words(s, st)
            } else {
                [0; 16]
            }
        })
        .collect();
    let starts: Vec<usize> = (0..nodes.len()).filter(|&i| nodes[i].is_start() && !nodes[i].edge).collect();
    // stage 0's background, counted once: it counts every word upstream of every start, whatever the weights; a start
    // counts as without a motif only where it has no upstream word, as the weights are finite (clipped to [-4, 4]); so
    // the four stage-0 iterations would count the same table
    let mut stage0_bg: Option<(Vec<f64>, f64)> = None;
    for iter in 0..20 {
        let stage: u8 = if iter < 4 { 0 } else if iter < 12 { 1 } else { 2 };
        // 1. background: each start's best motif under the current weights (the starts side by side), counted
        let mots = {
            let (nodes, p): (&[Node], &Params) = (nodes, p);
            crate::par::map(&starts, |&i| sd::motif_from_words(&words[i], strand_view(seq, &nodes[i]).1, p, stage == 2))
        };
        for (&i, mot) in starts.iter().zip(mots) {
            nodes[i].mot = mot;
        }
        let (mut mbg, mut zbg) = match stage0_bg.as_ref().filter(|_| stage == 0) {
            Some(bg) => bg.clone(),
            None => {
                let mut mbg = vec![0.0f64; CELLS];
                let mut zbg = 0.0f64;
                for &i in &starts {
                    count_motif(&mut mbg, &mut zbg, &words[i], strand_view(seq, &nodes[i]).1, &nodes[i], stage);
                }
                let btot: f64 = mbg.iter().sum::<f64>() + zbg;
                for v in mbg.iter_mut() {
                    *v /= btot;
                }
                zbg /= btot;
                if stage == 0 {
                    stage0_bg = Some((mbg.clone(), zbg));
                }
                (mbg, zbg)
            }
        };
        // 2. passes
        let mut mreal = vec![0.0f64; CELLS];
        let mut zreal = 0.0f64;
        let mut treal = [0.0f64; 3];
        let mut ngenes = 0.0f64;
        let type_wt = p.type_wt;
        let mut ups = p.ups_comp;
        let last = iter == 19;
        {
            let nodes_ro: &[Node] = nodes;
            let value = |nd: &Node| {
                let c1 = fp::madd(wt, nd.mot.score, nd.cscore);
                fp::madd(wt, type_wt[nd.typ as usize], c1)
            };
            let mut observe = |b: usize| {
                let nd = &nodes_ro[b];
                ngenes += 1.0;
                treal[nd.typ as usize] += 1.0;
                let (s, st) = strand_view(seq, nd);
                count_motif(&mut mreal, &mut zreal, &words[b], st, nd, stage);
                if last {
                    count_upstream(&mut ups, s, st);
                }
            };
            best_start_passes(nodes_ro, sthresh, value, &mut observe);
        }
        p.ups_comp = ups;
        // 3. coverage map
        if stage < 2 {
            cov = coverage_map(&mreal, ngenes);
        }
        // 4. motif weights
        let s: f64 = mreal.iter().sum::<f64>() + zreal;
        if s == 0.0 {
            p.mot_wt = vec![0.0; CELLS];
            p.no_mot = 0.0;
        } else {
            for k in 0..CELLS {
                if cov[k] == 0 {
                    zreal += mreal[k];
                    zbg += mreal[k];
                    mreal[k] = 0.0;
                    mbg[k] = 0.0;
                }
                let r = mreal[k] / s;
                let v = if mbg[k] != 0.0 { (r / mbg[k]).ln() } else { -4.0 };
                p.mot_wt[k] = clip(v, -4.0, 4.0);
            }
        }
        // 5. no-motif weight
        zreal /= s;
        let v = if zbg != 0.0 { (zreal / zbg).ln() } else { -4.0 };
        p.no_mot = clip(v, -4.0, 4.0);
        // 6. type weights
        let tsum: f64 = treal.iter().sum();
        log_weights(&treal, &tbg, &mut p.type_wt);
        if tsum <= nn / 2000.0 {
            sthresh /= 2.0;
        }
    }
    convert_upstream(&mut p.ups_comp, p.gc);
}

/// Train all parameters on the joined training sequence.
pub fn train(t: &TrainingInput, table: u8, closed: bool, force_nonsd: bool, repeats: RepeatTraining) -> Params {
    if force_nonsd {
        return train_both(t, table, closed, repeats).1;
    }
    let (mut p, mut nodes, test_sd) = train_through_sd(t, table, closed, repeats);
    p.uses_sd = test_sd;
    if !p.uses_sd {
        nonsd_training(&mut nodes, &t.seq, &mut p);
    }
    p
}

/// Both RBS-model variants from one training pass: (Prodigal's choice by its SD test; the non-SD motif model forced,
/// -n). They share everything up to SD training; when the test already chooses the motif model the
/// two are the same parameters. Skuld's model calls with the motif model forced (-n is its default) and keeps the other
/// variant for the genomes the leaderless gate restarts with Prodigal's SD test, so those need no second training.
pub fn train_both(t: &TrainingInput, table: u8, closed: bool, repeats: RepeatTraining) -> (Params, Params) {
    let (mut p, mut nodes, test_sd) = train_through_sd(t, table, closed, repeats);
    let seq = &t.seq;
    if test_sd {
        let mut prodigal = p.clone();
        prodigal.uses_sd = true;
        p.uses_sd = false;
        nonsd_training(&mut nodes, seq, &mut p);
        (prodigal, p)
    } else {
        p.uses_sd = false;
        nonsd_training(&mut nodes, seq, &mut p);
        (p.clone(), p)
    }
}

/// Training up to and including SD training; returns the parameters (RBS model not yet chosen), the training nodes and
/// Prodigal's SD test.
fn train_through_sd(t: &TrainingInput, table: u8, closed: bool, repeats: RepeatTraining) -> (Params, Vec<Node>, bool) {
    let seq = &t.seq;
    let mut p = Params::new(t.gc, table);
    let mut nodes = node::create_nodes(seq, table, closed);
    let f = gc_frame_plot(&seq.fwd);
    frame_scores(&mut nodes, &f);
    p.bias = frame_bias(&nodes);
    let chain = dp::dprog(&mut nodes, Mode::Gc, &p.bias, p.st_wt);
    let genes = dp::gene_list(&nodes, &chain);
    p.gene_dc = hexamer_table(&nodes, &genes, &seq.fwd, &seq.rev, table, repeats);
    let orf_list = score::orfs(&nodes);
    score::coding_scores(&mut nodes, seq, &p.gene_dc, p.gc, table, &orf_list);
    // each start's RBS bins (the starts side by side)
    let zero = [0.0f64; 28];
    let rbs = crate::par::map(&nodes, |nd| {
        let (s, st) = strand_view(seq, nd);
        (nd.is_start() && !nd.edge).then(|| sd::rbs_bins(s, st, nd.fwd(), &zero))
    });
    for (nd, r) in nodes.iter_mut().zip(rbs) {
        if let Some(r) = r {
            nd.rbs = [r[0] as u8, r[1] as u8];
        }
    }
    sd_training(&nodes, seq, &mut p);
    let test_sd = uses_sd(&p.rbs_wt);
    (p, nodes, test_sd)
}
