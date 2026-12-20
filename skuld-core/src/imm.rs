//! Skuld's coding statistic for the existence decision: whether an ORF is a gene (which of its starts it uses is a
//! separate decision). On the development genomes GeneMarkS-2's coding statistic was better than the coding score
//! (`cscore`, spec 04 §4.2) at telling which ORFs are genes, and the coding score was better at choosing starts. So
//! this statistic, of GeneMark's kind, is used for existence alone: each ORF's existence uses it at the ORF's best
//! start in place of the coding score, every start of the ORF shifts alike (as `score::existence_mix`), and start
//! choice within the ORF is left to the start models.
//!
//! The statistic of Skuld's model (its settings: Spec::skuld):
//! - Per-nucleotide three-periodic Markov chains of order 5 (the probability of a base given the five bases before it
//!   and its codon position) against a homogeneous non-coding chain of order 2, summed from the start codon to the last
//!   sense codon, in nats. Every chain is smoothed toward lower orders by Dirichlet backoff (an interpolated Markov
//!   model, alpha 8): P_k(x | h_k) = (N(h_k x) + alpha P_{k-1}(x | h_{k-1})) / (N(h_k) + alpha), so classes with little
//!   data stay sane.
//! - Native classes: up to 8 composition classes trained on the training sequence's likely genes, posterior-weighted as
//!   coding EM does (em.rs). They are learned by 10 rounds of EM, starting from k-means on the codon usage of the
//!   likely genes (data-driven and deterministic: split along the first principal component, then Lloyd iterations).
//!   There is at most one class per 10 likely genes, so that a small input trains fewer classes.
//! - The library class (prior 0.1): GC-binned chains built into Skuld (`BUILTIN`), made from the genes of 529 reference
//!   genomes. An ORF is scored with the chains of its GC bin, against the library's intergenic chain of that GC. A
//!   length term of its own lowers the class for genes shorter than 300 nt.
//! - The classes are combined per ORF by log-sum-exp with their priors.
//! - The non-coding chain is trained on the sequence outside likely genes (each position weighted by one minus its
//!   posterior coding coverage, as em.rs), both strands.
//! - Other reading frames are in the null of every class: an antisense or shifted shadow of a real gene
//!   loses most of its score.
//! - In the existence decision the statistic has weight 1.5, and GeneMarkS-2's length term (decays 750 and 150 nt,
//!   capped at 0.77) weight 1.5.
//!
//! An offset per genome comes on top of every ORF's change. It is first set so that the training sequence keeps the
//! existence mix's number of likely genes (count_matched_offset), then calibrated on a decoy drawn from the genome's
//! intergenic DNA (intergenic_decoy; main.rs runs the calibration).

use crate::node::Node;
use crate::posterior::{Grammar, Posteriors};
use crate::seq::Seq;
use std::collections::BTreeMap;

/// Six-mers: the context (five bases) and the base predicted, oldest base most significant (A0 G1 C2 T3).
pub const W: usize = 4096;
/// GeneMarkS-2's duration log-odds of a gene of `len` nt: gamma-shaped gene lengths (decay `dc`) against exponential
/// intergenic lengths (decay `dn`), 2 ln(len / 240) - (len - 240) / dc + (len - 240) / dn, 0 at 240 nt (Lomsadze et al.
/// 2018, supplement Eqs. 1 and 3).
pub fn gms2_duration(len: f64, dc: f64, dn: f64) -> f64 {
    2.0 * (len / 240.0).ln() - (len - 240.0) / dc + (len - 240.0) / dn
}

/// The statistic's settings (Skuld's model: Spec::skuld); the trained model and offset depend on all of them, and a
/// training file records them (canonical).
#[derive(Debug, Clone, PartialEq)]
pub struct Spec {
    /// native composition classes at most (fewer with kgenes)
    pub k: usize,
    /// order of the coding chains, and the Dirichlet smoothing's alpha
    pub order: usize,
    pub alpha: f64,
    /// order of the non-coding chain
    pub nc_order: usize,
    /// weight of the statistic in the existence decision
    pub w: f64,
    /// prior of the library class
    pub lib: f64,
    /// EM rounds of the native classes
    pub em: usize,
    /// GeneMarkS-2's length term in the existence decision: its weight, its cap, and the gene and intergenic length
    /// decays in nt (gms2_duration)
    pub lw: f64,
    pub lmax: f64,
    pub dc: f64,
    pub dn: f64,
    /// the library class's own length term: llw x (the gms2 duration log-odds of the gene's length with decays ldc,
    /// ldn, less its value at lref nt), never above 0, so it lowers that class for genes shorter than lref only
    /// (GeneMarkS-2's atypical models carry their own length durations, Tang 2016 p. 33, and a longer coding duration
    /// kept them from short non-coding ORFs, Zhu 2010 p. 99)
    pub llw: f64,
    pub ldc: f64,
    pub ldn: f64,
    pub lref: usize,
    /// likely genes per native class: the number of classes is capped at the training set's likely genes / kgenes (at
    /// least one), so that a small input trains fewer classes instead of failing
    pub kgenes: usize,
}

impl Spec {
    /// Skuld's model: 8 native composition classes seeded on codon usage, at most one per 10 likely genes, so that small
    /// inputs still train (10 chosen over 20 and 40 on pieces of 250 kb to 1 Mb; 8 classes, not 24: nearly the same gain
    /// in conserved genes with fewer weak short calls in intergenic DNA, which more classes add and the decoys do not
    /// show); the library class at prior 0.1; the statistic at weight 1.5, GeneMarkS-2's length term (decays 750 and 150
    /// nt, capped at 0.77) at weight 1.5, and the library's own length term at weight 4 below 300 nt.
    pub fn skuld() -> Spec {
        Spec { k: 8, order: 5, alpha: 8.0, nc_order: 2, w: 1.5, lib: 0.1, em: 10, lw: 1.5, lmax: 0.77, dc: 750.0, dn: 150.0, llw: 4.0, ldc: 750.0, ldn: 150.0, lref: 300, kgenes: 10 }
    }

    /// The settings as a training file records them (calling must use the same). The form names every setting, the
    /// fixed ones too (the intergenic non-coding chain, log-sum-exp, the library's GC reference, seeding on codon usage,
    /// GeneMarkS-2's length terms, the other frames in every class's null), so that a file's settings can be read off it.
    pub fn canonical(&self) -> String {
        let dn = if self.dn != 150.0 { format!(",dn={}", self.dn) } else { String::new() };
        format!(
            "k={},order={},alpha={},nc=intergenic,ncorder={},comb=lse,w={},lib={},libref=gc,init=codon,em={},len=gms2,lw={},lmax={},dc={}{dn},shadow=all,llen=gms2,llw={},ldc={},ldn={},lref={},kgenes={}",
            self.k, self.order, self.alpha, self.nc_order, self.w, self.lib, self.em, self.lw, self.lmax, self.dc, self.llw, self.ldc, self.ldn, self.lref, self.kgenes
        )
    }
}

/// ln P(x | the `order` bases before it) for every six-mer index (context = its first five bases, x = its last), from
/// six-mer counts by Dirichlet backoff toward lower orders: P_0(x) = (N(x) + alpha / 4) / (N + alpha), P_k(x | h_k) =
/// (N(h_k x) + alpha P_{k-1}(x | h_{k-1})) / (N(h_k) + alpha); contexts longer than `order` use P_order.
pub fn smooth(c: &[f64], order: usize, alpha: f64) -> Vec<f64> {
    assert_eq!(c.len(), W);
    // m[k]: counts of (k-base context, x), indexed by the last k + 1 bases of the six-mer
    let mut m: Vec<Vec<f64>> = vec![Vec::new(); 6];
    m[5] = c.to_vec();
    for k in (0..5).rev() {
        let size = 4usize.pow(k as u32 + 1);
        let mut v = vec![0.0f64; size];
        for (idx, &x) in m[k + 1].iter().enumerate() {
            v[idx % size] += x; // the oldest base dropped
        }
        m[k] = v;
    }
    let tot0: f64 = m[0].iter().sum();
    let mut p: Vec<f64> = (0..4).map(|x| (m[0][x] + alpha * 0.25) / (tot0 + alpha)).collect();
    for k in 1..=order {
        let size = 4usize.pow(k as u32 + 1);
        let lower = size / 4;
        let mut q = vec![0.0f64; size];
        for h in 0..lower {
            let tot: f64 = m[k][h * 4..h * 4 + 4].iter().sum();
            for x in 0..4 {
                let idx = h * 4 + x;
                q[idx] = (m[k][idx] + alpha * p[idx % lower]) / (tot + alpha);
            }
        }
        p = q;
    }
    let size = p.len();
    (0..W).map(|w| p[w % size].ln()).collect()
}

/// The six-mer ending at position i (i >= 5).
#[inline]
fn w6(s: &[u8], i: usize) -> usize {
    ((s[i - 5] as usize) << 10) | ((s[i - 4] as usize) << 8) | ((s[i - 3] as usize) << 6) | ((s[i - 2] as usize) << 4) | ((s[i - 1] as usize) << 2) | s[i] as usize
}

/// GC-binned chains for the library class: per 1% bin of gene GC, six-mer counts of the genes by codon position, and
/// the whole-sequence and intergenic six-mer counts (both strands) of the library records of the same GC.
#[derive(Clone)]
pub struct Library {
    first: u32,
    /// per bin: coding counts by codon position (3 x 4096), genome counts, intergenic counts
    bins: Vec<([Vec<f64>; 3], Vec<f64>, Vec<f64>)>,
}

/// The library built into Skuld (Skuld's model uses it): from 529 NCBI RefSeq reference genomes, at most one per genus
/// (the same genomes as the library of atypical coding models).
const BUILTIN: &str = include_str!("../models/imm_library.txt");

impl Library {
    /// The library built into Skuld (parsed once per process and not copied: a copy is 11.6 MB per run).
    pub fn builtin() -> Result<&'static Self, String> {
        Self::parsed().as_ref().map_err(|e| e.clone())
    }

    /// The built-in library as parsed, once per process.
    fn parsed() -> &'static Result<Library, String> {
        static LIB: std::sync::OnceLock<Result<Library, String>> = std::sync::OnceLock::new();
        LIB.get_or_init(|| Self::from_text(BUILTIN, "built-in library"))
    }

    /// Parse the built-in library ahead, without a copy (main's warm-up).
    pub fn warm() {
        let _ = Self::parsed();
    }

    fn from_text(text: &str, name: &str) -> Result<Self, String> {
        let mut lines = text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty());
        if lines.next() != Some("skuld-imm-library 1") {
            return Err(format!("{name}: not a Skuld coding-model library"));
        }
        let mut by_gc: BTreeMap<u32, ([Vec<f64>; 3], Vec<f64>, Vec<f64>)> = BTreeMap::new();
        for line in lines {
            let mut it = line.split('\t');
            let (Some(gc), Some(kind), Some(vals)) = (it.next(), it.next(), it.next()) else {
                return Err(format!("{}: bad line", name));
            };
            let gc: u32 = gc.parse().map_err(|_| format!("{}: bad GC {gc}", name))?;
            let v: Vec<f64> = vals.split(' ').map(|x| x.parse::<f64>()).collect::<Result<_, _>>().map_err(|e| format!("{}: {e}", name))?;
            if v.len() != W {
                return Err(format!("{}: a count line needs {W} values", name));
            }
            // counts: finite and not negative ("nan" or a negative count would make the statistic NaN)
            if !v.iter().all(|x| x.is_finite() && *x >= 0.0) {
                return Err(format!("{name}: GC {gc} {kind}: counts must be finite numbers of at least 0"));
            }
            let e = by_gc.entry(gc).or_insert_with(|| ([Vec::new(), Vec::new(), Vec::new()], Vec::new(), Vec::new()));
            match kind {
                "c0" => e.0[0] = v,
                "c1" => e.0[1] = v,
                "c2" => e.0[2] = v,
                "genome" => e.1 = v,
                "intergenic" => e.2 = v,
                _ => return Err(format!("{}: unknown kind {kind}", name)),
            }
        }
        let first = *by_gc.keys().next().ok_or_else(|| format!("{}: no bins", name))?;
        let mut bins = Vec::new();
        for (k, (gc, b)) in by_gc.into_iter().enumerate() {
            if gc != first + k as u32 || b.0.iter().any(|v| v.len() != W) || b.1.len() != W || b.2.len() != W {
                return Err(format!("{}: bins must be consecutive and complete (GC {gc})", name));
            }
            bins.push(b);
        }
        Ok(Library { first, bins })
    }
}

/// Model::shadow_terms' sums for `K` native classes: per frame (0-2 the region's own strand from `from` to `t`, 3-5 the
/// same nucleotides on the opposite strand) each class's summed log-odds (`lo_x`, Model's interleaved table) and the
/// library bin's (`lib_x`). With K fixed the running sums stay in registers; each gets the same additions in the same
/// order as one running sum per class and frame.
#[allow(clippy::too_many_arguments)]
fn shadow_sums<const K: usize>(lo_x: &[f64], lib_x: Option<&[f64]>, s: &[u8], unk_s: &[u32], opp: &[u8], unk_o: &[u32], from: i64, t: i64) -> ([[f64; K]; 6], [f64; 6]) {
    let mut nat = [[0.0f64; K]; 6];
    let mut lib = [0.0f64; 6];
    let n = s.len() as i64;
    if from < t {
        let mut w = w6(s, from as usize) >> 2;
        for i in from..t {
            w = ((w << 2) | s[i as usize] as usize) & (W - 1);
            if !unk_s.is_empty() && unk_s[i as usize + 1] != unk_s[i as usize - 5] {
                continue;
            }
            let ph = (i - t).rem_euclid(3) as usize;
            for f in 0..3 {
                let r = w * 3 + (ph + f) % 3;
                let row: &[f64; K] = lo_x[r * K..r * K + K].try_into().unwrap();
                for c in 0..K {
                    nat[f][c] += row[c];
                }
                if let Some(l) = lib_x {
                    lib[f] += l[r];
                }
            }
        }
        let (a, b) = ((n - t).max(5), n - from);
        if a < b {
            let mut w = w6(opp, a as usize) >> 2;
            for i in a..b {
                w = ((w << 2) | opp[i as usize] as usize) & (W - 1);
                if !unk_o.is_empty() && unk_o[i as usize + 1] != unk_o[i as usize - 5] {
                    continue;
                }
                let ph = (i - a).rem_euclid(3) as usize;
                for f in 0..3 {
                    let r = w * 3 + (ph + f) % 3;
                    let row: &[f64; K] = lo_x[r * K..r * K + K].try_into().unwrap();
                    for c in 0..K {
                        nat[3 + f][c] += row[c];
                    }
                    if let Some(l) = lib_x {
                        lib[3 + f] += l[r];
                    }
                }
            }
        }
    }
    (nat, lib)
}

/// shadow_sums' frames-by-class sums as one [frame sums] per class, and the library's.
fn per_class<const K: usize>((nat, lib): ([[f64; K]; 6], [f64; 6])) -> (Vec<[f64; 6]>, [f64; 6]) {
    ((0..K).map(|c| std::array::from_fn(|f| nat[f][c])).collect(), lib)
}

/// A trained model: native class chains, their priors, the non-coding chain; log-odds tables derived from them (and
/// from the library, if any).
pub struct Model {
    pub spec: Spec,
    /// per native class: ln P(x | context, codon position), index cp x 4096 + six-mer
    coding: Vec<Vec<f64>>,
    /// log priors of the native classes (their probabilities sum to 1)
    log_prior: Vec<f64>,
    /// ln P_nc(x | context), by six-mer
    noncoding: Vec<f64>,
    /// per native class: coding - non-coding, index cp x 4096 + six-mer
    lo: Vec<Vec<f64>>,
    /// class log priors in the combination: native classes (x (1 - lib)), then the library class
    comb_prior: Vec<f64>,
    /// library: first GC percent and per bin coding - the bin's own intergenic chain, index cp x 4096 + six-mer
    lib: Option<(u32, Vec<Vec<f64>>)>,
    /// `lo` and each library bin's table interleaved by six-mer for shadow_terms, index (six-mer x 3 + cp) x k + class and
    /// six-mer x 3 + cp: the values one position adds lie side by side (not about 24 reads per base from tables 96 KB
    /// apart)
    lo_x: Vec<f64>,
    lib_x: Option<Vec<Vec<f64>>>,
    /// the intergenic six-mer counts the non-coding chain was made from, when trained in this run: the calibration
    /// decoy's chain is made from the same counts
    inter_counts: Option<Vec<f64>>,
}

impl Model {
    fn new(spec: Spec, coding: Vec<Vec<f64>>, log_prior: Vec<f64>, noncoding: Vec<f64>, library: Option<&Library>) -> Result<Self, String> {
        if (spec.lib > 0.0) != library.is_some() {
            return Err("imm model: the library class needs the library, and the library a prior above 0".to_string());
        }
        let lo: Vec<Vec<f64>> = coding.iter().map(|c| (0..3 * W).map(|j| c[j] - noncoding[j % W]).collect()).collect();
        let mut comb_prior: Vec<f64> = log_prior.iter().map(|p| p + (1.0 - spec.lib).ln()).collect();
        // each library bin's chains against the bin's own intergenic chain (of the genes' GC)
        let lib = library.map(|l| {
            comb_prior.push(spec.lib.ln());
            let mut tables: Vec<Vec<f64>> = Vec::new();
            for (c, _, inter) in &l.bins {
                let r = smooth(inter, spec.nc_order, spec.alpha);
                let chains: Vec<Vec<f64>> = c.iter().map(|cc| smooth(cc, spec.order, spec.alpha)).collect();
                tables.push((0..3 * W).map(|j| chains[j / W][j % W] - r[j % W]).collect());
            }
            (l.first, tables)
        });
        let k = lo.len();
        let mut lo_x = vec![0.0f64; 3 * W * k];
        for (c, t) in lo.iter().enumerate() {
            for cp in 0..3 {
                for w in 0..W {
                    lo_x[(w * 3 + cp) * k + c] = t[cp * W + w];
                }
            }
        }
        let lib_x = lib.as_ref().map(|(_, tables)| {
            tables
                .iter()
                .map(|t| {
                    let mut x = vec![0.0f64; 3 * W];
                    for cp in 0..3 {
                        for w in 0..W {
                            x[w * 3 + cp] = t[cp * W + w];
                        }
                    }
                    x
                })
                .collect()
        });
        Ok(Model { spec, coding, log_prior, noncoding, lo, comb_prior, lib, lo_x, lib_x, inter_counts: None })
    }

    /// The intergenic six-mer counts the model was trained from (None: read from a training file).
    pub fn intergenic_counts(&self) -> Option<&[f64]> {
        self.inter_counts.as_deref()
    }

    /// Text form (the training file's imm part): header, spec, non-coding chain, class log priors, one line per class.
    pub fn to_text(&self) -> String {
        let line = |v: &[f64]| v.iter().map(|x| format!("{x:e}")).collect::<Vec<_>>().join(" ");
        let mut out = format!("skuld-imm 1\nspec\t{}\nnoncoding\t{}\n", self.spec.canonical(), line(&self.noncoding));
        out += &format!("prior\t{}\n", line(&self.log_prior));
        for c in &self.coding {
            out += &format!("class\t{}\n", line(c));
        }
        out
    }

    pub fn from_text(text: &str, spec: &Spec, library: Option<&Library>) -> Result<Self, String> {
        let mut lines = text.lines();
        if lines.next() != Some("skuld-imm 1") {
            return Err("not a Skuld coding model (.imm)".to_string());
        }
        let mut field = |key: &str| -> Result<String, String> {
            let l = lines.next().ok_or("imm model: truncated")?;
            let (k, v) = l.split_once('\t').ok_or("imm model: bad line")?;
            if k != key {
                return Err(format!("imm model: expected {key}, found {k}"));
            }
            Ok(v.to_string())
        };
        // finite values only (NaN or inf would wreck the calls)
        let nums = |v: &str| -> Result<Vec<f64>, String> {
            v.split(' ').map(|x| x.parse::<f64>().map_err(|e| format!("imm model: {e}")).and_then(|f| if f.is_finite() { Ok(f) } else { Err(format!("imm model: non-finite value {x}")) })).collect()
        };
        let s = field("spec")?;
        if s != spec.canonical() {
            return Err(format!("trained with other existence-statistic settings ({s})"));
        }
        let noncoding = nums(&field("noncoding")?)?;
        let log_prior = nums(&field("prior")?)?;
        let mut coding = Vec::new();
        for _ in 0..log_prior.len() {
            coding.push(nums(&field("class")?)?);
        }
        // with kgenes a small input trains fewer classes than k
        let classes_ok = if spec.kgenes > 0 { (1..=spec.k).contains(&log_prior.len()) } else { log_prior.len() == spec.k };
        if noncoding.len() != W || coding.iter().any(|c| c.len() != 3 * W) || !classes_ok {
            return Err("imm model: wrong table sizes".to_string());
        }
        Model::new(spec.clone(), coding, log_prior, noncoding, library)
    }

    /// The statistic with other reading frames in the null: per class, L(f) the summed log-odds of the region (start
    /// codon to the last sense codon; `opp` the opposite strand) in frame f (0 the gene's own, 1-2 shifted on its strand,
    /// 3-5 on the opposite strand), and L(0) - ln(1/2 + 1/10 sum_{f > 0} e^{L(f)}); the classes combined by log-sum-exp
    /// with their priors (combine).
    ///
    /// `unk_s` / `unk_o`: prefix counts of unknown letters along `s` / `opp` (empty: none); a six-mer with one adds 0.
    #[cfg(test)]
    pub fn score_shadow(&self, s: &[u8], unk_s: &[u32], opp: &[u8], unk_o: &[u32], start: i64, t: i64, gc: f64) -> f64 {
        self.combine(&self.shadow_terms(s, unk_s, opp, unk_o, start, t, gc, false))
    }

    /// Per class (native classes, then the library class) the log-odds of score_shadow, before the class priors, with the
    /// GC bin of the library class chosen by `gc`. `open`: the ORF runs off its record (no stop codon), so its length is
    /// unknown (no library length term).
    pub fn shadow_terms(&self, s: &[u8], unk_s: &[u32], opp: &[u8], unk_o: &[u32], start: i64, t: i64, gc: f64, open: bool) -> Vec<f64> {
        let k = self.lo.len();
        let bin = self.lib.as_ref().map(|(first, tables)| ((gc * 100.0).round() as i64 - *first as i64).clamp(0, tables.len() as i64 - 1) as usize);
        let lib = self.lib.as_ref().zip(bin).map(|((_, tables), i)| &tables[i]);
        // the sums along the region and the same nucleotides on the opposite strand (from position 5 on, where a six-mer
        // fits), from the interleaved tables with the running sums in registers (shadow_sums)
        let lib_x = self.lib_x.as_ref().zip(bin).map(|(x, i)| x[i].as_slice()).filter(|_| lib.is_some());
        let from = start.max(5);
        macro_rules! sums_for {
            ($($k:literal),*) => {
                match k {
                    $($k => per_class(shadow_sums::<$k>(&self.lo_x, lib_x, s, unk_s, opp, unk_o, from, t)),)*
                    _ => unreachable!("1 to 8 native classes (Spec::skuld)"),
                }
            };
        }
        let (mut sums, lib_sums) = sums_for!(1, 2, 3, 4, 5, 6, 7, 8);
        if lib.is_some() {
            sums.push(lib_sums);
        }
        let nc = sums.len();
        let against_frames = |v: &[f64; 6]| -> f64 {
            let terms = [0.5f64.ln(), 0.1f64.ln() + v[1], 0.1f64.ln() + v[2], 0.1f64.ln() + v[3], 0.1f64.ln() + v[4], 0.1f64.ln() + v[5]];
            let m = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            v[0] - (m + terms.iter().map(|x| (x - m).exp()).sum::<f64>().ln())
        };
        let mut out: Vec<f64> = (0..nc).map(|c| against_frames(&sums[c])).collect();
        if lib.is_some() {
            out[k] += self.lib_len_term(start, t, open);
        }
        out
    }

    /// The library class's own length term (Spec::llw): llw x (the gms2 duration log-odds of the gene's length with decays
    /// ldc, ldn, less its value at lref nt), never above 0; 0 for an ORF that runs off its record (`open`: its length is
    /// unknown).
    pub fn lib_len_term(&self, start: i64, t: i64, open: bool) -> f64 {
        if open {
            return 0.0;
        }
        let len = (t - start + 3) as f64;
        let lref = self.spec.lref as f64;
        self.spec.llw * (gms2_duration(len, self.spec.ldc, self.spec.ldn) - gms2_duration(lref, self.spec.ldc, self.spec.ldn)).min(0.0)
    }

    /// Per-class log-odds combined with the class priors by log-sum-exp; one class: its log-odds.
    pub fn combine(&self, acc: &[f64]) -> f64 {
        if acc.len() == 1 {
            return acc[0];
        }
        let v: Vec<f64> = acc.iter().zip(&self.comb_prior).map(|(a, p)| a + p).collect();
        let m = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        m + v.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
    }

}

/// One ORF of the posterior on the training sequence: its strand, the stop codon's first base, and its candidate starts
/// (positions on the strand, ascending) with posterior probabilities.
struct Unit {
    fwd: bool,
    t: i64,
    starts: Vec<(i64, f64)>,
    p: f64,
}

impl Unit {
    /// Every position from the most upstream start to the last sense codon (from position 5 on, where a six-mer ends)
    /// with its cumulative posterior weight: a base is in the gene of every candidate whose start is at or upstream of it.
    fn visit(&self, mut f: impl FnMut(i64, f64)) {
        let mut cum = 0.0f64;
        let mut si = 0usize;
        for i in self.starts[0].0..self.t {
            while si < self.starts.len() && self.starts[si].0 <= i {
                cum += self.starts[si].1;
                si += 1;
            }
            if i >= 5 {
                f(i, cum);
            }
        }
    }
}

/// A unit's coding six-mers (codon position x W + six-mer) at its clean positions in visiting order, in runs of positions
/// that share one cumulative posterior weight: what every M-step and E-step reads, made once per training so that no
/// pass recomputes the six-mer, its codon position and its weight at every position.
struct Coded {
    j: Vec<u16>,
    /// (first index into `j`, the run's cumulative weight)
    runs: Vec<(usize, f64)>,
}

impl Coded {
    fn new(u: &Unit, s: &[u8], clean: impl Fn(i64) -> bool) -> Coded {
        let mut c = Coded { j: Vec::new(), runs: Vec::new() };
        u.visit(|i, cum| {
            if !clean(i) {
                return;
            }
            if c.runs.last().is_none_or(|r| r.1.to_bits() != cum.to_bits()) {
                c.runs.push((c.j.len(), cum));
            }
            c.j.push(((i - u.t).rem_euclid(3) as usize * W + w6(s, i as usize)) as u16);
        });
        c
    }

    /// Each run's six-mers and weight, in order.
    fn each_run(&self) -> impl Iterator<Item = (&[u16], f64)> {
        self.runs.iter().enumerate().map(|(r, &(a, cum))| (&self.j[a..self.runs.get(r + 1).map_or(self.j.len(), |x| x.0)], cum))
    }
}

fn units(seq: &Seq, nodes: &[Node], post: &Posteriors) -> Vec<Unit> {
    let n = seq.len() as i64;
    // stop-node order: the counts are floating-point sums (see em.rs)
    let mut by_stop: BTreeMap<usize, Vec<(i64, f64)>> = BTreeMap::new();
    for (k, c) in post.cands.iter().enumerate() {
        let p = post.p_gene[k];
        if p < 1e-6 {
            continue;
        }
        let s = &nodes[c.start];
        by_stop.entry(c.stop).or_default().push((if s.fwd() { s.ndx } else { n - 1 - s.ndx }, p));
    }
    by_stop
        .into_iter()
        .map(|(stop, mut starts)| {
            let t = &nodes[stop];
            starts.sort_by_key(|a| a.0);
            let p = starts.iter().map(|x| x.1).sum();
            Unit { fwd: t.fwd(), t: if t.fwd() { t.ndx } else { n - 1 - t.ndx }, starts, p }
        })
        .filter(|u: &Unit| u.starts[0].0 < u.t)
        .collect()
}

/// Six-mer counts of non-coding sequence, both strands: `weight` per forward position (1 for the whole sequence; one
/// minus the posterior coding coverage for the sequence outside genes), a six-mer counted with the least weight of its
/// six positions.
fn noncoding_counts(seq: &Seq, weight: Option<&[f64]>) -> Vec<f64> {
    let n = seq.len();
    let mut c = vec![0.0f64; W];
    if n < 6 {
        return c;
    }
    // six-mers with an unknown letter or a record spacer are not counted (Seq::skip_prefix)
    let skip = seq.skip_prefix();
    for i in 5..n {
        if skip[i + 1] != skip[i - 5] {
            continue;
        }
        let wt = weight.map_or(1.0, |w| w[i - 5..=i].iter().cloned().fold(f64::INFINITY, f64::min));
        if wt > 0.0 {
            c[w6(&seq.fwd, i)] += wt;
        }
    }
    for j in 5..n {
        // reverse-strand positions j-5..j are forward positions n-1-j..n-1-j+5
        if skip[n - 1 - j + 6] != skip[n - 1 - j] {
            continue;
        }
        let wt = weight.map_or(1.0, |w| w[n - 1 - j..=n - 1 - j + 5].iter().cloned().fold(f64::INFINITY, f64::min));
        if wt > 0.0 {
            c[w6(&seq.rev, j)] += wt;
        }
    }
    c
}

/// One minus the posterior coding coverage of every forward position (both strands' genes), clamped to [0, 1].
fn intergenic_weight(n: usize, post: &Posteriors) -> Vec<f64> {
    let mut cov = vec![0.0f64; n + 1];
    for (k, c) in post.cands.iter().enumerate() {
        let (l, r) = (c.left.max(0) as usize, (c.right.max(-1) + 1) as usize);
        if l < n {
            cov[l] += post.p_gene[k];
            cov[r.min(n)] -= post.p_gene[k];
        }
    }
    let mut run = 0.0f64;
    (0..n)
        .map(|i| {
            run += cov[i];
            (1.0 - run).clamp(0.0, 1.0)
        })
        .collect()
}

/// Composition vector of a unit's gene from its most probable start: sense-codon frequencies (64, stops 0).
fn composition(s: &[u8], u: &Unit, table: u8, skip: &[u32]) -> Option<Vec<f64>> {
    let n = s.len() as i64;
    // codons with an unknown letter or a record spacer are left out (Seq::skip_prefix; forward coordinates)
    let clean = |i: i64| {
        let a = if u.fwd { i } else { n - 3 - i } as usize;
        skip[a + 3] == skip[a]
    };
    let start = u.starts.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;
    let mut v = vec![0.0f64; 64];
    let mut n = 0.0f64;
    let mut i = start;
    while i + 3 <= u.t {
        let c = [s[i as usize], s[i as usize + 1], s[i as usize + 2]];
        if clean(i) && !crate::tables::is_stop(table, c) {
            v[(c[0] as usize) << 4 | (c[1] as usize) << 2 | c[2] as usize] += 1.0;
            n += 1.0;
        }
        i += 3;
    }
    (n > 0.0).then(|| v.iter().map(|x| x / n).collect())
}

/// k-means on standardised composition vectors, initialised by splitting along the first principal component into k
/// groups of equal size (deterministic); the cluster of each point.
fn kmeans(points: &[Vec<f64>], k: usize) -> Vec<usize> {
    let n = points.len();
    let d = points[0].len();
    let mean: Vec<f64> = (0..d).map(|j| points.iter().map(|p| p[j]).sum::<f64>() / n as f64).collect();
    let sd: Vec<f64> = (0..d).map(|j| (points.iter().map(|p| (p[j] - mean[j]).powi(2)).sum::<f64>() / n as f64).sqrt().max(1e-9)).collect();
    let z: Vec<Vec<f64>> = points.iter().map(|p| (0..d).map(|j| (p[j] - mean[j]) / sd[j]).collect()).collect();
    // first principal component by power iteration on the covariance (z^T z), from a fixed vector
    let mut v: Vec<f64> = (0..d).map(|j| 1.0 + j as f64 / d as f64).collect();
    for _ in 0..100 {
        let mut nv = vec![0.0f64; d];
        for p in &z {
            let dot: f64 = p.iter().zip(&v).map(|(a, b)| a * b).sum();
            for j in 0..d {
                nv[j] += dot * p[j];
            }
        }
        let norm = nv.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
        v = nv.iter().map(|x| x / norm).collect();
    }
    let mut order: Vec<usize> = (0..n).collect();
    let proj: Vec<f64> = z.iter().map(|p| p.iter().zip(&v).map(|(a, b)| a * b).sum()).collect();
    order.sort_by(|&a, &b| proj[a].total_cmp(&proj[b]).then(a.cmp(&b)));
    let mut assign = vec![0usize; n];
    for (r, &i) in order.iter().enumerate() {
        assign[i] = (r * k / n).min(k - 1);
    }
    for _ in 0..50 {
        let mut cent = vec![vec![0.0f64; d]; k];
        let mut cnt = vec![0usize; k];
        for (p, &a) in z.iter().zip(&assign) {
            cnt[a] += 1;
            for j in 0..d {
                cent[a][j] += p[j];
            }
        }
        for c in 0..k {
            if cnt[c] > 0 {
                for j in 0..d {
                    cent[c][j] /= cnt[c] as f64;
                }
            }
        }
        let mut changed = false;
        for (i, p) in z.iter().enumerate() {
            let best = (0..k)
                .filter(|&c| cnt[c] > 0)
                .min_by(|&a, &b| {
                    let da: f64 = p.iter().zip(&cent[a]).map(|(x, y)| (x - y).powi(2)).sum();
                    let db: f64 = p.iter().zip(&cent[b]).map(|(x, y)| (x - y).powi(2)).sum();
                    da.total_cmp(&db).then(a.cmp(&b))
                })
                .unwrap();
            if best != assign[i] {
                assign[i] = best;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    assign
}

/// Stop-to-stop ORFs of at least `len` nt (from after one in-frame stop through the next, both strands) in a sequence:
/// the gene-length ORFs a decoy offers, the opportunity for false calls (the setting calibrate_per_orf; AT-rich DNA, with frequent
/// stops, offers far fewer per Mb).
pub fn orfs_at_least(seq: &Seq, table: u8, len: usize) -> usize {
    let n = seq.len();
    let mut count = 0;
    for s in [&seq.fwd, &seq.rev] {
        for fr in 0..3 {
            let mut last: Option<usize> = None;
            let mut i = fr;
            while i + 3 <= n {
                if crate::tables::is_stop(table, crate::seq::codon(s, i)) {
                    if let Some(l) = last {
                        count += (i - l >= len) as usize;
                    }
                    last = Some(i);
                }
                i += 3;
            }
        }
    }
    count
}

/// A decoy of `len` bases from a Markov chain of order `order` (at most 5; Dirichlet backoff `alpha`) fitted to the
/// training sequence's intergenic DNA, each position weighted by one minus its posterior coding coverage, both strands
/// (as the non-coding chain), drawn with a fixed seed after 1,000 bases of burn-in: sequence like the genome's DNA
/// outside genes, where every call is a false one, for the per-genome threshold (the calibrated offset).
/// `counts`: the intergenic six-mer counts of this sequence and posterior when made already (Model::intergenic_counts),
/// else made here.
pub fn intergenic_decoy(seq: &Seq, post: &Posteriors, counts: Option<&[f64]>, order: usize, alpha: f64, len: usize, seed: u64) -> Seq {
    let own;
    let counts = match counts {
        Some(c) => c,
        None => {
            own = noncoding_counts(seq, Some(&intergenic_weight(seq.len(), post)));
            &own
        }
    };
    let lp = smooth(counts, order, alpha);
    // per context, the cumulative probabilities of its first three bases, added in the order of the draw below (made
    // once, not with exp() for every base drawn)
    let cum: Vec<[f64; 3]> = (0..W / 4)
        .map(|ctx| {
            let mut acc = 0.0f64;
            let mut c = [0.0f64; 3];
            for (b, v) in c.iter_mut().enumerate() {
                acc += lp[(ctx << 2) | b].exp();
                *v = acc;
            }
            c
        })
        .collect();
    // SplitMix64: a fixed, portable stream of uniform numbers
    let mut state = seed;
    let mut uniform = || {
        state = state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut ctx = 0usize; // the five bases before, as in a six-mer index
    let mut out = Vec::with_capacity(len);
    for i in 0..len + 1000 {
        let u = uniform();
        let c = &cum[ctx];
        let x = if u < c[0] { 0 } else if u < c[1] { 1 } else if u < c[2] { 2 } else { 3 };
        ctx = ((ctx << 2) | x) & (W / 4 - 1);
        if i >= 1000 {
            out.push(x as u8);
        }
    }
    Seq::from_codes(out)
}

/// Train the model on the training sequence from the posterior of the existence mix's calls on it
/// (score::existence_mix; `nodes` as scored for them).
pub fn train(seq: &Seq, nodes: &[Node], post: &Posteriors, spec: &Spec, table: u8, library: Option<&Library>, quiet: bool) -> Result<Model, String> {
    let us = units(seq, nodes, post);
    let strand = |u: &Unit| -> &[u8] { if u.fwd { &seq.fwd } else { &seq.rev } };
    let n = seq.len();
    // coding six-mers with an unknown letter or a record spacer are not counted (Seq::skip_prefix): the six-mer ending
    // at strand position i covers forward positions i-5..i (forward strand) or n-1-i..n+4-i (reverse strand)
    let skip = seq.skip_prefix();
    let clean = |u: &Unit, i: i64| {
        let a = if u.fwd { i - 5 } else { n as i64 - 1 - i } as usize;
        skip[a + 6] == skip[a]
    };
    let coded: Vec<Coded> = crate::par::map(&us, |u| Coded::new(u, strand(u), |i| clean(u, i)));
    // the non-coding chain: the sequence outside likely genes, each position weighted by one minus its posterior coding
    // coverage, both strands
    let inter = noncoding_counts(seq, Some(&intergenic_weight(n, post)));
    let noncoding = smooth(&inter, spec.nc_order, spec.alpha);
    // responsibilities of the native classes per unit (None: left out of the first M-step)
    // the number of native classes: k, or with kgenes at most the likely genes / kgenes
    let (k, mut resp): (usize, Vec<Option<Vec<f64>>>) = if spec.k == 1 {
        (1, vec![Some(vec![1.0]); us.len()])
    } else {
        // k-means on the composition of the likely genes of at least 240 nt (from their most probable start)
        let mut idx = Vec::new();
        let mut pts = Vec::new();
        for (i, u) in us.iter().enumerate() {
            let start = u.starts.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;
            if u.p > 0.5 && u.t - start >= 240
                && let Some(c) = composition(strand(u), u, table, &skip) {
                    idx.push(i);
                    pts.push(c);
                }
        }
        let needed = if spec.kgenes > 0 { spec.kgenes } else { 10 * spec.k };
        if pts.len() < needed {
            // the cause is too few likely genes, not the input's size as such; a related genome's training file helps
            return Err(format!("too few likely genes ({}; {needed} needed) to train Skuld's gene model on this input; call it with a training file made from a related genome (-t)", pts.len()));
        }
        let k = pts.len().checked_div(spec.kgenes).map_or(spec.k, |q| spec.k.min(q));
        if k == 1 {
            (1, vec![Some(vec![1.0]); us.len()])
        } else {
            let a = kmeans(&pts, k);
            let mut r = vec![None; us.len()];
            for (&i, &c) in idx.iter().zip(&a) {
                let mut v = vec![0.0f64; k];
                v[c] = 1.0;
                r[i] = Some(v);
            }
            (k, r)
        }
    };
    let mstep = |resp: &[Option<Vec<f64>>]| -> (Vec<Vec<f64>>, Vec<f64>) {
        // each class's counts and mass on their own, the classes side by side: every class adds the units in their
        // order, as one pass adding to all classes does
        let classes: Vec<usize> = (0..k).collect();
        let per_class = crate::par::map(&classes, |&c| {
            let mut counts = vec![0.0f64; 3 * W];
            let mut mass = 0.0f64;
            for ((u, r), cu) in us.iter().zip(resp).zip(&coded) {
                let Some(r) = r else { continue };
                mass += u.p * r[c];
                if r[c] > 0.0 {
                    for (js, cum) in cu.each_run() {
                        let x = cum * r[c];
                        for &j in js {
                            counts[j as usize] += x;
                        }
                    }
                }
            }
            let mut t = vec![0.0f64; 3 * W];
            for cp in 0..3 {
                let ch = smooth(&counts[cp * W..(cp + 1) * W], spec.order, spec.alpha);
                t[cp * W..(cp + 1) * W].copy_from_slice(&ch);
            }
            (t, mass)
        });
        let tot: f64 = per_class.iter().map(|x| x.1).sum();
        let log_prior = per_class.iter().map(|x| ((x.1 + 1e-9) / (tot + 1e-9 * k as f64)).ln()).collect();
        let coding = per_class.into_iter().map(|x| x.0).collect();
        (coding, log_prior)
    };
    let (mut coding, mut log_prior) = mstep(&resp);
    if k > 1 {
        let with_coded: Vec<(&Unit, &Coded)> = us.iter().zip(&coded).collect();
        for _ in 0..spec.em {
            // E-step: per unit, the expected log-likelihood of its gene under each class (over its start
            // distribution); the units side by side
            resp = crate::par::map(&with_coded, |&(u, cu)| {
                let mut ll = log_prior.clone();
                for (js, cum) in cu.each_run() {
                    let f = cum / u.p;
                    for &j in js {
                        for (c, l) in ll.iter_mut().enumerate() {
                            *l += f * coding[c][j as usize];
                        }
                    }
                }
                let mx = ll.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let z: f64 = ll.iter().map(|x| (x - mx).exp()).sum();
                Some(ll.iter().map(|x| (x - mx).exp() / z).collect())
            });
            (coding, log_prior) = mstep(&resp);
        }
        if !quiet {
            let of = if k < spec.k { format!(" (at most one per {} likely genes)", spec.kgenes) } else { String::new() };
            eprintln!("Coding statistic: {k} composition classes{of}");
        }
    }
    let mut model = Model::new(spec.clone(), coding, log_prior, noncoding, library)?;
    model.inter_counts = Some(inter);
    Ok(model)
}

/// Per ORF whose best start (by total score) is not at an edge: its starts and the change of its existence that puts
/// the statistic in place of the coding score at the best start, with the existence mix's (a, b) for the start terms
/// (score::existence_mix): w x statistic - cscore + (a - 1) x sscore + b x context score, all at the best start. The
/// offset comes on top, and so does lw x GeneMarkS-2's length term of the best start's gene (at most lmax).
pub fn changes(nodes: &[Node], seq: &Seq, ctx: &crate::context::ContextModel, a: f64, b: f64, model: &Model) -> Vec<(Vec<usize>, f64)> {
    let n = seq.len() as i64;
    let mut out = Vec::new();
    // prefix counts of unknown letters along each strand (none: empty), so that six-mers with one add 0 to the statistic
    let (unk_f, unk_r): (Vec<u32>, Vec<u32>) = if seq.unknown.iter().any(|&u| u) {
        let along = |rev: bool| {
            let mut p = vec![0u32; seq.len() + 1];
            for i in 0..seq.len() {
                p[i + 1] = p[i] + seq.unknown[if rev { seq.len() - 1 - i } else { i }] as u32;
            }
            p
        };
        (along(false), along(true))
    } else {
        (Vec::new(), Vec::new())
    };
    let open_stops = crate::score::open_stops(nodes);
    // a start's strand: (its sequence, unknown-letter counts, those of the other strand, the strand's coordinate of a
    // forward position)
    let view = |bn: &Node| {
        let fwd = bn.fwd();
        let s: &[u8] = if fwd { &seq.fwd } else { &seq.rev };
        let (unk_s, unk_o): (&[u32], &[u32]) = if fwd { (&unk_f, &unk_r) } else { (&unk_r, &unk_f) };
        (s, unk_s, unk_o, move |p: i64| if fwd { p } else { n - 1 - p })
    };
    // the per-class terms of the statistic at a start, from the chains along its gene and the other frames
    let terms = |bn: &Node, gc: f64| {
        let (s, unk_s, unk_o, tr) = view(bn);
        let opp: &[u8] = if bn.fwd() { &seq.rev } else { &seq.fwd };
        model.shadow_terms(s, unk_s, opp, unk_o, tr(bn.ndx), tr(bn.partner), gc, open_stops.contains(&(bn.partner, bn.strand)))
    };
    let orfs = crate::score::orfs(nodes);
    // each ORF's best start (not at an edge), with the statistic and the context score there: the ORFs side by side
    let scored = crate::par::map(&orfs, |orf| {
        let best = crate::score::best_start(nodes, orf);
        let bn = &nodes[best];
        if bn.edge {
            return None;
        }
        let stat = model.combine(&terms(bn, nodes[orf[0]].gc_cont));
        Some((best, stat, ctx.score(seq, bn)))
    });
    for (orf, scored) in orfs.into_iter().zip(scored) {
        let Some((best, stat, c)) = scored else {
            continue;
        };
        let bn = &nodes[best];
        let mut change = model.spec.w * stat - bn.cscore + (a - 1.0) * bn.sscore + b * c;
        // the gene's length in codons, the stop codon included (an ORF that runs off its record: its truncated length)
        let g = ((bn.partner - bn.ndx).abs() as f64 + 3.0) / 3.0;
        change += model.spec.lw * gms2_duration(3.0 * g, model.spec.dc, model.spec.dn).min(model.spec.lmax);
        out.push((orf, change));
    }
    out
}

/// Shift every start of each ORF by its change plus `offset`.
pub fn apply(nodes: &mut [Node], changes: &[(Vec<usize>, f64)], offset: f64) {
    for (orf, c) in changes {
        for &i in orf {
            nodes[i].sscore += c + offset;
        }
    }
}

/// Each node's change in `changes` (None: in no listed ORF), for shifted_total.
fn node_changes(n: usize, changes: &[(Vec<usize>, f64)]) -> Vec<Option<f64>> {
    let mut out = vec![None; n];
    for (orf, c) in changes {
        for &i in orf {
            debug_assert!(out[i].is_none(), "a start in two ORFs");
            out[i] = Some(*c);
        }
    }
    out
}

/// A start's total score after apply(changes, offset): cscore + (sscore + (change + offset)), the same additions in the
/// same order, so the posterior on these totals is the posterior on the shifted nodes bit for bit.
fn shifted_total(nd: &Node, change: Option<f64>, offset: f64) -> f64 {
    match change {
        Some(c) => nd.cscore + (nd.sscore + (c + offset)),
        None => nd.cscore + nd.sscore,
    }
}

fn p_orf(nodes: &[Node], post: &Posteriors) -> crate::fasthash::FastMap<(i64, i8), f64> {
    let mut out: crate::fasthash::FastMap<(i64, i8), f64> = Default::default();
    for (k, c) in post.cands.iter().enumerate() {
        *out.entry((nodes[c.stop].ndx, nodes[c.stop].strand)).or_insert(0.0) += post.p_gene[k];
    }
    out
}

/// The offset for which the training sequence has `target` likely genes (P(ORF) > 0.5) under the changes: a first
/// guess with every ORF shifted on its own (as score::existence_mix_offset), then bracketing and bisection on the
/// number of likely genes of the full posterior (a coding-statistic swap moves an ORF very differently from the real
/// gene it overlaps, where the one-ORF approximation fails).
/// `lattice`: the nodes' posterior lattice (posterior::Lattice::new, or one made from nodes at the same positions).
pub fn count_matched_offset(nodes: &[Node], lattice: &crate::posterior::Lattice, ch: &[(Vec<usize>, f64)], post: &Posteriors, gr: &Grammar, st_wt: f64, target: usize) -> f64 {
    let po = p_orf(nodes, post);
    let mut v: Vec<f64> = ch
        .iter()
        .map(|(orf, c)| {
            // clamped well inside (0, 1): near 1 the logit of a posterior is rounding noise (it differed by tenths
            // between machines), and the guess only starts the search
            let p = po.get(&(nodes[orf[0]].partner, nodes[orf[0]].strand)).copied().unwrap_or(0.0).clamp(1e-6, 1.0 - 1e-6);
            -((p / (1.0 - p)).ln() / gr.tau + c)
        })
        .collect();
    v.sort_by(f64::total_cmp);
    let guess = if target == 0 || target >= v.len() { 0.0 } else { 0.5 * (v[target - 1] + v[target]) };
    // the shifted totals read directly, not from a copy of every node shifted by apply (the copies would be a large
    // part of this, the largest training phase); the counts are the same (shifted_total)
    let change = node_changes(nodes.len(), ch);
    let count_at = |x: f64| -> usize {
        let p = crate::posterior::infer_on_totals(lattice, nodes, st_wt, gr, |i| shifted_total(&nodes[i], change[i], x));
        crate::score::likely_genes(nodes, &p)
    };
    // with threads to spare, the counts the next two steps may need are made side by side before they are asked for
    // (the search takes the same steps; counts it does not reach are not used): with 6 threads three counts run at
    // once, each with its posterior's two passes side by side
    let ahead: std::cell::RefCell<Vec<(f64, usize)>> = std::cell::RefCell::new(Vec::new());
    let known = |x: f64| ahead.borrow().iter().find(|a| a.0 == x).map(|a| a.1);
    let prefetch = |xs: &[f64]| {
        if crate::par::threads() < 6 || known(xs[0]).is_some() {
            return;
        }
        let r = crate::par::map(xs, |&x| count_at(x));
        ahead.borrow_mut().extend(xs.iter().copied().zip(r));
    };
    let mut evals = 0usize;
    let mut best = (usize::MAX, guess);
    let mut count = |x: f64| -> usize {
        evals += 1;
        let c = known(x).unwrap_or_else(|| count_at(x));
        if c.abs_diff(target) < best.0 {
            best = (c.abs_diff(target), x);
        }
        c
    };
    // the number of likely genes rises with the offset: bracket the target from the guess, then bisect
    'search: {
        prefetch(&[guess, guess + 1.0, guess - 1.0]);
        let c0 = count(guess);
        if c0 == target {
            break 'search;
        }
        let up = c0 < target;
        let (mut lo, mut hi) = (guess, guess);
        let mut step = 1.0f64;
        loop {
            let x = if up { guess + step } else { guess - step };
            let c = count(x);
            if c == target {
                break 'search;
            }
            if (c > target) == up {
                if up { hi = x } else { lo = x }
                break;
            }
            if up { lo = x } else { hi = x }
            if step >= 1024.0 {
                break 'search;
            }
            step *= 2.0;
        }
        for _ in 0..30 {
            if hi - lo <= 1e-3 {
                break;
            }
            let mid = 0.5 * (lo + hi);
            prefetch(&[mid, 0.5 * (mid + hi), 0.5 * (lo + mid)]);
            let c = count(mid);
            if c == target {
                break;
            }
            if c < target { lo = mid } else { hi = mid }
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Skuld's settings in the form a training file records them.
    #[test]
    fn skuld_settings_text() {
        assert_eq!(
            Spec::skuld().canonical(),
            "k=8,order=5,alpha=8,nc=intergenic,ncorder=2,comb=lse,w=1.5,lib=0.1,libref=gc,init=codon,em=10,len=gms2,lw=1.5,lmax=0.77,dc=750,shadow=all,llen=gms2,llw=4,ldc=750,ldn=150,lref=300,kgenes=10"
        );
    }

    #[test]
    fn length_term() {
        // zero at 240 nt, rising with length up to its peak
        assert!(gms2_duration(240.0, 750.0, 150.0).abs() < 1e-12);
        let v: Vec<f64> = [90.0, 150.0, 300.0, 600.0].iter().map(|&l| gms2_duration(l, 750.0, 150.0)).collect();
        assert!(v.windows(2).all(|w| w[0] < w[1]), "{v:?}");
        // 90 nt: 2 ln(90 / 240) + (90 - 240) / 300 with Dc 300, Dn 150 as GeneMarkS-2's defaults ...
        assert!((gms2_duration(90.0, 300.0, 150.0) - (2.0 * (0.375f64).ln() - 0.5)).abs() < 1e-12);
        // ... and with Skuld's Dc 750: 2 ln(0.375) + 150 / 750 - 150 / 150
        assert!((gms2_duration(90.0, 750.0, 150.0) - (2.0 * (0.375f64).ln() + 0.2 - 1.0)).abs() < 1e-12);
    }

    #[test]
    fn library_length_term_lowers_short_genes_only() {
        let mut m = toy();
        m.spec.llw = 1.0;
        // a gene from 0 to the stop codon at t is t + 3 nt: 0 at lref (300) and above, below it negative and falling with
        // length
        assert_eq!(m.lib_len_term(0, 297, false), 0.0);
        assert_eq!(m.lib_len_term(0, 1497, false), 0.0);
        let v: Vec<f64> = [87, 147, 207, 267].iter().map(|&t| m.lib_len_term(0, t, false)).collect();
        assert!(v.iter().all(|&x| x < 0.0) && v.windows(2).all(|w| w[0] < w[1]), "{v:?}");
        // 90 nt: llw x (d(90) - d(300)), d the gms2 duration log-odds with Dc 750, Dn 150
        let d = |l: f64| 2.0 * (l / 240.0).ln() - (l - 240.0) / 750.0 + (l - 240.0) / 150.0;
        assert!((m.lib_len_term(0, 87, false) - (d(90.0) - d(300.0))).abs() < 1e-12);
        m.spec.llw = 4.0;
        assert!((m.lib_len_term(0, 87, false) - 4.0 * (d(90.0) - d(300.0))).abs() < 1e-12);
        // an ORF that runs off its record: unknown length, no term
        assert_eq!(m.lib_len_term(0, 87, true), 0.0);
    }

    /// A one-class model without the library class, Skuld's other settings, arbitrary tables; deterministic
    /// pseudo-random values.
    fn toy() -> Model {
        let mut x = 12345u64;
        let mut next = || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((x >> 33) as f64 / (1u64 << 31) as f64) - 0.5
        };
        let coding: Vec<f64> = (0..3 * W).map(|_| next()).collect();
        let noncoding: Vec<f64> = (0..W).map(|_| next()).collect();
        Model::new(Spec { k: 1, lib: 0.0, ..Spec::skuld() }, vec![coding], vec![0.0], noncoding, None).unwrap()
    }
}

#[cfg(test)]
mod regression_tests {
    use super::*;
    use crate::posterior::{Cand, Posteriors};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 11
        }
        fn unif(&mut self) -> f64 {
            (self.next() as f64) / ((1u64 << 53) as f64)
        }
        fn base(&mut self) -> u8 {
            (self.next() % 4) as u8
        }
    }

    fn rc(s: &[u8]) -> Vec<u8> {
        s.iter().rev().map(|&b| 3 - b).collect()
    }

    /// Every context's probabilities sum to 1 at every order.
    #[test]
    fn smooth_normalised() {
        let mut r = Rng(7);
        let c: Vec<f64> = (0..W).map(|i| if i % 7 == 0 { 0.0 } else { (r.unif() * 50.0).floor() }).collect();
        for order in 0..=5 {
            let lp = smooth(&c, order, 8.0);
            for ctx in 0..W / 4 {
                let s: f64 = (0..4).map(|x| lp[ctx * 4 + x].exp()).sum();
                assert!((s - 1.0).abs() < 1e-12, "order {order} ctx {ctx}: {s}");
            }
        }
    }

    fn frame_sum(lo: &[f64], s: &[u8], from: i64, to: i64, refp: i64) -> f64 {
        let mut v = 0.0;
        for i in from..to {
            v += lo[(i - refp).rem_euclid(3) as usize * W + w6(s, i as usize)];
        }
        v
    }

    /// A one-class model without the library class, with Skuld's other settings and pseudo-random tables.
    fn toy1(seed: u64) -> Model {
        let mut r = Rng(seed);
        let coding: Vec<f64> = (0..3 * W).map(|_| r.unif() - 0.5).collect();
        let noncoding: Vec<f64> = (0..W).map(|_| r.unif() - 0.5).collect();
        Model::new(Spec { k: 1, lib: 0.0, ..Spec::skuld() }, vec![coding], vec![0.0], noncoding, None).unwrap()
    }

    /// score_shadow (one class) against a direct implementation of the documented formula: own frame, the
    /// two shifted frames and the opposite strand's three frames over the same nucleotides, ORFs at both ends included.
    #[test]
    fn shadow_matches_reference() {
        let mut r = Rng(99);
        let n = 3000usize;
        let s: Vec<u8> = (0..n).map(|_| r.base()).collect();
        let opp = rc(&s);
        let m = toy1(5);
        let lo = &m.lo[0];
        let ni = n as i64;
        for (start, t) in [(10i64, 400i64), (0, 90), (2, 2997), (2400, 2997), (1000, 1003), (3, 2001), (6, 2994)] {
            let from = start.max(5);
            let l0 = frame_sum(lo, &s, from, t, t);
            let l1 = frame_sum(lo, &s, from, t, t - 1);
            let l2 = frame_sum(lo, &s, from, t, t - 2);
            let (a, b) = ((ni - t).max(5), ni - from);
            let l3 = frame_sum(lo, &opp, a, b, a);
            let l4 = frame_sum(lo, &opp, a, b, a - 1);
            let l5 = frame_sum(lo, &opp, a, b, a - 2);
            let expect = l0 - (0.5 + 0.1 * (l1.exp() + l2.exp() + l3.exp() + l4.exp() + l5.exp())).ln();
            let got = m.score_shadow(&s, &[], &opp, &[], start, t, 0.5);
            assert!((got - expect).abs() < 1e-9 * (1.0 + expect.abs()), "({start},{t}): {got} vs {expect}");
        }
    }

    /// The text form's round trip (the training file's imm part): the same text and statistic, bit for bit.
    #[test]
    fn model_text_roundtrip() {
        let mut r = Rng(3);
        let mut tab = |n: usize| -> Vec<f64> { (0..n).map(|_| (r.unif() * 0.9 + 0.05).ln()).collect() };
        let s: Vec<u8> = {
            let mut q = Rng(11);
            (0..2000).map(|_| q.base()).collect()
        };
        let opp = rc(&s);
        for k in [1usize, 2] {
            let sp = Spec { k, lib: 0.0, ..Spec::skuld() };
            let coding = vec![tab(3 * W); k];
            let lp = if k == 1 { vec![0.0] } else { vec![0.4f64.ln(), 0.6f64.ln()] };
            let m = Model::new(sp.clone(), coding, lp, tab(W), None).unwrap();
            let text = m.to_text();
            let m2 = Model::from_text(&text, &sp, None).unwrap();
            assert_eq!(m2.to_text(), text, "k={k}");
            for (a, b) in [(10i64, 400i64), (100, 1000), (5, 1997)] {
                assert_eq!(m.score_shadow(&s, &[], &opp, &[], a, b, 0.5).to_bits(), m2.score_shadow(&s, &[], &opp, &[], a, b, 0.5).to_bits());
            }
            // other settings are refused
            assert!(Model::from_text(&text, &Spec { k, lib: 0.0, w: 1.0, ..Spec::skuld() }, None).is_err());
        }
    }

    /// noncoding_counts: a six-mer is left out on both strands when any of its positions has weight 0, or is an unknown
    /// letter.
    #[test]
    fn noncoding_counts_strand_mapping() {
        let mut r = Rng(17);
        let n = 500usize;
        let seq = Seq::from_codes((0..n).map(|_| r.base()).collect());
        let mut w = vec![1.0f64; n];
        w[250] = 0.0;
        let c = noncoding_counts(&seq, Some(&w));
        assert_eq!(c.iter().sum::<f64>(), (2 * (n - 5) - 2 * 6) as f64);
        let mut seq = seq;
        seq.unknown[100] = true;
        let c = noncoding_counts(&seq, None);
        assert_eq!(c.iter().sum::<f64>(), (2 * (n - 5) - 2 * 6) as f64);
    }

    fn empty_post() -> Posteriors {
        Posteriors { cands: Vec::<Cand>::new(), p_gene: Vec::new(), log_z: 0.0 }
    }

    fn longest_c_run(s: &[u8]) -> (usize, usize) {
        let (mut best, mut cur, mut in_runs) = (0usize, 0usize, 0usize);
        for &b in s {
            if b == 2 {
                cur += 1;
            } else {
                if cur >= 20 {
                    in_runs += cur;
                }
                cur = 0;
            }
            best = best.max(cur);
        }
        if cur >= 20 {
            in_runs += cur;
        }
        (best, in_runs)
    }

    /// N runs (stored as C) stay out of the decoy chain: with 1% N in 20 runs the decoy has no long C runs (counted as
    /// C, the N runs gave it 15,307 bases in C runs of 20 or more); the same input gives the same decoy.
    #[test]
    fn decoy_without_n_runs() {
        let mut r = Rng(23);
        let body: Vec<u8> = (0..200_000).map(|_| b"ACGT"[r.base() as usize]).collect();
        let mut with_n = Vec::new();
        for (i, ch) in body.chunks(5000).enumerate() {
            with_n.extend_from_slice(ch);
            if i % 2 == 0 {
                with_n.extend_from_slice(&[b'N'; 100]);
            }
        }
        let fa = |s: &[u8]| -> Vec<u8> {
            let mut v = b">x\n".to_vec();
            v.extend_from_slice(s);
            v.push(b'\n');
            v
        };
        let plain = crate::seq::read_training(&fa(&body), false).unwrap().seq;
        let gapped = crate::seq::read_training(&fa(&with_n), false).unwrap().seq;
        let d0 = intergenic_decoy(&plain, &empty_post(), None, 5, 8.0, 2_000_000, 1);
        let d1 = intergenic_decoy(&gapped, &empty_post(), None, 5, 8.0, 2_000_000, 1);
        let (b0, r0) = longest_c_run(&d0.fwd);
        let (b1, r1) = longest_c_run(&d1.fwd);
        assert_eq!(intergenic_decoy(&plain, &empty_post(), None, 5, 8.0, 10_000, 1).fwd, d0.fwd[..10_000].to_vec());
        assert!(r0 == 0 && r1 == 0 && b1 < 20, "C runs in the decoy: without N {b0} ({r0} bases in runs >= 20), with 1% N {b1} ({r1})");
    }

    /// The record spacers of a joined training sequence are marked, and left out like unknown letters.
    #[test]
    fn spacers_marked() {
        let t = crate::seq::read_training(&[b">a\n".as_slice(), &[b'A'; 15_000], b"\n>b\n", &[b'G'; 15_000], b"\n"].concat(), false).unwrap();
        let n = t.seq.len();
        assert_eq!(n, 30_000 + 2 * crate::seq::SPACER.len());
        let p = t.seq.skip_prefix();
        assert_eq!(p[n] as usize, 2 * crate::seq::SPACER.len());
        assert!(t.seq.spacer[15_000] && t.seq.spacer[15_011] && !t.seq.spacer[15_012] && t.seq.spacer[n - 1]);
    }

    /// Random nodes of a random sequence with random scores, and a random change per ORF.
    fn random_changes(r: &mut Rng, len: usize) -> (Vec<Node>, Vec<(Vec<usize>, f64)>) {
        let seq = Seq::from_codes((0..len).map(|_| r.base()).collect());
        let mut nodes = crate::node::create_nodes(&seq, 11, false);
        for nd in nodes.iter_mut() {
            nd.cscore = r.unif() * 6.0 - 3.0;
            nd.sscore = r.unif() * 2.0 - 1.0;
        }
        let ch = crate::score::orfs(&nodes).into_iter().map(|o| (o, r.unif() * 4.0 - 2.0)).collect();
        (nodes, ch)
    }

    /// The posterior on shifted totals (count_matched_offset's counts) is the posterior on the nodes shifted by apply,
    /// bit for bit.
    #[test]
    fn shifted_totals_are_apply() {
        let mut r = Rng(31);
        let (nodes, ch) = random_changes(&mut r, 40_000);
        let gr = Grammar { tau: 0.3, ..Default::default() };
        let lattice = crate::posterior::Lattice::new(&nodes);
        let change = node_changes(nodes.len(), &ch);
        for x in [-1.5, 0.0, 0.7, 3.25] {
            let mut nd = nodes.clone();
            apply(&mut nd, &ch, x);
            let a = crate::posterior::infer_on(&lattice, &nd, 4.35, &gr);
            let b = crate::posterior::infer_on_totals(&lattice, &nodes, 4.35, &gr, |i| shifted_total(&nodes[i], change[i], x));
            assert_eq!(a.log_z.to_bits(), b.log_z.to_bits());
            assert!(a.p_gene.iter().zip(&b.p_gene).all(|(p, q)| p.to_bits() == q.to_bits()));
            assert_eq!(crate::score::likely_genes(&nd, &a), crate::score::likely_genes(&nodes, &b));
        }
    }

    /// The count-matched offset is the same with any number of threads (with 6 or more the next counts are made ahead).
    #[test]
    fn count_matched_offset_any_threads() {
        let mut r = Rng(41);
        let (nodes, ch) = random_changes(&mut r, 60_000);
        let gr = Grammar { tau: 0.3, ..Default::default() };
        let post = crate::posterior::infer(&nodes, 4.35, &gr);
        let target = crate::score::likely_genes(&nodes, &post) / 2 + 10;
        let lattice = crate::posterior::Lattice::new(&nodes);
        let mut got = Vec::new();
        for t in [1, 8, 3] {
            crate::par::set_threads(t);
            got.push(count_matched_offset(&nodes, &lattice, &ch, &post, &gr, 4.35, target).to_bits());
        }
        crate::par::set_threads(1);
        assert!(got.iter().all(|&g| g == got[0]), "{got:?}");
    }

    /// The statistic is the same for a gene on either strand: a sequence and its reverse complement give each ORF the
    /// same change, a forward ORF of one being a reverse ORF of the other.
    #[test]
    fn changes_strand_symmetric() {
        let mut r = Rng(17);
        let s: Vec<u8> = (0..30_000).map(|_| r.base()).collect();
        let n = s.len() as i64;
        let model = toy1(23);
        let ctx = crate::context::ContextModel::from_text("skuld-context 1\n1\n-1 3\n0\n0 0 0 0\n0 0 0 0\n").unwrap();
        let run = |codes: Vec<u8>| -> std::collections::HashMap<(i64, i8), f64> {
            let seq = Seq::from_codes(codes);
            let mut nodes = crate::node::create_nodes(&seq, 11, false);
            // start scores that depend on the gene only, so that the best start is the same gene on either strand
            for nd in nodes.iter_mut() {
                if nd.is_start() {
                    nd.cscore = ((nd.partner - nd.ndx).abs() % 7) as f64;
                }
            }
            changes(&nodes, &seq, &ctx, 1.0, 0.0, &model).into_iter().map(|(orf, c)| ((nodes[orf[0]].partner, nodes[orf[0]].strand), c)).collect()
        };
        let a = run(s.clone());
        // a stop at p on one strand of the sequence is at n - 1 - p on the other strand of its reverse complement
        let b: std::collections::HashMap<(i64, i8), f64> = run(rc(&s)).into_iter().map(|((p, st), c)| ((n - 1 - p, -st), c)).collect();
        let mut same = 0;
        for (k, c) in &a {
            if let Some(d) = b.get(k) {
                assert_eq!(c.to_bits(), d.to_bits(), "ORF {k:?}: {c} against {d}");
                same += 1;
            }
        }
        assert!(same > 200 && same + 12 >= a.len(), "{same} of {} ORFs matched", a.len());
    }
}

