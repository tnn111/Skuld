//! Profile HMMs (HMMER3 text format, versions 3/b to 3/f) scored against protein sequences, for the ribosomal-protein
//! rescue (rescue.rs): a profile hit on an ORF is evidence that it codes.
//!
//! The scores are HMMER3's as published (Eddy 2011, PLoS Comput Biol 7:e1002195; the HMMER user guide): the profile in
//! local multihit mode (entry B -> M_k weighted by match occupancy, free exit from every M and D state, E -> J and
//! E -> C at 1/2), the N / J / C length model for the sequence's L residues, insert states emitting with background
//! odds, and the Forward log likelihood against the null model (background composition, geometric length with mean L),
//! in bits. HMMER's second null model (the composition-bias correction) is approximated along the best alignment path
//! (`best_domain`), for profiles that reach their thresholds. Written without HMMER's code and checked against
//! hmmsearch.
//!
//! Only seeded profile / sequence pairs are scored (BLAST's scheme): an index of the 3-residue words that score at least
//! SEED_BITS at some profile position; two such words on one alignment diagonal within 40 residues; and the best
//! ungapped segment on that diagonal scoring at least UNGAPPED_BITS.

use std::sync::OnceLock;

/// Amino acids in HMMER's order; residue codes are indices into it, 20 for anything else.
pub const AMINO: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";

/// Background residue frequencies of HMMER's protein null model (the Swiss-Prot 50.8 composition), in AMINO order.
const BG: [f64; 20] = [
    0.0787945, 0.0151600, 0.0535222, 0.0668298, 0.0397062, 0.0695071, 0.0229198, 0.0590092, 0.0594422, 0.0963728,
    0.0237718, 0.0414386, 0.0482904, 0.0395639, 0.0540978, 0.0683364, 0.0540687, 0.0673417, 0.0114135, 0.0304133,
];

/// The ribosomal-protein families built into skuld-core: 125 Pfam-A families (CC0) - bacterial, archaeal and plastid
/// ribosomal proteins; mitochondrial and eukaryote-only families left out, and eL41 (a 25-residue Arg-rich peptide that
/// any Arg-rich repeat matches).
const BUILTIN: &str = include_str!("../models/ribosomal_pfam.hmm");

/// The short ribosomal-protein families Skuld's model adds: bS22, the 29-40-residue form of bL37 and THX, built from
/// RefSeq proteins (none from the test set's genomes), each with a threshold from non-gene ORFs; Pfam has no bacterial
/// bS22 family, and its Thx and HR_L37 thresholds leave a quarter of THX and the long bL37 form out. Skuld's model
/// reads BUILTIN followed by these (`Library::builtin_full`).
const EXTRA: &str = include_str!("../models/ribosomal_extra.hmm");

/// Seed word score threshold (bits), two-hit window (residues) and ungapped segment threshold (bits) of the prefilter.
pub const SEED_BITS: f32 = 7.0;
const WINDOW: usize = 40;
/// The largest dense seed table (profiles x (sequence + longest profile)) `candidates` uses, entries; beyond it a map.
const DENSE_SEEDS: usize = 8 << 20;
/// A seed table entry's flag: the diagonal was tried; the rest is the last hit's position + 1 (0: none).
const TRIED: u32 = 1 << 31;

thread_local! {
    static SEEDS: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
}
pub const UNGAPPED_BITS: f32 = 20.0;
/// `passing_hit` scores a sequence of up to this many residues with `forward_fast` first; longer ones (giant ORFs) with
/// `forward` only.
const FAST_MAX_LEN: usize = 100_000;
/// How far below its thresholds (bits) `forward_fast` must put a profile for `passing_hit` to leave it out, for a
/// sequence of `l` residues and thresholds of `thr` bits. `forward`'s f32 sums drift from the exact value by up to
/// about an ulp per residue in each of its J and C states after a hit (measured: 0.1 bits on a 100,000-residue sequence
/// with a hit, 0.43 on a 300,000-residue one, under 0.006 without one), an ulp of a value near the thresholds in nats
/// (with 16 nats for the length model); and 1 bit for the rest (measured: at most 0.06 bits on every one of the 24
/// million seeded pairs of the test, development and Patescibacteriota genomes and the test genomes' decoys, under
/// codes 11, 4 and 25).
fn fast_margin(l: usize, thr: f32) -> f64 {
    1.0 + l as f64 * 2.0 * ((thr as f64 + 4.0) * std::f64::consts::LN_2 + 16.0) * f32::EPSILON as f64 / std::f64::consts::LN_2
}
/// A hit counts only if its best alignment spans at least this share of the profile: short alignments in low-complexity
/// sequence (Arg-, Gly-, Lys-rich repeats) reach the gathering thresholds through composition alone.
pub const MIN_COVER: f32 = 0.6;

/// The prefilter's thresholds and the coverage gate: the settings profile_seed_bits, profile_ungapped_bits and
/// profile_min_cover, set once at start-up before any library is built.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub seed_bits: f32,
    pub ungapped_bits: f32,
    pub min_cover: f32,
}

static SETTINGS: std::sync::OnceLock<Settings> = std::sync::OnceLock::new();

/// The settings for this process (the first call wins).
pub fn set_settings(s: Settings) {
    let _ = SETTINGS.set(s);
}

fn settings() -> Settings {
    *SETTINGS.get_or_init(|| Settings { seed_bits: SEED_BITS, ungapped_bits: UNGAPPED_BITS, min_cover: MIN_COVER })
}

fn seed_bits() -> f32 {
    settings().seed_bits
}

fn ungapped_bits() -> f32 {
    settings().ungapped_bits
}

fn min_cover() -> f32 {
    settings().min_cover
}

const NEG: f32 = f32::NEG_INFINITY;
const LN2: f32 = std::f32::consts::LN_2;
// transition indices, HMMER's order
const MM: usize = 0;
const MI: usize = 1;
const MD: usize = 2;
const IM: usize = 3;
const II: usize = 4;
const DM: usize = 5;
const DD: usize = 6;

/// Residue code of an amino-acid letter (upper or lower case); 20 for anything not in AMINO.
pub fn code(a: u8) -> u8 {
    AMINO.iter().position(|&c| c == a.to_ascii_uppercase()).map_or(20, |i| i as u8)
}

fn logsum(a: f32, b: f32) -> f32 {
    if a == NEG {
        return b;
    }
    if b == NEG {
        return a;
    }
    let (hi, lo) = if a > b { (a, b) } else { (b, a) };
    hi + (lo - hi).exp().ln_1p()
}

pub struct Profile {
    pub name: String,
    /// gathering thresholds (bits): sequence, domain
    pub ga: Option<(f32, f32)>,
    m: usize,
    /// match emission log-odds against the background (nats); node k at [k - 1]; code 20 scores 0
    msc: Vec<[f32; 21]>,
    /// log probabilities of the transitions out of node k = 0..M (MM, MI, MD, IM, II, DM, DD)
    tsc: Vec<[f32; 7]>,
    /// local entry B -> M_k (log probability); node k at [k - 1]
    entry: Vec<f32>,
    /// `forward_fast`'s parameters, the exponentials of the f32 values above as f64, laid out by kind: the transitions
    /// out of node k = 0..M at [kind][k], the entry of node k at [k - 1], the emission odds of node k for code a at
    /// [a * M + k - 1]
    pt: [Vec<f64>; 7],
    pentry: Vec<f64>,
    podds: Vec<f64>,
}

/// A profile's score against one sequence.
#[derive(Debug, Clone, Copy)]
pub struct Hit {
    pub profile: usize,
    /// Forward score of the whole sequence (bits)
    pub bits: f32,
    /// at or above the profile's gathering thresholds
    pub pass: bool,
    /// best single local alignment (Viterbi): first and last aligned residues, 1-based
    pub from: usize,
    pub to: usize,
    /// the first profile node of that alignment (1-based)
    pub node_from: usize,
}

impl Profile {

    /// Forward score (bits) of the sequence (residue codes): local multihit, the length model for its length, against the
    /// null model.
    pub fn forward(&self, x: &[u8]) -> f32 {
        let l = x.len();
        if l == 0 {
            return NEG;
        }
        let m = self.m;
        let lf = l as f32;
        // multihit: N, J and C loop with probability L / (L + 3)
        let lmove = (3.0 / (lf + 3.0)).ln();
        let lloop = (lf / (lf + 3.0)).ln();
        let half = 0.5f32.ln();
        let (mut pm, mut pi, mut pd) = (vec![NEG; m + 1], vec![NEG; m + 1], vec![NEG; m + 1]);
        let (mut cm, mut ci, mut cd) = (vec![NEG; m + 1], vec![NEG; m + 1], vec![NEG; m + 1]);
        let (mut xn, mut xj, mut xc) = (0.0f32, NEG, NEG);
        let mut xb = xn + lmove;
        for &a in x {
            let a = a.min(20) as usize;
            let mut xe = NEG;
            for k in 1..=m {
                let t = &self.tsc[k - 1];
                let into = logsum(logsum(pm[k - 1] + t[MM], pi[k - 1] + t[IM]), logsum(pd[k - 1] + t[DM], xb + self.entry[k - 1]));
                cm[k] = into + self.msc[k - 1][a];
                cd[k] = if k > 1 { logsum(cm[k - 1] + t[MD], cd[k - 1] + t[DD]) } else { NEG };
                ci[k] = if k < m { logsum(pm[k] + self.tsc[k][MI], pi[k] + self.tsc[k][II]) } else { NEG };
                xe = logsum(xe, logsum(cm[k], cd[k]));
            }
            xj = logsum(xj + lloop, xe + half);
            xc = logsum(xc + lloop, xe + half);
            xn += lloop;
            xb = logsum(xn + lmove, xj + lmove);
            std::mem::swap(&mut pm, &mut cm);
            std::mem::swap(&mut pi, &mut ci);
            std::mem::swap(&mut pd, &mut cd);
        }
        let null = lf * (lf / (lf + 1.0)).ln() + (1.0 / (lf + 1.0)).ln();
        (xc + lmove - null) / LN2
    }

    /// `forward` in probability space: the same model with the same parameters (`forward`'s f32 values, exponentiated),
    /// summed in f64 and rescaled before a value leaves f64's range, without an exp or a log per cell. It differs from
    /// `forward` only by rounding, almost all of it `forward`'s f32 log-space arithmetic (`fast_margin`), so
    /// `passing_hit` reads it to leave out profiles that cannot pass.
    pub fn forward_fast(&self, x: &[u8]) -> f64 {
        let l = x.len();
        if l == 0 {
            return f64::NEG_INFINITY;
        }
        let m = self.m;
        let lf = l as f32;
        // the special states' transitions as `forward` has them
        let lmove = (3.0 / (lf + 3.0)).ln();
        let lloop = (lf / (lf + 3.0)).ln();
        let (mv, lp, half) = ((lmove as f64).exp(), (lloop as f64).exp(), (0.5f32.ln() as f64).exp());
        let [mm, mi, md, im, ii, dm, dd] = &self.pt;
        // the previous row's and this row's match, insert and delete values, node k at [k]; [0] (no node 0) stays 0, as
        // do the insert at node M and the delete at node 1
        let (mut pm, mut pi, mut pd) = (vec![0f64; m + 1], vec![0f64; m + 1], vec![0f64; m + 1]);
        let (mut cm, mut ci, mut cd) = (vec![0f64; m + 1], vec![0f64; m + 1], vec![0f64; m + 1]);
        let (mut xn, mut xj, mut xc) = (1.0f64, 0.0f64, 0.0f64);
        let mut xb = xn * mv;
        // the natural log of the factor every value has been divided by
        let mut scale = 0.0f64;
        for &a in x {
            let odds = &self.podds[a.min(20) as usize * m..][..m];
            // matches and inserts read the previous row only
            for k in 0..m {
                cm[k + 1] = (pm[k] * mm[k] + pi[k] * im[k] + pd[k] * dm[k] + xb * self.pentry[k]) * odds[k];
            }
            for k in 1..m {
                ci[k] = pm[k] * mi[k] + pi[k] * ii[k];
            }
            // deletes along the row; the end state collects every match and delete
            let mut xe = cm[1];
            for k in 2..=m {
                cd[k] = cm[k - 1] * md[k - 1] + cd[k - 1] * dd[k - 1];
                xe += cm[k] + cd[k];
            }
            xj = xj * lp + xe * half;
            xc = xc * lp + xe * half;
            xn *= lp;
            xb = (xn + xj) * mv;
            // every value is at most a small multiple of N + J + C, a sum that shrinks by no more than N's loop over the
            // whole sequence (exp(-3)): only its growth needs a rescale
            let s = xn + xj + xc;
            if s > 1e100 {
                let r = 1.0 / s;
                for v in cm.iter_mut().chain(ci.iter_mut()).chain(cd.iter_mut()) {
                    *v *= r;
                }
                (xn, xj, xc, xb) = (xn * r, xj * r, xc * r, xb * r);
                scale += s.ln();
            }
            std::mem::swap(&mut pm, &mut cm);
            std::mem::swap(&mut pi, &mut ci);
            std::mem::swap(&mut pd, &mut cd);
        }
        let null = lf * (lf / (lf + 1.0)).ln() + (1.0 / (lf + 1.0)).ln();
        (xc.ln() + scale + lmove as f64 - null as f64) / std::f64::consts::LN_2
    }

    /// The best single local alignment (Viterbi, local entry to an exit at a match state): its first and last residues
    /// (1-based), and the composition-bias correction of the score in nats - HMMER's second null model, approximated
    /// along this path: the null2 composition is the mean emission distribution of the path's states (match emissions;
    /// inserts at the background), and the correction ln(1 + exp(null2 score) / 256); the share of the profile's nodes the
    /// alignment spans, and its first node.
    pub fn best_domain(&self, x: &[u8]) -> (usize, usize, f32, f32, usize) {
        let (m, l) = (self.m, x.len());
        let w = m + 1;
        // where each state's best path came from, per residue and node: [M, I, D] (0 entry, 1 M, 2 I, 3 D)
        let mut tb = vec![[0u8; 3]; l * w];
        let (mut pm, mut pi, mut pd) = (vec![NEG; w], vec![NEG; w], vec![NEG; w]);
        let (mut cm, mut ci, mut cd) = (vec![NEG; w], vec![NEG; w], vec![NEG; w]);
        let (mut best, mut end) = (NEG, (0usize, 0usize));
        for (i, &a) in x.iter().enumerate() {
            let a = a.min(20) as usize;
            for k in 1..=m {
                let t = &self.tsc[k - 1];
                let (mut v, mut from) = (self.entry[k - 1], 0u8);
                for (u, f) in [(pm[k - 1] + t[MM], 1u8), (pi[k - 1] + t[IM], 2), (pd[k - 1] + t[DM], 3)] {
                    if u > v {
                        (v, from) = (u, f);
                    }
                }
                cm[k] = v + self.msc[k - 1][a];
                tb[i * w + k][0] = from;
                if cm[k] > best {
                    (best, end) = (cm[k], (i, k));
                }
                cd[k] = if k > 1 {
                    let (u, z) = (cm[k - 1] + t[MD], cd[k - 1] + t[DD]);
                    tb[i * w + k][2] = if u >= z { 1 } else { 3 };
                    u.max(z)
                } else {
                    NEG
                };
                ci[k] = if k < m {
                    let (u, z) = (pm[k] + self.tsc[k][MI], pi[k] + self.tsc[k][II]);
                    tb[i * w + k][1] = if u >= z { 1 } else { 2 };
                    u.max(z)
                } else {
                    NEG
                };
            }
            std::mem::swap(&mut pm, &mut cm);
            std::mem::swap(&mut pi, &mut ci);
            std::mem::swap(&mut pd, &mut cd);
        }
        if best == NEG {
            return (0, 0, 0.0, 0.0, 0);
        }
        // trace back: each emitted residue with its match node (None: an insert)
        let mut path: Vec<(usize, Option<usize>)> = Vec::new();
        let (mut i, mut k, mut st) = (end.0, end.1, 1u8);
        loop {
            match st {
                1 => {
                    path.push((i, Some(k)));
                    let f = tb[i * w + k][0];
                    if f == 0 || i == 0 {
                        break;
                    }
                    (i, k, st) = (i - 1, k - 1, f);
                }
                2 => {
                    path.push((i, None));
                    let f = tb[i * w + k][1];
                    if i == 0 {
                        break;
                    }
                    (i, st) = (i - 1, f);
                }
                _ => {
                    st = tb[i * w + k][2];
                    k -= 1;
                }
            }
        }
        let n = path.len() as f64;
        let mut f2 = [0f64; 20];
        for &(_, node) in &path {
            for (a, f) in f2.iter_mut().enumerate() {
                *f += match node {
                    Some(k) => BG[a] * (self.msc[k - 1][a] as f64).exp(),
                    None => BG[a],
                } / n;
            }
        }
        let null2: f64 = path.iter().map(|&(i, _)| x[i] as usize).filter(|&a| a < 20).map(|a| (f2[a] / BG[a]).ln()).sum();
        // ln(1 + exp(null2) / 256), without overflow
        let z = null2 - 256f64.ln();
        let bias = if z > 30.0 { z } else { z.exp().ln_1p() };
        let first_node = path.iter().rev().find_map(|e| e.1).unwrap_or(end.1);
        let cover = (end.1 + 1 - first_node) as f32 / m as f32;
        (path.last().map_or(0, |e| e.0) + 1, end.0 + 1, bias as f32, cover, first_node)
    }

    /// Match emission log-odds in bits, node k (1-based), residue code a.
    fn bits(&self, k: usize, a: usize) -> f32 {
        self.msc[k - 1][a] / LN2
    }
}

/// Parse HMMER3 text (one or more profiles). Protein profiles only.
pub fn parse(text: &str) -> Result<Vec<Profile>, String> {
    let mut out = Vec::new();
    let mut lines = text.lines().enumerate();
    let num = |s: &str, ln: usize| -> Result<f64, String> {
        if s == "*" {
            Ok(f64::INFINITY)
        } else {
            s.parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.0).ok_or_else(|| format!("line {}: bad value {s}", ln + 1))
        }
    };
    while let Some((ln, line)) = lines.next() {
        if line.trim().is_empty() {
            continue;
        }
        if !line.starts_with("HMMER3/") {
            return Err(format!("line {}: expected a HMMER3 header", ln + 1));
        }
        let (mut name, mut leng, mut ga) = (None, None, None);
        loop {
            let (ln, l) = lines.next().ok_or("profile header without HMM section")?;
            if l.starts_with("HMM ") {
                break;
            }
            // the tag is the line's first word, as HMMER reads it
            let l = l.trim_end();
            let (tag, rest) = l.split_once(char::is_whitespace).map_or((l, ""), |(t, r)| (t, r.trim()));
            match tag {
                "NAME" => {
                    // the name goes into the GFF's homology attribute: one word, nothing that would break the line
                    if rest.is_empty() || rest.contains(|c: char| c.is_whitespace() || matches!(c, ';' | '=' | ',' | '&')) {
                        return Err(format!("line {}: NAME must be one word without spaces, ';', '=', ',' or '&' ({rest:?})", ln + 1));
                    }
                    name = Some(rest.to_string());
                }
                "LENG" => leng = Some(rest.parse::<usize>().map_err(|_| format!("line {}: bad LENG", ln + 1))?),
                "ALPH" if rest != "amino" => return Err(format!("line {}: alphabet {rest}, protein profiles only", ln + 1)),
                "GA" => {
                    // the gathering thresholds: the sequence's and the domain's score, in bits
                    let v: Vec<f32> = rest.trim_end_matches(';').split_whitespace().filter_map(|x| x.parse().ok()).filter(|x: &f32| x.is_finite()).collect();
                    if v.len() != 2 || rest.trim_end_matches(';').split_whitespace().count() != 2 {
                        return Err(format!("line {}: GA needs two numbers, the sequence and the domain threshold ({rest:?})", ln + 1));
                    }
                    ga = Some((v[0], v[1]));
                }
                _ => {}
            }
        }
        let name = name.ok_or("profile without NAME")?;
        let m = leng.filter(|&m| m > 0).ok_or(format!("{name}: no LENG"))?;
        lines.next().ok_or(format!("{name}: truncated"))?; // the transition header
        let mut next = || lines.next().ok_or(format!("{name}: truncated"));
        let (mut ln, mut l) = next()?;
        if l.trim_start().starts_with("COMPO") {
            (ln, l) = next()?;
        }
        let _ = (ln, l); // node 0 insert emissions
        let fields = |l: &str| l.split_whitespace().map(str::to_string).collect::<Vec<_>>();
        let (ln, l) = next()?;
        let f = fields(l);
        if f.len() < 7 {
            return Err(format!("{name}: line {}: node 0 transitions", ln + 1));
        }
        let mut trans = vec![[0f64; 7]; m + 1];
        for j in 0..7 {
            trans[0][j] = (-num(&f[j], ln)?).exp();
        }
        let mut mat = vec![[0f64; 20]; m];
        for k in 1..=m {
            let (ln, l) = next()?;
            let f = fields(l);
            if f.len() < 21 || f[0] != k.to_string() {
                return Err(format!("{name}: line {}: match emissions of node {k}", ln + 1));
            }
            for a in 0..20 {
                mat[k - 1][a] = (-num(&f[a + 1], ln)?).exp();
            }
            next()?; // insert emissions (scored as background)
            let (ln, l) = next()?;
            let f = fields(l);
            if f.len() < 7 {
                return Err(format!("{name}: line {}: transitions of node {k}", ln + 1));
            }
            for j in 0..7 {
                trans[k][j] = (-num(&f[j], ln)?).exp();
            }
        }
        let (ln, l) = next()?;
        if !l.starts_with("//") {
            return Err(format!("{name}: line {}: expected //", ln + 1));
        }
        out.push(configure(name, ga, &mat, &trans));
    }
    Ok(out)
}

/// The search profile of a model: local entry weighted by match occupancy, log-odds emissions, log transitions.
fn configure(name: String, ga: Option<(f32, f32)>, mat: &[[f64; 20]], trans: &[[f64; 7]]) -> Profile {
    let m = mat.len();
    let mut occ = vec![0f64; m + 1];
    occ[1] = trans[0][MI] + trans[0][MM];
    for k in 2..=m {
        occ[k] = occ[k - 1] * (trans[k - 1][MM] + trans[k - 1][MI]) + (1.0 - occ[k - 1]) * trans[k - 1][DM];
    }
    let z: f64 = (1..=m).map(|k| occ[k] * (m - k + 1) as f64).sum();
    let entry: Vec<f32> = (1..=m).map(|k| (occ[k] / z).ln() as f32).collect();
    let msc: Vec<[f32; 21]> = mat
        .iter()
        .map(|p| {
            let mut s = [0f32; 21];
            for a in 0..20 {
                s[a] = (p[a] / BG[a]).ln() as f32;
            }
            s
        })
        .collect();
    let tsc: Vec<[f32; 7]> = trans.iter().map(|t| t.map(|v| v.ln() as f32)).collect();
    let pt = std::array::from_fn(|j| tsc.iter().map(|t| (t[j] as f64).exp()).collect());
    let pentry = entry.iter().map(|&e| (e as f64).exp()).collect();
    let podds = (0..21).flat_map(|a| msc.iter().map(move |s| (s[a] as f64).exp())).collect();
    Profile { name, ga, m, msc, tsc, entry, pt, pentry, podds }
}

/// Profiles with their seed index.
pub struct Library {
    pub profiles: Vec<Profile>,
    /// per 3-residue word (20^3): (profile, first node of the word, 1-based)
    words: Vec<Vec<(u32, u32)>>,
    /// the longest profile's nodes (the dense seed table's diagonal offset)
    max_len: usize,
    ungapped: f32,
    cover: f32,
}

impl Library {
    pub fn new(profiles: Vec<Profile>, seed_bits: f32) -> Library {
        let mut words = vec![Vec::new(); 8000];
        for (p, pr) in profiles.iter().enumerate() {
            for k in 1..pr.m.saturating_sub(1) {
                let best = |j: usize| (0..20).map(|a| pr.bits(j, a)).fold(NEG, f32::max);
                let (b1, b2) = (best(k + 1), best(k + 2));
                for a in 0..20 {
                    let sa = pr.bits(k, a);
                    if sa + b1 + b2 < seed_bits {
                        continue;
                    }
                    for b in 0..20 {
                        let sb = sa + pr.bits(k + 1, b);
                        if sb + b2 < seed_bits {
                            continue;
                        }
                        for c in 0..20 {
                            if sb + pr.bits(k + 2, c) >= seed_bits {
                                words[(a * 20 + b) * 20 + c].push((p as u32, k as u32));
                            }
                        }
                    }
                }
            }
        }
        let max_len = profiles.iter().map(|p| p.m).max().unwrap_or(0);
        Library { profiles, words, max_len, ungapped: ungapped_bits(), cover: min_cover() }
    }

    /// The best ungapped segment score (bits) of profile p on diagonal d (residue i, 0-based, against node i - d).
    fn diagonal(&self, p: usize, x: &[u8], d: i64) -> f32 {
        let pr = &self.profiles[p];
        let (mut cur, mut best) = (0f32, 0f32);
        let first = (d + 1).max(0) as usize;
        let last = (d + pr.m as i64).min(x.len() as i64 - 1);
        for i in first..=last.max(first as i64 - 1) as usize {
            if i >= x.len() {
                break;
            }
            let a = x[i] as usize;
            cur = (cur + if a < 20 { pr.bits((i as i64 - d) as usize, a) } else { 0.0 }).max(0.0);
            best = best.max(cur);
        }
        best
    }

    /// The 125 built-in Pfam families (parsed once).
    pub fn builtin() -> &'static Library {
        static LIB: OnceLock<Library> = OnceLock::new();
        LIB.get_or_init(|| Library::new(parse(BUILTIN).expect("built-in ribosomal profiles"), seed_bits()))
    }

    /// All the built-in families, used by Skuld's model: the 125 Pfam families and after them the 3 families built from
    /// RefSeq proteins (parsed once).
    pub fn builtin_full() -> &'static Library {
        static LIB: OnceLock<Library> = OnceLock::new();
        LIB.get_or_init(|| Library::new(parse(&format!("{BUILTIN}{EXTRA}")).expect("built-in ribosomal profiles"), seed_bits()))
    }

    pub fn load(path: &std::path::Path) -> Result<Library, String> {
        let text = crate::inputs::text(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let profiles = parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        if profiles.is_empty() {
            return Err(format!("{}: no profiles", path.display()));
        }
        // a hit passes by its profile's gathering thresholds (the GA line), so every profile needs one; and a name may
        // occur only once, since the GFF names the profile that passed
        let no_ga: Vec<&str> = profiles.iter().filter(|p| p.ga.is_none()).map(|p| p.name.as_str()).collect();
        if !no_ga.is_empty() {
            return Err(format!("{}: {} of {} profiles have no GA line (gathering thresholds), e.g. {}; add one to each",
                path.display(), no_ga.len(), profiles.len(), no_ga[..no_ga.len().min(3)].join(", ")));
        }
        let mut seen = std::collections::HashSet::new();
        if let Some(p) = profiles.iter().find(|p| !seen.insert(p.name.as_str())) {
            return Err(format!("{}: the name {} is used by more than one profile", path.display(), p.name));
        }
        Ok(Library::new(profiles, seed_bits()))
    }

    /// Profiles with two seed words on one diagonal within WINDOW residues of each other and an ungapped segment of at
    /// least the threshold on that diagonal.
    pub fn candidates(&self, x: &[u8]) -> Vec<usize> {
        // the last hit of each (profile, diagonal) in a dense table, reused by the thread and cleared after each
        // sequence (a hash map per ORF took most of the prefilter's time); a giant ORF takes the map below. The same
        // hits in the same order either way, so the same profiles in the same order.
        let off = self.max_len + 1;
        let span = x.len() + off;
        let p_n = self.profiles.len();
        if p_n.saturating_mul(span) > DENSE_SEEDS {
            return self.candidates_map(x);
        }
        SEEDS.with(|cell| {
            let mut buf = cell.borrow_mut();
            if buf.len() < p_n * span {
                buf.resize(p_n * span, 0);
            }
            let mut touched: Vec<usize> = Vec::new();
            let mut out = Vec::new();
            for i in 0..x.len().saturating_sub(2) {
                if x[i] >= 20 || x[i + 1] >= 20 || x[i + 2] >= 20 {
                    continue;
                }
                let w = (x[i] as usize * 20 + x[i + 1] as usize) * 20 + x[i + 2] as usize;
                for &(p, k) in &self.words[w] {
                    let d = i as i64 - k as i64;
                    let idx = p as usize * span + (d + off as i64) as usize;
                    let e = buf[idx];
                    if e != 0 {
                        let j = (e & !TRIED) as usize - 1;
                        if i >= j + 3 && i <= j + WINDOW {
                            if !out.contains(&(p as usize)) && e & TRIED == 0 {
                                buf[idx] |= TRIED;
                                if self.diagonal(p as usize, x, d) >= self.ungapped {
                                    out.push(p as usize);
                                }
                            }
                        } else if i < j + 3 {
                            continue;
                        }
                    } else {
                        touched.push(idx);
                    }
                    buf[idx] = (i as u32 + 1) | (buf[idx] & TRIED);
                }
            }
            for idx in touched {
                buf[idx] = 0;
            }
            out
        })
    }

    /// `candidates` with a hash map: for sequences whose dense table would be too large, and as its reference (tests).
    fn candidates_map(&self, x: &[u8]) -> Vec<usize> {
        let mut last: crate::fasthash::FastMap<(u32, i64), usize> = Default::default();
        let mut tried: crate::fasthash::FastSet<(u32, i64)> = Default::default();
        let mut out = Vec::new();
        for i in 0..x.len().saturating_sub(2) {
            if x[i] >= 20 || x[i + 1] >= 20 || x[i + 2] >= 20 {
                continue;
            }
            let w = (x[i] as usize * 20 + x[i + 1] as usize) * 20 + x[i + 2] as usize;
            for &(p, k) in &self.words[w] {
                let key = (p, i as i64 - k as i64);
                match last.get(&key) {
                    Some(&j) if i >= j + 3 && i <= j + WINDOW => {
                        if !out.contains(&(p as usize)) && tried.insert(key) && self.diagonal(p as usize, x, key.1) >= self.ungapped {
                            out.push(p as usize);
                        }
                    }
                    Some(&j) if i < j + 3 => continue,
                    _ => {}
                }
                last.insert(key, i);
            }
        }
        out
    }

    /// The best profile hit (passing profiles first, then by score) among the seeded profiles, or None. `all`: score every
    /// profile, without the prefilter (validation).
    #[cfg(test)]
    pub fn best_hit(&self, x: &[u8], all: bool) -> Option<Hit> {
        self.best_scored(x, all, false).map(|mut h| {
            if h.to == 0 {
                let (f, t, b, _, k) = self.profiles[h.profile].best_domain(x);
                (h.from, h.to, h.bits, h.node_from) = (f, t, h.bits - b / LN2, k);
            }
            h
        })
    }

    /// The best hit if it passes, or None: best_hit without the alignment that best_hit makes for a best hit that does
    /// not pass, which the rescue does not use (a full traceback per seeded ORF, up to 100 MB on a giant one). A
    /// passing hit has its alignment already: it reached its thresholds, so its alignment exists. Profiles whose
    /// `forward_fast` score is more than `fast_margin` below their thresholds are left out: they cannot pass, and a hit
    /// that does not pass is never the best when one passes, so the result is best_hit's.
    pub fn passing_hit(&self, x: &[u8]) -> Option<Hit> {
        self.best_scored(x, false, true).filter(|h| h.pass)
    }

    /// best_hit before the alignment of a best hit that did not reach its thresholds; `fast`: without the profiles that
    /// cannot pass - those without thresholds and those `forward_fast` puts more than `fast_margin` below them
    /// (`passing_hit`).
    fn best_scored(&self, x: &[u8], all: bool, fast: bool) -> Option<Hit> {
        let cand = if all { (0..self.profiles.len()).collect() } else { self.candidates(x) };
        let mut best: Option<Hit> = None;
        for p in cand {
            let pr = &self.profiles[p];
            let cannot_pass = |(s, d): (f32, f32)| x.len() <= FAST_MAX_LEN && pr.forward_fast(x) < s.max(d) as f64 - fast_margin(x.len(), s.max(d));
            if fast && pr.ga.is_none_or(cannot_pass) {
                continue;
            }
            let raw = pr.forward(x);
            // the bias correction (it only lowers a score) where a profile reaches its thresholds before it
            let (from, to, bits, cover, node_from) = if pr.ga.is_some_and(|(s, d)| raw >= s.max(d)) {
                let (f, t, b, c, k) = pr.best_domain(x);
                (f, t, raw - b / LN2, c, k)
            } else {
                (0, 0, raw, 0.0, 0)
            };
            let pass = pr.ga.is_some_and(|(s, d)| bits >= s.max(d)) && cover >= self.cover;
            if best.is_none_or(|b| (pass, bits) > (b.pass, b.bits)) {
                best = Some(Hit { profile: p, bits, pass, from, to, node_from });
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The dense seed table finds the same profiles in the same order as the map: random flanks around a profile's
    /// consensus with 30% of its residues changed (so that seeds and diagonals are hit), unknown residues included.
    #[test]
    fn dense_seeds_as_the_map() {
        let lib = Library::builtin_full();
        let mut state = 20261021u64;
        let mut rnd = |n: u64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) % n
        };
        let mut found = 0;
        for t in 0..400 {
            let mut x: Vec<u8> = (0..rnd(400)).map(|_| rnd(21) as u8).collect();
            let p = &lib.profiles[rnd(lib.profiles.len() as u64) as usize];
            for k in 1..=p.m {
                let best = (0..20).max_by(|&a, &b| p.msc[k - 1][a].total_cmp(&p.msc[k - 1][b])).unwrap();
                x.push(if rnd(10) < 3 { rnd(21) as u8 } else { best as u8 });
            }
            x.extend((0..rnd(400)).map(|_| rnd(21) as u8));
            let dense = lib.candidates(&x);
            assert_eq!(dense, lib.candidates_map(&x), "trial {t}");
            found += !dense.is_empty() as usize;
        }
        assert!(found > 200, "{found}");
    }

    /// Random sequences, some with a profile's consensus inside (30% of its residues changed), lengths up to `max`.
    fn random_seqs(lib: &Library, trials: usize, max: u64, seed: u64) -> Vec<Vec<u8>> {
        let mut state = seed;
        let mut rnd = |n: u64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) % n
        };
        (0..trials)
            .map(|t| {
                let mut x: Vec<u8> = (0..rnd(max)).map(|_| rnd(21) as u8).collect();
                if t % 2 == 0 {
                    let p = &lib.profiles[rnd(lib.profiles.len() as u64) as usize];
                    for k in 1..=p.m {
                        let best = (0..20).max_by(|&a, &b| p.msc[k - 1][a].total_cmp(&p.msc[k - 1][b])).unwrap();
                        x.push(if rnd(10) < 3 { rnd(21) as u8 } else { best as u8 });
                    }
                    x.extend((0..rnd(max)).map(|_| rnd(21) as u8));
                }
                x
            })
            .collect()
    }

    /// forward_fast is forward up to forward's rounding, far within fast_margin, for sequences that score far below and
    /// far above the thresholds, short and long (up to FAST_MAX_LEN, a hit in its middle).
    #[test]
    fn forward_fast_is_forward() {
        let lib = Library::builtin_full();
        let mut worst = 0f64;
        // each sequence against every eighth profile; the long ones against two
        let short = random_seqs(lib, 48, 600, 11);
        let long = random_seqs(lib, 2, 20_000, 12);
        let pairs = short.iter().enumerate().flat_map(|(t, x)| lib.profiles.iter().skip(t % 8).step_by(8).map(move |p| (t, x, p)));
        let pairs = pairs.chain(long.iter().flat_map(|x| lib.profiles.iter().step_by(64).map(move |p| (99, x, p))));
        // the longest sequence the filter reads, with a hit of the profile in its middle
        let p = &lib.profiles[0];
        let mut state = 13u64;
        let mut rnd = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) % 20) as u8
        };
        let mut giant: Vec<u8> = (0..FAST_MAX_LEN / 2).map(|_| rnd()).collect();
        for k in 1..=p.m {
            giant.push((0..20).max_by(|&a, &b| p.msc[k - 1][a].total_cmp(&p.msc[k - 1][b])).unwrap() as u8);
        }
        while giant.len() < FAST_MAX_LEN {
            giant.push(rnd());
        }
        for (t, x, p) in pairs.chain([(100, &giant, p)]) {
            let (a, b) = (p.forward(x) as f64, p.forward_fast(x));
            let thr = p.ga.unwrap().0.max(p.ga.unwrap().1);
            assert!((a - b).abs() < fast_margin(x.len(), thr) / 10.0, "trial {t}, {} ({} residues): {a} against {b}", p.name, x.len());
            worst = worst.max((a - b).abs());
        }
        assert!(worst > 0.0);
        eprintln!("forward_fast_is_forward: largest difference {worst:.2e} bits");
    }

    /// passing_hit leaves out only profiles that cannot pass: the same hits as without the filter.
    #[test]
    fn passing_hit_as_unfiltered() {
        let lib = Library::builtin_full();
        let mut passed = 0;
        for x in random_seqs(lib, 600, 400, 21) {
            let a = lib.passing_hit(&x);
            let b = lib.best_scored(&x, false, false).filter(|h| h.pass);
            assert_eq!(format!("{a:?}"), format!("{b:?}"));
            passed += a.is_some() as usize;
        }
        assert!(passed > 100, "{passed}");
    }

    /// A three-node toy profile: node 1 prefers K, node 2 R, node 3 G (probability 0.81 each), simple transitions.
    fn toy() -> String {
        let row = |fav: usize| -> String {
            (0..20).map(|a| format!(" {:.5}", -(if a == fav { 0.81f64 } else { 0.01 }).ln())).collect()
        };
        let bg: String = BG.iter().map(|p| format!(" {:.5}", -p.ln())).collect();
        let t = |mm: f64, mi: f64, md: f64| format!(" {:.5} {:.5} {:.5} {:.5} {:.5} {:.5} {:.5}", -mm.ln(), -mi.ln(), -md.ln(), -(0.6f64).ln(), -(0.4f64).ln(), -(0.7f64).ln(), -(0.3f64).ln());
        let k = AMINO.iter().position(|&c| c == b'K').unwrap();
        let r = AMINO.iter().position(|&c| c == b'R').unwrap();
        let g = AMINO.iter().position(|&c| c == b'G').unwrap();
        format!(
            "HMMER3/f [toy]\nNAME  toy\nDESC  toy profile\nLENG  3\nALPH  amino\nGA    5.00 5.00;\nHMM  A C D\n m->m\n  COMPO{bg}\n{bg}\n{}\n      1{}\n{bg}\n{}\n      2{}\n{bg}\n{}\n      3{}\n{bg}\n 0.00000 * * 0.00000 * 0.00000 *\n//\n",
            t(0.9, 0.05, 0.05), row(k), t(0.9, 0.05, 0.05), row(r), t(0.9, 0.05, 0.05), row(g)
        )
    }

    fn enc(s: &[u8]) -> Vec<u8> {
        s.iter().map(|&a| code(a)).collect()
    }

    #[test]
    fn parses_and_scores_a_toy_profile() {
        let p = parse(&toy()).unwrap();
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].name, "toy");
        assert_eq!(p[0].m, 3);
        assert_eq!(p[0].ga, Some((5.0, 5.0)));
        let hit = p[0].forward(&enc(b"AAAAKRGAAAA"));
        let miss = p[0].forward(&enc(b"AAAAWWWAAAA"));
        assert!(hit > miss + 5.0, "{hit} {miss}");
        let (from, to, _, cover, node_from) = p[0].best_domain(&enc(b"AAAAKRGAAAA"));
        assert_eq!((from, to, cover, node_from), (5, 7, 1.0, 1));
    }

    #[test]
    fn rejects_bad_input() {
        assert!(parse("not a profile\n").is_err());
        assert!(parse(&toy().replace("LENG  3", "LENG  4")).is_err());
        assert!(parse(&toy().replace("ALPH  amino", "ALPH  DNA")).is_err());
    }

    #[test]
    fn builtin_library_loads() {
        let lib = Library::builtin();
        assert_eq!(lib.profiles.len(), 125);
        assert!(lib.profiles.iter().all(|p| p.ga.is_some()));
        // E. coli L36 (rpmJ): the L36 family passes, through the prefilter
        let l36 = enc(b"MKVRASVKKLCRNCKIVKRDGVIRVICSAEPKHKQRQG");
        let h = lib.best_hit(&l36, false).expect("seeded");
        assert_eq!(lib.profiles[h.profile].name, "Ribosomal_L36");
        assert!(h.pass, "{h:?}");
        assert!(h.from <= 3 && h.to >= 35, "{h:?}");
    }

    #[test]
    fn builtin_full_adds_three_short_families() {
        let (base, lib) = (Library::builtin(), Library::builtin_full());
        assert_eq!(lib.profiles.len(), 128);
        assert!(base.profiles.iter().zip(&lib.profiles).all(|(a, b)| a.name == b.name && a.ga == b.ga));
        let added: Vec<&str> = lib.profiles[125..].iter().map(|p| p.name.as_str()).collect();
        assert_eq!(added, ["bS22_refseq", "bL37_long_refseq", "THX_refseq"]);
        assert!(lib.profiles.iter().all(|p| p.ga.is_some()));
        // a Mycobacterium bS22 (RefSeq WP_483605201.1): none of the 125 Pfam families passes it, the added one does
        let bs22 = enc(b"MGSVIKKRRKRMSKRKHRKLLRRTRVQRRKLGK");
        assert!(base.best_hit(&bs22, false).is_none_or(|h| !h.pass));
        let h = lib.best_hit(&bs22, false).expect("seeded");
        assert_eq!(lib.profiles[h.profile].name, "bS22_refseq");
        assert!(h.pass, "{h:?}");
    }
}
