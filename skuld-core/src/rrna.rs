//! rRNA genes found by skuld-core itself, for the rRNA mask (the setting rrna_mask; on in Skuld's model). GeneMarkS and
//! MetaGeneMark kept RNA genes out of training and calling (Besemer & Borodovsky 2005 p. W454; Zhu 2010 pp. 72-73). On
//! the development genomes, without the mask, three quarters of the calls inside RNA genes lie in rRNA genes, nearly
//! all short ORFs of 16S and 23S genes.
//!
//! The profiles (models/rrna_rfam.hmm) are HMMER3 DNA profiles of Rfam 15.1's seed alignments (CC0) of bacterial and
//! archaeal 16S and 23S rRNA and of 5S rRNA, built by hmmbuild 3.4 with --dna --enone; only their match emissions are
//! read, as log-odds in bits against equal base frequencies.
//!
//! A gene is found from seed words, as BLAST seeds its alignments: every WORD-mer that scores at least SEED_BITS at
//! some profile position (enumerated from the profile, so the conserved stretches give words for every lineage the
//! seeds represent) is looked up along both strands of the record. The words of one profile on one strand are chained
//! where they are collinear with the profile: the next word further along both, the sequence distance at most
//! MAX_INSERT nt more or MAX_DELETE nt less than the profile distance. Where two consecutive words of a chain lie more
//! than INSERTION nt further apart in the sequence than in the profile, the gene holds an insertion there (introns with
//! ORFs are common in the rRNA genes of Patescibacteriota), and the stretch between the two words is left out of the
//! mask; a block of words at either end of a chain beyond such a gap that covers fewer than END_BLOCK profile positions
//! is dropped (a stray word would otherwise stretch the gene). A chain of at least MIN_WORDS words whose words cover at
//! least a fifth of the profile (MIN_COVER positions at least) is a gene, reaching from the profile's first position to
//! its last as the chain's end words place them, but at most EXTEND nt beyond its outermost words (otherwise a short
//! fragment of an rRNA gene would be stretched to the full length over the genes beside it); of genes that overlap by
//! more than half the shorter, whatever their kind, the one covering more of its profile is kept (a 16S and a 23S gene
//! never overlap). The 5S profile's words fall in one or two short conserved motifs of the 120-nt gene, too few to tell
//! a gene from chance anywhere in a genome: a 5S gene needs only two words, but must begin within NEAR_LSU nt
//! downstream of a 23S gene found on the same strand (the operon order 16S-23S-5S; standalone 5S genes are not found).
//!
//! The mask: a candidate gene (a start node with its stop) at least half inside the masked stretches of the record's
//! rRNA genes, on either strand, gets the score MASKED, so that the DP never calls it. Training is not masked.

use crate::fasthash::FastMap;
use crate::node::Node;
use crate::seq::Seq;
use std::sync::OnceLock;

const BUILTIN: &str = include_str!("../models/rrna_rfam.hmm");

/// Seed word length (nt) and score threshold (bits).
pub const WORD: usize = 14;
pub const SEED_BITS: f32 = 18.0;
/// At most this many words per profile position (low-information stretches would give many).
const MAX_WORDS: usize = 64;
/// Chaining: the sequence distance between two consecutive words may exceed the profile distance by up to MAX_INSERT nt
/// or fall short of it by up to MAX_DELETE nt; departures over SMALL_GAP nt cost GAP_COST (in profile positions gained);
/// each word looks back over at most LOOKBACK earlier words.
const MAX_INSERT: i64 = 3000;
const MAX_DELETE: i64 = 200;
const SMALL_GAP: i64 = 20;
const GAP_COST: f64 = 10.0;
const LOOKBACK: usize = 400;
/// An insertion: two consecutive words more than this many nt further apart in the sequence than in the profile. The
/// allowance is the normal variation of rRNA gene length: a gene up to 150 nt longer than its phylum's median is of
/// normal length.
pub const INSERTION: i64 = 150;
/// A gene: at least MIN_WORDS chained words covering at least a fifth of the profile and MIN_COVER positions; end blocks
/// beyond an insertion covering fewer than END_BLOCK positions dropped.
const MIN_WORDS: usize = 4;
const MIN_COVER: usize = 40;
const END_BLOCK: usize = 3 * WORD;
/// Profiles shorter than SHORT_PROFILE (5S): genes of SHORT_WORDS words over SHORT_COVER positions (any two words),
/// beginning within NEAR_LSU nt downstream of a 23S gene on the same strand (where a chance word is about 0.01 per kb).
const SHORT_PROFILE: usize = 200;
const SHORT_WORDS: usize = 2;
const SHORT_COVER: usize = WORD + 1;
const NEAR_LSU: i64 = 1000;
/// A gene reaches at most this many nt beyond its outermost words (real genes have words within about 10 nt of their
/// ends).
const EXTEND: i64 = 100;
/// The score of a masked candidate gene.
pub const MASKED: f64 = -1.0e9;

/// One profile: its name and length, and its match log-odds in bits per position, in skuld-core's base codes (A 0, G 1,
/// C 2, T 3).
pub struct Profile {
    pub name: String,
    pub len: usize,
    lo: Vec<[f32; 4]>,
}

/// The profiles and their seed-word index: word (2 bits per base, first base highest) -> (profile, position of the
/// word's first base).
pub struct Library {
    pub profiles: Vec<Profile>,
    index: FastMap<u32, Vec<(u16, u16)>>,
    /// a bit per hash bucket of the index's words: a word whose bit is clear is not in the index, so most positions skip
    /// the map lookup (otherwise one per position and strand)
    present: Vec<u64>,
}

/// The `present` bit of a word: a multiplicative hash to FILTER_BITS bits.
#[inline]
fn bucket(w: u32) -> usize {
    (w.wrapping_mul(0x9E37_79B1) >> (32 - FILTER_BITS)) as usize
}

const FILTER_BITS: u32 = 20;

/// An rRNA gene in a record: the profile, its strand, its extent and its insertions in forward coordinates (0-based,
/// closed), and the chain's words and the profile positions they cover.
#[derive(Debug, Clone, PartialEq)]
pub struct Gene {
    pub profile: usize,
    pub fwd: bool,
    pub first: i64,
    pub last: i64,
    pub words: usize,
    pub cover: usize,
    pub inserts: Vec<(i64, i64)>,
}

/// The kind of rRNA a profile finds (its name's first part: SSU, LSU, 5S).
fn kind(name: &str) -> &str {
    name.split('_').next().unwrap_or(name)
}

/// Profile positions a chain's words cover (in chain order).
fn cover_of(h: &[(i64, u16)], c: &[usize]) -> usize {
    let mut n = if c.is_empty() { 0 } else { WORD };
    for p in c.windows(2) {
        n += ((h[p[1]].1 as i64 - h[p[0]].1 as i64).min(WORD as i64)).max(0) as usize;
    }
    n
}

/// Is the step from word b to word a an insertion?
fn is_insert(h: &[(i64, u16)], b: usize, a: usize) -> bool {
    (h[a].0 - h[b].0) - (h[a].1 as i64 - h[b].1 as i64) > INSERTION
}

/// A chain less its end blocks beyond an insertion that cover fewer than END_BLOCK profile positions.
fn trim(h: &[(i64, u16)], mut c: Vec<usize>) -> Vec<usize> {
    loop {
        let cut = (1..c.len()).find(|&j| is_insert(h, c[j - 1], c[j]));
        match cut {
            Some(j) if cover_of(h, &c[..j]) < END_BLOCK => {
                c.drain(..j);
            }
            _ => break,
        }
    }
    loop {
        let cut = (1..c.len()).rev().find(|&j| is_insert(h, c[j - 1], c[j]));
        match cut {
            Some(j) if cover_of(h, &c[j..]) < END_BLOCK => c.truncate(j),
            _ => break,
        }
    }
    c
}

/// HMMER3 DNA profiles (text format): name, length and match emissions; anything else is skipped.
pub fn parse(text: &str) -> Result<Vec<Profile>, String> {
    let mut out = Vec::new();
    let mut lines = text.lines();
    let (mut name, mut len, mut dna) = (String::new(), 0usize, false);
    while let Some(line) = lines.next() {
        if let Some(v) = line.strip_prefix("NAME ") {
            name = v.trim().to_string();
        } else if let Some(v) = line.strip_prefix("LENG ") {
            len = v.trim().parse().map_err(|_| format!("{name}: LENG {v}"))?;
        } else if line.starts_with("ALPH ") {
            dna = line.split_whitespace().nth(1) == Some("DNA");
        } else if line.starts_with("HMM ") {
            if !dna {
                return Err(format!("{name}: not a DNA profile"));
            }
            lines.next(); // the transition header
            // the begin state: COMPO (optional), its insert emissions and its transitions
            let first = lines.next().ok_or_else(|| format!("{name}: truncated"))?;
            if first.split_whitespace().next() == Some("COMPO") {
                lines.next();
            }
            lines.next();
            let mut lo = Vec::with_capacity(len);
            for k in 1..=len {
                let m = lines.next().ok_or_else(|| format!("{name}: truncated at node {k}"))?;
                let f: Vec<&str> = m.split_whitespace().collect();
                if f.len() < 5 || f[0] != k.to_string() {
                    return Err(format!("{name}: node {k}: {m}"));
                }
                // HMMER's order A C G T, as -ln p; skuld-core's codes A G C T
                let bits = |s: &str| -> Result<f32, String> {
                    if s == "*" {
                        return Ok(-20.0);
                    }
                    let v: f64 = s.parse().map_err(|_| format!("{name}: node {k}: {s}"))?;
                    Ok(((-v).exp() / 0.25).log2().max(-20.0) as f32)
                };
                lo.push([bits(f[1])?, bits(f[3])?, bits(f[2])?, bits(f[4])?]);
                lines.next();
                lines.next();
            }
            if lines.next().map(str::trim) != Some("//") {
                return Err(format!("{name}: no // after node {len}"));
            }
            out.push(Profile { name: std::mem::take(&mut name), len, lo });
            len = 0;
            dna = false;
        }
    }
    if out.is_empty() {
        return Err("no profile".to_string());
    }
    Ok(out)
}

impl Profile {
    /// The words of at least SEED_BITS at position k (at most MAX_WORDS, highest-scoring branches first).
    fn words_at(&self, k: usize, out: &mut Vec<u32>) {
        let best: Vec<f32> = self.lo[k..k + WORD].iter().map(|r| r.iter().cloned().fold(f32::MIN, f32::max)).collect();
        // what the positions from d on can add at most
        let mut rest = [0f32; WORD + 1];
        for d in (0..WORD).rev() {
            rest[d] = rest[d + 1] + best[d];
        }
        let start = out.len();
        let mut stack: Vec<(usize, u32, f32)> = vec![(0, 0, 0.0)];
        while let Some((d, w, s)) = stack.pop() {
            if d == WORD {
                out.push(w);
                if out.len() - start >= MAX_WORDS {
                    return;
                }
                continue;
            }
            let row = &self.lo[k + d];
            let mut order = [0usize, 1, 2, 3];
            // the best base last on the stack, so that it is taken first
            order.sort_by(|&a, &b| row[a].partial_cmp(&row[b]).unwrap().then(a.cmp(&b)));
            for &c in &order {
                let s2 = s + row[c];
                if s2 + rest[d + 1] >= SEED_BITS {
                    stack.push((d + 1, (w << 2) | c as u32, s2));
                }
            }
        }
    }
}

impl Library {
    pub fn new(profiles: Vec<Profile>) -> Library {
        let mut index: FastMap<u32, Vec<(u16, u16)>> = FastMap::default();
        let mut words = Vec::new();
        for (m, p) in profiles.iter().enumerate() {
            for k in 0..p.len.saturating_sub(WORD - 1) {
                words.clear();
                p.words_at(k, &mut words);
                for &w in &words {
                    index.entry(w).or_default().push((m as u16, k as u16));
                }
            }
        }
        let mut present = vec![0u64; 1 << (FILTER_BITS - 6)];
        for &w in index.keys() {
            let b = bucket(w);
            present[b >> 6] |= 1 << (b & 63);
        }
        Library { profiles, index, present }
    }

    /// The built-in profiles (Rfam 15.1: bacterial and archaeal 16S and 23S rRNA, 5S rRNA).
    pub fn builtin() -> &'static Library {
        static LIB: OnceLock<Library> = OnceLock::new();
        LIB.get_or_init(|| Library::new(parse(BUILTIN).expect("built-in rRNA profiles")))
    }

    /// Distinct seed words.
    #[cfg(test)]
    pub fn n_words(&self) -> usize {
        self.index.len()
    }

    /// The word hits of one strand (its codes and unknown flags), per profile: (sequence position of the word's first
    /// base on that strand, profile position), in sequence order.
    fn hits(&self, codes: &[u8], unknown: impl Fn(usize) -> bool) -> Vec<Vec<(i64, u16)>> {
        let mut hits = vec![Vec::new(); self.profiles.len()];
        let mask = (1u32 << (2 * WORD)) - 1;
        let (mut w, mut valid) = (0u32, 0usize);
        for (i, &c) in codes.iter().enumerate() {
            if unknown(i) {
                valid = 0;
                continue;
            }
            w = ((w << 2) | c as u32) & mask;
            valid += 1;
            if valid >= WORD && self.present[bucket(w) >> 6] >> (bucket(w) & 63) & 1 == 1
                && let Some(v) = self.index.get(&w) {
                    let at = (i + 1 - WORD) as i64;
                    for &(m, k) in v {
                        hits[m as usize].push((at, k));
                    }
                }
        }
        for h in hits.iter_mut() {
            h.sort_unstable();
        }
        hits
    }

    /// The record's rRNA genes, in forward-coordinate order.
    pub fn find(&self, seq: &Seq) -> Vec<Gene> {
        let n = seq.len() as i64;
        let mut genes = Vec::new();
        for fwd in [true, false] {
            let hits = if fwd {
                self.hits(&seq.fwd, |i| seq.unknown[i])
            } else {
                self.hits(&seq.rev, |i| seq.unknown[seq.len() - 1 - i])
            };
            for (m, h) in hits.iter().enumerate() {
                let plen = self.profiles[m].len;
                let short = plen < SHORT_PROFILE;
                for c in chains(h, plen) {
                    let c = trim(h, c);
                    let cover = cover_of(h, &c);
                    let (words, need) = if short { (SHORT_WORDS, SHORT_COVER) } else { (MIN_WORDS, MIN_COVER.max(plen / 5)) };
                    if c.len() < words || cover < need {
                        continue;
                    }
                    let (i0, k0) = (h[c[0]].0, h[c[0]].1 as i64);
                    let (i1, k1) = (h[c[c.len() - 1]].0, h[c[c.len() - 1]].1 as i64);
                    // strand coordinates: the profile's ends placed by the end words, the insertions between words
                    let first = (i0 - k0).max(i0 - EXTEND).max(0);
                    let last = (i1 + WORD as i64 - 1 + (plen as i64 - (k1 + WORD as i64))).min(i1 + WORD as i64 - 1 + EXTEND).min(n - 1);
                    let mut ins = Vec::new();
                    for p in c.windows(2) {
                        let (ib, ia) = (h[p[0]].0, h[p[1]].0);
                        if is_insert(h, p[0], p[1]) && ia > ib + WORD as i64 {
                            ins.push((ib + WORD as i64, ia - 1));
                        }
                    }
                    let to_fwd = |a: i64, b: i64| if fwd { (a, b) } else { (n - 1 - b, n - 1 - a) };
                    let (first, last) = to_fwd(first, last);
                    let mut inserts: Vec<(i64, i64)> = ins.into_iter().map(|(a, b)| to_fwd(a, b)).collect();
                    inserts.sort_unstable();
                    genes.push(Gene { profile: m, fwd, first, last, words: c.len(), cover, inserts });
                }
            }
        }
        // short-profile genes (5S) only just downstream of a 23S gene on their strand
        let lsu: Vec<(bool, i64, i64)> =
            genes.iter().filter(|g| kind(&self.profiles[g.profile].name) == "LSU").map(|g| (g.fwd, g.first, g.last)).collect();
        genes.retain(|g| {
            self.profiles[g.profile].len >= SHORT_PROFILE
                || lsu.iter().any(|&(f, a, b)| f == g.fwd && if f { g.first >= b && g.first <= b + NEAR_LSU } else { g.last <= a && g.last >= a - NEAR_LSU })
        });
        // of genes overlapping by more than half the shorter (any kinds), the one covering more of its profile
        genes.sort_by(|a, b| {
            let fa = a.cover as f64 / self.profiles[a.profile].len as f64;
            let fb = b.cover as f64 / self.profiles[b.profile].len as f64;
            fb.partial_cmp(&fa).unwrap().then(a.first.cmp(&b.first)).then(a.profile.cmp(&b.profile))
        });
        let mut kept: Vec<Gene> = Vec::new();
        for g in genes {
            let clash = kept.iter().any(|o| 2 * (g.last.min(o.last) - g.first.max(o.first) + 1) > (g.last - g.first + 1).min(o.last - o.first + 1));
            if !clash {
                kept.push(g);
            }
        }
        kept.sort_by_key(|g| (g.first, g.last, g.profile, !g.fwd));
        kept
    }
}

/// Collinear chains of one profile's hits on one strand (sorted by sequence position): each hit's best predecessor by
/// profile positions gained, then the chains from their best ends, every hit in one chain (BLAST / minimap2-style
/// chaining).
fn chains(h: &[(i64, u16)], plen: usize) -> Vec<Vec<usize>> {
    let n = h.len();
    let mut score = vec![0f64; n];
    let mut pred = vec![usize::MAX; n];
    for a in 0..n {
        let (ia, ka) = (h[a].0, h[a].1 as i64);
        let (mut best, mut bp) = (WORD as f64, usize::MAX);
        for b in (a.saturating_sub(LOOKBACK)..a).rev() {
            let (ib, kb) = (h[b].0, h[b].1 as i64);
            let di = ia - ib;
            if di > MAX_INSERT + plen as i64 {
                break;
            }
            if di <= 0 || kb >= ka {
                continue;
            }
            let dk = ka - kb;
            let gap = di - dk;
            if !(-MAX_DELETE..=MAX_INSERT).contains(&gap) {
                continue;
            }
            let s = score[b] + dk.min(WORD as i64) as f64 - if gap.abs() <= SMALL_GAP { 0.0 } else { GAP_COST };
            if s > best {
                best = s;
                bp = b;
            }
        }
        score[a] = best;
        pred[a] = bp;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| score[y].partial_cmp(&score[x]).unwrap().then(x.cmp(&y)));
    let mut used = vec![false; n];
    let mut out = Vec::new();
    for &a in &order {
        if used[a] {
            continue;
        }
        let mut c = Vec::new();
        let mut x = a;
        while !used[x] {
            used[x] = true;
            c.push(x);
            if pred[x] == usize::MAX {
                break;
            }
            x = pred[x];
        }
        c.reverse();
        out.push(c);
    }
    out
}

/// The masked stretches of a record's genes: each gene less its insertions, merged (forward coordinates, 0-based,
/// closed, in order).
pub fn masked(genes: &[Gene]) -> Vec<(i64, i64)> {
    let mut iv = Vec::new();
    for g in genes {
        let mut at = g.first;
        for &(a, b) in &g.inserts {
            if a > at {
                iv.push((at, a - 1));
            }
            at = at.max(b + 1);
        }
        if at <= g.last {
            iv.push((at, g.last));
        }
    }
    iv.sort_unstable();
    let mut out: Vec<(i64, i64)> = Vec::new();
    for (a, b) in iv {
        match out.last_mut() {
            Some(l) if a <= l.1 + 1 => l.1 = l.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// Positions of [a, b] inside merged intervals.
fn covered(iv: &[(i64, i64)], a: i64, b: i64) -> i64 {
    let mut k = iv.partition_point(|x| x.1 < a);
    let mut n = 0;
    while k < iv.len() && iv[k].0 <= b {
        n += iv[k].1.min(b) - iv[k].0.max(a) + 1;
        k += 1;
    }
    n
}

/// The mask on a record's nodes: every candidate gene at least half inside the masked stretches gets the score MASKED.
/// Returns the number of candidates masked.
pub fn apply(genes: &[Gene], nodes: &mut [Node]) -> usize {
    let iv = masked(genes);
    if iv.is_empty() {
        return 0;
    }
    let mut n = 0;
    for nd in nodes.iter_mut().filter(|x| x.is_start()) {
        let (a, b) = if nd.fwd() { (nd.ndx, nd.partner + 2) } else { (nd.partner - 2, nd.ndx) };
        let len = b - a + 1;
        if len > 0 && 2 * covered(&iv, a, b) >= len {
            nd.cscore = MASKED;
            n += 1;
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    /// xorshift64*: a test's own random bases
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn bases(&mut self, n: usize) -> Vec<u8> {
            (0..n).map(|_| (self.next() >> 33) as u8 & 3).collect()
        }
    }

    fn consensus(p: &Profile) -> Vec<u8> {
        p.lo.iter().map(|r| (0..4).max_by(|&a, &b| r[a].partial_cmp(&r[b]).unwrap().then(b.cmp(&a))).unwrap() as u8).collect()
    }

    fn revcomp(s: &[u8]) -> Vec<u8> {
        s.iter().rev().map(|&c| 3 - c).collect()
    }

    #[test]
    fn builtin_profiles() {
        let lib = Library::builtin();
        let names: Vec<(&str, usize)> = lib.profiles.iter().map(|p| (p.name.as_str(), p.len)).collect();
        assert_eq!(
            names,
            [("SSU_rRNA_bacteria", 1533), ("SSU_rRNA_archaea", 1478), ("LSU_rRNA_bacteria", 2925), ("LSU_rRNA_archaea", 2987), ("5S_rRNA", 120)]
        );
        assert!(lib.n_words() > 10_000, "{} words", lib.n_words());
        for (m, p) in lib.profiles.iter().enumerate() {
            let at = lib.index.values().flatten().filter(|x| x.0 as usize == m).count();
            assert!(at > p.len / 4, "{}: {at} word positions", p.name);
        }
    }

    #[test]
    fn finds_a_16s_gene_on_either_strand_and_nothing_in_random_dna() {
        let lib = Library::builtin();
        let mut rng = Rng(7);
        let mut gene = consensus(&lib.profiles[0]);
        // about 8% of positions changed, as between distant bacteria
        for x in gene.iter_mut() {
            if rng.next().is_multiple_of(12) {
                *x = (*x + 1 + (rng.next() % 3) as u8) & 3;
            }
        }
        let (left, right) = (rng.bases(5000), rng.bases(5000));
        let mut s = left.clone();
        s.extend(&gene);
        s.extend(&right);
        let found = lib.find(&Seq::from_codes(s.clone()));
        let ssu: Vec<&Gene> = found.iter().filter(|g| g.profile == 0).collect();
        assert_eq!(ssu.len(), 1, "{found:?}");
        assert!(ssu[0].fwd && (ssu[0].first - 5000).abs() <= 20 && (ssu[0].last - (5000 + gene.len() as i64 - 1)).abs() <= 20, "{:?}", ssu[0]);
        assert!(ssu[0].inserts.is_empty());
        // the reverse strand
        let found = lib.find(&Seq::from_codes(revcomp(&s)));
        let ssu: Vec<&Gene> = found.iter().filter(|g| g.profile == 0).collect();
        assert_eq!(ssu.len(), 1);
        assert!(!ssu[0].fwd && (ssu[0].first - 5000).abs() <= 20 && (ssu[0].last - (5000 + gene.len() as i64 - 1)).abs() <= 20, "{:?}", ssu[0]);
        // 400 kb of random DNA: no gene
        assert!(lib.find(&Seq::from_codes(rng.bases(400_000))).is_empty());
    }

    #[test]
    fn an_insertion_is_left_out_of_the_mask() {
        let lib = Library::builtin();
        let mut rng = Rng(11);
        let gene = consensus(&lib.profiles[2]);
        let cut = 1200;
        let intron = rng.bases(600);
        let mut s = rng.bases(3000);
        s.extend(&gene[..cut]);
        s.extend(&intron);
        s.extend(&gene[cut..]);
        s.extend(rng.bases(3000));
        let found = lib.find(&Seq::from_codes(s));
        let lsu: Vec<&Gene> = found.iter().filter(|g| g.profile == 2).collect();
        assert_eq!(lsu.len(), 1, "{found:?}");
        let g = lsu[0];
        assert_eq!(g.inserts.len(), 1, "{g:?}");
        let (a, b) = g.inserts[0];
        let (ia, ib) = (3000 + cut as i64, 3000 + cut as i64 + 600 - 1);
        assert!(a <= ia + 5 && b >= ib - 5 && b - a < 600 + 2 * WORD as i64 + 40, "{:?} against {ia}-{ib}", g.inserts);
        // the mask: the gene less its insertion
        let m = masked(&found.iter().filter(|g| g.profile == 2).cloned().collect::<Vec<_>>());
        assert_eq!(m.len(), 2);
        assert!(covered(&m, ia + 50, ib - 50) == 0);
        assert!(covered(&m, 3000 + 100, 3000 + 200) == 101);
    }

    #[test]
    fn a_5s_gene_only_just_after_a_23s_gene() {
        let lib = Library::builtin();
        let mut rng = Rng(5);
        let (lsu, fives) = (consensus(&lib.profiles[2]), consensus(&lib.profiles[4]));
        // 23S, 80 nt, 5S; and the same 5S alone 20 kb away
        let mut s = rng.bases(2000);
        s.extend(&lsu);
        s.extend(rng.bases(80));
        let at = s.len() as i64;
        s.extend(&fives);
        s.extend(rng.bases(20_000));
        let alone = s.len() as i64;
        s.extend(&fives);
        s.extend(rng.bases(2000));
        let found = lib.find(&Seq::from_codes(s));
        let f5: Vec<&Gene> = found.iter().filter(|g| g.profile == 4).collect();
        assert_eq!(f5.len(), 1, "{found:?}");
        assert!((f5[0].first - at).abs() <= 10, "{:?} against {at}", f5[0]);
        assert!(f5[0].first < alone);
    }

    #[test]
    fn the_mask_takes_candidates_at_least_half_inside() {
        let genes = vec![Gene { profile: 0, fwd: true, first: 1000, last: 2499, words: 50, cover: 1400, inserts: vec![(1600, 1999)] }];
        assert_eq!(masked(&genes), vec![(1000, 1599), (2000, 2499)]);
        // candidates by hand: forward [1100, 1399] inside; reverse [1500, 1799]: 100 of 300 inside; forward [2400,
        // 2599]: 100 of 200 inside (half: masked)
        let mk = |strand: i8, ndx: i64, partner: i64| {
            let mut n = Node::new(crate::node::Kind::Start, 0, strand, ndx, partner, false);
            n.cscore = 1.0;
            n
        };
        let mut v = vec![mk(1, 1100, 1397), mk(-1, 1799, 1502), mk(1, 2400, 2597)];
        assert_eq!(apply(&genes, &mut v), 2);
        assert_eq!(v[0].cscore, MASKED);
        assert_eq!(v[1].cscore, 1.0);
        assert_eq!(v[2].cscore, MASKED);
    }
}
