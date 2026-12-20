//! Atypical coding models (GeneMarkS-2's idea, our own library).
//!
//! A library of generic coding models indexed by gene GC percent, built from the genes of 529 RefSeq reference genomes
//! (at most one per genus). A candidate gene's coding evidence becomes a mixture of the genome's native model and the
//! generic model for the ORF's GC:
//!
//!   raw = log((1 - pi) * exp(raw_native) + pi * exp(raw_atypical))
//!
//! where the native score is a sum of hexamer log ratios against this genome's background and the
//! atypical score a sum of log ratios of coding versus background hexamer frequencies among library
//! genomes of the ORF's GC, so horizontally transferred genes whose composition departs from the
//! native model can still score as coding, without rewarding mere GC departure.

/// The library built into skuld-core (used by Skuld's model): from 529 NCBI RefSeq reference genomes, at most one per
/// genus.
const BUILTIN: &str = include_str!("../models/atypical_library.txt");

#[derive(Clone)]
pub struct Atypical {
    pub first: u32,
    /// per GC bin: log(P_bin(w) / bg_genome(w)), clipped to [-5, 5]
    pub tables: Vec<Vec<f64>>,
    pub log_prior: f64,
    pub log_native: f64,
}

impl Atypical {

    /// The built-in library (parsed once per process).
    pub fn builtin(prior: f64) -> Self {
        Atypical { log_prior: prior.ln(), log_native: (1.0 - prior).ln(), ..Self::parsed().clone() }
    }

    /// The built-in library as parsed, once per process.
    fn parsed() -> &'static Atypical {
        static LIB: std::sync::OnceLock<Atypical> = std::sync::OnceLock::new();
        LIB.get_or_init(|| Self::from_text(BUILTIN, 0.5).expect("built-in atypical library"))
    }

    /// Parse the built-in library ahead, without a copy (main's warm-up).
    pub fn warm() {
        Self::parsed();
    }

    /// The library; a malformed file is an error, not a panic.
    fn from_text(text: &str, prior: f64) -> Result<Self, String> {
        let mut lines = text.lines().filter(|l| !l.starts_with('#'));
        let hdr: Vec<u32> = lines.next().unwrap_or("").split_whitespace().map(|x| x.parse().map_err(|_| "bad header".to_string())).collect::<Result<_, _>>()?;
        if hdr.len() != 2 || hdr[1] == 0 {
            return Err("header must be FIRST_GC NBINS with NBINS > 0".to_string());
        }
        let (first, nbins) = (hdr[0], hdr[1] as usize);
        // each bin line: coding count, 4096 coding probabilities, 4096 background probabilities of
        // genomes of the same GC; the table is their log ratio, so it measures coding signal (codon
        // usage and frame) independent of the GC shift between the ORF and its host genome
        let mut tables = Vec::with_capacity(nbins);
        for b in 0..nbins {
            let line = lines.next().ok_or(format!("bin {b} missing"))?;
            let mut it = line.split_whitespace();
            let _count = it.next();
            // probabilities: finite and not negative (a negative one would give NaN scores)
            let v: Vec<f64> = it.map(|x| x.parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.0).ok_or(format!("bin {b}: bad number {x}"))).collect::<Result<_, _>>()?;
            if v.len() != 8192 {
                return Err(format!("bin {b}: {} values, 8192 expected", v.len()));
            }
            let (p, q) = v.split_at(4096);
            let t = (0..4096).map(|w| if q[w] == 0.0 { 0.0 } else { (p[w] / q[w]).ln().clamp(-5.0, 5.0) }).collect();
            tables.push(t);
        }
        Ok(Atypical { first, tables, log_prior: prior.ln(), log_native: (1.0 - prior).ln() })
    }

    pub fn table_for(&self, gc: f64) -> &[f64] {
        let pct = (gc * 100.0).round() as i64;
        let i = (pct - self.first as i64).clamp(0, self.tables.len() as i64 - 1) as usize;
        &self.tables[i]
    }
}
