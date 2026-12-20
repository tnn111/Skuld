//! External start evidence, e.g. conservation of start codons across related genomes (computed by another program).
//! The file gives, for candidate starts of some ORFs, a probability over the starts of that ORF. It is added to each
//! start's sscore as weight * ln(p / p_max), so the best-supported start of an ORF gets 0 and the others a negative
//! amount: like the context model, the evidence redistributes among an ORF's starts and does not change how gene-like
//! the ORF is. ORFs without evidence are left alone.
//!
//! Format (TSV, 1-based coordinates as in --features; a first line that is not a data row is a header): seqid, strand
//! (+/-), start (first base of the start codon in the direction of translation), stop (first base of the stop codon in
//! the direction of translation), p. Coordinates are whole numbers: a decimal is an error, not truncated. A row given
//! twice is an error.

use std::collections::HashMap;

use crate::node::Node;

/// A 1-based coordinate: an integer of at least 1.
fn coord(s: &str, name: &str, line: usize) -> Result<i64, String> {
    s.trim().parse::<i64>().ok().filter(|&x| x >= 1).ok_or_else(|| format!("{name}: line {line}: bad coordinate {s} (a whole number of at least 1)"))
}

/// The table's lines with their numbers, without a header: the first line that is neither empty nor a comment is a
/// header when it is not a data row (`row` fails on it), so a file without a header keeps its first row, and a header
/// below comment lines is still read as a header.
fn data_lines<'a>(text: &'a str, off: usize, row: impl Fn(&'a str, usize) -> Result<(), String>) -> Vec<(usize, &'a str)> {
    let mut out = Vec::new();
    let mut first = true;
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        if std::mem::take(&mut first) && row(line, i + off).is_err() {
            continue;
        }
        out.push((i + off, line));
    }
    out
}

/// seqid -> (strand, stop) -> start -> p (by record, so that a record is looked up once)
pub struct StartEvidence {
    orfs: HashMap<String, HashMap<(i8, i64), HashMap<i64, f64>>>,
}

impl StartEvidence {
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let text = crate::inputs::text(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_text(&text, &path.display().to_string())
    }

    /// Parse the table from text (a first line that is not a data row is a header).
    pub fn from_text(text: &str, name: &str) -> Result<Self, String> {
        Self::from_text_at(text, name, 1)
    }

    /// One data row: (seqid, strand, start, stop, p).
    fn row<'a>(line: &'a str, name: &str, ln: usize) -> Result<(&'a str, i8, i64, i64, f64), String> {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 5 {
            return Err(format!("{name}: line {ln}: expected 5 columns"));
        }
        let strand = match f[1] {
            "+" => 1,
            "-" => -1,
            s => return Err(format!("{name}: line {ln}: bad strand {s}")),
        };
        let p = f[4].trim().parse::<f64>().ok().filter(|x| x.is_finite()).ok_or_else(|| format!("{name}: line {ln}: bad number {}", f[4]))?;
        // p enters as ln(p / p_max): an infinite p or a p of 0 would wreck the run
        if !(p > 0.0 && p <= 1e6) {
            return Err(format!("{name}: line {ln}: p must be > 0 (and at most 1e6), not {}", f[4]));
        }
        Ok((f[0], strand, coord(f[2], name, ln)?, coord(f[3], name, ln)?, p))
    }

    /// from_text with line numbers shifted by `off` (1: the text's own numbering).
    pub fn from_text_at(text: &str, name: &str, off: usize) -> Result<Self, String> {
        let mut orfs: HashMap<String, HashMap<(i8, i64), HashMap<i64, f64>>> = HashMap::new();
        for (ln, line) in data_lines(text, off, |l, n| Self::row(l, name, n).map(|_| ())) {
            let (seqid, strand, start, stop, p) = Self::row(line, name, ln)?;
            if orfs.entry(seqid.to_string()).or_default().entry((strand, stop)).or_default().insert(start, p).is_some() {
                return Err(format!("{name}: line {ln}: start {start} of the ORF with stop {stop} ({seqid} {}) given twice", if strand > 0 { '+' } else { '-' }));
            }
        }
        Ok(StartEvidence { orfs })
    }

    pub fn n_orfs(&self) -> usize {
        self.orfs.values().map(|r| r.len()).sum()
    }

    /// ORFs whose listed starts all have the same p, one listed start included: every start of such an ORF gets that p,
    /// so the evidence leaves its starts as they were.
    pub fn n_flat(&self) -> usize {
        self.orfs
            .values()
            .flat_map(|r| r.values())
            .filter(|ps| {
                let mut p = ps.values();
                let p0 = p.next();
                p.all(|x| Some(x) == p0)
            })
            .count()
    }
}

/// Add weight * ln(p / p_max) to the sscore of every non-edge start of each ORF with evidence.
/// Starts of such an ORF that the file does not list get the ORF's smallest listed p. Returns the
/// number of ORFs adjusted, and the number of listed starts that are not candidate starts of their ORF
/// (no start codon there, or a gene below the minimum length), which count for nothing and are counted here so that
/// the run can warn about them. `orf_list`: the nodes' ORFs (score::orfs).
pub fn apply(ev: &StartEvidence, seqid: &str, nodes: &mut [Node], orf_list: &[Vec<usize>], weight: f64) -> (usize, usize) {
    let (mut used, mut unmatched) = (0, 0);
    let Some(rec) = ev.orfs.get(seqid) else {
        return (used, unmatched);
    };
    for orf in orf_list {
        let first = &nodes[orf[0]];
        let Some(ps) = rec.get(&(first.strand, first.partner + 1)) else {
            continue;
        };
        unmatched += ps.keys().filter(|&&s| !orf.iter().any(|&i| !nodes[i].edge && nodes[i].ndx + 1 == s)).count();
        let floor = ps.values().cloned().fold(f64::INFINITY, f64::min).max(1e-12);
        let p: Vec<Option<f64>> = orf
            .iter()
            .map(|&i| if nodes[i].edge { None } else { Some(ps.get(&(nodes[i].ndx + 1)).copied().unwrap_or(floor).max(1e-12)) })
            .collect();
        let best = p.iter().flatten().cloned().fold(0.0f64, f64::max);
        if best <= 0.0 {
            continue;
        }
        for (&i, pi) in orf.iter().zip(p) {
            if let Some(v) = pi {
                nodes[i].sscore += weight * (v / best).ln();
            }
        }
        used += 1;
    }
    (used, unmatched)
}

/// External evidence that an ORF codes (gene existence), e.g. protein conservation of its frame across related genomes.
/// A score per ORF in the units of skuld-core's scores (a log-likelihood ratio, coding against not coding; the
/// posterior scales it by tau), added as
/// weight * score to the cscore of every start of the ORF, so it changes how gene-like the ORF is and not which of its
/// starts is used. ORFs without evidence are left alone.
///
/// Format (TSV, header line): seqid, strand (+/-), stop (first base of the stop codon in the direction of translation,
/// 1-based as in --features), score.
pub struct OrfEvidence {
    /// seqid -> (strand, stop) -> score
    orfs: HashMap<String, HashMap<(i8, i64), f64>>,
}

impl OrfEvidence {
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let text = crate::inputs::text(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_text(&text, &path.display().to_string())
    }

    /// Parse the table from text (a first line that is not a data row is a header).
    pub fn from_text(text: &str, name: &str) -> Result<Self, String> {
        Self::from_text_at(text, name, 1)
    }

    /// One data row: (seqid, strand, stop, score).
    fn row<'a>(line: &'a str, name: &str, ln: usize) -> Result<(&'a str, i8, i64, f64), String> {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 4 {
            return Err(format!("{name}: line {ln}: expected 4 columns"));
        }
        let strand = match f[1] {
            "+" => 1,
            "-" => -1,
            s => return Err(format!("{name}: line {ln}: bad strand {s}")),
        };
        let score = f[3].trim().parse::<f64>().ok().filter(|x| x.is_finite()).ok_or_else(|| format!("{name}: line {ln}: bad number {}", f[3]))?;
        // the score is added to the coding score: an infinite or huge one (1e20) would halve a genome's calls
        if score.abs() > 1e4 {
            return Err(format!("{name}: line {ln}: score {} beyond +-1e4", f[3]));
        }
        Ok((f[0], strand, coord(f[2], name, ln)?, score))
    }

    /// from_text with line numbers shifted by `off` (1: the text's own numbering).
    pub fn from_text_at(text: &str, name: &str, off: usize) -> Result<Self, String> {
        let mut orfs: HashMap<String, HashMap<(i8, i64), f64>> = HashMap::new();
        for (ln, line) in data_lines(text, off, |l, n| Self::row(l, name, n).map(|_| ())) {
            let (seqid, strand, stop, score) = Self::row(line, name, ln)?;
            if orfs.entry(seqid.to_string()).or_default().insert((strand, stop), score).is_some() {
                return Err(format!("{name}: line {ln}: the ORF with stop {stop} ({seqid} {}) given twice", if strand > 0 { '+' } else { '-' }));
            }
        }
        Ok(OrfEvidence { orfs })
    }

    pub fn n_orfs(&self) -> usize {
        self.orfs.values().map(|r| r.len()).sum()
    }

    /// The largest |score| in the table (0 for an empty one).
    pub fn max_abs(&self) -> f64 {
        self.orfs.values().flat_map(|r| r.values()).fold(0.0f64, |m, s| m.max(s.abs()))
    }
}

/// Add weight * score to the cscore of every start of each ORF with evidence. Returns the number of ORFs adjusted.
/// `orf_list`: the nodes' ORFs (score::orfs).
pub fn apply_orf(ev: &OrfEvidence, seqid: &str, nodes: &mut [Node], orf_list: &[Vec<usize>], weight: f64) -> usize {
    let mut used = 0;
    let Some(rec) = ev.orfs.get(seqid) else {
        return used;
    };
    for orf in orf_list {
        let first = &nodes[orf[0]];
        let Some(&s) = rec.get(&(first.strand, first.partner + 1)) else {
            continue;
        };
        for &i in orf {
            nodes[i].cscore += weight * s;
        }
        used += 1;
    }
    used
}

/// Comparative evidence on which frame codes where two ORFs overlap: for the ORF judged the shadow, the overlap and a
/// factor f, the probability that the other frame is the coding one. The hexamer coding score that the shadow earns
/// from codons inside the overlap is evidence of coding only if its own frame codes there; when the other frame codes,
/// that composition is explained by the other frame. So f times the positive part of that in-overlap coding score is
/// taken off the cscore of every start of the shadow ORF (each start counts only the overlap codons between it and the
/// stop). The coding score the ORF earns elsewhere is kept.
///
/// Format (TSV, header line): seqid, strand, stop (first base of the stop codon in the direction of translation,
/// 1-based as in --features), region start, region end (1-based genome coordinates of the overlap, inclusive), f. A
/// region given twice for an ORF is an error (it would count twice); distinct regions of an ORF that overlap each
/// count their shared codons.
pub struct FrameEvidence {
    /// seqid -> (strand, stop) -> regions
    orfs: HashMap<String, HashMap<(i8, i64), Vec<(i64, i64, f64)>>>,
}

impl FrameEvidence {
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let text = crate::inputs::text(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_text(&text, &path.display().to_string())
    }

    /// Parse the table from text (a first line that is not a data row is a header).
    pub fn from_text(text: &str, name: &str) -> Result<Self, String> {
        Self::from_text_at(text, name, 1)
    }

    /// One data row: (seqid, strand, stop, region start, region end, f).
    fn row<'a>(line: &'a str, name: &str, ln: usize) -> Result<(&'a str, i8, i64, i64, i64, f64), String> {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 6 {
            return Err(format!("{name}: line {ln}: expected 6 columns"));
        }
        let strand = match f[1] {
            "+" => 1,
            "-" => -1,
            s => return Err(format!("{name}: line {ln}: bad strand {s}")),
        };
        let fr = f[5].trim().parse::<f64>().ok().filter(|x| x.is_finite()).ok_or_else(|| format!("{name}: line {ln}: bad number {}", f[5]))?;
        // f is a fraction of a coding score
        if !(0.0..=1.0).contains(&fr) {
            return Err(format!("{name}: line {ln}: f must be in [0, 1], not {}", f[5]));
        }
        Ok((f[0], strand, coord(f[2], name, ln)?, coord(f[3], name, ln)?, coord(f[4], name, ln)?, fr))
    }

    /// from_text with line numbers shifted by `off` (1: the text's own numbering). An ORF may have several regions.
    pub fn from_text_at(text: &str, name: &str, off: usize) -> Result<Self, String> {
        let mut orfs: HashMap<String, HashMap<(i8, i64), Vec<(i64, i64, f64)>>> = HashMap::new();
        for (ln, line) in data_lines(text, off, |l, n| Self::row(l, name, n).map(|_| ())) {
            let (seqid, strand, stop, a, b, fr) = Self::row(line, name, ln)?;
            let regions = orfs.entry(seqid.to_string()).or_default().entry((strand, stop)).or_default();
            if regions.iter().any(|r| (r.0, r.1) == (a.min(b), a.max(b))) {
                return Err(format!("{name}: line {ln}: region {}-{} of the ORF with stop {stop} ({seqid} {}) given twice", a.min(b), a.max(b), if strand > 0 { '+' } else { '-' }));
            }
            regions.push((a.min(b), a.max(b), fr));
        }
        Ok(FrameEvidence { orfs })
    }

    pub fn n_orfs(&self) -> usize {
        self.orfs.values().map(|r| r.len()).sum()
    }
}

/// Take f x the positive part of the in-overlap hexamer coding score off the cscore of every start of each shadow ORF.
/// Returns the number of ORFs adjusted. `orf_list`: the nodes' ORFs (score::orfs).
pub fn apply_frame(ev: &FrameEvidence, seqid: &str, nodes: &mut [Node], orf_list: &[Vec<usize>], seq: &crate::seq::Seq, gene_dc: &[f64]) -> usize {
    use crate::seq::word;
    let n = seq.len() as i64;
    let mut used = 0;
    let Some(rec) = ev.orfs.get(seqid) else {
        return used;
    };
    for orf in orf_list {
        let first = &nodes[orf[0]];
        let Some(regions) = rec.get(&(first.strand, first.partner + 1)) else {
            continue;
        };
        let p = first.partner;
        let fwd = first.fwd();
        // walk from the stop toward the most upstream start, as hexamer_sums does, summing per region the hexamer
        // scores of codons whose first base (1-based, direction of translation) lies inside it
        let mut sums = vec![0.0f64; regions.len()];
        let inside = |pos1: i64, sums: &mut Vec<f64>, v: f64| {
            for (k, &(a, b, _)) in regions.iter().enumerate() {
                if pos1 >= a && pos1 <= b {
                    sums[k] += v;
                }
            }
        };
        if fwd {
            let mut pos = p - 3;
            for &si in orf.iter().rev() {
                let s = nodes[si].ndx;
                while pos >= s {
                    inside(pos + 1, &mut sums, gene_dc[word(&seq.fwd, pos as usize, 6)]);
                    pos -= 3;
                }
                let d: f64 = regions.iter().zip(&sums).map(|(r, &c)| r.2 * c.max(0.0)).sum();
                nodes[si].cscore -= d;
            }
        } else {
            let mut j = p + 3;
            for &si in orf.iter().rev() {
                let s = nodes[si].ndx;
                while j <= s {
                    inside(j + 1, &mut sums, gene_dc[word(&seq.rev, (n - 1 - j) as usize, 6)]);
                    j += 3;
                }
                let d: f64 = regions.iter().zip(&sums).map(|(r, &c)| r.2 * c.max(0.0)).sum();
                nodes[si].cscore -= d;
            }
        }
        used += 1;
    }
    used
}

/// A line of genetic-code evidence (--code-evidence, and "code" lines of --evidence): a code skuld-core accepts and a
/// score of at most 1e4 in absolute value.
pub fn code_row(line: &str) -> Option<(u8, f64)> {
    let c: Vec<&str> = line.split('\t').collect();
    let table = c.first().and_then(|x| x.trim().parse::<u8>().ok()).filter(|x| crate::tables::ACCEPTED.contains(x))?;
    let score = c.get(1).and_then(|x| x.trim().parse::<f64>().ok()).filter(|x| x.is_finite() && x.abs() <= 1e4)?;
    Some((table, score))
}

/// One evidence file for all kinds (--evidence): every line starts with its kind, then that kind's columns as in
/// the separate tables: "start" seqid strand start stop p; "orf" seqid strand stop score; "frame" seqid strand stop
/// region_start region_end f; "code" table score. Lines starting with '#' and empty lines are skipped.
pub struct Combined {
    pub start: Option<StartEvidence>,
    pub orf: Option<OrfEvidence>,
    pub frame: Option<FrameEvidence>,
    pub code: Vec<(u8, f64)>,
}

pub fn load_combined(path: &std::path::Path) -> Result<Combined, String> {
    let text = crate::inputs::text(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut parts: HashMap<String, String> = HashMap::new();
    let mut code = Vec::new();
    // rows given twice, found here so that the error names this file's lines
    let mut seen_start: HashMap<(String, i8, i64, i64), usize> = HashMap::new();
    let mut seen_orf: HashMap<(String, i8, i64), usize> = HashMap::new();
    let mut seen_frame: HashMap<(String, i8, i64, i64, i64), usize> = HashMap::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let (kind, rest) = line.split_once('\t').ok_or_else(|| format!("{}: line {}: no columns", path.display(), i + 1))?;
        match kind {
            "start" | "orf" | "frame" => {
                // checked here, so an error names this file's line
                let one = format!("header\n{rest}\n");
                let name = path.display().to_string();
                match kind {
                    "start" => StartEvidence::from_text_at(&one, &name, i).map(|_| ())?,
                    "orf" => OrfEvidence::from_text_at(&one, &name, i).map(|_| ())?,
                    _ => FrameEvidence::from_text_at(&one, &name, i).map(|_| ())?,
                }
                let twice = |first: Option<usize>| first.map_or(Ok(()), |f| Err(format!("{name}: line {}: the same {kind} row as line {f}", i + 1)));
                match kind {
                    "start" => {
                        let (s, st, a, b, _) = StartEvidence::row(rest, &name, i + 1)?;
                        twice(seen_start.insert((s.to_string(), st, b, a), i + 1))?;
                    }
                    "orf" => {
                        let (s, st, b, _) = OrfEvidence::row(rest, &name, i + 1)?;
                        twice(seen_orf.insert((s.to_string(), st, b), i + 1))?;
                    }
                    _ => {
                        let (s, st, b, x, y, _) = FrameEvidence::row(rest, &name, i + 1)?;
                        twice(seen_frame.insert((s.to_string(), st, b, x.min(y), x.max(y)), i + 1))?;
                    }
                }
                let t = parts.entry(kind.to_string()).or_insert_with(|| "header\n".to_string());
                t.push_str(rest);
                t.push('\n');
            }
            "code" => {
                let (t, v) = code_row(rest).ok_or_else(|| format!("{}: line {}: bad code line (a genetic code and a score of at most 1e4 in absolute value)", path.display(), i + 1))?;
                if code.iter().any(|x: &(u8, f64)| x.0 == t) {
                    return Err(format!("{}: line {}: genetic code {t} given twice", path.display(), i + 1));
                }
                code.push((t, v));
            }
            k => return Err(format!("{}: line {}: unknown evidence kind {k}", path.display(), i + 1)),
        }
    }
    let name = path.display().to_string();
    Ok(Combined {
        start: parts.get("start").map(|t| StartEvidence::from_text(t, &name)).transpose()?,
        orf: parts.get("orf").map(|t| OrfEvidence::from_text(t, &name)).transpose()?,
        frame: parts.get("frame").map(|t| FrameEvidence::from_text(t, &name)).transpose()?,
        code,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_below_comments() {
        // the first line that is neither empty nor a comment may be a header
        let ev = OrfEvidence::from_text("# made by hand\n\nseqid\tstrand\tstop\tscore\nc1\t+\t300\t1.5\n", "t").unwrap();
        assert_eq!(ev.n_orfs(), 1);
        let ev = OrfEvidence::from_text("# no header\nc1\t+\t300\t1.5\nc1\t-\t900\t1\n", "t").unwrap();
        assert_eq!(ev.n_orfs(), 2);
        assert!(OrfEvidence::from_text("seqid\tstrand\tstop\tscore\nc1\tx\t300\t1.5\n", "t").is_err());
    }

    #[test]
    fn rows_given_twice() {
        // a frame region given twice is an error (it would count twice); two regions of one ORF are fine
        assert!(FrameEvidence::from_text("c1\t+\t300\t100\t200\t0.5\nc1\t+\t300\t150\t250\t0.5\n", "t").is_ok());
        assert!(FrameEvidence::from_text("c1\t+\t300\t100\t200\t0.5\nc1\t+\t300\t200\t100\t0.2\n", "t").err().is_some_and(|e| e.contains("given twice")));
        assert_eq!(code_row("11\t2.5"), Some((11, 2.5)));
        assert_eq!(code_row("7\t2.5"), None);
        assert_eq!(code_row("4\t1e5"), None);
    }

    #[test]
    fn flat_start_evidence() {
        // one listed start, or the same p for all, ranks nothing
        let ev = StartEvidence::from_text("c1\t+\t100\t400\t1\nc1\t+\t1000\t1300\t0.5\nc1\t+\t1009\t1300\t0.5\nc1\t+\t2000\t2300\t0.9\nc1\t+\t2009\t2300\t0.1\n", "t").unwrap();
        assert_eq!((ev.n_orfs(), ev.n_flat()), (3, 2));
    }
}
