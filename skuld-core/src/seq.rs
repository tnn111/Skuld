//! Input reading and sequence encoding (spec 01).
//!
//! Bases are stored as 2-bit codes A = 0, G = 1, C = 2, T = 3. A letter other than ACGT is an
//! "unknown" base: stored as C on both strands and flagged, so that it counts as G+C inside the
//! gene finder but is translated as X.

use std::collections::HashMap;
use std::io;

pub const SPACER: &[u8] = b"TTAATTAATTAA";
pub const MASK_SIZE: usize = 50;
/// Prodigal (-m) refuses more than this many masked N runs in its training input (exit 52) or in a record (exit 55);
/// skuld-core does the same in Prodigal mode (measured with the 2.6.3 binary: 5,000 runs pass, 5,001 fail)
pub const MAX_MASKS: usize = 5000;
pub const TOO_MANY_MASKS: &str = "Error: saw too many regions of 'N''s in the sequence.";
const MAX_PIECE: usize = 9999;
const MAX_LEN: usize = 32_000_000;

/// One strand-pair of a sequence plus unknown-letter flags and masks.
#[derive(Debug, Clone, Default)]
pub struct Seq {
    pub fwd: Vec<u8>,
    pub rev: Vec<u8>,
    pub unknown: Vec<bool>,
    /// Closed intervals [first, last] of N runs (only filled with -m).
    pub masks: Vec<(i64, i64)>,
    /// The record spacers of a joined training sequence (empty when there are none).
    pub spacer: Vec<bool>,
}

impl Seq {
    pub fn len(&self) -> usize {
        self.fwd.len()
    }

    /// Prefix counts of the positions that Skuld's own composition counts skip: unknown letters (stored as C) and the
    /// record spacers of a joined training sequence, in forward coordinates (`p[b + 1] - p[a]` of them in [a, b]).
    /// Prodigal's own training counts them as sequence; the coding EM, the imm chains and the calibration decoy do not
    /// (counted, N runs would teach those models long runs of C).
    pub fn skip_prefix(&self) -> Vec<u32> {
        let n = self.len();
        let mut p = vec![0u32; n + 1];
        for i in 0..n {
            p[i + 1] = p[i] + (self.unknown[i] || self.spacer.get(i).copied().unwrap_or(false)) as u32;
        }
        p
    }

    /// A sequence from base codes (A 0, G 1, C 2, T 3), with no unknown bases.
    pub fn from_codes(codes: Vec<u8>) -> Seq {
        let n = codes.len();
        let mut s = Seq { fwd: codes, rev: Vec::new(), unknown: vec![false; n], masks: Vec::new(), spacer: Vec::new() };
        s.finish();
        s
    }

    fn finish(&mut self) {
        let n = self.fwd.len();
        self.rev = (0..n)
            .map(|k| {
                let j = n - 1 - k;
                if self.unknown[j] { 2 } else { 3 - self.fwd[j] }
            })
            .collect();
    }

    fn push_letter(&mut self, c: u8) {
        let (code, unk) = match c {
            b'A' | b'a' => (0, false),
            b'G' | b'g' => (1, false),
            b'C' | b'c' => (2, false),
            b'T' | b't' => (3, false),
            _ => (2, true),
        };
        self.fwd.push(code);
        self.unknown.push(unk);
    }
}

/// A record of the gene-finding phase.
#[derive(Debug, Clone)]
pub struct Record {
    /// Header text: the header line without '>' and without its last character; for GenBank the text of the record's
    /// last DEFINITION line (definition_text); with neither, Skuld_Seq_k (where Prodigal writes Prodigal_Seq_k).
    pub header: Vec<u8>,
    /// The header up to its first space, tab or line end (Skuld_Seq_k if that is empty), as read: GFF column 1 and the
    /// protein IDs, written byte for byte as Prodigal writes them, bytes that are not UTF-8 included
    pub short_raw: Vec<u8>,
    /// short_raw as text, with U+FFFD for bytes that are not UTF-8: evidence keys, messages and Skuld's own tables
    pub short_header: String,
    pub seq: Seq,
}

/// Split the input into lines of at most MAX_PIECE bytes (the newline counts), as the reference
/// reads them.
fn pieces(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    for line in data.split_inclusive(|&b| b == b'\n') {
        let mut rest = line;
        while rest.len() > MAX_PIECE {
            out.push(&rest[..MAX_PIECE]);
            rest = &rest[MAX_PIECE..];
        }
        if !rest.is_empty() {
            out.push(rest);
        }
    }
    out
}

/// Prodigal's warning, once per read, for a header line or a line outside a record's sequence that is longer than its
/// line buffer (cut into pieces); sequence lines may be any length (measured with the 2.6.3 binary)
const LONG_LINE: &str = "Warning: saw non-sequence line longer than 10000 chars, sequence might not be read correctly.";

/// A piece cut off at MAX_PIECE bytes before the end of its line.
fn cut(p: &[u8]) -> bool {
    p.len() == MAX_PIECE && p.last() != Some(&b'\n')
}

fn is_header(p: &[u8]) -> bool {
    p.first() == Some(&b'>') || p.starts_with(b"SQ") || (p.starts_with(b"ORIGIN") && p.len() > 6)
}

/// The text Prodigal 2.6.3 takes from a DEFINITION line: the C string at offset 12 of its line buffer, without its last
/// character. A line too short to reach offset 12 leaves the buffer's bytes from earlier lines there (measured with the
/// binary: "DEFINITION" alone after "LOCUS       R0  30000 bp" gives "R0  30000 bp"). `buf` is that buffer
/// (LineBuffer), kept as the lines are read: rebuilding it by a scan back over the earlier lines for each byte would be
/// quadratic on many short DEFINITION lines after a long one.
fn definition_text(buf: &[u8]) -> Vec<u8> {
    let mut s = Vec::new();
    for &b in &buf[12..=MAX_PIECE] {
        if b == 0 {
            break;
        }
        s.push(b);
    }
    s.pop();
    s
}

/// Prodigal's line buffer: each line (piece) written over its start and ended with a NUL; a byte no line has reached
/// is 0.
struct LineBuffer(Vec<u8>);

impl LineBuffer {
    fn new() -> Self {
        LineBuffer(vec![0u8; MAX_PIECE + 1])
    }

    fn read(&mut self, p: &[u8]) {
        self.0[..p.len()].copy_from_slice(p);
        self.0[p.len()] = 0;
    }
}

fn is_seq_letter(c: u8) -> bool {
    (65..=122).contains(&c)
}

/// Tracks runs of N for masking.
struct MaskState {
    enabled: bool,
    run_start: Option<usize>,
}

impl MaskState {
    fn letter(&mut self, c: u8, pos: usize, masks: &mut Vec<(i64, i64)>) {
        if !self.enabled {
            return;
        }
        if c == b'N' || c == b'n' {
            if self.run_start.is_none() {
                self.run_start = Some(pos);
            }
        } else if let Some(s) = self.run_start.take()
            && pos - s >= MASK_SIZE {
                masks.push((s as i64, pos as i64 - 1));
            }
    }
}

#[derive(Debug)]
pub struct TrainingInput {
    pub seq: Seq,
    pub gc: f64,
}

/// The input as the readers take it after check_input (a byte-order mark taken out, CR and CRLF line ends made LF), and
/// the number of its sequence letters other than A, C, G and T.
pub struct CheckedInput<'a> {
    pub data: std::borrow::Cow<'a, [u8]>,
    pub unknown: usize,
}

/// Checks the input before anything reads it, so that every reader (skuld-core's and the skuld command's) reads the same
/// records: FASTA only and not compressed (gzip is decompressed before); sequence lines of letters only (spaces and tabs at a line's end allowed), at
/// least nine in ten of them A, C, G, T or N; header lines of printable ASCII and tabs, shorter than the readers' line
/// buffer, each with a name right after '>'; and record names (a header's first word) that occur once. Errors are
/// returned as the message to print.
pub fn check_input(data: &[u8]) -> Result<CheckedInput<'_>, String> {
    // gzip is decompressed when the file is read (inputs.rs); the other compressions are refused
    const COMPRESSED: [(&[u8], &str); 3] = [(b"BZh", "bzip2"), (b"\xfd7zXZ\x00", "xz"), (b"\x28\xb5\x2f\xfd", "zstd")];
    if let Some((_, kind)) = COMPRESSED.iter().find(|(m, _)| data.starts_with(m)) {
        return Err(format!("Error: the input is compressed ({kind}); decompress it first"));
    }
    let mut d = std::borrow::Cow::Borrowed(data.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(data));
    if d.contains(&b'\r') {
        let mut v = Vec::with_capacity(d.len());
        let mut i = 0;
        while i < d.len() {
            if d[i] == b'\r' {
                v.push(b'\n');
                if d.get(i + 1) == Some(&b'\n') {
                    i += 1;
                }
            } else {
                v.push(d[i]);
            }
            i += 1;
        }
        d = std::borrow::Cow::Owned(v);
    }
    let (mut letters, mut dna, mut unknown, mut records) = (0usize, 0usize, 0usize, 0usize);
    let mut names: HashMap<Vec<u8>, usize> = HashMap::new();
    for (k, line) in d.split(|&b| b == b'\n').enumerate() {
        let l = line.trim_ascii_end();
        if l.is_empty() {
            continue;
        }
        if l[0] == b'>' {
            records += 1;
            if line.len() >= MAX_PIECE {
                return Err(format!("Error: line {}: a header line longer than {} characters", k + 1, MAX_PIECE - 1));
            }
            // a header line is plain text: printable ASCII characters and tabs. FASTA has no formal standard; NCBI's
            // sequence identifiers are ASCII letters, digits and - _ . : * #, and vsearch's specification expects
            // printable ASCII (it refuses control characters and warns on other bytes). The skuld command reads the
            // names again, and another byte could be read there differently (a Unicode space splits a name in Python).
            if let Some(&c) = l.iter().find(|&&c| c != b'\t' && !(0x20..0x7f).contains(&c)) {
                let what = if c >= 0x80 { format!("a character that is not ASCII (byte 0x{c:02X})") } else { format!("a control character (byte 0x{c:02X})") };
                return Err(format!("Error: line {}: the header holds {what}; header lines may hold printable ASCII characters only", k + 1));
            }
            // the record's name: from right after '>' up to the first space or tab; a FASTA header starts with it
            let name: Vec<u8> = l[1..].iter().copied().take_while(|&c| c != b' ' && c != b'\t').collect();
            if name.is_empty() {
                return Err(format!("Error: line {}: the header has no name right after '>' (a header starts with '>' and the sequence's name, with no space between)", k + 1));
            }
            if let Some(first) = names.insert(name.clone(), records) {
                return Err(format!(
                    "Error: the record name {} occurs more than once (records {first} and {records}); record names must be unique",
                    String::from_utf8_lossy(&name)
                ));
            }
            continue;
        }
        if records == 0 {
            let kind = if l.starts_with(b"LOCUS") || l.starts_with(b"ID ") { "GenBank or EMBL, not FASTA" } else { "not FASTA" };
            return Err(format!("Error: the input is {kind}: skuld-core reads FASTA, which starts with a '>' header line; convert it to FASTA first"));
        }
        for &c in l {
            if !c.is_ascii_alphabetic() {
                return Err(format!("Error: line {}: {:?} in a sequence line; sequence lines may hold letters only", k + 1, c as char));
            }
            letters += 1;
            match c.to_ascii_uppercase() {
                b'A' | b'C' | b'G' | b'T' => dna += 1,
                b'N' => {
                    dna += 1;
                    unknown += 1;
                }
                _ => unknown += 1,
            }
        }
    }
    if letters > 0 && dna * 10 < letters * 9 {
        return Err(format!(
            "Error: the input does not look like DNA: {:.0}% of its sequence letters are A, C, G, T or N (protein or RNA?)",
            100.0 * dna as f64 / letters as f64
        ));
    }
    Ok(CheckedInput { data: d, unknown })
}

/// The message when the training read finds no sequence: exit 9, as in Prodigal, whose message there names formats Skuld
/// does not read (too short a sequence exits 10)
pub const READ_FAILED: &str = "Error: the input holds no sequence (an empty file, or header lines without sequence lines)";

/// The training reader (spec 01 §1.4): all records joined with 12-base spacers.
pub fn read_training(data: &[u8], mask: bool) -> Result<TrainingInput, String> {
    let mut seq = Seq::default();
    let mut ms = MaskState { enabled: mask, run_start: None };
    let mut headers = 0usize;
    let mut collecting = false;
    let mut gc_letters = 0usize;
    let mut spacers: Vec<usize> = Vec::new();
    let mut long_line = false;
    for p in pieces(data) {
        long_line |= cut(p) && (is_header(p) || !collecting);
        if is_header(p) {
            if headers > 0 {
                spacers.push(seq.len());
                for &c in SPACER {
                    seq.push_letter(c);
                }
            }
            headers += 1;
            collecting = true;
            continue;
        }
        if headers == 0 {
            continue;
        }
        if p.starts_with(b"//") {
            collecting = false;
            continue;
        }
        if !collecting {
            continue;
        }
        for &c in p {
            if is_seq_letter(c) {
                ms.letter(c, seq.len(), &mut seq.masks);
                if matches!(c, b'G' | b'g' | b'C' | b'c') {
                    gc_letters += 1;
                }
                seq.push_letter(c);
            }
        }
        if seq.len() + 10_000 >= MAX_LEN {
            eprintln!("Warning: Sequence is long (max 32000000 for training).");
            break;
        }
    }
    if headers > 1 {
        spacers.push(seq.len());
        for &c in SPACER {
            seq.push_letter(c);
        }
    }
    if !spacers.is_empty() {
        seq.spacer = vec![false; seq.len()];
        for s in spacers {
            seq.spacer[s..s + SPACER.len()].iter_mut().for_each(|x| *x = true);
        }
    }
    if seq.len() == 0 {
        return Err(READ_FAILED.into());
    }
    if seq.len() < 20_000 {
        return Err(format!("Error: training needs at least 20000 bases ({} read); call this input with a training file made from a related genome (-t)", seq.len()));
    }
    if long_line {
        eprintln!("{LONG_LINE}");
    }
    if seq.len() < 100_000 {
        eprintln!("Warning: ideally Skuld should be given at least 100000 bases for training.");
    }
    let gc = gc_letters as f64 / seq.len() as f64;
    seq.finish();
    Ok(TrainingInput { seq, gc })
}

/// De-duplicated training (the setting train_dedup; Skuld's model uses a `min_run` of 200 nt): the training input with repeated
/// sequence cut out, so that sequence present in several copies (rRNA operons, IS elements, duplicated genes) enters
/// training about once. Repeats are found with canonical 32-mers (both strands): every occurrence of a 32-mer after its
/// first marks its 32 bases, and runs of marked bases at least `min_run` long are excised; the first copy of a repeat
/// stays. Copies need not be identical: a base where a later copy differs from every earlier copy is not marked and
/// splits the copy's run, and the pieces shorter than `min_run` stay. Runs pieced together from shorter repeats, and
/// long tandem arrays after their first unit, are excised as well: the rule is not limited to exact repeats. The kept
/// pieces become records of a new training input (joined with spacers by `read_training`, which also recounts GC).
/// None when nothing is excised; an error when what is left cannot be trained on. Returns (input, excised nt, excised
/// runs).
pub fn dedup_training(t: &TrainingInput, min_run: usize, mask: bool) -> Result<Option<(TrainingInput, usize, usize)>, String> {
    const K: usize = 32;
    let s = &t.seq;
    let n = s.len();
    if n < K {
        return Ok(None);
    }
    let skip = |i: usize| s.unknown[i] || s.spacer.get(i).copied().unwrap_or(false);
    let kmask: u64 = u64::MAX; // 32 bases x 2 bits
    let mut kmers: Vec<(u64, u32)> = Vec::with_capacity(n);
    let (mut fw, mut rc, mut valid) = (0u64, 0u64, 0usize);
    for i in 0..n {
        if skip(i) {
            valid = 0;
            continue;
        }
        let c = s.fwd[i] as u64;
        fw = ((fw << 2) | c) & kmask;
        rc = (rc >> 2) | ((3 - c) << (2 * (K - 1)));
        valid += 1;
        if valid >= K {
            kmers.push((fw.min(rc), (i + 1 - K) as u32));
        }
    }
    kmers.sort_unstable();
    // bases covered by a later occurrence of a 32-mer (difference array over starts)
    let mut cover = vec![0i32; n + 1];
    let mut j = 0;
    while j < kmers.len() {
        let mut e = j + 1;
        while e < kmers.len() && kmers[e].0 == kmers[j].0 {
            e += 1;
        }
        for &(_, p) in &kmers[j + 1..e] {
            cover[p as usize] += 1;
            cover[p as usize + K] -= 1;
        }
        j = e;
    }
    drop(kmers);
    let mut cut = vec![false; n];
    let (mut run, mut acc, mut excised, mut runs) = (0usize, 0i32, 0usize, 0usize);
    for i in 0..=n {
        let dup = i < n && {
            acc += cover[i];
            acc > 0
        };
        if dup {
            run += 1;
        } else {
            if run >= min_run {
                cut[i - run..i].iter_mut().for_each(|x| *x = true);
                excised += run;
                runs += 1;
            }
            run = 0;
        }
    }
    if excised == 0 {
        return Ok(None);
    }
    // the kept pieces as records (letters back from the codes), cut at the excised runs and at the spacers of a joined
    // input; an unknown letter inside a masked N run (-m) is written as N, any other as X, so that -m masks the same
    // runs as without de-duplication (with every unknown letter written as N, IUPAC and X runs would become masks in
    // training only)
    let mut buf: Vec<u8> = Vec::with_capacity(n + n / 40);
    let (mut open, mut pieces, mut col) = (false, 0usize, 0usize);
    let mut masks = s.masks.clone();
    masks.sort_unstable();
    let mut mk = 0usize;
    for i in 0..n {
        while mk < masks.len() && masks[mk].1 < i as i64 {
            mk += 1;
        }
        let in_mask = mk < masks.len() && masks[mk].0 <= i as i64;
        if cut[i] || s.spacer.get(i).copied().unwrap_or(false) {
            if open {
                buf.push(b'\n');
                open = false;
            }
            continue;
        }
        if !open {
            pieces += 1;
            buf.extend_from_slice(format!(">piece_{pieces}\n").as_bytes());
            (open, col) = (true, 0);
        } else if col == 80 {
            buf.push(b'\n');
            col = 0;
        }
        buf.push(if s.unknown[i] { if in_mask { b'N' } else { b'X' } } else { b"AGCT"[s.fwd[i] as usize] });
        col += 1;
    }
    if open {
        buf.push(b'\n');
    }
    // too little left to train on: an error, not a silent fall-back to the whole input
    read_training(&buf, mask).map(|d| Some((d, excised, runs))).map_err(|e| format!("{excised} nt would be left out, and what remains cannot be trained on ({e})"))
}

/// Records of the gene-finding phase, with what an empty record did to the input.
pub struct Records {
    pub recs: Vec<Record>,
    /// records after an empty one that were not read (`stop_at_empty`)
    pub dropped: usize,
    /// empty records skipped (without `stop_at_empty`)
    pub skipped: usize,
}

/// The record reader (spec 01 §1.5). With `stop_at_empty` (Prodigal reproduction) it stops at the first empty record
/// and drops the rest of the input, as Prodigal does; otherwise empty records are skipped.
pub fn read_records(data: &[u8], mask: bool, stop_at_empty: bool) -> io::Result<Records> {
    let mut out: Vec<Record> = Vec::new();
    let mut skipped = 0usize;
    // a record's header text: None for neither a '>' header nor a DEFINITION line
    let mut cur: Option<(Option<Vec<u8>>, Seq, MaskState)> = None;
    let flush = |cur: Option<(Option<Vec<u8>>, Seq, MaskState)>, out: &mut Vec<Record>| -> bool {
        if let Some((header, mut seq, _)) = cur {
            if seq.len() == 0 {
                return false;
            }
            seq.finish();
            let k = out.len() + 1;
            let header = header.unwrap_or_else(|| format!("Skuld_Seq_{k}").into_bytes());
            let end = header.iter().position(|&c| matches!(c, b' ' | b'\t' | b'\r' | b'\n')).unwrap_or(header.len());
            let short_raw = if end == 0 { format!("Skuld_Seq_{k}").into_bytes() } else { header[..end].to_vec() };
            let short = String::from_utf8_lossy(&short_raw).into_owned();
            out.push(Record { header, short_raw, short_header: short, seq });
        }
        true
    };
    let all = pieces(data);
    // a line starting with // ends a record's sequence until the next header (spec 01 §1.4-1.5; GenBank / EMBL)
    let mut collecting = false;
    // GenBank: the last DEFINITION line names the record - inside a record (its letters still count as sequence) that
    // record, otherwise the next one; a '>' header replaces it (Prodigal 2.6.3, measured)
    let mut pending: Option<Vec<u8>> = None;
    let mut long_line = false;
    let mut line_buf = LineBuffer::new();
    for (pi, &p) in all.iter().enumerate() {
        if !long_line && cut(p) && (is_header(p) || !collecting) {
            long_line = true;
            eprintln!("{LONG_LINE}");
        }
        line_buf.read(p);
        if p.starts_with(b"DEFINITION") {
            let text = definition_text(&line_buf.0);
            match cur.as_mut() {
                Some((h, _, _)) if collecting => *h = Some(text),
                _ => pending = Some(text),
            }
        }
        if is_header(p) {
            if !flush(cur.take(), &mut out) {
                if stop_at_empty {
                    let dropped = all[pi..].iter().filter(|q| is_header(q)).count();
                    return Ok(Records { recs: out, dropped, skipped });
                }
                skipped += 1;
            }
            // the header line without '>' and without its last character (a bare '>' at the end of the file: empty)
            let text = if p[0] == b'>' {
                pending = None;
                Some(p.get(1..p.len() - 1).map_or_else(Vec::new, <[u8]>::to_vec))
            } else {
                pending.take()
            };
            cur = Some((text, Seq::default(), MaskState { enabled: mask, run_start: None }));
            collecting = true;
            continue;
        }
        if let Some((_, seq, ms)) = cur.as_mut() {
            if p.starts_with(b"//") {
                collecting = false;
                continue;
            }
            if !collecting {
                continue;
            }
            for &c in p {
                if is_seq_letter(c) {
                    ms.letter(c, seq.len(), &mut seq.masks);
                    seq.push_letter(c);
                }
            }
            if seq.len() + 10_000 >= MAX_LEN {
                return Err(io::Error::other("Sequence too long (max 32000000 permitted)."));
            }
        }
    }
    if !flush(cur.take(), &mut out) {
        skipped += 1;
    }
    Ok(Records { recs: out, dropped: 0, skipped })
}

/// The number of bases of the longest record, as the record reader would read them (a cheap scan before training); with
/// `stop_at_empty` it stops where that reader does, at the first empty record (so that a record of 32 Mb after an empty
/// one does not stop a Prodigal-mode run that Prodigal finishes).
pub fn longest_record(data: &[u8], stop_at_empty: bool) -> usize {
    let (mut best, mut cur, mut collecting, mut started) = (0usize, 0usize, false, false);
    for p in pieces(data) {
        if is_header(p) {
            if stop_at_empty && started && cur == 0 {
                return best;
            }
            best = best.max(cur);
            cur = 0;
            collecting = true;
            started = true;
        } else if p.starts_with(b"//") {
            collecting = false;
        } else if collecting {
            cur += p.iter().filter(|&&c| is_seq_letter(c)).count();
        }
    }
    best.max(cur)
}

/// Codes of a codon on a strand array, first base first.
#[inline]
pub fn codon(s: &[u8], i: usize) -> [u8; 3] {
    [s[i], s[i + 1], s[i + 2]]
}

/// Word index of k bases at p (first base least significant; A0 G1 C2 T3).
#[inline]
pub fn word(s: &[u8], p: usize, k: usize) -> usize {
    let mut idx = 0usize;
    for t in (0..k).rev() {
        idx = idx * 4 + s[p + t] as usize;
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_record_stops_where_the_reader_does() {
        // Prodigal's reader stops at the first empty record
        let data = b">a\nACGTACGT\n>empty\n>c\nACGTACGTACGTACGT\n";
        assert_eq!(longest_record(data, false), 16);
        assert_eq!(longest_record(data, true), 8);
        assert_eq!(longest_record(b">a\n>b\nACGT\n", true), 0);
        assert_eq!(longest_record(b"ACGT\n>a\nACG\n", true), 3);
    }

    #[test]
    fn word_index_examples() {
        let enc = |t: &[u8]| -> Vec<u8> {
            t.iter().map(|c| match c { b'A' => 0, b'G' => 1, b'C' => 2, _ => 3 }).collect()
        };
        assert_eq!(word(&enc(b"ATGAAA"), 0, 6), 28);
        assert_eq!(word(&enc(b"AGGAGG"), 0, 6), 1300);
    }

    #[test]
    fn record_header_and_unknowns() {
        let data = b">a one\nACGTn\n>b\nGG\n";
        let r = read_records(data, false, true).unwrap().recs;
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].header, b"a one");
        assert_eq!(r[0].short_header, "a");
        assert_eq!(r[0].seq.fwd, vec![0, 2, 1, 3, 2]);
        assert!(r[0].seq.unknown[4]);
        // reverse of an unknown is C (2), not G
        assert_eq!(r[0].seq.rev[0], 2);
    }

    /// GenBank names as Prodigal 2.6.3 takes them (measured): the text from column 13 of the record's last DEFINITION
    /// line (one line only; inside a record it renames that record and its letters count), Skuld_Seq_k without one
    /// (where Prodigal writes Prodigal_Seq_k), and a short DEFINITION line shows the bytes an earlier, longer line left
    /// in the buffer
    #[test]
    fn genbank_definition_names() {
        let data = b"LOCUS       A1\nDEFINITION  alpha one; multi\n            line.\nORIGIN\n        1 acgt\n//\nLOCUS       B2\nORIGIN\n        1 gg\n//\nLOCUS       C3  30 bp\nDEFINITION\nORIGIN\n        1 tt\n//\n";
        let r = read_records(data, false, true).unwrap().recs;
        assert_eq!(r.len(), 3);
        assert_eq!((r[0].header.as_slice(), r[0].short_header.as_str()), (b"alpha one; multi".as_slice(), "alpha"));
        assert_eq!((r[1].header.as_slice(), r[1].short_header.as_str()), (b"Skuld_Seq_2".as_slice(), "Skuld_Seq_2"));
        assert_eq!((r[2].header.as_slice(), r[2].short_header.as_str()), (b"C3  30 bp".as_slice(), "C3"));
        let r = read_records(b">fa first\nACGT\nDEFINITION  inside\nACGT\n", false, true).unwrap().recs;
        assert_eq!((r[0].header.as_slice(), r[0].seq.len()), (b"inside".as_slice(), 8 + 16));
    }

    #[test]
    fn empty_middle_record_stops() {
        let r = read_records(b">A\nAC\n>B\n>C\nGG\n", false, true).unwrap();
        assert_eq!(r.recs.len(), 1);
        assert_eq!(r.dropped, 1); // C: B itself is empty
    }

    #[test]
    fn empty_middle_record_skipped() {
        let r = read_records(b">A\nAC\n>B\n>C\nGG\n>D\n", false, false).unwrap();
        assert_eq!(r.recs.len(), 2);
        assert_eq!(r.recs[1].short_header, "C");
        assert_eq!(r.skipped, 2);
    }

    /// A `//` line ends a record's sequence until the next header, as in the training reader (Prodigal 2.6.3 reads
    /// record a of `>a`, 150 kb, `//`, 10 kb, `>c` as 150,000 bp).
    #[test]
    fn slash_line_ends_the_record() {
        let r = read_records(b">a\nACGT\n//\nGGGG\n>c\nTT\n", false, true).unwrap().recs;
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].seq.fwd, vec![0, 2, 1, 3]);
        assert_eq!(r[1].seq.fwd, vec![3, 3]);
        // GenBank: the next record's LOCUS / DEFINITION / FEATURES lines are not sequence
        let gb = b"LOCUS x\nORIGIN      \n        1 acgt\n//\nLOCUS y\nDEFINITION z.\nFEATURES q\nORIGIN      \n        1 gg\n//\n";
        let r = read_records(gb, false, true).unwrap().recs;
        assert_eq!(r.iter().map(|x| x.seq.len()).collect::<Vec<_>>(), vec![4, 2]);
    }

    /// A bare `>` as the last byte of the file is an empty last record, not a panic.
    #[test]
    fn bare_header_at_the_end() {
        let r = read_records(b">a\nACGT\n>", false, true).unwrap();
        assert_eq!(r.recs.len(), 1);
        let r = read_records(b">a\nACGT\n>", false, false).unwrap();
        assert_eq!((r.recs.len(), r.skipped), (1, 1));
    }

    fn random_letters(n: usize, seed: u64) -> Vec<u8> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                b"ACGT"[(x >> 62) as usize]
            })
            .collect()
    }

    fn revcomp(s: &[u8]) -> Vec<u8> {
        s.iter().rev().map(|&c| match c { b'A' => b'T', b'C' => b'G', b'G' => b'C', _ => b'A' }).collect()
    }

    fn occurrences(hay: &[u8], needle: &[u8]) -> usize {
        hay.windows(needle.len()).filter(|w| *w == needle).count()
    }

    /// De-duplicated training: of a 2-kb block present three times (the second copy reverse-complemented), the two later copies
    /// are cut out of the training sequence and the first stays; a sequence without repeats is left as it is.
    #[test]
    fn dedup_cuts_later_copies() {
        let mut g = random_letters(60_000, 7);
        let block = random_letters(2_000, 11);
        g[10_000..12_000].copy_from_slice(&block);
        g[45_000..47_000].copy_from_slice(&revcomp(&block));
        g[30_000..32_000].copy_from_slice(&block);
        let fasta = [b">t\n".as_slice(), &g, b"\n"].concat();
        let t = read_training(&fasta, false).unwrap();
        let (d, nt, runs) = dedup_training(&t, 200, false).unwrap().unwrap();
        assert_eq!(runs, 2);
        assert!((4_000..4_010).contains(&nt), "excised {nt}");
        let kept: Vec<u8> = (0..d.seq.len()).filter(|&i| !d.seq.spacer.get(i).copied().unwrap_or(false)).map(|i| b"AGCT"[d.seq.fwd[i] as usize]).collect();
        assert_eq!(kept.len(), 60_000 - nt);
        let probe = &block[500..600];
        assert_eq!(occurrences(&kept, probe) + occurrences(&kept, &revcomp(probe)), 1);
        // the first copy is the one kept: the kept sequence begins as the input did, through the block
        assert_eq!(&kept[..12_100], &g[..12_100]);
        let plain = [b">t\n".as_slice(), &random_letters(40_000, 3), b"\n"].concat();
        assert!(dedup_training(&read_training(&plain, false).unwrap(), 200, false).unwrap().is_none());
    }
}
