//! Candidate start and stop nodes (spec 02 §2.4-2.6).

use crate::seq::{codon, Seq};
use crate::tables;

pub const MIN_GENE: i64 = 90;
pub const MIN_EDGE_GENE: i64 = 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Start,
    Stop,
}

/// A start's best motif. The integer fields are as narrow as their values allow (word index < 4^6, length 0 or 3-6,
/// spacer 0-15, class 0-3): with Node's they halve a node's size, and the many copies of a record's nodes with it.
#[derive(Debug, Clone, Copy, Default)]
pub struct Motif {
    pub index: u16,
    pub len: u8,
    pub spacer: i8,
    pub class: u8,
    pub score: f64,
}

#[derive(Debug, Clone)]
pub struct Node {
    pub kind: Kind,
    /// 0 ATG, 1 GTG, 2 TTG (edge starts 0)
    pub typ: u8,
    /// +1 or -1
    pub strand: i8,
    /// forward coordinate (see spec 02 §2.4)
    pub ndx: i64,
    /// start: its stop's ndx; stop: the upstream bounding stop's ndx (or a sentinel)
    pub partner: i64,
    pub edge: bool,
    // training-only codon-position scores
    pub gc_bias: u8,
    pub gc_score: [f64; 3],
    // scores
    pub cscore: f64,
    pub gc_cont: f64,
    /// RBS bins 0-27 (exact, mismatch)
    pub rbs: [u8; 2],
    pub mot: Motif,
    pub uscore: f64,
    pub tscore: f64,
    pub rscore: f64,
    pub sscore: f64,
    // dynamic programming: node indices as u32 and a frame as u8 (a record has far fewer than 2^32 nodes)
    pub score: f64,
    pub traceb: Option<u32>,
    pub ov_mark: Option<u8>,
    pub star: [Option<u32>; 3],
    pub elim: bool,
}

impl Node {
    /// The DP's back pointer, a node index.
    #[inline]
    pub fn back(&self) -> Option<usize> {
        self.traceb.map(|b| b as usize)
    }

    /// The best overlapping start of frame `f` (the star pointer), a node index.
    #[inline]
    pub fn star_of(&self, f: usize) -> Option<usize> {
        self.star[f].map(|s| s as usize)
    }

    /// The overlap mark: the frame of a triple overlap's start.
    #[inline]
    pub fn mark(&self) -> Option<usize> {
        self.ov_mark.map(|m| m as usize)
    }

    pub(crate) fn new(kind: Kind, typ: u8, strand: i8, ndx: i64, partner: i64, edge: bool) -> Self {
        Node {
            kind, typ, strand, ndx, partner, edge,
            gc_bias: 0, gc_score: [0.0; 3], cscore: 0.0, gc_cont: 0.0, rbs: [0, 0],
            mot: Motif::default(), uscore: 0.0, tscore: 0.0, rscore: 0.0, sscore: 0.0,
            score: 0.0, traceb: None, ov_mark: None, star: [None; 3], elim: false,
        }
    }

    pub fn is_start(&self) -> bool {
        self.kind == Kind::Start
    }
    pub fn is_stop(&self) -> bool {
        self.kind == Kind::Stop
    }
    pub fn fwd(&self) -> bool {
        self.strand == 1
    }
    pub fn frame(&self) -> usize {
        self.ndx.rem_euclid(3) as usize
    }
}

/// Create nodes on one strand, in that strand's own coordinates (spec 02 §2.5).
fn strand_nodes(s: &[u8], table: u8, closed: bool, masked: &dyn Fn(i64, i64) -> bool, out: &mut Vec<(Kind, u8, i64, i64, bool)>, min_gene: i64, min_edge: i64) {
    let n = s.len() as i64;
    let mut last = [0i64; 3];
    let mut min_len = [min_edge; 3];
    let mut saw_start = [false; 3];
    let m = n % 3;
    for r in 0..3 {
        let f = ((r + m) % 3) as usize;
        last[f] = n + r;
        if !closed {
            while last[f] + 2 > n - 1 {
                last[f] -= 3;
            }
        }
    }
    let stop_at = |p: i64| p >= 0 && p + 2 < n && tables::is_stop(table, codon(s, p as usize));
    let mut i = n - 3;
    while i >= 0 {
        let f = (i % 3) as usize;
        let c = codon(s, i as usize);
        if tables::is_stop(table, c) {
            if saw_start[f] {
                out.push((Kind::Stop, 0, last[f], i, !stop_at(last[f])));
            }
            min_len[f] = min_gene;
            last[f] = i;
            saw_start[f] = false;
            i -= 1;
            continue;
        }
        if last[f] >= n {
            i -= 1;
            continue;
        }
        let len = last[f] - i + 3;
        let mut made = false;
        if let Some(t) = tables::start_type(table, c)
            && len >= min_len[f] && !masked(i, last[f]) {
                out.push((Kind::Start, t, i, last[f], false));
                saw_start[f] = true;
                made = true;
            }
        if !made && i <= 2 && !closed && last[f] - i > min_edge && !masked(i, last[f]) {
            out.push((Kind::Start, 0, i, last[f], true));
            saw_start[f] = true;
        }
        i -= 1;
    }
    for f in 0..3 {
        if saw_start[f] {
            out.push((Kind::Stop, 0, last[f], f as i64 - 6, !stop_at(last[f])));
        }
    }
}

/// All nodes of a sequence, sorted by ndx with forward before reverse for equal ndx.
pub fn create_nodes(seq: &Seq, table: u8, closed: bool) -> Vec<Node> {
    create_nodes_with(seq, table, closed, MIN_GENE, MIN_EDGE_GENE)
}

/// As create_nodes, with the minimum gene lengths as parameters (Prodigal: 90 and 60).
pub fn create_nodes_with(seq: &Seq, table: u8, closed: bool, min_gene: i64, min_edge: i64) -> Vec<Node> {
    let n = seq.len() as i64;
    // whether a masked run overlaps [a, b]: the readers make the runs in order and disjoint, so the first one ending at or
    // after a decides (a scan of every run per start candidate costs seconds on scaffolds with thousands of N runs);
    // any other list is scanned whole
    let ordered = seq.masks.windows(2).all(|w| w[0].1 < w[1].0);
    let hits = |a: i64, b: i64| {
        if ordered {
            let k = seq.masks.partition_point(|&(_, me)| me < a);
            k < seq.masks.len() && seq.masks[k].0 <= b
        } else {
            seq.masks.iter().any(|&(mb, me)| !(b < mb || a > me))
        }
    };
    // (kind, type, strand, ndx, partner, edge) in forward coordinates, sorted before the (much larger) nodes are made
    let mut all = Vec::new();
    // forward: tested span [i, last]
    let mut raw = Vec::new();
    strand_nodes(&seq.fwd, table, closed, &|i, last| hits(i, last), &mut raw, min_gene, min_edge);
    all.extend(raw.drain(..).map(|(kind, t, p, partner, edge)| (kind, t, 1i8, p, partner, edge)));
    // reverse: own coordinates, tested span in forward coordinates [N-1-last, N-1-i]
    strand_nodes(&seq.rev, table, closed, &|i, last| hits(n - 1 - last, n - 1 - i), &mut raw, min_gene, min_edge);
    all.extend(raw.drain(..).map(|(kind, t, p, partner, edge)| (kind, t, -1i8, n - 1 - p, n - 1 - partner, edge)));
    all.sort_by(|a, b| a.3.cmp(&b.3).then(b.2.cmp(&a.2)));
    all.into_iter().map(|(kind, t, strand, ndx, partner, edge)| Node::new(kind, t, strand, ndx, partner, edge)).collect()
}
