//! The ribosomal-protein rescue: homology evidence for genes the ab initio model misses.
//!
//! `scan`, before scoring: each ORF's longest gene of at least `min_gene` nt (60, below Skuld's 90-nt minimum) is
//! translated and scored with the rescue's profiles (profile.rs; Skuld's model has 128 ribosomal-protein families built
//! in, 125 from Pfam and 3 built from RefSeq proteins). An ORF whose best profile passes gets the start nodes of
//! `min_gene` nt and more that it lacks (and its stop node), so short genes such as bL37 can be called from their own
//! start; it is then scored like any ORF.
//!
//! `apply`, after the existence statistic and its calibration and the other evidence terms: each such ORF gets evidence
//! that it codes - `bonus` score units added to the coding score of every start (as --orf-evidence does; the posterior
//! scales them by tau) - and `penalty` taken off the start score of starts the alignment speaks against: starts that
//! would leave out more than a fifth of the aligned residues; and, for an ORF the model alone would not call (its best
//! score before the bonus not above 0) whose alignment reaches the profile's N-terminus (first node <= 3), also starts
//! more than START_UP residues upstream or START_DOWN downstream of the residue the first node would align to (true
//! starts lie 0-8 residues upstream of it on the development genomes). Genes the model calls anyway keep its start
//! choice: the window moved hundreds of their starts, for the worse. The dynamic programming and the start model then
//! decide as for any evidence: which starts, and what wins an overlap; nothing else in the genome moves.

use crate::node::Node;
use crate::profile::{self, Hit, Library};
use crate::seq::{codon, Seq};
use crate::tables;
use crate::fasthash::{FastMap, FastSet};

/// A rescued ORF: its profile hit and the ndx of the start its translation began at (residue 1 of the alignment
/// coordinates).
pub struct Rescued {
    pub hit: Hit,
    origin: i64,
}

/// The rescued ORFs by (stop ndx, strand).
pub type Hits = FastMap<(i64, i8), Rescued>;

/// The start window around the residue the profile's first node aligns to (residues upstream, downstream), when the
/// alignment reaches the profile's N-terminus (the settings rescue_up and rescue_down, set_window).
pub const START_UP: f64 = 12.0;
pub const START_DOWN: f64 = 3.0;
const N_TERMINUS: usize = 3;

static WINDOW: std::sync::OnceLock<(f64, f64)> = std::sync::OnceLock::new();

/// The window for this process (the first call wins), set at start-up.
pub fn set_window(up: f64, down: f64) {
    let _ = WINDOW.set((up, down));
}

fn window() -> (f64, f64) {
    *WINDOW.get_or_init(|| (START_UP, START_DOWN))
}

/// Each codon's residue code under `table` (index 16 x base 1 + 4 x base 2 + base 3): built once per scan, so that a
/// codon does not go through tables::translate's match and profile::code's search each time it is read.
fn residue_codes(table: u8) -> [u8; 64] {
    std::array::from_fn(|c| profile::code(tables::translate(table, [(c >> 4) as u8, ((c >> 2) & 3) as u8, (c & 3) as u8], false)))
}

/// Residue codes of the gene from start node `s` to its stop (stop codon excluded; an unknown base gives code 20).
fn translate(seq: &Seq, codes: &[u8; 64], s: &Node) -> Vec<u8> {
    let n = seq.len() as i64;
    let (arr, from, to) = if s.fwd() { (&seq.fwd, s.ndx, s.partner) } else { (&seq.rev, n - 1 - s.ndx, n - 1 - s.partner) };
    let fwd_pos = |q: i64| if s.fwd() { q } else { n - 1 - q };
    let mut out = Vec::with_capacity(((to - from) / 3).max(0) as usize);
    let mut p = from;
    while p + 2 < to {
        let unknown = (0..3).any(|t| seq.unknown[fwd_pos(p + t) as usize]);
        let c = codon(arr, p as usize);
        out.push(if unknown { 20 } else { codes[(c[0] as usize) << 4 | (c[1] as usize) << 2 | c[2] as usize] });
        p += 3;
    }
    out
}

/// Score every ORF's longest gene of at least `min_gene` nt; for each ORF whose best profile passes, add the start nodes
/// of at least `min_gene` nt that `nodes` lacks (and its stop node). Returns the rescued ORFs and how many of them got
/// nodes added.
pub fn scan(lib: &Library, seq: &Seq, table: u8, closed: bool, min_gene: i64, nodes: &mut Vec<Node>) -> (Hits, usize) {
    let have: FastSet<(i64, i8, i64)> = nodes.iter().map(|n| (n.ndx, n.strand, if n.is_start() { n.partner } else { -1 })).collect();
    let more = crate::node::create_nodes_with(seq, table, closed, min_gene, crate::node::MIN_EDGE_GENE);
    let stops: FastMap<(i64, i8), usize> = more.iter().enumerate().filter(|(_, n)| n.is_stop()).map(|(i, n)| ((n.ndx, n.strand), i)).collect();
    let mut hits = Hits::default();
    let mut added = 0;
    let mut extra = Vec::new();
    let orfs = crate::score::orfs(&more);
    // the profile search of each ORF on its own, side by side
    let codes = residue_codes(table);
    let found = crate::par::map(&orfs, |orf| lib.passing_hit(&translate(seq, &codes, &more[orf[0]])));
    for (orf, hit) in orfs.into_iter().zip(found) {
        let first = &more[orf[0]];
        let Some(hit) = hit else {
            continue;
        };
        let key = (first.partner, first.strand);
        hits.insert(key, Rescued { hit, origin: first.ndx });
        let missing: Vec<usize> = orf
            .iter()
            .copied()
            .chain(stops.get(&key).copied())
            .filter(|&i| !have.contains(&(more[i].ndx, more[i].strand, if more[i].is_start() { more[i].partner } else { -1 })))
            .collect();
        if !missing.is_empty() {
            added += 1;
            extra.extend(missing.into_iter().map(|i| more[i].clone()));
        }
    }
    if !extra.is_empty() {
        nodes.extend(extra);
        nodes.sort_by(|a, b| a.ndx.cmp(&b.ndx).then(b.strand.cmp(&a.strand)));
    }
    (hits, added)
}

/// The rescue's evidence on the scored nodes of the rescued ORFs. `orf_list`: the nodes' ORFs (score::orfs).
pub fn apply(hits: &Hits, nodes: &mut [Node], orf_list: &[Vec<usize>], bonus: f64, penalty: f64, start_window: bool) {
    let (up, down) = window();
    for orf in orf_list {
        let key = (nodes[orf[0]].partner, nodes[orf[0]].strand);
        let Some(r) = hits.get(&key) else {
            continue;
        };
        // residues (0-based, from the translation's first codon): where the profile's first node would align, and the
        // first residue a gene may start at and keep four fifths of the alignment (residues from..to, 1-based)
        let first_node = r.hit.from as f64 - r.hit.node_from as f64;
        let limit = r.hit.from as f64 - 1.0 + 0.2 * (r.hit.to + 1 - r.hit.from) as f64;
        let rescued = orf.iter().map(|&i| nodes[i].cscore + nodes[i].sscore).fold(f64::NEG_INFINITY, f64::max) <= 0.0;
        let window = start_window && rescued && r.hit.node_from <= N_TERMINUS;
        for &i in orf {
            let s = &mut nodes[i];
            s.cscore += bonus;
            let offset = ((s.ndx - r.origin).abs() / 3) as f64;
            if offset > limit || window && (offset < first_node - up || offset > first_node + down) {
                s.sscore -= penalty;
            }
        }
    }
}
