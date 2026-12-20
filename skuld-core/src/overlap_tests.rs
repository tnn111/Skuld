//! Tests of the wide same-strand overlap rule of gene finding (dp.rs; WIDE below) and of the calling-time posterior
//! grammar (posterior.rs). Each builds a small case in which a wide rule can put one gene inside another on the same
//! strand, or chain two candidates of one ORF; the last one checks that Prodigal's rule (the default Overlap) never
//! gives these containments.

use crate::dp::{self, Gene, Overlap};
use crate::node::{Kind, Motif, Node};
use crate::posterior::{self, Grammar};

fn node(kind: Kind, strand: i8, ndx: i64, partner: i64) -> Node {
    Node {
        kind,
        typ: 0,
        strand,
        ndx,
        partner,
        edge: false,
        gc_bias: 0,
        gc_score: [0.0; 3],
        cscore: 0.0,
        gc_cont: 0.0,
        rbs: [0, 0],
        mot: Motif::default(),
        uscore: 0.0,
        tscore: 0.0,
        rscore: 0.0,
        sscore: 0.0,
        score: 0.0,
        traceb: None,
        ov_mark: None,
        star: [None; 3],
        elim: false,
    }
}

fn start(strand: i8, ndx: i64, stop: i64, cscore: f64, sscore: f64, rscore: f64) -> Node {
    let mut n = node(Kind::Start, strand, ndx, stop);
    n.cscore = cscore;
    n.sscore = sscore;
    n.rscore = rscore;
    n
}

fn sorted(mut v: Vec<Node>) -> Vec<Node> {
    v.sort_by(|a, b| a.ndx.cmp(&b.ndx).then(b.strand.cmp(&a.strand)));
    v
}

fn idx(nodes: &[Node], kind: Kind, strand: i8, ndx: i64) -> usize {
    nodes.iter().position(|n| n.kind == kind && n.strand == strand && n.ndx == ndx).unwrap()
}

/// The wide same-strand overlap rule of Skuld's model: same-strand overlaps of up to 200 nt at a cost (10 plus 0.05 per
/// nt beyond Prodigal's 63); here without the start tweak's opposite-strand guard.
const WIDE: Overlap = Overlap { max_same: 200, pen: 0.05, base: 10.0, opp_guard: false };
const ST_WT: f64 = 4.35;

/// Forward: the start tweak of the upstream gene (gene i) could move its start past the start of the downstream gene
/// (gene i + 1), which would then contain it. Prodigal's tweak checks only gene i - 1 for a forward gene.
#[test]
fn tweak_forward_containment() {
    // gene 0: F-start 102 (frame 0) .. F-stop 300; alternative start 111 (same ORF, 9 nt downstream, better RBS)
    // gene 1: F-start 106 (frame 1) .. F-stop 400: overlaps gene 0 by 197 nt, starts after gene 0's start (DP-valid)
    let nodes = sorted(vec![
        start(1, 102, 300, 10.0, 1.0, 0.0),
        start(1, 106, 400, 50.0, 5.0, 0.0),
        start(1, 111, 300, 10.0, 5.0, 1.0),
        node(Kind::Stop, 1, 300, -6),
        node(Kind::Stop, 1, 400, -5),
    ]);
    let (s0, s1) = (idx(&nodes, Kind::Start, 1, 102), idx(&nodes, Kind::Start, 1, 106));
    let (t0, t1) = (idx(&nodes, Kind::Stop, 1, 300), idx(&nodes, Kind::Stop, 1, 400));
    let mut genes = vec![Gene { begin: 103, end: 303, start: s0, stop: t0 }, Gene { begin: 107, end: 403, start: s1, stop: t1 }];
    assert!(genes[0].begin < genes[1].begin, "DP-valid input");
    dp::tweak_starts_with(&nodes, &mut genes, ST_WT, &WIDE);
    let contained = genes[1].begin <= genes[0].begin && genes[0].end <= genes[1].end;
    assert!(!contained, "after the tweak gene 0 {}..{} lies inside gene 1 {}..{}", genes[0].begin, genes[0].end, genes[1].begin, genes[1].end);
}

/// Reverse: the tweak of the downstream-in-coordinates reverse gene (gene i) could move its start (right end) left of
/// the start of gene i - 1, which would then contain it. Prodigal's tweak checks only gene i + 1 for a reverse gene.
#[test]
fn tweak_reverse_containment() {
    // gene 0: R-stop 102 (left end 100) .. R-start 300 (frame 0)
    // gene 1: R-stop 106 (left end 104) .. R-start 307 (frame 1); alternative R-start 298 (same ORF, 9 nt shorter)
    let nodes = sorted(vec![
        node(Kind::Stop, -1, 102, 600),
        node(Kind::Stop, -1, 106, 601),
        start(-1, 298, 106, 10.0, 5.0, 1.0),
        start(-1, 300, 102, 50.0, 5.0, 0.0),
        start(-1, 307, 106, 10.0, 1.0, 0.0),
    ]);
    let (t0, t1) = (idx(&nodes, Kind::Stop, -1, 102), idx(&nodes, Kind::Stop, -1, 106));
    let (s0, s1) = (idx(&nodes, Kind::Start, -1, 300), idx(&nodes, Kind::Start, -1, 307));
    let mut genes = vec![Gene { begin: 101, end: 301, start: s0, stop: t0 }, Gene { begin: 105, end: 308, start: s1, stop: t1 }];
    assert!(genes[0].end < genes[1].end, "DP-valid input");
    dp::tweak_starts_with(&nodes, &mut genes, ST_WT, &WIDE);
    let contained = genes[0].begin <= genes[1].begin && genes[1].end <= genes[0].end;
    assert!(!contained, "after the tweak gene 1 {}..{} lies inside gene 0 {}..{}", genes[1].begin, genes[1].end, genes[0].begin, genes[0].end);
}

/// Rule B of the tweak adds (igm0 - t) to a close alternative; with the overlap cost folded into igm0 and t, a start
/// 6 nt upstream that crosses Prodigal's 63-nt limit would get its 10.3 cost refunded and win on a 1-point better
/// score. Rule B must make up for the intergenic modifiers only.
#[test]
fn tweak_rule_b_refunds_overlap_cost() {
    // gene 0: F-start 0 .. F-stop 300 (ends at 302); gene 1: F-start 240 (overlap 63, no cost), alternative 234
    // (overlap 69, cost 10.3), better RBS and score by 1
    let nodes = sorted(vec![
        start(1, 0, 300, 100.0, 5.0, 0.0),
        start(1, 234, 1000, 21.0, 3.0, 1.0),
        start(1, 240, 1000, 20.0, 2.0, 0.0),
        node(Kind::Stop, 1, 300, -6),
        node(Kind::Stop, 1, 1000, 150),
    ]);
    let (s0, t0) = (idx(&nodes, Kind::Start, 1, 0), idx(&nodes, Kind::Stop, 1, 300));
    let (s1, t1) = (idx(&nodes, Kind::Start, 1, 240), idx(&nodes, Kind::Stop, 1, 1000));
    let mut genes = vec![Gene { begin: 1, end: 303, start: s0, stop: t0 }, Gene { begin: 241, end: 1003, start: s1, stop: t1 }];
    dp::tweak_starts_with(&nodes, &mut genes, ST_WT, &WIDE);
    let ov = 303 - genes[1].begin + 1;
    assert!(ov <= 63, "the tweak moved gene 1 to a {ov}-nt overlap without paying the overlap cost (10.3)");
}

/// The posterior grammar must not chain two candidates of one reverse ORF (they share the left end, the stop), also
/// when the shorter one is at most max_same_ovlp long: P(ORF) would then exceed 1.
#[test]
fn posterior_same_reverse_orf_chained() {
    // reverse ORF: R-stop 102 (left end 100), R-starts 219 (120 nt) and 699 (600 nt)
    let nodes = sorted(vec![node(Kind::Stop, -1, 102, 900), start(-1, 219, 102, 25.0, 5.0, 0.0), start(-1, 699, 102, 55.0, 5.0, 0.0)]);
    let gr = Grammar { tau: 0.3, max_same_ovlp: 203, max_opp_ovlp: 200, same_pen: 0.05, same_base: 10.0 };
    let post = posterior::infer(&nodes, ST_WT, &gr);
    let p_orf: f64 = post.p_gene.iter().sum();
    assert!(p_orf <= 1.0 + 1e-9, "P(ORF) = {p_orf:.4} (p_gene {:?})", post.p_gene);
}

/// The same with the default grammar (max_same_ovlp 60, as Prodigal's rule): a reverse edge ORF at the left end of a
/// record may have a 60-nt candidate (edge ORFs take candidates from 60 nt), which must not be chained with the ORF's
/// longer candidates.
#[test]
fn posterior_same_reverse_edge_orf_chained_default_grammar() {
    let mut stop = node(Kind::Stop, -1, 2, 900); // edge stop: left end 0
    stop.edge = true;
    let nodes = sorted(vec![stop, start(-1, 59, 2, 10.0, 2.0, 0.0), start(-1, 299, 2, 40.0, 2.0, 0.0)]);
    let gr = Grammar { tau: 0.3, ..Default::default() };
    let post = posterior::infer(&nodes, ST_WT, &gr);
    let p_orf: f64 = post.p_gene.iter().sum();
    assert!(p_orf <= 1.0 + 1e-9, "P(ORF) = {p_orf:.4} (p_gene {:?})", post.p_gene);
}

fn stop(strand: i8, ndx: i64, partner: i64) -> Node {
    node(Kind::Stop, strand, ndx, partner)
}

/// The Viterbi gene list of gene finding (as the record loop calls it).
fn call(nodes: &mut [Node], ovl: &Overlap) -> Vec<(i64, i64, char, f64)> {
    let chain = dp::dprog_with(nodes, dp::Mode::Final, &[1.0, 1.0, 1.0], ST_WT, ovl);
    dp::modifiers_and_elimination(nodes, &chain, ST_WT);
    let mut genes = dp::gene_list(nodes, &chain);
    dp::tweak_starts_with(nodes, &mut genes, ST_WT, ovl);
    genes.iter().map(|g| (g.begin, g.end, if nodes[g.start].fwd() { '+' } else { '-' }, nodes[g.start].cscore + nodes[g.start].sscore)).collect()
}

fn containments(genes: &[(i64, i64, char, f64)]) -> Vec<String> {
    let mut out = Vec::new();
    for (i, a) in genes.iter().enumerate() {
        for b in &genes[i + 1..] {
            if a.2 == b.2 && ((a.0 <= b.0 && b.1 <= a.1) || (b.0 <= a.0 && a.1 <= b.1)) {
                out.push(format!("{}..{} and {}..{} ({})", a.0, a.1, b.0, b.1, a.2));
            }
        }
    }
    out
}

/// Three reverse genes chained by two type-8 connections: the middle gene's start (the star of the third gene's stop)
/// lies left of the first gene's start, so the first gene would contain the middle one. Under a wide rule type 8 needs
/// a guard of its own, as type 2 has.
#[test]
fn dp_type8_type8_containment() {
    let mut nodes = sorted(vec![
        stop(-1, 100, 901),                 // G1 stop (frame 1)
        stop(-1, 200, 902),                 // G2 stop (frame 2)
        stop(-1, 300, 903),                 // G3 stop (frame 0)
        start(-1, 395, 200, 30.0, 0.0, 0.0), // G2 start (frame 2): G2 = 198..395
        start(-1, 397, 100, 30.0, 0.0, 0.0), // G1 start (frame 1): G1 = 98..397
        start(-1, 600, 300, 50.0, 0.0, 0.0), // G3 start (frame 0)
    ]);
    let genes = call(&mut nodes, &WIDE);
    let c = containments(&genes);
    assert!(c.is_empty(), "genes {genes:?}: contained {c:?}");
}

/// Type 4 with a triple overlap: the inserted reverse gene overlaps the next reverse gene by 133 nt, which costs 13.5
/// in type 8 and in the star choice. Type 4 must charge the same cost when it adds the inserted gene's score, or a
/// 5-point gene comes in with an uncharged 133-nt same-strand overlap.
#[test]
fn dp_type4_triple_skips_overlap_cost() {
    let mut nodes = sorted(vec![
        start(1, 10, 400, 50.0, 0.0, 0.0), // G_f = 10..402 (frame 1)
        stop(1, 400, 1),
        stop(-1, 390, 903),                // G_x stop (frame 0): G_x = 388..600, overlaps G_f by 15 nt
        start(-1, 600, 390, 5.0, 0.0, 0.0),
        stop(-1, 470, 902),                // G_n stop (frame 2): G_n = 468..800, overlaps G_x by 133 nt
        start(-1, 800, 470, 40.0, 0.0, 0.0),
    ]);
    let genes = call(&mut nodes, &WIDE);
    let has_gx = genes.iter().any(|g| g.0 == 389 && g.1 == 601);
    assert!(!has_gx, "G_x (score 5) called with a 133-nt same-strand overlap that costs 13.5: {genes:?}");
}

/// Type 4 with a triple overlap followed by type 2: the next reverse gene's start lies left of the inserted gene's start
/// (the next gene would be inside it), so the type-2 guard must look at a type-4 entry as well as a type-8 one.
#[test]
fn dp_type4_type2_containment() {
    let mut nodes = sorted(vec![
        start(1, 10, 400, 50.0, 0.0, 0.0),
        stop(1, 400, 1),
        stop(-1, 390, 903),
        start(-1, 600, 390, 30.0, 0.0, 0.0), // G_x = 388..600
        stop(-1, 470, 902),
        start(-1, 569, 470, 20.0, 0.0, 0.0), // G_n = 468..569, inside G_x
    ]);
    let genes = call(&mut nodes, &WIDE);
    let c = containments(&genes);
    assert!(c.is_empty(), "genes {genes:?}: contained {c:?}");
}

/// The same configurations with Prodigal's rule (the default Overlap) never produce containment (window 60 < 90).
#[test]
fn dp_default_rule_same_inputs_no_containment() {
    for mut nodes in [
        sorted(vec![stop(-1, 100, 901), stop(-1, 200, 902), stop(-1, 300, 903), start(-1, 395, 200, 30.0, 0.0, 0.0), start(-1, 397, 100, 30.0, 0.0, 0.0), start(-1, 600, 300, 50.0, 0.0, 0.0)]),
        sorted(vec![start(1, 10, 400, 50.0, 0.0, 0.0), stop(1, 400, 1), stop(-1, 390, 903), start(-1, 600, 390, 30.0, 0.0, 0.0), stop(-1, 470, 902), start(-1, 569, 470, 20.0, 0.0, 0.0)]),
    ] {
        let genes = call(&mut nodes, &Overlap::default());
        assert!(containments(&genes).is_empty(), "{genes:?}");
    }
}
