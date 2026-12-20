//! Dynamic programming, traceback, gene list and start tweak (spec 05).

use crate::fp;
use crate::node::Node;

pub const MAX_SAM_OVLP: i64 = 60;
pub const MAX_OPP_OVLP: i64 = 200;
pub const MAX_NODE_DIST: usize = 500;
pub const OPER_DIST: i64 = 60;

/// Same-strand overlaps in gene finding (the settings max_same_overlap, overlap_penalty and overlap_cost).
/// Prodigal allows a downstream gene's start at most MAX_SAM_OVLP nt before the upstream gene's stop codon (overlaps of
/// up to 63 nt, the stop included); GeneMarkS-2 keeps longer same-strand overlaps of genes it trusts. `max_same` widens
/// that window; an overlap beyond 63 nt costs `base` plus `pen` per nt beyond 63 (a long same-strand overlap is rare
/// between real genes); a gene may then not start before the gene it overlaps starts (no gene inside another). The
/// default is Prodigal's rule, which Skuld's model widens; training (Mode::Gc) always uses Prodigal's rule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Overlap {
    pub max_same: i64,
    pub pen: f64,
    pub base: f64,
    /// the start tweak keeps the DP's tail-to-tail rule with the opposite-strand neighbour (the setting tweak_guard; on in
    /// Skuld's model): Prodigal's tweak checks only one neighbour and can break that rule, even so far that one gene
    /// contains the other
    pub opp_guard: bool,
}

impl Default for Overlap {
    fn default() -> Self {
        Overlap { max_same: MAX_SAM_OVLP, pen: 0.0, base: 0.0, opp_guard: false }
    }
}

impl Overlap {
    fn wide(&self) -> bool {
        self.max_same > MAX_SAM_OVLP
    }

    /// The cost of a same-strand overlap of `ov` nt.
    fn cost(&self, ov: i64) -> f64 {
        if ov > MAX_SAM_OVLP + 3 { self.base + self.pen * (ov - MAX_SAM_OVLP - 3) as f64 } else { 0.0 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Training first pass: scored by GC frame bias.
    Gc,
    /// Gene finding.
    Final,
}

/// Intergenic modifier igm(n1, n2) (spec 05 §5.2).
pub fn igm(n1: &Node, n2: &Node, st_wt: f64) -> f64 {
    igm_at(n1.ndx, n1.fwd(), n2.ndx, n2.fwd(), || (n1.rscore, n1.uscore), || (n2.rscore, n2.uscore), st_wt)
}

/// `igm` from the nodes' positions and strands, reading their RBS and upstream scores (rscore, uscore) only where it
/// uses them, between adjacent genes on one strand: the posterior's links take the positions from their candidates,
/// without a load of each node. Strands are +1 or -1, so different strands are different fwd().
#[inline]
pub fn igm_at(ndx1: i64, fwd1: bool, ndx2: i64, fwd2: bool, scores1: impl Fn() -> (f64, f64), scores2: impl Fn() -> (f64, f64), st_wt: f64) -> f64 {
    let mut r = 0.0f64;
    let adjacent = ndx2 == ndx1 + 2 || ndx2 == ndx1 - 1;
    if fwd1 && fwd2 && adjacent {
        let (rscore, uscore) = scores2();
        if rscore < 0.0 { r -= rscore; }
        if uscore < 0.0 { r -= uscore; }
    }
    if !fwd1 && !fwd2 && adjacent {
        let (rscore, uscore) = scores1();
        if rscore < 0.0 { r -= rscore; }
        if uscore < 0.0 { r -= uscore; }
    }
    let d = (ndx1 - ndx2).abs();
    let ovlp = (fwd1 && fwd2 && ndx1 + 2 >= ndx2) || (!fwd1 && !fwd2 && ndx1 >= ndx2 + 2);
    if d > 3 * OPER_DIST || fwd1 != fwd2 {
        fp::madd(-0.15, st_wt, r)
    } else if (d <= OPER_DIST && !ovlp) || d < OPER_DIST / 4 {
        let f = (2.0 - d as f64 / OPER_DIST as f64) * 0.15;
        fp::madd(f, st_wt, r)
    } else {
        r
    }
}

/// GC score of a start (spec 03 §3.3).
#[inline]
pub fn gc_score(bias: &[f64; 3], n: &Node) -> f64 {
    let t = bias[1] * n.gc_score[1];
    let t = fp::madd(bias[0], n.gc_score[0], t);
    fp::madd(bias[2], n.gc_score[2], t)
}

/// Best overlapping start per frame (spec 05 §5.1).
fn record_stars(nodes: &mut [Node], mode: Mode, st_wt: f64, ovl: &Overlap) {
    let nn = nodes.len();
    let win = if mode == Mode::Final { ovl.max_same } else { MAX_SAM_OVLP };
    for i in 0..nn {
        nodes[i].star = [None; 3];
        if !nodes[i].is_stop() || nodes[i].edge {
            continue;
        }
        let x = nodes[i].ndx;
        let mut best = -100.0f64;
        let mut stars = [None; 3];
        if nodes[i].fwd() {
            let mut j = (i + 3).min(nn.saturating_sub(1)) as i64;
            if i + 3 >= nn {
                j = nn as i64 - 1;
            }
            // examine from index i+3 downward
            let mut k = (i + 3) as i64;
            while k >= 0 {
                if (k as usize) >= nn {
                    k -= 1;
                    continue;
                }
                let s = &nodes[k as usize];
                if s.ndx > x + 2 {
                    k -= 1;
                    continue;
                }
                if s.ndx + win < x {
                    break;
                }
                if s.is_start() && s.fwd() && s.partner > x {
                    let f = s.frame();
                    match mode {
                        Mode::Gc => {
                            if stars[f].is_none() {
                                stars[f] = Some(k as u32);
                            }
                        }
                        Mode::Final => {
                            let v = (s.cscore + s.sscore) + igm(&nodes[i], s, st_wt) - ovl.cost(x - s.ndx + 3);
                            if v > best {
                                best = v;
                                stars[f] = Some(k as u32);
                            }
                        }
                    }
                }
                k -= 1;
            }
            let _ = j;
        } else {
            let mut k = i as i64 - 3;
            while (k as usize) < nn || k < 0 {
                if k < 0 {
                    k += 1;
                    continue;
                }
                let s = &nodes[k as usize];
                if s.ndx < x - 2 {
                    k += 1;
                    continue;
                }
                if s.ndx - win > x {
                    break;
                }
                if s.is_start() && !s.fwd() && s.partner < x {
                    let f = s.frame();
                    match mode {
                        Mode::Gc => {
                            if stars[f].is_none() {
                                stars[f] = Some(k as u32);
                            }
                        }
                        Mode::Final => {
                            let v = (s.cscore + s.sscore) + igm(s, &nodes[i], st_wt) - ovl.cost(s.ndx - x + 3);
                            if v > best {
                                best = v;
                                stars[f] = Some(k as u32);
                            }
                        }
                    }
                }
                k += 1;
            }
        }
        nodes[i].star = stars;
    }
}

/// The start of the reverse gene that overlaps the reverse gene beginning at R-stop `na` on the same strand, when `na`
/// was entered through such an overlap: through connection 8 (that gene's start is `na.star_of(frame of the previous
/// R-stop)`) or through a triple overlap of connection 4 (`na.star_of(overlap mark)`). Wide overlaps only.
fn upstream_reverse_start(nodes: &[Node], na: &Node) -> Option<usize> {
    let np = &nodes[na.back()?];
    if !np.is_stop() {
        return None;
    }
    if np.fwd() {
        na.mark().and_then(|k| na.star_of(k))
    } else {
        na.star_of(np.frame())
    }
}

/// Contribution of connection a -> b, or None if not allowed. Returns (contribution, overlap mark).
fn connect(nodes: &[Node], a: usize, b: usize, mode: Mode, bias: &[f64; 3], st_wt: f64, ovl: &Overlap) -> Option<(f64, Option<usize>)> {
    let na = &nodes[a];
    let nb = &nodes[b];
    let gcv = |left: i64, right: i64, n: &Node, ov: i64| (right - left + 1 - 2 * ov) as f64 * gc_score(bias, n);
    let final_mode = mode == Mode::Final;
    let has_back = na.back().is_some();
    match (na.is_start(), na.fwd(), nb.is_start(), nb.fwd()) {
        // 1: F-start -> F-stop
        (true, true, false, true) => {
            if nb.partner < na.ndx && na.ndx.rem_euclid(3) == nb.ndx.rem_euclid(3) {
                let c = if final_mode { na.cscore + na.sscore } else { gcv(na.ndx, nb.ndx + 2, na, 0) };
                Some((c, None))
            } else {
                None
            }
        }
        // 2: R-stop -> R-start
        (false, false, true, false) => {
            // wide overlaps: a reverse gene entered through a same-strand overlap (connection 8, or a triple overlap of
            // connection 4) must start after the start of the gene that overlaps it, or that gene would contain it
            if final_mode && ovl.wide()
                && let Some(t) = upstream_reverse_start(nodes, na)
                    && nb.ndx <= nodes[t].ndx {
                        return None;
                    }
            if na.partner > nb.ndx && na.ndx.rem_euclid(3) == nb.ndx.rem_euclid(3) {
                let c = if final_mode { nb.cscore + nb.sscore } else { gcv(na.ndx - 2, nb.ndx, nb, 0) };
                Some((c, None))
            } else {
                None
            }
        }
        // 3: F-stop -> F-start
        (false, true, true, true) => {
            if has_back && na.ndx + 2 < nb.ndx {
                Some((if final_mode { igm(na, nb, st_wt) } else { 0.0 }, None))
            } else {
                None
            }
        }
        // 4: F-stop -> R-stop
        (false, true, false, false) => {
            if !(has_back && na.ndx + 2 < nb.ndx - 2) {
                return None;
            }
            let left = na.ndx + 2;
            let right = nb.ndx - 2;
            let pred_ndx = nodes[na.back().unwrap()].ndx;
            let mut best = 0.0f64;
            let mut kstar: Option<usize> = None;
            let mut best_val = 0.0f64;
            let mut ov_last = 0i64;
            for k in 0..3 {
                let Some(n3i) = nb.star_of(k) else { continue };
                let n3 = &nodes[n3i];
                let ov = left - n3.partner + 3;
                ov_last = ov;
                if !(ov > 0 && ov < MAX_OPP_OVLP && ov < n3.ndx - left && ov < n3.partner - pred_ndx - 2) {
                    continue;
                }
                let mut val = (n3.cscore + n3.sscore) + igm(n3, nb, st_wt);
                if final_mode && ovl.wide() {
                    // the inserted reverse gene overlaps the next reverse gene (stop nb) on the same strand: the same
                    // cost connection 8 charges for this overlap
                    val -= ovl.cost(n3.ndx - nb.ndx + 3);
                }
                if final_mode {
                    if val > best {
                        best = val;
                        best_val = val;
                        kstar = Some(k);
                    }
                } else if gc_score(bias, n3) > best {
                    best = val;
                    kstar = Some(k);
                }
            }
            match kstar {
                Some(k) => {
                    let c = if final_mode {
                        best_val
                    } else {
                        let n3 = &nodes[nb.star_of(k).unwrap()];
                        (right - left + 1 - 2 * ov_last) as f64 * gc_score(bias, n3)
                    };
                    Some((c, Some(k)))
                }
                None => Some((if final_mode { igm(na, nb, st_wt) } else { 0.0 }, None)),
            }
        }
        // 5: R-start -> R-stop
        (true, false, false, false) => {
            if has_back && na.ndx < nb.ndx - 2 {
                Some((if final_mode { igm(na, nb, st_wt) } else { 0.0 }, None))
            } else {
                None
            }
        }
        // 6: R-start -> F-start
        (true, false, true, true) => {
            if has_back && na.ndx < nb.ndx {
                Some((if final_mode { igm(na, nb, st_wt) } else { 0.0 }, None))
            } else {
                None
            }
        }
        // 7: F-stop -> F-stop
        (false, true, false, true) => {
            if !(has_back && nb.partner < na.ndx) {
                return None;
            }
            let n3i = na.star_of(nb.frame())?;
            let n3 = &nodes[n3i];
            // wide overlaps: the downstream gene may not start before the upstream gene (ending at na) starts
            if final_mode && ovl.wide() {
                let up = na.back().map(|p| if nodes[p].is_start() { Some(p) } else { nodes[p].star_of(na.frame()) });
                if let Some(Some(u)) = up
                    && n3.ndx <= nodes[u].ndx {
                        return None;
                    }
            }
            let c = if final_mode {
                (n3.cscore + n3.sscore) + igm(na, n3, st_wt) - ovl.cost(na.ndx - n3.ndx + 3)
            } else {
                gcv(n3.ndx, nb.ndx + 2, n3, 0)
            };
            Some((c, None))
        }
        // 8: R-stop -> R-stop
        (false, false, false, false) => {
            if na.partner <= nb.ndx {
                return None;
            }
            let n3i = nb.star_of(na.frame())?;
            let n3 = &nodes[n3i];
            // wide overlaps: the gene starting at na (ending at n3) may not lie inside the reverse gene that overlaps it
            if final_mode && ovl.wide()
                && let Some(t) = upstream_reverse_start(nodes, na)
                    && n3.ndx <= nodes[t].ndx {
                        return None;
                    }
            let c = if final_mode {
                (n3.cscore + n3.sscore) + igm(n3, nb, st_wt) - ovl.cost(n3.ndx - nb.ndx + 3)
            } else {
                gcv(na.ndx - 2, n3.ndx, n3, 0)
            };
            Some((c, None))
        }
        // 9: F-stop -> R-start
        (false, true, true, false) => {
            if !has_back {
                return None;
            }
            if !(nb.partner - 2 < na.ndx + 2) {
                return None;
            }
            let ov = (na.ndx + 2) - (nb.partner - 2) + 1;
            if ov >= MAX_OPP_OVLP {
                return None;
            }
            let pred_ndx = nodes[na.back().unwrap()].ndx;
            let w = na.ndx - nb.partner + 1;
            if !(w < nb.ndx - na.ndx + 4 && w < nb.partner - 2 - pred_ndx) {
                return None;
            }
            let c = if final_mode {
                fp::madd(-0.15, st_wt, nb.cscore + nb.sscore)
            } else {
                gcv(nb.partner - 2, nb.ndx, nb, ov)
            };
            Some((c, None))
        }
        _ => None,
    }
}

/// Run the DP over all nodes; returns the chain of node indices from first to last (spec 05 §5.3-5.7).
pub fn dprog(nodes: &mut [Node], mode: Mode, bias: &[f64; 3], st_wt: f64) -> Vec<usize> {
    dprog_with(nodes, mode, bias, st_wt, &Overlap::default())
}

/// Node classes of the lookback (start or stop, and strand); `class` gives a node's.
const R_STOP: usize = 0;
const F_STOP: usize = 1;
const R_START: usize = 2;
const F_START: usize = 3;

fn class(n: &Node) -> usize {
    2 * n.is_start() as usize + n.fwd() as usize
}

/// The classes of node that can come right before a node of each class in a gene chain: the connections of `connect`
/// (any other pair is never connected).
const PRECEDING: [&[usize]; 4] = [
    &[F_STOP, R_START, R_STOP], // R-stop: connections 4, 5, 8
    &[F_START, F_STOP],         // F-stop: 1, 7
    &[R_STOP, F_STOP],          // R-start: 2, 9
    &[F_STOP, R_START],         // F-start: 3, 6
];

/// Prodigal's lookback window: the 2 x MAX_NODE_DIST nodes before a node, except that an R-start or F-stop whose ORF
/// reaches back past the window's middle looks back to the start of the sequence (to every start of a long ORF).
fn looks_back_to_start(nodes: &[Node], i: usize) -> bool {
    let nd = &nodes[i];
    let rstart_or_fstop = (nd.is_start() && !nd.fwd()) || (nd.is_stop() && nd.fwd());
    rstart_or_fstop && nodes[i.saturating_sub(MAX_NODE_DIST)].ndx >= nd.partner
}

/// For an F-stop or R-start, the position its predecessors lie beyond (None for the other classes): an F-stop's lie
/// inside its ORF (connections 1 and 7: `partner < ndx`), an R-start's are its own stop (connection 2; another R-stop
/// in its frame is followed by a stop codon before the start) or an F-stop ending at most 3 nt before that stop
/// (connection 9: `partner - 2 < ndx + 2`).
fn predecessors_beyond(nd: &Node) -> Option<i64> {
    match class(nd) {
        F_STOP => Some(nd.partner),
        R_START => Some(nd.partner - 4),
        _ => None,
    }
}

/// Far links: across strands or more than FAR nt apart, the intergenic term (igm) is the constant -0.15 st_wt (0 in
/// Mode::Gc, which scores links 0), so a far predecessor's total is its score plus `far_link`.
const FAR: i64 = 3 * OPER_DIST;

fn far_link(mode: Mode, st_wt: f64) -> f64 {
    if mode == Mode::Final { fp::madd(-0.15, st_wt, 0.0) } else { 0.0 }
}

/// The far predecessors of one kind of connection in a sliding window: an F-start's R-starts (connection 6, all of
/// them), an F-start's F-stops (3) and an R-stop's R-starts (5) more than FAR nt upstream, each with a traceback. Kept in
/// node order with decreasing totals (a node ends the claim of every earlier one whose total is not higher), the first
/// is the highest total and, of equal totals, the last node - what the scan of all of them finds.
#[derive(Default)]
struct FarWindow {
    queue: std::collections::VecDeque<(usize, f64)>,
    /// for connections 3 and 5: the position in the predecessors' class list up to which they have entered
    entered: usize,
}

impl FarWindow {
    fn enter(&mut self, a: usize, total: f64) {
        if total.is_nan() {
            return; // never the best
        }
        while self.queue.back().is_some_and(|b| b.1 <= total) {
            self.queue.pop_back();
        }
        self.queue.push_back((a, total));
    }

    /// The best of those from node `from` on.
    fn best(&mut self, from: usize) -> Option<(usize, f64)> {
        while self.queue.front().is_some_and(|f| f.0 < from) {
            self.queue.pop_front();
        }
        self.queue.front().copied()
    }
}

/// The DP's scores and tracebacks (spec 05 §5.3-5.6): for each node in turn, the best connection from an earlier node
/// in its lookback window. Only the classes of node that can precede it are visited (by class, in node order), for an
/// F-stop or R-start only those beyond its partner bound, and far links come from sliding windows (FarWindow). The best
/// is the highest total and, of equal totals, the last node in node order, as Prodigal's scan of the whole window keeping
/// the last of equal totals; a node with no connection totalling at least 0 keeps score 0 and no traceback.
fn dp_scores(nodes: &mut [Node], mode: Mode, bias: &[f64; 3], st_wt: f64, ovl: &Overlap) {
    for nd in nodes.iter_mut() {
        nd.score = 0.0;
        nd.traceb = None;
        nd.ov_mark = None;
        nd.elim = false;
    }
    record_stars(nodes, mode, st_wt, ovl);
    let mut by_class: [Vec<usize>; 4] = Default::default();
    for (k, nd) in nodes.iter().enumerate() {
        by_class[class(nd)].push(k);
    }
    // per class: how many of its nodes come before node i, and the first of them in the 2 x MAX_NODE_DIST nodes
    // before it (that window only moves forward)
    let mut before = [0usize; 4];
    let mut in_window = [0usize; 4];
    // the last R-stop of each frame so far (an R-stop's R-stop predecessors, below)
    let mut last_rstop: [Option<usize>; 3] = [None; 3];
    let far = far_link(mode, st_wt);
    let (mut far6, mut far3, mut far5) = (FarWindow::default(), FarWindow::default(), FarWindow::default());
    for i in 0..nodes.len() {
        let window = i.saturating_sub(2 * MAX_NODE_DIST);
        let to_start = looks_back_to_start(nodes, i);
        let beyond = predecessors_beyond(&nodes[i]);
        let ci = class(&nodes[i]);
        let mut best: (f64, Option<usize>, Option<usize>) = (0.0, None, None);
        let mut offer = |tot: f64, a: usize, mark: Option<usize>| {
            if tot > best.0 || (tot == best.0 && Some(a) > best.1) {
                best = (tot, Some(a), mark);
            }
        };
        for &k in PRECEDING[ci] {
            let list = &by_class[k];
            let hi = before[k];
            while in_window[k] < hi && list[in_window[k]] < window {
                in_window[k] += 1;
            }
            let floor = if to_start { 0 } else { in_window[k] };
            let mut lo = floor;
            if let Some(p) = beyond {
                // by binary search: a class's nodes are in position order (not a scan back over a long ORF's span for
                // each of its starts)
                lo = floor + list[floor..hi].partition_point(|&a| nodes[a].ndx <= p);
            }
            // far links from their windows; connections 3 and 5 enumerate the near ones below
            let far_window = match (ci, k) {
                (F_START, R_START) => {
                    if let Some((a, tot)) = far6.best(window) {
                        offer(tot, a, None);
                    }
                    continue;
                }
                (F_START, F_STOP) => Some(&mut far3),
                (R_STOP, R_START) => Some(&mut far5),
                _ => None,
            };
            if let Some(w) = far_window {
                let near = nodes[i].ndx - FAR;
                while w.entered < hi && nodes[list[w.entered]].ndx < near {
                    let a = list[w.entered];
                    if nodes[a].back().is_some() {
                        w.enter(a, nodes[a].score + far);
                    }
                    w.entered += 1;
                }
                if let Some((a, tot)) = w.best(window) {
                    offer(tot, a, None);
                }
                lo = lo.max(w.entered);
            }
            // only the predecessors that can connect, the rest of the window left out (an R-start trying every stop of
            // its ORF's span would be quadratic in the length of a reverse ORF). An R-stop's R-stops are the last of
            // each frame before it (connection 8: an earlier one's ORF ends at the next one of its frame); an R-start's
            // R-stop is its own stop (connection 2: another of its frame below it ends the ORF first, one above lies
            // inside it, the other frames fail the frame test), and its F-stops end less than MAX_OPP_OVLP into its ORF
            // (connection 9's overlap). The best does not depend on the order tried (highest total, then last node).
            if ci == R_STOP && k == R_STOP {
                for a in last_rstop.iter().flatten().copied().filter(|&a| a >= window) {
                    if let Some((c, mark)) = connect(nodes, a, i, mode, bias, st_wt, ovl) {
                        offer(nodes[a].score + c, a, mark);
                    }
                }
                continue;
            }
            let top = match (ci, k) {
                (R_START, R_STOP) => lo + list[lo..hi].partition_point(|&a| nodes[a].ndx <= nodes[i].partner),
                (R_START, F_STOP) => lo + list[lo..hi].partition_point(|&a| nodes[a].ndx < nodes[i].partner - 5 + MAX_OPP_OVLP),
                _ => hi,
            };
            for &a in &list[lo..top] {
                if let Some((c, mark)) = connect(nodes, a, i, mode, bias, st_wt, ovl) {
                    offer(nodes[a].score + c, a, mark);
                }
            }
        }
        let (score, back, mark) = best;
        (nodes[i].score, nodes[i].traceb, nodes[i].ov_mark) = (score, back.map(|b| b as u32), mark.map(|m| m as u8));
        if ci == R_START && nodes[i].back().is_some() {
            far6.enter(i, nodes[i].score + far);
        }
        if ci == R_STOP {
            last_rstop[nodes[i].frame()] = Some(i);
        }
        before[ci] += 1;
    }
}

/// The DP with the given same-strand overlap rule (gene finding; Mode::Gc keeps Prodigal's).
pub fn dprog_with(nodes: &mut [Node], mode: Mode, bias: &[f64; 3], st_wt: f64, ovl: &Overlap) -> Vec<usize> {
    let nn = nodes.len();
    dp_scores(nodes, mode, bias, st_wt, ovl);
    // end of the path
    let mut end: Option<usize> = None;
    let mut best = -1.0f64;
    for i in (0..nn).rev() {
        let nd = &nodes[i];
        if ((nd.is_stop() && nd.fwd()) || (nd.is_start() && !nd.fwd()))
            && nd.score > best {
                best = nd.score;
                end = Some(i);
            }
    }
    let Some(end) = end else { return Vec::new() };
    if nodes[end].back().is_none() {
        return Vec::new();
    }
    untangle(nodes, end);
    let mut chain = vec![end];
    let mut cur = end;
    while let Some(b) = nodes[cur].back() {
        chain.push(b);
        cur = b;
    }
    chain.reverse();
    chain
}

/// Genes on the chain segments of a DP run, as Skuld's model counts the calibration decoy: Prodigal's DP reports the
/// segment ending at the best end node, and a stretch with no gene end within the node window restarts the path, so the
/// genes before it are not on the reported chain - on a gene-poor decoy the reported count is a lower bound. The
/// reported segment's genes, then repeatedly those of the best-scoring chain ending before the earliest node counted so
/// far. Segments right of the reported one, and lower-scoring ones between, are not counted, so where a decoy's path
/// breaks the count is still a lower bound and the threshold looser than the target. Skuld's model keeps this count:
/// counting every segment (gene_count_every_segment) made it stricter on 698 of 1,559 development genomes, with fewer
/// decoy calls for more missed genes, not a clear gain.
/// `nodes_dp`: the nodes as dprog_with left them; `chain`: its result.
/// Each chain's genes are counted on a copy of its own nodes, and each segment's end is read from one pass over the
/// nodes (not by copying the whole node list per segment and rescanning the prefix): untangling a chain rewrites only
/// nodes on it, so the nodes left of every counted chain are as the DP left them.
pub fn gene_count_all_segments(nodes_dp: &[Node], chain: &[usize], st_wt: f64) -> usize {
    let nn = nodes_dp.len();
    let mut all = chain_gene_count(nodes_dp, chain, st_wt);
    // the end node the scan below [0, i) once found: the highest score above 0, ties to the highest index
    let mut end_before: Vec<Option<usize>> = vec![None; nn + 1];
    for i in 0..nn {
        let nd = &nodes_dp[i];
        let end = ((nd.is_stop() && nd.fwd()) || (nd.is_start() && !nd.fwd())) && nd.back().is_some() && nd.score > 0.0;
        end_before[i + 1] = if end && end_before[i].is_none_or(|b| nd.score >= nodes_dp[b].score) { Some(i) } else { end_before[i] };
    }
    let mut nodes = nodes_dp.to_vec();
    let mut first = chain.iter().copied().min().unwrap_or(nn);
    while let Some(e) = end_before[first] {
        untangle(&mut nodes, e);
        let mut ch = vec![e];
        let mut cur = e;
        while let Some(b) = nodes[cur].back() {
            ch.push(b);
            cur = b;
        }
        ch.reverse();
        all += chain_gene_count(&nodes, &ch, st_wt);
        first = ch.iter().copied().min().unwrap_or(0);
    }
    all
}

/// The genes of one chain after the intergenic modifiers and elimination, counted on a copy of the chain's own nodes:
/// modifiers_and_elimination and gene_list read and write only the chain's nodes, and a chain holds each node once.
fn chain_gene_count(nodes: &[Node], ch: &[usize], st_wt: f64) -> usize {
    let mut own: Vec<Node> = ch.iter().map(|&i| nodes[i].clone()).collect();
    let idx: Vec<usize> = (0..own.len()).collect();
    modifiers_and_elimination(&mut own, &idx, st_wt);
    gene_list(&own, &idx).len()
}

/// Genes on every chain segment of a DP run, each counted once (for the tests):
/// gene_count_all_segments counts the reported segment and then only the running maxima to its left, so it misses
/// segments to the right of the reported one, and lower ones between. Here: the reported chain, then in each stretch
/// left or right of a counted chain the best chain lying wholly inside it (the best end, as dprog_with chooses it,
/// among those whose path's first node is in the stretch), and so on. A node's path is followed through the tracebacks
/// as the DP left them (they point to earlier nodes; the reported chain is untangled already). A chain's genes are
/// counted on a copy of its own nodes, not of the whole node list.
#[cfg(test)]
pub fn gene_count_every_segment(nodes_dp: &[Node], chain: &[usize], st_wt: f64) -> usize {
    let nn = nodes_dp.len();
    let (Some(&first), Some(&last)) = (chain.first(), chain.last()) else { return 0 };
    let mut nodes = nodes_dp.to_vec();
    let mut root = vec![0usize; nn];
    for i in 0..nn {
        root[i] = nodes[i].back().map_or(i, |p| root[p]);
    }
    let genes = |nodes: &[Node], ch: &[usize]| chain_gene_count(nodes, ch, st_wt);
    let mut all = genes(&nodes, chain);
    let mut stretches = vec![(0usize, first), (last + 1, nn)];
    while let Some((lo, hi)) = stretches.pop() {
        let mut end = None;
        let mut best = 0.0f64;
        for i in (lo..hi).rev() {
            let nd = &nodes[i];
            if ((nd.is_stop() && nd.fwd()) || (nd.is_start() && !nd.fwd())) && nd.back().is_some() && root[i] >= lo && nd.score > best {
                best = nd.score;
                end = Some(i);
            }
        }
        let Some(e) = end else { continue };
        untangle(&mut nodes, e);
        let mut ch = vec![e];
        let mut cur = e;
        while let Some(b) = nodes[cur].back() {
            ch.push(b);
            cur = b;
        }
        ch.reverse();
        all += genes(&nodes, &ch);
        stretches.push((lo, ch[0]));
        stretches.push((e + 1, hi));
    }
    all
}

/// The reverse stop at `ndx`, searched downward from `from` (the stop of a reverse start). It is the reverse stop
/// itself that is tested for, not any node at `ndx` (that would find the stop only because reverse nodes sort after
/// forward ones at the same position).
fn find_down(nodes: &[Node], from: usize, ndx: i64) -> usize {
    let mut j = from as i64;
    while j >= 0 {
        let nd = &nodes[j as usize];
        if nd.ndx == ndx && nd.is_stop() && !nd.fwd() {
            return j as usize;
        }
        j -= 1;
    }
    panic!("traceback: partner node not found");
}

/// Traceback rewriting (spec 05 §5.7).
fn untangle(nodes: &mut [Node], end: usize) {
    // pass 1: triple overlaps
    let mut p = end;
    while let Some(q) = nodes[p].back() {
        let (pn, qn) = (&nodes[p], &nodes[q]);
        if pn.is_stop() && !pn.fwd() && qn.is_stop() && qn.fwd() && pn.ndx > qn.ndx
            && let Some(k) = pn.mark() {
                let t = pn.star_of(k).expect("overlap mark without star");
                let u = find_down(nodes, t, nodes[t].partner);
                nodes[p].traceb = Some(t as u32);
                nodes[t].traceb = Some(u as u32);
                nodes[u].ov_mark = None;
                nodes[u].traceb = Some(q as u32);
            }
        match nodes[p].back() {
            Some(np) => p = np,
            None => break,
        }
    }
    // pass 2: simple overlaps (the node inserted between p and q found first, then linked, without cloning whole nodes)
    let mut p = end;
    while let Some(q) = nodes[p].back() {
        let (pn, qn) = (&nodes[p], &nodes[q]);
        let inserted = if pn.is_start() && !pn.fwd() && qn.is_stop() && qn.fwd() {
            Some(find_down(nodes, p, pn.partner))
        } else if pn.is_stop() && pn.fwd() && qn.is_stop() && qn.fwd() {
            Some(qn.star_of(pn.frame()).expect("type 7 without star"))
        } else if pn.is_stop() && !pn.fwd() && qn.is_stop() && !qn.fwd() {
            Some(pn.star_of(qn.frame()).expect("type 8 without star"))
        } else {
            None
        };
        if let Some(t) = inserted {
            nodes[p].traceb = Some(t as u32);
            nodes[t].traceb = Some(q as u32);
        }
        match nodes[p].back() {
            Some(np) => p = np,
            None => break,
        }
    }
}

/// Intergenic modifiers and elimination (spec 05 §5.8).
pub fn modifiers_and_elimination(nodes: &mut [Node], chain: &[usize], st_wt: f64) {
    for w in chain.windows(2) {
        let (p, q) = (w[0], w[1]);
        if nodes[p].is_stop() && nodes[p].fwd() {
            let m = igm(&nodes[p], &nodes[q], st_wt);
            nodes[q].sscore += m;
        } else if nodes[p].is_start() && !nodes[p].fwd() {
            let m = igm(&nodes[p], &nodes[q], st_wt);
            nodes[p].sscore += m;
        }
    }
    for (k, &p) in chain.iter().enumerate() {
        let nd = &nodes[p];
        if nd.is_start() && nd.fwd() && nd.cscore + nd.sscore < 0.0 {
            nodes[p].elim = true;
            if let Some(&q) = chain.get(k + 1) {
                nodes[q].elim = true;
            }
        } else if nd.is_stop() && !nd.fwd()
            && let Some(&q) = chain.get(k + 1)
                && nodes[q].cscore + nodes[q].sscore < 0.0 {
                    nodes[p].elim = true;
                    nodes[q].elim = true;
                }
    }
}

#[derive(Debug, Clone)]
pub struct Gene {
    pub begin: i64,
    pub end: i64,
    pub start: usize,
    pub stop: usize,
}

/// Gene list (spec 05 §5.9).
pub fn gene_list(nodes: &[Node], chain: &[usize]) -> Vec<Gene> {
    let mut out = Vec::new();
    let (mut begin, mut start, mut stop) = (0i64, 0usize, 0usize);
    for &p in chain {
        let nd = &nodes[p];
        if nd.elim {
            continue;
        }
        match (nd.is_start(), nd.fwd()) {
            (true, true) => {
                begin = nd.ndx + 1;
                start = p;
            }
            (false, false) => {
                begin = nd.ndx - 1;
                stop = p;
            }
            (false, true) => {
                out.push(Gene { begin, end: nd.ndx + 3, start, stop: p });
            }
            (true, false) => {
                out.push(Gene { begin, end: nd.ndx + 1, start: p, stop });
            }
        }
        if out.len() >= 30_000 {
            eprintln!("Warning: Max number of genes per sequence exceeded (30000).");
            break;
        }
    }
    out
}

/// Final start tweak (spec 05 §5.10).
pub fn tweak_starts(nodes: &[Node], genes: &mut [Gene], st_wt: f64) {
    tweak_starts_with(nodes, genes, st_wt, &Overlap::default())
}

/// The start tweak under the given same-strand overlap rule: alternative starts within its window, each paying its
/// overlap cost (the current start too), and none before the start of the same-strand gene it overlaps.
pub fn tweak_starts_with(nodes: &[Node], genes: &mut [Gene], st_wt: f64, ovl: &Overlap) {
    let nn = nodes.len() as i64;
    let ng = genes.len();
    for i in 0..ng {
        let oi = genes[i].start;
        let o = &nodes[oi];
        let sc = o.sscore + o.cscore;
        let mut igm0 = 0.0f64;
        // the same-strand overlap cost included in igm0 (0 under Prodigal's rule)
        let mut c_o = 0.0f64;
        if i > 0 && o.fwd() {
            let prev = &genes[i - 1];
            if nodes[prev.start].fwd() {
                c_o = ovl.cost(nodes[prev.stop].ndx - o.ndx + 3);
                igm0 = igm(&nodes[prev.stop], o, st_wt) - c_o;
            } else {
                igm0 = igm(&nodes[prev.start], o, st_wt);
            }
        }
        if i + 1 < ng && !o.fwd() {
            let next = &genes[i + 1];
            if nodes[next.start].fwd() {
                igm0 = igm(o, &nodes[next.start], st_wt);
            } else {
                c_o = ovl.cost(o.ndx - nodes[next.stop].ndx + 3);
                igm0 = igm(o, &nodes[next.stop], st_wt) - c_o;
            }
        }
        // slots: (node, v, t, the overlap cost included in t)
        let mut slots: [Option<(usize, f64, f64, f64)>; 2] = [None, None];
        for j in (oi as i64 - 100)..(oi as i64 + 100) {
            if j < 0 || j >= nn || j == oi as i64 {
                continue;
            }
            let ju = j as usize;
            let alt = &nodes[ju];
            if !alt.is_start() || alt.partner != o.partner {
                continue;
            }
            let mut t = 0.0f64;
            let mut c_alt = 0.0f64;
            // wide overlaps: the other neighbour may not end up containing this gene either
            if ovl.wide() {
                if alt.fwd() && i + 1 < ng && nodes[genes[i + 1].start].fwd() && alt.ndx >= nodes[genes[i + 1].start].ndx {
                    continue;
                }
                if !alt.fwd() && i > 0 && !nodes[genes[i - 1].start].fwd() && alt.ndx <= nodes[genes[i - 1].start].ndx {
                    continue;
                }
            }
            // the tail-to-tail rule of connection 9 with the opposite-strand neighbour: the overlap w = forward stop -
            // reverse stop + 1 shorter than the forward gene's part before the reverse stop and than the reverse gene's
            // part after the forward stop
            if ovl.opp_guard {
                if alt.fwd() && i + 1 < ng && !nodes[genes[i + 1].start].fwd() {
                    let (tf, tr) = (nodes[genes[i].stop].ndx, nodes[genes[i + 1].stop].ndx);
                    if tr - 2 < tf + 2 && tf - tr + 1 >= tr - 2 - alt.ndx {
                        continue;
                    }
                }
                if !alt.fwd() && i > 0 && nodes[genes[i - 1].start].fwd() {
                    let (tf, tr) = (nodes[genes[i - 1].stop].ndx, nodes[genes[i].stop].ndx);
                    if tr - 2 < tf + 2 && tf - tr + 1 >= alt.ndx - tf + 4 {
                        continue;
                    }
                }
            }
            if i > 0 && alt.fwd() {
                let prev = &genes[i - 1];
                if nodes[prev.start].fwd() {
                    if nodes[prev.stop].ndx - alt.ndx > ovl.max_same || (ovl.wide() && alt.ndx <= nodes[prev.start].ndx) {
                        continue;
                    }
                    c_alt = ovl.cost(nodes[prev.stop].ndx - alt.ndx + 3);
                    t = igm(&nodes[prev.stop], alt, st_wt) - c_alt;
                } else {
                    if nodes[prev.start].ndx - alt.ndx >= 0 {
                        continue;
                    }
                    t = igm(&nodes[prev.start], alt, st_wt);
                }
            }
            if i + 1 < ng && !alt.fwd() {
                let next = &genes[i + 1];
                if nodes[next.start].fwd() {
                    if alt.ndx - nodes[next.start].ndx >= 0 {
                        continue;
                    }
                    t = igm(alt, &nodes[next.start], st_wt);
                } else {
                    if alt.ndx - nodes[next.stop].ndx > ovl.max_same || (ovl.wide() && alt.ndx >= nodes[next.start].ndx) {
                        continue;
                    }
                    c_alt = ovl.cost(alt.ndx - nodes[next.stop].ndx + 3);
                    t = igm(alt, &nodes[next.stop], st_wt) - c_alt;
                }
            }
            let v = alt.cscore + alt.sscore;
            match slots[0] {
                None => slots[0] = Some((ju, v, t, c_alt)),
                Some((_, v0, _, _)) if v + t > v0 => {
                    slots[1] = slots[0];
                    slots[0] = Some((ju, v, t, c_alt));
                }
                _ => match slots[1] {
                    None => slots[1] = Some((ju, v, t, c_alt)),
                    Some((_, v1, _, _)) if v + t > v1 => slots[1] = Some((ju, v, t, c_alt)),
                    _ => {}
                },
            }
        }
        let mut chosen: Option<(usize, f64)> = None;
        for slot in slots.iter().flatten() {
            let (mi, mut v, t, c_alt) = *slot;
            let m = &nodes[mi];
            if m.tscore < o.tscore
                && v - m.tscore >= (sc - o.tscore) + st_wt
                && m.rscore > o.rscore
                && m.uscore > o.uscore
                && m.cscore > o.cscore
                && (m.ndx - o.ndx).abs() > 15
            {
                v += o.tscore - m.tscore;
            } else if (m.ndx - o.ndx).abs() <= 15 && m.rscore + m.tscore > o.rscore + o.tscore && !o.edge && !m.edge {
                if o.cscore > m.cscore {
                    v += o.cscore - m.cscore;
                }
                if o.uscore > m.uscore {
                    v += o.uscore - m.uscore;
                }
                // compensate the intergenic modifiers only: each start keeps its own overlap cost (with Prodigal's rule
                // both costs are 0 and this is Prodigal's rule B)
                let (i0, ia) = (igm0 + c_o, t + c_alt);
                if i0 > ia {
                    v += i0 - ia;
                }
            } else {
                v = -1000.0;
            }
            let total = v + t;
            match chosen {
                None => {
                    if total > sc + igm0 {
                        chosen = Some((mi, total));
                    }
                }
                Some((_, ct)) => {
                    if total > ct {
                        chosen = Some((mi, total));
                    }
                }
            }
        }
        if let Some((mi, _)) = chosen {
            let m = &nodes[mi];
            genes[i].start = mi;
            if m.fwd() {
                genes[i].begin = m.ndx + 1;
            } else {
                genes[i].end = m.ndx + 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node;
    use crate::seq::Seq;

    /// Prodigal's scan, the reference for the class-wise lookback: every node of the lookback window in node order,
    /// keeping the last of equal totals.
    fn dp_scores_full_scan(nodes: &mut [Node], mode: Mode, bias: &[f64; 3], st_wt: f64, ovl: &Overlap) {
        for nd in nodes.iter_mut() {
            nd.score = 0.0;
            nd.traceb = None;
            nd.ov_mark = None;
            nd.elim = false;
        }
        record_stars(nodes, mode, st_wt, ovl);
        for i in 0..nodes.len() {
            let m = i.saturating_sub(MAX_NODE_DIST);
            let b_is_rstart_or_fstop = (nodes[i].is_start() && !nodes[i].fwd()) || (nodes[i].is_stop() && nodes[i].fwd());
            let from = if b_is_rstart_or_fstop && nodes[m].ndx >= nodes[i].partner {
                0
            } else { m.saturating_sub(MAX_NODE_DIST) };
            for a in from..i {
                if let Some((c, mark)) = connect(nodes, a, i, mode, bias, st_wt, ovl) {
                    let tot = nodes[a].score + c;
                    if tot >= nodes[i].score {
                        nodes[i].score = tot;
                        nodes[i].traceb = Some(a as u32);
                        nodes[i].ov_mark = mark.map(|m| m as u8);
                    }
                }
            }
        }
    }

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        /// A multiple of `step` in [lo, hi): coarse values, so that equal totals are common.
        fn coarse(&mut self, lo: f64, hi: f64, step: f64) -> f64 {
            let n = ((hi - lo) / step) as u64;
            lo + step * (self.next() % n) as f64
        }
    }

    /// Random DNA of the given GC content with stretches of long ORFs (up to 18 kb, either strand), so that some
    /// R-starts and F-stops look back to the start of the sequence.
    fn sequence(rng: &mut Lcg, len: usize, gc: f64) -> Seq {
        let base = |rng: &mut Lcg| {
            let r = (rng.next() % 1000) as f64 / 1000.0;
            if r < gc / 2.0 { 1 } else if r < gc { 2 } else if r < (1.0 + gc) / 2.0 { 0 } else { 3 }
        };
        let mut s: Vec<u8> = Vec::with_capacity(len);
        while s.len() < len {
            if rng.next().is_multiple_of(4) {
                // an ORF: ATG, codons without a stop, TAA; on the reverse strand as its reverse complement
                let mut orf = vec![0u8, 3, 1];
                for _ in 0..(100 + rng.next() % 6000) {
                    loop {
                        let c = [base(rng), base(rng), base(rng)];
                        let stop = c[0] == 3 && ((c[1] == 0 && (c[2] == 0 || c[2] == 1)) || (c[1] == 1 && c[2] == 0));
                        if !stop {
                            orf.extend_from_slice(&c);
                            break;
                        }
                    }
                }
                orf.extend_from_slice(&[3, 0, 0]);
                if rng.next().is_multiple_of(2) {
                    orf = orf.iter().rev().map(|&b| 3 - b).collect();
                }
                s.extend_from_slice(&orf);
            } else {
                for _ in 0..(rng.next() % 3000) {
                    s.push(base(rng));
                }
            }
        }
        Seq::from_codes(s)
    }

    /// The class-wise lookback gives every node the same score (to the bit), traceback and overlap mark as the scan of
    /// the whole window, in both modes and under both overlap rules, on sequences with many equal totals.
    #[test]
    fn lookback_by_class_is_the_full_scan() {
        let mut rng = Lcg(2026);
        let wide = Overlap { max_same: 200, pen: 0.05, base: 10.0, opp_guard: true };
        let (mut checked, mut long) = (0, 0);
        for (len, gc) in [(200_000, 0.5), (300_000, 0.68), (150_000, 0.3)] {
            let seq = sequence(&mut rng, len, gc);
            let mut nodes = node::create_nodes(&seq, 11, false);
            for nd in nodes.iter_mut() {
                nd.cscore = rng.coarse(-6.0, 12.0, 0.25);
                nd.sscore = rng.coarse(-4.0, 4.0, 0.25);
                nd.rscore = rng.coarse(-2.0, 1.0, 0.5);
                nd.uscore = rng.coarse(-2.0, 1.0, 0.5);
                nd.gc_score = [rng.coarse(-1.0, 1.0, 0.125), rng.coarse(-1.0, 1.0, 0.125), rng.coarse(-1.0, 1.0, 0.125)];
            }
            long += (0..nodes.len()).filter(|&i| i >= 2 * MAX_NODE_DIST && looks_back_to_start(&nodes, i)).count();
            for (mode, ovl, st_wt) in [(Mode::Gc, Overlap::default(), 4.35), (Mode::Final, Overlap::default(), 4.35), (Mode::Final, Overlap::default(), 4.0), (Mode::Final, wide, 4.0), (Mode::Final, wide, 4.35)] {
                let bias = [1.25, 0.5, 2.0];
                let mut x = nodes.clone();
                let mut y = nodes.clone();
                dp_scores(&mut x, mode, &bias, st_wt, &ovl);
                dp_scores_full_scan(&mut y, mode, &bias, st_wt, &ovl);
                for (p, q) in x.iter().zip(&y) {
                    assert_eq!((p.score.to_bits(), p.traceb, p.ov_mark), (q.score.to_bits(), q.traceb, q.ov_mark));
                }
                checked += x.iter().filter(|n| n.back().is_some()).count();
            }
        }
        assert!(checked > 100_000 && long > 20, "{checked} nodes with a traceback, {long} looking back to the start");
    }

    /// Genes counted on every chain segment once: three stretches of genes kept apart by stretches whose starts never
    /// join a path (more nodes than the DP's window), the first with the best total. The reported chain is the first
    /// stretch's, and gene_count_all_segments, which looks only left of it, counts that one; every segment is all
    /// three, each as the DP finds it with the other stretches' starts left out.
    #[test]
    fn every_segment_counted_once() {
        let mut rng = Lcg(77);
        let seq = sequence(&mut rng, 600_000, 0.5);
        let n = seq.len() as i64;
        let stretch = |x: i64| [(0, 10), (40, 50), (80, 90)].iter().position(|&(a, b)| x >= a * n / 100 && x < b * n / 100);
        let mut nodes = node::create_nodes(&seq, 11, false);
        for nd in nodes.iter_mut() {
            (nd.rscore, nd.uscore) = (0.0, 0.0);
            if nd.is_start() {
                nd.cscore = match stretch(nd.ndx) {
                    Some(r) => rng.coarse(0.0, 12.0, 0.25) * [3.0, 1.0, 1.5][r],
                    // (a path pays any finite penalty once its total is large enough: these starts are out)
                    None => -1e9,
                };
                nd.sscore = rng.coarse(-1.0, 1.0, 0.25);
            }
        }
        let (st_wt, ovl) = (4.35, Overlap::default());
        let run = |keep: Option<usize>| {
            let mut x = nodes.clone();
            if let Some(r) = keep {
                for nd in x.iter_mut().filter(|nd| nd.is_start() && stretch(nd.ndx) != Some(r)) {
                    nd.cscore = -1e9;
                }
            }
            let chain = dprog_with(&mut x, Mode::Final, &[1.0; 3], st_wt, &ovl);
            let mut y = x.clone();
            modifiers_and_elimination(&mut y, &chain, st_wt);
            (gene_list(&y, &chain).len(), gene_count_all_segments(&x, &chain, st_wt), gene_count_every_segment(&x, &chain, st_wt))
        };
        let (reported, old, every) = run(None);
        let alone: Vec<(usize, usize, usize)> = (0..3).map(|r| run(Some(r))).collect();
        // one segment per stretch: alone, its reported chain is all of it
        assert!(alone.iter().all(|a| a.0 == a.2 && a.0 > 20), "{alone:?}");
        assert_eq!(every, alone.iter().map(|a| a.0).sum::<usize>());
        assert_eq!((reported, old), (alone[0].0, alone[0].0));
    }

    /// gene_count_all_segments done the slow way (the whole node list copied per segment, the prefix rescanned for each
    /// segment's end): the reference the faster count must match.
    fn all_segments_reference(nodes_dp: &[Node], chain: &[usize], st_wt: f64) -> usize {
        let mut nodes = nodes_dp.to_vec();
        let mut y = nodes.clone();
        modifiers_and_elimination(&mut y, chain, st_wt);
        let mut all = gene_list(&y, chain).len();
        let mut first = chain.iter().copied().min().unwrap_or(nodes.len());
        loop {
            let mut end = None;
            let mut best = 0.0f64;
            for i in (0..first).rev() {
                let nd = &nodes[i];
                if ((nd.is_stop() && nd.fwd()) || (nd.is_start() && !nd.fwd())) && nd.back().is_some() && nd.score > best {
                    best = nd.score;
                    end = Some(i);
                }
            }
            let Some(e) = end else { break };
            untangle(&mut nodes, e);
            let mut ch = vec![e];
            let mut cur = e;
            while let Some(b) = nodes[cur].back() {
                ch.push(b);
                cur = b;
            }
            ch.reverse();
            let mut z = nodes.clone();
            modifiers_and_elimination(&mut z, &ch, st_wt);
            all += gene_list(&z, &ch).len();
            first = ch.iter().copied().min().unwrap_or(0);
        }
        all
    }

    #[test]
    fn all_segments_count_unchanged() {
        // DP runs whose paths break into four to seven segments of scaled scores (genes kept apart by starts no path
        // takes), coarse values so that equal totals occur, negative genes so that elimination acts
        let (st_wt, ovl) = (4.35, Overlap::default());
        let mut more = 0;
        for seed in 0..12u64 {
            let mut rng = Lcg(1000 + seed);
            let seq = sequence(&mut rng, 300_000, 0.35 + 0.03 * seed as f64);
            let n = seq.len() as i64;
            let k = 4 + (rng.next() % 4) as i64;
            let stretches: Vec<(i64, i64, f64)> = (0..k)
                .map(|j| {
                    let a = j * n / k + (rng.next() % (n / (4 * k)) as u64) as i64;
                    (a, a + n / (3 * k), rng.coarse(0.5, 3.0, 0.5))
                })
                .collect();
            let mut nodes = node::create_nodes(&seq, 11, false);
            for nd in nodes.iter_mut() {
                (nd.rscore, nd.uscore) = (0.0, 0.0);
                if nd.is_start() {
                    nd.cscore = match stretches.iter().find(|s| nd.ndx >= s.0 && nd.ndx < s.1) {
                        Some(s) => rng.coarse(-4.0, 12.0, 0.25) * s.2,
                        None => -1e9,
                    };
                    nd.sscore = rng.coarse(-1.0, 1.0, 0.25);
                }
            }
            let chain = dprog_with(&mut nodes, Mode::Final, &[1.0; 3], st_wt, &ovl);
            let count = gene_count_all_segments(&nodes, &chain, st_wt);
            assert_eq!(count, all_segments_reference(&nodes, &chain, st_wt), "seed {seed}");
            more += (count > chain_gene_count(&nodes, &chain, st_wt)) as usize;
        }
        // segments beyond the reported one were counted
        assert!(more > 6, "{more}");
    }
}

