//! Output formats (spec 06): GFF3, protein FASTA, start file.

use crate::dp::Gene;
use crate::node::Node;
use crate::params::Params;
use crate::sd;
use crate::seq::{codon, Record};
use crate::tables;
use std::io::{self, Write};

/// Skuld's names in the output: the GFF's source column, the version in its model lines and the start file, and a
/// header line with Skuld's version, the gene model and the options that set the calls. With Prodigal's model the
/// files are otherwise as Prodigal 2.6.3 writes them.
pub struct Tag {
    pub source: String,
    pub version: String,
    pub header: String,
}

/// (motif, spacer) strings of a start (spec 06 intro).
pub fn rbs_strings(nd: &Node, p: &Params) -> (String, String) {
    let r1 = p.rbs_wt[nd.rbs[0] as usize] * p.st_wt;
    let r2 = p.rbs_wt[nd.rbs[1] as usize] * p.st_wt;
    let bin_strings = |b: usize| {
        let (m, s) = sd::BIN_LABELS[b];
        (m.to_string(), s.to_string())
    };
    if p.uses_sd {
        return bin_strings(if r1 > r2 { nd.rbs[0] } else { nd.rbs[1] } as usize);
    }
    let ms = nd.mot.score * p.st_wt;
    if p.no_mot > -0.5 && r1 > r2 && r1 > ms {
        bin_strings(nd.rbs[0] as usize)
    } else if p.no_mot > -0.5 && r2 >= r1 && r2 > ms {
        bin_strings(nd.rbs[1] as usize)
    } else if nd.mot.len == 0 {
        ("None".to_string(), "None".to_string())
    } else {
        (sd::word_text(nd.mot.index as usize, nd.mot.len as usize), format!("{}bp", nd.mot.spacer))
    }
}

fn start_type_str(nd: &Node) -> &'static str {
    if nd.edge {
        "Edge"
    } else {
        ["ATG", "GTG", "TTG"][nd.typ as usize]
    }
}

pub fn conf(score: f64, st_wt: f64) -> f64 {
    let x = score / st_wt;
    let mut c = if x < 41.0 {
        let e = x.exp();
        (e / (e + 1.0)) * 100.0
    } else {
        99.99
    };
    if c <= 50.00 {
        c = 50.00;
    }
    c
}

fn partial(nodes: &[Node], g: &Gene) -> String {
    let s = &nodes[g.start];
    let t = &nodes[g.stop];
    let l = (s.fwd() && s.edge) || (!s.fwd() && t.edge);
    let r = (s.fwd() && t.edge) || (!s.fwd() && s.edge);
    format!("{}{}", l as u8, r as u8)
}

fn gene_data(nodes: &[Node], g: &Gene, rec_no: usize, gene_no: usize, p: &Params) -> String {
    let s = &nodes[g.start];
    let (m, sp) = rbs_strings(s, p);
    format!(
        "ID={}_{};partial={};start_type={};rbs_motif={};rbs_spacer={};gc_cont={:.3}",
        rec_no, gene_no, partial(nodes, g), start_type_str(s), m, sp, s.gc_cont
    )
}

fn score_data(nodes: &[Node], g: &Gene, p: &Params) -> String {
    let s = &nodes[g.start];
    let score = s.cscore + s.sscore;
    format!(
        "conf={:.2};score={:.2};cscore={:.2};sscore={:.2};rscore={:.2};uscore={:.2};tscore={:.2};",
        conf(score, p.st_wt), score, s.cscore, s.sscore, s.rscore, s.uscore, s.tscore
    )
}

/// GFF3 as Prodigal writes it; `probs` (Skuld's model and metagenome mode) adds each gene's posterior probabilities
/// (p_orf: the ORF is a gene; p_start: its start, given the ORF) after Prodigal's attributes; `homology` (the ribosomal
/// rescue) the name of the profile that rescued its ORF.
#[allow(clippy::too_many_arguments)]
pub fn write_gff<W: Write>(
    w: &mut W,
    rec: &Record,
    rec_no: usize,
    nodes: &[Node],
    genes: &[Gene],
    p: &Params,
    probs: Option<&[(f64, f64)]>,
    homology: Option<&[Option<&str>]>,
    tag: &Tag,
) -> io::Result<()> {
    if rec_no == 1 {
        writeln!(w, "##gff-version  3")?;
        writeln!(w, "{}", tag.header)?;
    }
    write!(w, "# Sequence Data: seqnum={};seqlen={};seqhdr=\"", rec_no, rec.seq.len())?;
    w.write_all(&rec.header)?;
    writeln!(w, "\"")?;
    writeln!(
        w,
        "# Model Data: version={};run_type=Single;model=\"Ab initio\";gc_cont={:.2};transl_table={};uses_sd={}",
        tag.version, p.gc * 100.0, p.table, p.uses_sd as u8
    )?;
    let source = tag.source.as_str();
    for (k, g) in genes.iter().enumerate() {
        let s = &nodes[g.start];
        w.write_all(&rec.short_raw)?;
        write!(
            w,
            "\t{}\tCDS\t{}\t{}\t{:.1}\t{}\t0\t{};{}",
            source, g.begin, g.end, s.cscore + s.sscore,
            if s.fwd() { '+' } else { '-' },
            gene_data(nodes, g, rec_no, k + 1, p), score_data(nodes, g, p)
        )?;
        if let Some(pr) = probs {
            write!(w, "p_orf={:.4};p_start={:.4};", pr[k].0, pr[k].1)?;
        }
        if let Some(Some(name)) = homology.map(|h| h[k]) {
            write!(w, "homology={name};")?;
        }
        writeln!(w)?;
    }
    Ok(())
}

pub fn write_proteins<W: Write>(w: &mut W, rec: &Record, rec_no: usize, nodes: &[Node], genes: &[Gene], p: &Params) -> io::Result<()> {
    let n = rec.seq.len() as i64;
    for (k, g) in genes.iter().enumerate() {
        let s = &nodes[g.start];
        w.write_all(b">")?;
        w.write_all(&rec.short_raw)?;
        writeln!(w, "_{} # {} # {} # {} # {}", k + 1, g.begin, g.end, if s.fwd() { 1 } else { -1 }, gene_data(nodes, g, rec_no, k + 1, p))?;
        let (arr, from, to) = if s.fwd() {
            (&rec.seq.fwd, g.begin - 1, g.end - 1)
        } else {
            (&rec.seq.rev, n - g.end, n - g.begin)
        };
        let mut prot = Vec::new();
        let mut pos = from;
        while pos + 2 <= to {
            let fwd_positions = |q: i64| if s.fwd() { q } else { n - 1 - q };
            let unk = (0..3).any(|t| rec.seq.unknown[fwd_positions(pos + t) as usize]);
            let aa = if unk {
                b'X'
            } else {
                tables::translate(p.table, codon(arr, pos as usize), pos == from && !s.edge)
            };
            prot.push(aa);
            pos += 3;
        }
        for chunk in prot.chunks(60) {
            w.write_all(chunk)?;
            writeln!(w)?;
        }
    }
    Ok(())
}

/// The genes' DNA (-d): each gene's bases from its first to its last (the stop codon included), on its own strand, under
/// the same header as its protein (-a); a letter other than A, C, G or T is written as N. 70 bases per line.
pub fn write_genes_dna<W: Write>(w: &mut W, rec: &Record, rec_no: usize, nodes: &[Node], genes: &[Gene], p: &Params) -> io::Result<()> {
    const LETTER: [u8; 4] = *b"AGCT";
    let n = rec.seq.len() as i64;
    for (k, g) in genes.iter().enumerate() {
        let s = &nodes[g.start];
        w.write_all(b">")?;
        w.write_all(&rec.short_raw)?;
        writeln!(w, "_{} # {} # {} # {} # {}", k + 1, g.begin, g.end, if s.fwd() { 1 } else { -1 }, gene_data(nodes, g, rec_no, k + 1, p))?;
        // forward: positions begin-1..=end-1 of the forward strand; reverse: the same bases read on the reverse strand,
        // whose position q is the forward strand's n-1-q
        let dna: Vec<u8> = if s.fwd() {
            (g.begin - 1..g.end).map(|q| if rec.seq.unknown[q as usize] { b'N' } else { LETTER[rec.seq.fwd[q as usize] as usize] }).collect()
        } else {
            (n - g.end..n - g.begin + 1)
                .map(|q| if rec.seq.unknown[(n - 1 - q) as usize] { b'N' } else { LETTER[rec.seq.rev[q as usize] as usize] })
                .collect()
        };
        for chunk in dna.chunks(70) {
            w.write_all(chunk)?;
            writeln!(w)?;
        }
    }
    Ok(())
}

pub fn write_starts<W: Write>(w: &mut W, rec: &Record, rec_no: usize, nodes: &[Node], p: &Params, tag: &Tag) -> io::Result<()> {
    write!(w, "# Sequence Data: seqnum={};seqlen={};seqhdr=\"", rec_no, rec.seq.len())?;
    w.write_all(&rec.header)?;
    writeln!(w, "\"")?;
    writeln!(
        w,
        "# Run Data: version={};run_type=Single;model=\"Ab initio\";gc_cont={:.2};transl_table={};uses_sd={}",
        tag.version, p.gc * 100.0, p.table, p.uses_sd as u8
    )?;
    writeln!(w)?;
    writeln!(w, "Beg\tEnd\tStd\tTotal\tCodPot\tStrtSc\tCodon\tRBSMot\tSpacer\tRBSScr\tUpsScr\tTypeScr\tGCCont")?;
    let mut idx: Vec<usize> = (0..nodes.len()).filter(|&i| nodes[i].is_start()).collect();
    idx.sort_by(|&a, &b| {
        let (x, y) = (&nodes[a], &nodes[b]);
        x.partner.cmp(&y.partner).then(y.strand.cmp(&x.strand)).then(x.ndx.cmp(&y.ndx))
    });
    let mut last: Option<(i64, i8)> = None;
    for &i in &idx {
        let nd = &nodes[i];
        if last != Some((nd.partner, nd.strand)) {
            writeln!(w)?;
            last = Some((nd.partner, nd.strand));
        }
        let (b, e) = if nd.fwd() { (nd.ndx + 1, nd.partner + 3) } else { (nd.partner - 1, nd.ndx + 1) };
        let (m, sp) = rbs_strings(nd, p);
        writeln!(
            w,
            "{}\t{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{}\t{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{:.3}",
            b, e, if nd.fwd() { '+' } else { '-' }, nd.cscore + nd.sscore, nd.cscore, nd.sscore,
            start_type_str(nd), m, sp, nd.rscore, nd.uscore, nd.tscore, nd.gc_cont
        )?;
    }
    writeln!(w)?;
    Ok(())
}
