//! skuld-core: Skuld's gene model, which calls the protein-coding genes of bacterial and archaeal genomes. The skuld
//! command runs it and adds the language model.
//!
//! By default it trains Skuld's own model on the input. With --model prodigal it uses Prodigal 2.6.3's model instead,
//! and its files are as Prodigal 2.6.3 writes them, apart from the names Skuld puts in them (output::Tag). Metagenome
//! mode (a trained model for each record, from a library: --meta-library) is not part of this version; its code stays
//! for a later one.
//!
//! References such as "spec 05 §5.10" point to sections of the prose specification of Prodigal 2.6.3's behaviour
//! published with the paper's supplementary material.
//!
//! Exit codes: 0 done; 2 the command line could not be read; 3 -n with an existing training file; 4 a training file
//! that cannot be used (unreadable, damaged, or made with other settings); 5 an input that cannot be used (unreadable, not
//! FASTA, not DNA, a profile or evidence file in error); 7 an output that cannot be written; 8 a numerical failure (a
//! score out of range); 10 an input that cannot be trained on (too short, or too little ordinary sequence: call it with
//! a training file made from a related genome, -t); 15 an option in error. As in Prodigal: 9 an input that holds no
//! sequence, 18 no input sequences, 52 and 55 too many runs of N to mask, 56 a sequence too long or not readable.

// Numerical code indexes several arrays in step, and its functions take a model's many parts as arguments: clippy's
// lints against index loops, long argument lists and complex types are off for the crate
#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity)]

mod atypical;
mod context;
mod evidence;
mod fasthash;
mod fp;
mod gate;
mod imm;
mod inputs;
mod mechanism;
mod dp;
mod em;
mod node;
mod output;
mod par;
mod params;
mod posterior;
mod profile;
mod rescue;
mod rrna;
mod score;
mod sd;
mod seq;
mod tables;
mod train;
mod trainfile;
#[cfg(test)]
mod overlap_tests;

use clap::{CommandFactory, FromArgMatches, Parser};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// The release version, followed by the git commit when the program was built from a git checkout (build.rs)
const VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), env!("SKULD_BUILD"));

/// The gene model a run uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Model {
    /// Skuld's own model, trained on the input (the default)
    #[default]
    Skuld,
    /// Prodigal 2.6.3's model (--model prodigal)
    Prodigal,
    /// a library of trained models, one chosen per record (--meta-library, metagenome mode)
    Library,
}

#[derive(Parser, Debug, Clone)]
#[command(version = VERSION, about = "Skuld's gene model: the protein-coding genes of bacterial and archaeal genomes (the skuld command adds the language model)")]
struct Args {
    /// Input FASTA file
    #[arg(short = 'i')]
    input: PathBuf,
    /// Main output file (GFF3)
    #[arg(short = 'o')]
    output: Option<PathBuf>,
    /// Protein translations
    #[arg(short = 'a')]
    proteins: Option<PathBuf>,
    /// The genes' DNA (FASTA): each gene from its first to its last base, stop codon included, on its own strand, under
    /// the same header as its protein (-a)
    #[arg(short = 'd')]
    genes_dna: Option<PathBuf>,
    /// Start file (all candidate starts with scores)
    #[arg(short = 's')]
    starts: Option<PathBuf>,
    // its layout: trainfile.rs
    /// Training file: read if it exists, otherwise train, write it and exit (one file; with --model prodigal,
    /// Prodigal's own training file)
    #[arg(short = 't')]
    training: Option<PathBuf>,
    /// Output format (only gff is implemented)
    #[arg(short = 'f', default_value = "gff")]
    format: String,
    /// Genetic code: 11, 4 or 25, or "auto" to choose among them by marginal likelihood (codes 4 and 25 differ only in
    /// what TGA reads as; without other evidence, auto keeps 4)
    #[arg(short = 'g', default_value = "11")]
    table_arg: String,
    /// Closed ends: genes may not run off sequence ends
    #[arg(short = 'c')]
    closed: bool,
    /// Mask runs of N
    #[arg(short = 'm')]
    mask: bool,
    /// Bypass the SD test and train the non-SD motif model (only with --model prodigal; Skuld's model chooses its own)
    #[arg(short = 'n')]
    force_nonsd: bool,
    /// Quiet
    #[arg(short = 'q')]
    quiet: bool,
    /// Write posterior probabilities of every candidate gene (TSV). A diagnostic table, hidden from the help and
    /// documented here only
    #[arg(long = "posteriors", hide = true)]
    posteriors: Option<PathBuf>,
    /// Write the trained context model to this file (a metagenome-library sidecar: <model>.trn.ctx)
    #[arg(long = "context-out", hide = true)]
    context_out: Option<PathBuf>,
    /// Weight of a library model's context model (its .ctx sidecar) in --meta-library mode (0: not used)
    #[arg(long = "meta-context-weight", default_value_t = 1.5, hide = true)]
    meta_context_weight: f64,
    /// Write the trained initiation-mechanism model to this file (a metagenome-library sidecar: <model>.trn.mech)
    #[arg(long = "mechanism-out", hide = true)]
    mechanism_out: Option<PathBuf>,
    /// Apply a library model's mechanism model (its .mech sidecar) in --meta-library mode (true / false)
    #[arg(long = "meta-mechanisms", default_value_t = true, action = clap::ArgAction::Set, hide = true)]
    meta_mechanisms: bool,
    /// Write every candidate start with its score components, context score and posteriors (TSV). Hidden from the help
    /// (as --posteriors); the skuld command reads it in its first pass to choose the ORFs the language model scores
    #[arg(long = "features", hide = true)]
    features: Option<PathBuf>,
    /// Minimum gene length in bp for gene finding, stop codon included (Prodigal 90). Prodigal's training uses its own
    /// minimum; Skuld's model uses this one for its existence offsets, statistic and calibration as well.
    #[arg(long = "min-gene", default_value_t = 90)]
    min_gene: i64,
    /// Metagenome mode: no genes on a record whose log partition function per kb (the chosen model against all
    /// non-coding) is below this, as the sequence does not look protein-coding at all (0: off)
    #[arg(long = "min-contig-logz", hide = true, default_value_t = 20.0)]
    min_contig_logz: f64,
    /// Metagenome / fragment mode: a directory of trained parameter sets with index.tsv (file, gc,
    /// table, uses_sd); for each record the model with the highest marginal likelihood among the
    /// nearest-GC models is used, so no training on the input is needed
    #[arg(long = "meta-library", hide = true)]
    meta_library: Option<PathBuf>,
    /// Number of nearest-GC library models tried per record in --meta-library mode
    #[arg(long = "meta-models", default_value_t = 120, hide = true)]
    meta_models: usize,
    /// Metagenome mode: take the start-model sidecars of whichever of the K best coding models has the context model
    /// that best explains the record's starts (0 or 1: the coding model's own)
    #[arg(long = "meta-start-select", default_value_t = 20, hide = true)]
    meta_start_select: usize,
    /// Metagenome mode: rank the library models by a quick coding score and evaluate only the best K fully (0: all)
    #[arg(long = "meta-prescreen", default_value_t = 40, hide = true)]
    meta_prescreen: usize,
    /// Threads (0: the available cores, at most 8; never more than the machine's); the results are the same for any number
    #[arg(long = "threads", default_value_t = 1)]
    threads: usize,
    /// Evidence file (TSV; each line starts with its kind): "start" seqid strand start stop p (start-codon evidence,
    /// e.g. conservation of starts across relatives); "orf" seqid strand stop score (evidence that an ORF codes, in score
    /// units, which the posterior scales by tau: 0.3 nats per unit in Skuld's model);
    /// "frame" seqid strand stop region_start region_end f (which frame codes in an overlap); "code" table score
    /// (homology evidence on the genetic code). Not part of this version: hidden and refused; the code stays
    #[arg(long = "evidence", hide = true)]
    evidence: Option<PathBuf>,
    /// The gene model: Skuld's own (the default), or "prodigal" for Prodigal 2.6.3's model
    #[arg(long = "model", value_parser = ["prodigal"])]
    model_arg: Option<String>,
    /// Profile HMMs (HMMER3 text) used as evidence for genes, in place of the built-in ribosomal-protein profiles. Every
    /// profile needs a GA line (its gathering thresholds); a hit that passes them is strong evidence that its ORF is a
    /// gene. "none": no profile evidence. Only with Skuld's model
    #[arg(long = "profiles")]
    profiles: Option<PathBuf>,
    /// Homology evidence for -g auto (TSV: table, score in nats; e.g. the summed ln P(Trp) - ln P(Gly) at UGA
    /// codons for table 4 against 0 for table 25). Used only among tables that tie exactly, i.e. give identical ORFs
    /// (4 and 25), where the gene model cannot tell them apart
    #[arg(long = "code-evidence", hide = true)]
    code_evidence: Option<PathBuf>,
    /// External start evidence (TSV: seqid, strand, start, stop, p; 1-based as in --features), e.g.
    /// conservation across related genomes; added to start scores as weight * ln(p / p_max) within
    /// each ORF that has evidence
    #[arg(long = "start-evidence", hide = true)]
    start_evidence: Option<PathBuf>,
    /// External evidence that ORFs code (TSV: seqid, strand, stop, score; e.g. a log-likelihood ratio, coding against not
    /// coding, from protein conservation of the ORF's frame), added as weight * score (score units, which the posterior
    /// scales by tau) to every start of the ORF
    #[arg(long = "orf-evidence", hide = true)]
    orf_evidence: Option<PathBuf>,
    /// Weight of --orf-evidence
    #[arg(long = "orf-evidence-weight", default_value_t = 1.0, hide = true)]
    orf_evidence_weight: f64,
    /// Prodigal's -p: "single" is skuld-core's only procedure (accepted); "meta" is refused with a hint
    /// (--meta-library)
    #[arg(short = 'p', hide = true)]
    prodigal_p: Option<String>,
    /// Comparative evidence on which frame codes in overlaps (TSV: seqid, strand, stop of the shadow ORF, overlap start,
    /// overlap end, f): f x the positive part of the hexamer coding score the shadow earns inside the overlap is taken
    /// off every start of it
    #[arg(long = "frame-evidence", hide = true)]
    frame_evidence: Option<PathBuf>,
    /// Domain for the leaderless promoter seed: bacteria (-10 box) or archaea (TATA / BRE)
    #[arg(long = "domain", default_value = "bacteria")]
    domain: String,
    /// The gene model's settings (Settings)
    #[arg(skip)]
    settings: Settings,
    /// What one run hands the next (RunState)
    #[arg(skip)]
    state: RunState,
}

/// The gene model's settings, apart from the command-line options (Args): Prodigal's by default; set_model_settings sets
/// Skuld's, and -g and --model resolve the genetic code and the model.
#[derive(Clone, Debug)]
struct Settings {
    table: u8,
    /// Temperature of the posterior model: P(parse) proportional to exp(tau * score)
    tau: f64,
    /// Start-context mixture model with K components (0 = off, Prodigal-identical scoring)
    context_k: usize,
    /// Weight of the start-context score added to each start score
    context_weight: f64,
    /// Rounds of soft EM (posterior -> context model -> rescoring) on the training sequence
    context_rounds: usize,
    /// Prior of the context model: pseudo-starts per component toward the genome's pooled start context (0: none)
    context_prior: f64,
    /// Rounds of soft EM re-estimation of the hexamer coding model (0 = keep Prodigal's table)
    coding_em: usize,
    /// Prior probability that a gene follows an atypical model
    atypical_prior: f64,
    /// Multiplier on the truncation penalty for internal starts (Prodigal 1.0)
    trunc_scale: Option<f64>,
    /// Floor on a long ORF's coding score as a fraction of its length factor (Prodigal 0.5; -inf: none)
    long_orf_floor: Option<f64>,
    /// The existence mix (A, B, D): each ORF's existence becomes cscore + A x sscore + B x context-model score of its
    /// best start, plus the genome's offset (trained so that the genome keeps its number of likely genes; kept in the
    /// training header) and D; start choice is unchanged. Skuld's model: (0.75, 0.75, 0.5)
    existence_mix: Option<(f64, f64, f64)>,
    /// Skuld's own coding statistic for the existence decision (imm.rs; its settings imm::Spec::skuld): three-periodic
    /// Markov chains trained per genome, against a non-coding chain; each ORF's existence uses it at the ORF's best start
    /// in place of the coding score, start choice unchanged. With the existence mix; its offset keeps the existence
    /// mix's number of likely genes and is kept in the training header, the chains in the training file's imm part
    existence_imm: Option<imm::Spec>,
    /// Gene finding: the longest same-strand overlap, as nt from the upstream gene's stop codon to the downstream gene's
    /// start (Prodigal 60); training keeps Prodigal's
    max_same_overlap: i64,
    /// Gene finding: cost per nt of a same-strand overlap beyond Prodigal's 63 nt (with max_same_overlap)
    overlap_penalty: f64,
    /// Gene finding: fixed cost of a same-strand overlap beyond Prodigal's 63 nt (with max_same_overlap)
    overlap_cost: f64,
    /// The per-genome existence offset (T, LO, HI, MB): at training, a decoy of MB Mb from a chain of the genome's
    /// intergenic DNA (of order calibrate_order) is called at offsets LO..HI over the count-matched one, and the largest
    /// whose decoy calls are at most T per Mb replaces the existence mix's D (kept in the training header). Skuld's
    /// model: (20, -4, 2, 2)
    calibrate_offset: Option<(f64, f64, f64, f64)>,
    /// Calibration decoy counted over the DP's chain segments: Prodigal's DP reports only the segment ending at the
    /// best end node, so on a gene-poor decoy its count is a lower bound. Counts the reported segment and the best
    /// chains to its left (dp::gene_count_all_segments; set by Skuld's model). Kept in the header's calibration
    /// settings (",seg")
    calibrate_segments: bool,
    /// The calibration decoy's chain order: the decoy is drawn from a Markov chain of this order (0-5;
    /// 5 by default) fitted to the genome's intergenic DNA. GeneMarkS-2's 2016 training check drew its decoy from a
    /// second-order intergenic model (Tang 2016 p. 38); a fifth-order chain can copy coding-like stretches of
    /// intergenic DNA. Kept in the header's calibration settings (",order=N") when not 5
    calibrate_order: Option<usize>,
    /// The start tweak keeps the DP's tail-to-tail rule with the opposite-strand neighbour; calling only
    tweak_guard: bool,
    /// The long-ORF existence penalty (D, L): at calling, every ORF whose best start's gene is L nt or longer has its
    /// existence lowered by D score units (all its starts alike; 5'-edge and open-ended ORFs left alone); training and
    /// its offsets are not affected. Skuld's model: (3, 300)
    long_penalty: Option<(f64, i64)>,
    /// De-duplicated training (Skuld's model sets 200), "L": every stretch of at least L nt in which each base lies in
    /// a 32-nt word (either strand) that occurs earlier in the sequence is cut out of the training sequence, so that
    /// rRNA operons, IS elements and duplicated genes enter training about once (later copies need not be identical:
    /// where one differs from every earlier copy it is cut in pieces, and pieces under L nt stay); calling sees the
    /// whole input. Kept in the training header
    train_dedup: Option<usize>,
    /// Existence shift at calling (Skuld's model sets -1), "X": every ORF's existence moves by X score units (all its
    /// starts alike; edge ORFs left alone), on top of the trained offsets; training is not affected. For mapping each
    /// genome's calls against its decoy calls at several operating points
    existence_shift: Option<f64>,
    /// The calibration target per ORF opportunity (TAU, LEN): the per-genome offset's decoy target becomes the smaller
    /// of calibrate_offset's T calls per Mb and TAU calls per 1,000 stop-to-stop ORFs of at least LEN nt in the decoy,
    /// so genomes whose non-coding DNA offers few gene-length ORFs (AT-rich) are held to as few false calls per ORF as
    /// the others; kept in the training header with it. Skuld's model: (2.25, 150)
    calibrate_per_orf: Option<(f64, usize)>,
    /// The genetic codes -g auto chooses among (set by -g auto and by metagenome mode)
    code_select: Option<String>,
    /// Internal: the gene model of this run, resolved once from --model and --meta-library (main). Skuld's model trains
    /// on the input: coding statistics with a gene-length term decide whether an ORF is a gene, against a threshold
    /// calibrated for each genome on a decoy drawn from its own intergenic DNA; learned start models choose the start (a
    /// start-context model and a motif RBS model, or Prodigal's SD test with a leaderless mechanism where the genome's
    /// leaderless gate fires); built-in profiles add evidence for ribosomal-protein genes; rRNA genes are masked. Its
    /// settings are set in run(), where an option given on the command line overrides most of them.
    model: Model,
    /// How tandem repeats in the training genes enter the coding model's hexamer table (train.rs): every hexamer counts
    /// with Prodigal's model; Skuld's leaves codons in tandem-repeat protein windows out
    train_repeats: train::RepeatTraining,
    /// Ribosomal-protein rescue: ORFs whose longest gene reaches a built-in Pfam ribosomal-protein family's
    /// gathering thresholds get evidence that they code (development flag)
    ribosomal_rescue: bool,
    /// The rescue's evidence (score units), added to the coding score of every start of a rescued ORF (Skuld's model:
    /// 80)
    rescue_bonus: f64,
    /// Taken off the start score of a rescued ORF's starts that would leave out more than a fifth of the aligned residues
    rescue_start_penalty: f64,
    /// The rescue's minimum gene length (nt): ORFs from this length up to --min-gene get nodes when a profile passes
    /// (at or above --min-gene: none)
    rescue_min_gene: i64,
    /// The rescue's start window: residues upstream of the residue the profile's first node aligns to (development)
    rescue_up: f64,
    /// The rescue's start window: residues downstream of it (development)
    rescue_down: f64,
    /// rRNA mask: candidate genes at least half inside an rRNA gene skuld-core finds itself (16S, 23S and 5S
    /// rRNA from built-in Rfam profiles; insertions in them left unmasked) are not called (development flag)
    rrna_mask: bool,
    /// Profile prefilter: the seed word score threshold, bits (development)
    profile_seed_bits: f32,
    /// Profile prefilter: the ungapped segment threshold, bits (development)
    profile_ungapped_bits: f32,
    /// A profile hit counts only if its best alignment spans at least this share of the profile (development)
    profile_min_cover: f32,
    /// Keep each ORF's best total score unchanged by the start-choice terms (context model, mechanism, start
    /// evidence): they then choose among an ORF's starts without lowering how gene-like it is (development)
    keep_gene_scores: bool,
    /// Weight of --start-evidence in score units per nat (2.5 = 0.75 nats at Skuld's model's tau of 0.3)
    evidence_weight: f64,
    /// Initiation-mechanism mixture: a leaderless mechanism (promoter box learned per genome by
    /// seeded EM) beside the SD one, gated on the genome's share of SD-less transcription-unit heads
    mechanisms: bool,
    /// the atypical library built into skuld-core (Skuld's model)
    builtin_atypical: bool,
    /// the existence statistic's library built into skuld-core (Skuld's model)
    builtin_imm_lib: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            table: Default::default(),
            tau: 1.0,
            context_k: Default::default(),
            context_weight: 1.0,
            context_rounds: 3,
            context_prior: Default::default(),
            coding_em: Default::default(),
            atypical_prior: 0.1,
            trunc_scale: Default::default(),
            long_orf_floor: Default::default(),
            existence_mix: Default::default(),
            existence_imm: Default::default(),
            max_same_overlap: 60,
            overlap_penalty: Default::default(),
            overlap_cost: Default::default(),
            calibrate_offset: Default::default(),
            calibrate_segments: Default::default(),
            calibrate_order: Default::default(),
            tweak_guard: Default::default(),
            long_penalty: Default::default(),
            train_dedup: Default::default(),
            existence_shift: Default::default(),
            calibrate_per_orf: Default::default(),
            code_select: Default::default(),
            model: Default::default(),
            train_repeats: train::RepeatTraining::All,
            ribosomal_rescue: Default::default(),
            rescue_bonus: 20.0,
            rescue_start_penalty: 20.0,
            rescue_min_gene: 60,
            rescue_up: rescue::START_UP,
            rescue_down: rescue::START_DOWN,
            rrna_mask: Default::default(),
            profile_seed_bits: profile::SEED_BITS,
            profile_ungapped_bits: profile::UNGAPPED_BITS,
            profile_min_cover: profile::MIN_COVER,
            keep_gene_scores: Default::default(),
            evidence_weight: 2.5,
            mechanisms: Default::default(),
            builtin_atypical: Default::default(),
            builtin_imm_lib: Default::default(),
        }
    }
}

/// What one run hands the next: the leaderless gate's restart runs `run` again with the first run's training input and
/// Prodigal's training (gate.rs), and the header lines are made once from the command line.
#[derive(Clone, Debug, Default)]
struct RunState {
    /// Internal: Prodigal-mode parameters per genetic code from a first pass with the motif model forced (-n, set by
    /// Skuld's model), for the genomes the leaderless gate then restarts with Prodigal's SD test (no second training;
    /// train::train_both)
    pretrained: Option<Vec<(u8, params::Params)>>,
    /// Internal: that restart run ahead of the gate's decision (gate.rs)
    ahead: Option<std::sync::Arc<gate::Ahead>>,
    /// Internal: the training sequence of the run the gate restarts (the restart's is the same)
    training_input: Option<std::sync::Arc<seq::TrainingInput>>,
    /// Internal: the training nodes of the run the gate restarts, handed over with it (TrainingNodes)
    training_nodes: Option<std::sync::Arc<TrainingNodes>>,
    /// Internal: the options given on the command line, by field name
    explicit: HashSet<String>,
    /// Internal: this run is the leaderless gate's restart (gate_restart): Skuld's model's settings with Prodigal's
    /// SD-test RBS model instead of the learned motif model, and no gate of its own
    gate_restarted: bool,
    /// Internal: the genetic code that -g auto chose in the run the gate restarts; the restart reports its own choice
    /// only where it differs (it chooses again, with Prodigal's start model)
    code_chosen: Option<u8>,
    /// Internal: the options that set this run's calls, for the GFF header (main)
    settings_line: String,
    /// Internal: the options given that shape training (TRAINING_OPTIONS), for a training file's header (main)
    trained_with: String,
}

impl Args {
    /// Whether an option was given on the command line (not a default, not set by Skuld's model); `id` is its field
    /// name.
    fn given(&self, id: &str) -> bool {
        self.state.explicit.contains(id)
    }
}

/// The start models on scored nodes, as training, the calibration decoy and calling apply them: the context models (each
/// with its weight) and, where it is on, the initiation mechanism (with the transcription-unit heads of the nodes' own
/// Viterbi genes). With `keep` each ORF's best total score is restored afterwards, so that the start models choose among
/// an ORF's starts without changing how gene-like it is (Skuld's model). `between` acts after the models and before the
/// restore (calling's start evidence).
#[allow(clippy::too_many_arguments)]
fn apply_start_models(
    nodes: &mut [node::Node],
    seq: &seq::Seq,
    orf_list: &[Vec<usize>],
    params: &params::Params,
    contexts: &[(&context::ContextModel, f64)],
    mech: Option<&mechanism::Mechanism>,
    head_gap: i64,
    keep: bool,
    between: impl FnOnce(&mut [node::Node]),
) {
    let before = keep.then(|| score::orf_best_totals(nodes, orf_list));
    for &(m, w) in contexts {
        context::apply(m, seq, nodes, orf_list, None, w);
    }
    if let Some(m) = mech.filter(|m| m.on) {
        let heads = mechanism::head_flags(nodes, &viterbi_genes(nodes, params), head_gap);
        mechanism::apply(m, seq, nodes, orf_list, &heads);
    }
    between(nodes);
    if let Some(b) = before.as_ref() {
        score::restore_orf_best(nodes, orf_list, b);
    }
}

/// Viterbi (Prodigal) gene list on a copy of the nodes, for transcription-unit head flags.
fn viterbi_genes(nodes: &[node::Node], params: &params::Params) -> Vec<dp::Gene> {
    let mut nd = nodes.to_vec();
    let chain = dp::dprog(&mut nd, dp::Mode::Final, &params.bias, params.st_wt);
    dp::modifiers_and_elimination(&mut nd, &chain, params.st_wt);
    let mut genes = dp::gene_list(&nd, &chain);
    dp::tweak_starts(&nd, &mut genes, params.st_wt);
    genes
}

/// Whether this run uses the learned motif RBS model, and with it the leaderless gate: Skuld's model, but not the
/// gate's restart (gate_restart), which uses Prodigal's SD test.
fn motif_model(args: &Args) -> bool {
    args.settings.model == Model::Skuld && !args.state.gate_restarted
}

/// The RBS model a run's genome is called with, for the output's provenance (the GFF header, the training header):
/// "motif", Skuld's learned motif model, or "sd-test", Prodigal's SD test, which the leaderless gate's restart uses.
/// None for Prodigal's model and the library, whose RBS model is Prodigal's.
fn rbs_label(args: &Args) -> Option<&'static str> {
    if args.state.gate_restarted {
        Some("sd-test")
    } else if args.settings.model == Model::Skuld {
        Some("motif")
    } else {
        None
    }
}

/// The gene model's name in the output.
fn model_name(m: Model) -> &'static str {
    match m {
        Model::Skuld => "skuld",
        Model::Prodigal => "prodigal",
        Model::Library => "library",
    }
}

/// The staged outputs (stage) not yet renamed to their paths: removed when the run stops with an error (die) or a panic
/// (main's hook), so that a failed run leaves none behind.
static STAGED: std::sync::Mutex<Vec<PathBuf>> = std::sync::Mutex::new(Vec::new());

fn remove_staged() {
    for p in STAGED.lock().unwrap_or_else(|e| e.into_inner()).drain(..) {
        let _ = std::fs::remove_file(p);
    }
}

fn die(msg: &str, code: i32) -> ! {
    eprintln!("{msg}");
    remove_staged();
    std::process::exit(code);
}

fn main() {
    // a closed pipe (skuld-core ... | head) ends the program quietly, as Prodigal and other Unix tools do (Rust ignores
    // SIGPIPE, and the next write would panic)
    #[cfg(unix)]
    unsafe {
        unsafe extern "C" {
            fn signal(sig: i32, handler: usize) -> usize;
        }
        signal(13, 0); // SIGPIPE, SIG_DFL
    }
    // a panic removes the staged outputs, as an error does (die)
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        default_hook(info);
        remove_staged();
    }));
    let matches = Args::command().get_matches();
    let mut args = Args::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
    // the options given on the command line, by field name: clap knows them exactly, also inside combined short flags
    // such as -qn
    args.state.explicit = matches
        .ids()
        .filter(|id| matches.value_source(id.as_str()) == Some(clap::parser::ValueSource::CommandLine))
        .map(|id| id.as_str().to_string())
        .collect();
    // the gene model, resolved once: every later test asks args.settings.model
    // evidence files of one's own (--evidence and its kinds) are not part of this version either: hidden and refused the
    // same way
    for (id, opt) in [("evidence", "--evidence"), ("start_evidence", "--start-evidence"), ("frame_evidence", "--frame-evidence"), ("code_evidence", "--code-evidence")] {
        if args.given(id) {
            die(&format!("Error: {opt}: evidence files are not part of this version of Skuld"), 15);
        }
    }
    for (id, opt) in [("meta_models", "--meta-models"), ("meta_start_select", "--meta-start-select"), ("meta_prescreen", "--meta-prescreen"),
        ("meta_context_weight", "--meta-context-weight"), ("meta_mechanisms", "--meta-mechanisms"), ("min_contig_logz", "--min-contig-logz"),
        ("context_out", "--context-out"), ("mechanism_out", "--mechanism-out")] {
        if args.given(id) {
            die(&format!("Error: {opt}: metagenome mode is not part of this version of Skuld"), 15);
        }
    }
    // metagenome mode is not part of this version: its option is hidden and refused, and its code stays for a later one
    if args.meta_library.is_some() {
        die("Error: --meta-library: metagenome mode is not part of this version of Skuld", 15);
    }
    args.settings.model = match (args.model_arg.is_some(), args.meta_library.is_some()) {
        (true, true) => die("Error: --model prodigal and --meta-library cannot be combined", 15),
        (true, false) => Model::Prodigal,
        (false, true) => Model::Library,
        (false, false) => Model::Skuld,
    };
    profile::set_settings(profile::Settings { seed_bits: args.settings.profile_seed_bits, ungapped_bits: args.settings.profile_ungapped_bits, min_cover: args.settings.profile_min_cover });
    rescue::set_window(args.settings.rescue_up, args.settings.rescue_down);
    args.state.settings_line = settings_line(&matches, &args.state.explicit);
    args.state.trained_with = options_text(&matches, &args.state.explicit, |id| TRAINING_OPTIONS.contains(&id));
    // at most the machine's threads (without that cap, --threads 100000 was 27 times slower and could fail to start its
    // threads); the outputs are the same for any number
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    par::set_threads(if args.threads > 0 { args.threads.min(cores) } else { cores.min(8) });
    // Prodigal mode rounds as Prodigal's x86-64 build; Skuld's model and metagenome mode keep the fused multiply-adds
    // (fp.rs)
    fp::set_fused(args.settings.model != Model::Prodigal);
    run(args);
}

/// The options that do not change the calls (paths of inputs and outputs, -f, -q, --threads), left out of the GFF header's
/// options.
const SETTINGS_LEFT_OUT: [&str; 13] = ["input", "output", "proteins", "genes_dna", "starts", "training", "format", "quiet", "threads", "posteriors", "features",
    "context_out", "mechanism_out"];

/// The options given on the command line that set the calls, as they are typed (file options by their file name), for
/// the GFF header. The input, output and training-file paths, -f, -q and --threads are left out: they do not change the
/// calls, so equivalent runs (one run, or training and calling apart; any thread count) write the same header.
fn settings_line(matches: &clap::ArgMatches, explicit: &HashSet<String>) -> String {
    options_text(matches, explicit, |id| id != "model_arg" && !SETTINGS_LEFT_OUT.contains(&id))
}

/// The options that shape what training keeps in a training file and that calling reads too, beyond what the header
/// already records and checks (the model, the existence mix and statistic, the calibration, the repeats left out): kept
/// in the header as "trained_with" when any is given and compared when the file is used; a call that gives others gets
/// a warning and names the file's in its GFF header (otherwise a file trained with --min-gene 60 and called without it
/// would have its offsets used at 90 unseen). Options that act in training only (-n, --domain) are not kept: the file
/// carries what they did, and a call's value of them changes nothing.
const TRAINING_OPTIONS: &[&str] = &["closed", "mask", "min_gene"];

/// The given options that `keep` accepts, sorted by their field name, as they are typed: "-g 11", "--domain archaea",
/// file options by their file name, flags alone.
fn options_text(matches: &clap::ArgMatches, explicit: &HashSet<String>, keep: impl Fn(&str) -> bool) -> String {
    const FILES: [&str; 7] = ["evidence", "start_evidence", "orf_evidence", "frame_evidence", "code_evidence", "profiles", "meta_library"];
    // options only (clap's ids include the group of all arguments, "Args")
    let cmd = Args::command();
    let options: HashSet<String> = cmd.get_arguments().map(|a| a.get_id().to_string()).collect();
    let flag = |id: &str| {
        cmd.get_arguments()
            .find(|a| a.get_id() == id)
            .and_then(|a| a.get_long().map(|l| format!("--{l}")).or_else(|| a.get_short().map(|s| format!("-{s}"))))
            .unwrap_or_else(|| id.to_string())
    };
    let mut ids: Vec<&str> = explicit.iter().map(String::as_str).filter(|id| options.contains(*id) && keep(id)).collect();
    ids.sort_unstable();
    ids.iter()
        .map(|&id| {
            let vals: Vec<String> = matches
                .get_raw(id)
                .map(|v| {
                    v.map(|x| {
                        let s = x.to_string_lossy().to_string();
                        if FILES.contains(&id) { Path::new(&s).file_name().map_or(s.clone(), |f| f.to_string_lossy().to_string()) } else { s }
                    })
                    .collect()
                })
                .unwrap_or_default();
            if vals.is_empty() || vals == ["true"] { flag(id) } else { format!("{} {}", flag(id), vals.join(",")) }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// A record's calls (call_record): its outputs, in the order the output files take them, and its counts.
struct Called {
    gff: Vec<u8>,
    prot: Option<Vec<u8>>,
    dna: Option<Vec<u8>>,
    starts: Option<Vec<u8>>,
    post_out: Option<Vec<u8>>,
    feat_out: Option<Vec<u8>>,
    rrna_genes: usize,
    rrna_masked: usize,
    rescued_n: usize,
    rescued_short: usize,
    ev_used: usize,
    ev_starts_unmatched: usize,
    orf_ev_used: usize,
    frame_ev_used: usize,
}

/// What calling a record reads, gathered once training is done (run): the trained models, the evidence files' contents,
/// gene finding's overlap rule and what every output names (call_genome, call_record).
struct Calling {
    /// the gene model's parameters (metagenome mode chooses a library model per record instead)
    params: params::Params,
    /// metagenome mode: the library's models and the genetic codes chosen among per record (empty otherwise)
    library: Vec<LibModel>,
    meta_codes: Vec<u8>,
    /// the built-in model of atypical genes (Skuld's model)
    atyp: Option<atypical::Atypical>,
    /// the posterior's grammars: training's (choosing a library model) and the calls' (gene finding's overlap rule)
    gr: posterior::Grammar,
    gr_call: posterior::Grammar,
    /// the start models: the context model, and the initiation-mechanism model with its head gap
    ctx_model: Option<context::ContextModel>,
    mech: Option<mechanism::Mechanism>,
    head_gap: i64,
    /// the existence mix (a, b, D) and its trained offset; Skuld's coding statistic and its offset; the calibrated offset
    exmix: Option<(f64, f64, f64)>,
    exmix_offset: Option<f64>,
    imm_model: Option<(imm::Model, f64)>,
    calib_d: Option<f64>,
    /// the long-ORF existence penalty (D, L)
    long_pen: Option<(f64, i64)>,
    /// the profiles whose hits are evidence (none with --profiles none or Prodigal's model)
    rescue_lib: Option<&'static profile::Library>,
    /// the evidence files' contents
    start_ev: Option<evidence::StartEvidence>,
    orf_ev: Option<evidence::OrfEvidence>,
    frame_ev: Option<evidence::FrameEvidence>,
    /// gene finding's same-strand overlap rule
    ovl: dp::Overlap,
    /// what every output names: Skuld, its version, the gene model and the options that set the calls
    tag: output::Tag,
}

/// The training sequence's nodes (Prodigal's minimum gene length), the sequence-only part of scoring them and their
/// posterior lattice, for one genetic code, end rule and unknown-letter rule (`key`): made once per training sequence,
/// for every posterior on them, and handed to the leaderless gate's restart, which trains on the same sequence.
struct TrainingNodes {
    key: (u8, bool, bool),
    nodes: Vec<node::Node>,
    cache: score::RecordCache,
    lattice: posterior::Lattice,
}

impl std::fmt::Debug for TrainingNodes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TrainingNodes({} nodes)", self.nodes.len())
    }
}

/// The run the leaderless gate restarts as: Skuld's model's own settings with Prodigal's SD-test RBS model instead of
/// the learned motif model (`gate_restarted`), with Prodigal's training kept (`pretrained`) and the training sequence
/// `t`.
fn gate_restart(args: &Args, t: &std::sync::Arc<seq::TrainingInput>) -> Args {
    let mut a = args.clone();
    a.state.gate_restarted = true;
    a.force_nonsd = a.given("force_nonsd");
    a.state.training_input = Some(t.clone());
    a
}

/// A message of the run to stderr, held back while the run is the leaderless gate's restart run ahead of the decision
/// (`args.state.ahead`; gate.rs).
fn say(ahead: &Option<std::sync::Arc<gate::Ahead>>, msg: String) {
    match ahead {
        Some(a) => a.say(msg),
        None => eprintln!("{msg}"),
    }
}

/// --profiles none: no profile evidence.
fn profiles_none(args: &Args) -> bool {
    args.profiles.as_deref() == Some(Path::new("none"))
}

/// The file of profiles of one's own (--profiles FILE; not --profiles none).
fn profiles_file(args: &Args) -> Option<&PathBuf> {
    args.profiles.as_ref().filter(|_| !profiles_none(args))
}

/// The rescue's profiles: --profiles, or the built-in ribosomal-protein families, to which Skuld's model adds
/// three short families (profile::Library::builtin_full). The set follows the gene model, which the leaderless gate's
/// restart keeps.
fn rescue_library(args: &Args) -> &'static profile::Library {
    static LOADED: std::sync::OnceLock<profile::Library> = std::sync::OnceLock::new();
    match profiles_file(args) {
        Some(p) => LOADED.get_or_init(|| profile::Library::load(p).unwrap_or_else(|e| die(&format!("Error: --profiles: {e}"), 5))),
        None if args.settings.model == Model::Skuld => profile::Library::builtin_full(),
        None => profile::Library::builtin(),
    }
}

/// A metagenome-library model: a training file and the start models kept beside it, if any.
struct LibModel {
    gc: f64,
    params: params::Params,
    ctx: Option<context::ContextModel>,
    mech: Option<mechanism::Mechanism>,
}

/// The models of a metagenome library (`index.tsv`: file, gc, ...). An entry that cannot be read is reported and
/// skipped; a library with no readable model is an error, not a silent fall-back to single-genome training on the
/// joined contigs.
fn load_library(dir: &Path) -> Vec<LibModel> {
    let idx_path = dir.join("index.tsv");
    let idx = std::fs::read_to_string(&idx_path).unwrap_or_else(|e| die(&format!("Error: meta library: {}: {e}", idx_path.display()), 5));
    let entries: Vec<(usize, &str)> = idx.lines().enumerate().skip(1).filter(|(_, l)| !l.trim().is_empty()).collect();
    // the models read side by side (a library may hold hundreds of files), their messages written in index order
    let read = par::map(&entries, |&(i, l)| -> (Option<LibModel>, Vec<String>) {
        let mut said = Vec::new();
        let c: Vec<&str> = l.split('\t').collect();
        let Some(gc) = c.get(1).and_then(|x| x.trim().parse::<f64>().ok()) else {
            said.push(format!("Warning: meta library: {} line {}: no GC value; entry skipped", idx_path.display(), i + 1));
            return (None, said);
        };
        let trn = dir.join(c[0]);
        // read, and checked as a -t file is
        let params = match File::open(&trn)
            .map_err(|e| e.to_string())
            .and_then(|mut f| params::Params::read(&mut f).map_err(|_| "unreadable training file".to_string()))
            .and_then(|p| params_problem(&p).map_or(Ok(p), |why| Err(format!("not a valid training file ({why})"))))
        {
            Ok(p) => p,
            Err(e) => {
                said.push(format!("Warning: meta library: {}: {e}; entry skipped", trn.display()));
                return (None, said);
            }
        };
        // a missing sidecar is a model without that start model; one that exists must parse
        let mut side = |ext: &str| -> Option<String> {
            let q = sidecar(&trn, ext);
            q.exists().then(|| std::fs::read_to_string(&q).map_err(|e| said.push(format!("Warning: meta library: {}: {e}; not used", q.display()))).ok()).flatten()
        };
        let ctx_text = side("ctx");
        let mech_text = side("mech");
        let ctx = ctx_text.and_then(|t| context::ContextModel::from_text(&t).map_err(|e| said.push(format!("Warning: meta library: {}: {e}; not used", sidecar(&trn, "ctx").display()))).ok());
        let mech = mech_text.and_then(|t| mechanism::Mechanism::from_text(&t).map_err(|e| said.push(format!("Warning: meta library: {}: {e}; not used", sidecar(&trn, "mech").display()))).ok());
        (Some(LibModel { gc, params, ctx, mech }), said)
    });
    let mut out = Vec::new();
    for (m, said) in read {
        for w in said {
            eprintln!("{w}");
        }
        out.extend(m);
    }
    if out.is_empty() {
        die(&format!("Error: meta library {}: no model could be read", dir.display()), 5);
    }
    out
}

/// For a training file that does not fit the call: the model it was trained with, from its header.
fn trained_hint(path: &Path) -> String {
    let model = std::fs::read(path).ok().and_then(|d| trainfile::decode(&d).ok()).and_then(|c| c.fields().remove("model"));
    match model {
        Some(m) => format!(" (it was trained with the {m} model; call it with the options it was trained with, or train a new file)"),
        None => " (call it with the settings it was trained with, or train a new file)".to_string(),
    }
}

/// What makes a training file's model unusable, if anything: a genetic code skuld-core does not know, a GC fraction
/// outside (0, 1), or a start or coding weight that is not a finite number (for -t files and library models).
fn params_problem(p: &params::Params) -> Option<String> {
    if !tables::ACCEPTED.contains(&p.table) || !(p.gc.is_finite() && p.gc > 0.0 && p.gc < 1.0) {
        return Some(format!("table {}, GC {}", p.table, p.gc));
    }
    let finite = p.st_wt.is_finite() && p.gene_dc.iter().chain(&p.rbs_wt).chain(&p.type_wt).all(|v| v.is_finite());
    (!finite).then(|| "model values that are not finite numbers".to_string())
}

/// A file beside another: `<path>.<ext>`: an output's staged name, and the start models of a metagenome library's model
/// (`<model>.trn.ctx`, `<model>.trn.mech`).
fn sidecar(path: &Path, ext: &str) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".");
    s.push(ext);
    PathBuf::from(s)
}

/// Write a training file: with Skuld's model one file with a header and everything trained (trainfile.rs), so that `-t`
/// reproduces a single run exactly; with Prodigal's model Prodigal's own training file.
fn write_training(
    path: &Path,
    args: &Args,
    p: &params::Params,
    ctx: Option<&context::ContextModel>,
    mech: Option<&mechanism::Mechanism>,
    exmix: Option<(f64, f64, f64)>,
    imm: Option<(&imm::Model, f64)>,
    calib: Option<((f64, f64, f64, f64), f64)>,
) {
    // written beside its path and renamed when complete: a failed or interrupted run leaves no partial training file for a
    // later run or a resumable driver to read
    let finish = |bytes: &[u8]| {
        let (s, w) = (stage(path), written(path));
        std::fs::write(&s, bytes).unwrap_or_else(|e| die(&format!("Error: cannot write {}: {e}", path.display()), 7));
        if s != w {
            std::fs::rename(&s, &w).unwrap_or_else(|e| die(&format!("Error: cannot write {}: {e}", path.display()), 7));
            unstage(&s);
        }
    };
    let mut trn: Vec<u8> = Vec::new();
    p.write(&mut trn).unwrap_or_else(|e| die(&format!("Error: {e}"), 7));
    if args.settings.model != Model::Skuld && ctx.is_none() && mech.is_none() {
        finish(&trn); // Prodigal mode: the training file alone, as Prodigal writes it
        return;
    }
    let mut header = format!(
        "skuld-training 1\nversion\t{}\nmodel\t{}\nrbs_model\t{}\ntable\t{}\nuses_sd\t{}\ncontext\t{}\nmechanism\t{}\n",
        VERSION,
        model_name(args.settings.model),
        rbs_label(args).unwrap_or("none"),
        p.table,
        p.uses_sd as u8,
        if ctx.is_some() { "yes" } else { "no" },
        match mech {
            Some(m) if m.on => "on",
            Some(_) => "off",
            None => "no",
        }
    );
    if let Some((a, b, off)) = exmix {
        header.push_str(&format!("existence_mix\t{a},{b},{off}\n"));
    }
    if let Some((m, off)) = imm {
        header.push_str(&format!("existence_imm\t{}\t{off}\n", m.spec.canonical()));
    }
    if let Some((c, d)) = calib {
        header.push_str(&format!("existence_calib\t{}\t{d}\n", calib_settings(args, c)));
    }
    if let Some(l) = args.settings.train_dedup {
        header.push_str(&format!("train_dedup\t{l}\n"));
    }
    if !args.state.trained_with.is_empty() {
        header.push_str(&format!("trained_with\t{}\n", args.state.trained_with));
    }
    let (ctx_text, mech_text, imm_text) = (ctx.map(|m| m.to_text()), mech.map(|m| m.to_text()), imm.map(|(m, _)| m.to_text()));
    let mut parts: Vec<(&str, &[u8])> = vec![("params", &trn)];
    for (name, text) in [("context", &ctx_text), ("mechanism", &mech_text), ("imm", &imm_text)] {
        if let Some(t) = text {
            parts.push((name, t.as_bytes()));
        }
    }
    finish(&trainfile::encode(&header, &parts));
}

/// Option checks that need neither the input nor training, run before anything is read, so that a bad option fails at
/// once and also with -t (out-of-range values of hidden options can otherwise make a run panic or give NaN).
fn validate_options(args: &Args) {
    let bad = |msg: &str| -> ! { die(&format!("Error: {msg}"), 15) };
    // -n is Prodigal's: Skuld's model chooses its RBS model itself (the motif model, or Prodigal's SD test where the
    // leaderless gate fires)
    if args.given("force_nonsd") && args.settings.model != Model::Prodigal {
        bad("-n is only valid with the Prodigal model (--model prodigal)");
    }
    if !matches!(args.domain.to_ascii_lowercase().as_str(), "bacteria" | "archaea") {
        bad(&format!("--domain {} (bacteria or archaea)", args.domain));
    }
    // read by the mechanism model only, which Skuld's model trains
    if args.given("domain") && args.settings.model != Model::Skuld {
        eprintln!("Warning: --domain has no effect outside Skuld's model (it seeds its mechanism model)");
    }
    if args.profiles.is_some() && args.settings.model != Model::Skuld {
        bad("--profiles is only valid with Skuld's model");
    }
    if args.min_gene < 30 {
        bad("--min-gene must be at least 30");
    }
    // `-` is standard input (inputs.rs), which can be read once
    if let Some(p) = args.orf_evidence.as_ref().filter(|p| p.as_os_str() != "-" && !p.exists()) {
        die(&format!("Error: --orf-evidence {}: no such file", p.display()), 5);
    }
    let stdin_opts: Vec<&str> = [("-i", Some(&args.input)), ("--orf-evidence", args.orf_evidence.as_ref()), ("--profiles", profiles_file(args))]
        .into_iter()
        .filter(|(_, p)| p.is_some_and(|p| p.as_os_str() == "-"))
        .map(|(o, _)| o)
        .collect();
    if stdin_opts.len() > 1 {
        bad(&format!("standard input (-) can be read once, but {} all name it", stdin_opts.join(", ")));
    }
    // bounds on the weights (without them, --orf-evidence-weight 1e305 gives infinite scores and NaN probabilities with
    // exit 0); the ORF evidence's weight x score is checked when the file is read
    let within = |v: f64, lo: f64, hi: f64| v.is_finite() && v >= lo && v <= hi;
    if !within(args.orf_evidence_weight, -1e3, 1e3) {
        bad("--orf-evidence-weight must be -1000 to 1000");
    }
    // Prodigal's -p: a hint instead of clap's "unexpected argument"
    match args.prodigal_p.as_deref() {
        None | Some("single") => {}
        Some("meta") => bad("-p meta: this version of Skuld calls single genomes only (-p single, the default)"),
        Some(x) => bad(&format!("-p {x}: Skuld calls single genomes (-p single, the default)")),
    }
}

/// The calibration's settings as a training header keeps them and a call compares them: T,LO,HI,MB (calibrate_offset)
/// and the settings that change the calibration, built in one place so that the two cannot drift apart.
fn calib_settings(args: &Args, (t, lo, hi, mb): (f64, f64, f64, f64)) -> String {
    let orf = args.settings.calibrate_per_orf.map_or(String::new(), |(tau, len)| format!(",orf={tau}/{len}"));
    let seg = if args.settings.calibrate_segments { ",seg" } else { "" };
    let ord = calibrate_order_text(args);
    format!("{t},{lo},{hi},{mb}{orf}{seg}{ord}")
}

/// The decoy chain's order (calibrate_order) in the calibration settings of the training header: ",order=N" when not the default 5.
fn calibrate_order_text(args: &Args) -> String {
    args.settings.calibrate_order.filter(|&o| o != 5).map_or(String::new(), |o| format!(",order={o}"))
}

/// An existing training file, read once: Prodigal's parameters (all of a Prodigal training file) and, from Skuld's model,
/// the header's fields and the parts kept as text (trainfile.rs).
struct TrainingRead {
    params: Vec<u8>,
    header: Option<HashMap<String, String>>,
    context: Option<String>,
    mechanism: Option<String>,
    imm: Option<String>,
}

fn read_training_file(path: &Path) -> TrainingRead {
    let data = std::fs::read(path).unwrap_or_else(|e| die(&format!("Error: {}: {e}", path.display()), 4));
    if !data.starts_with(trainfile::MAGIC.as_bytes()) {
        return TrainingRead { params: data, header: None, context: None, mechanism: None, imm: None };
    }
    let mut c = trainfile::decode(&data).unwrap_or_else(|e| die(&format!("Error: {}: not a valid training file: {e}", path.display()), 4));
    let mut text = |name: &str| {
        c.parts.remove(name).map(|b| String::from_utf8(b).unwrap_or_else(|_| die(&format!("Error: {}: its {name} part is not text", path.display()), 4)))
    };
    let (context, mechanism, imm) = (text("context"), text("mechanism"), text("imm"));
    let params = c.parts.remove("params").unwrap_or_else(|| die(&format!("Error: {}: not a valid training file: it has no params part", path.display()), 4));
    TrainingRead { params, header: Some(c.fields()), context, mechanism, imm }
}

/// The start models and header of an existing training file (all None for a Prodigal training file).
fn read_training_models(path: &Path, f: &TrainingRead) -> (Option<context::ContextModel>, Option<mechanism::Mechanism>, Option<HashMap<String, String>>) {
    let ctx = f.context.as_ref().map(|t| context::ContextModel::from_text(t).unwrap_or_else(|e| die(&format!("Error: {}: context model: {e}", path.display()), 4)));
    let mech = f.mechanism.as_ref().map(|t| mechanism::Mechanism::from_text(t).unwrap_or_else(|e| die(&format!("Error: {}: mechanism model: {e}", path.display()), 4)));
    (ctx, mech, f.header.clone())
}

/// Where an output is written while the run goes on: beside its path, as `<path>.skuld-tmp.<process id>`, renamed to the
/// path when the run succeeds (commit_outputs), so that a failed run leaves an earlier file of that name as it was, and
/// a resumable driver cannot take a partial file for a finished one. The process id keeps two runs with the same output
/// apart (otherwise one run's write test could empty and remove the file another run is writing). A link to a plain
/// file is staged beside that file, which takes the output (the link stays); a path that exists and is not a plain file
/// (a device such as /dev/stdout, a pipe, a link to one) is written directly.
fn staged(p: &Path) -> PathBuf {
    let w = written(p);
    match std::fs::symlink_metadata(&w) {
        Ok(m) if !m.file_type().is_file() => w,
        _ => sidecar(&w, &format!("skuld-tmp.{}", std::process::id())),
    }
}

/// The file an output path names: the path, or for a link to a plain file the file it links to.
fn written(p: &Path) -> PathBuf {
    match std::fs::symlink_metadata(p) {
        Ok(m) if m.file_type().is_symlink() && std::fs::metadata(p).is_ok_and(|t| t.is_file()) => std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()),
        _ => p.to_path_buf(),
    }
}

/// `staged(p)`, kept in STAGED until it is renamed (unstage), so that an error or a panic removes it.
fn stage(p: &Path) -> PathBuf {
    let s = staged(p);
    if s != *p {
        STAGED.lock().unwrap_or_else(|e| e.into_inner()).push(s.clone());
    }
    s
}

fn unstage(s: &Path) {
    STAGED.lock().unwrap_or_else(|e| e.into_inner()).retain(|x| x != s);
}

/// The output files of the record loop (-o, -a, -d, -s, --posteriors, --features).
fn record_outputs(args: &Args) -> [&Option<PathBuf>; 6] {
    [&args.output, &args.proteins, &args.genes_dna, &args.starts, &args.posteriors, &args.features]
}

/// The outputs of the record loop, renamed from their staged files at the end of a successful run.
fn commit_outputs(args: &Args) {
    for p in record_outputs(args).into_iter().flatten() {
        let (s, w) = (staged(p), written(p));
        if s != w && s.exists() {
            std::fs::rename(&s, &w).unwrap_or_else(|e| die(&format!("Error: cannot write {}: {e}", p.display()), 7));
            unstage(&s);
        }
    }
}

/// The staged outputs removed (a run stopping with an error after the record loop leaves no partial files).
fn discard_outputs(args: &Args) {
    for p in record_outputs(args).into_iter().flatten() {
        let s = staged(p);
        if s != written(p) {
            let _ = std::fs::remove_file(&s);
        }
    }
}

/// A write to an output that failed (a full disk, a closed descriptor): an error naming it, exit 7, not a panic (exit
/// 101).
fn wrote<T>(r: std::io::Result<T>, what: &str) -> T {
    r.unwrap_or_else(|e| die(&format!("Error: writing {what}: {e}"), 7))
}

/// The output files are checked before anything is read or trained: a path that cannot be written fails at once, with
/// its name. An output that is also an input, under any name (a hard link too), or another output is refused. A training
/// file to be written is checked through its directory (it must not exist before training ends: an existing one is read).
fn check_outputs(args: &Args) {
    // a path as it will be once written: canonical where the file or its directory exists
    let norm = |p: &Path| -> PathBuf {
        if let Ok(c) = p.canonicalize() {
            return c;
        }
        let dir = p.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
        match (dir.canonicalize(), p.file_name()) {
            (Ok(d), Some(f)) => d.join(f),
            _ => p.to_path_buf(),
        }
    };
    // the same file under another name: device and inode, where it exists
    let inode = |p: &Path| -> Option<(u64, u64)> {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata(p).ok().filter(|m| m.is_file()).map(|m| (m.dev(), m.ino()))
    };
    // an existing path that is not a plain file (a device such as /dev/null or a pipe, through a link too) is not a file an
    // output could overwrite: it may take several outputs (-o /dev/null -a /dev/null, which Prodigal accepts), and it
    // is not opened to test it (a named pipe's reader would take the test's close for the end of the output)
    let special = |p: &Path| std::fs::metadata(p).is_ok_and(|m| !m.is_file());
    // every file skuld-core may read: the inputs, libraries and profiles named, and a training file (an input when it
    // exists; a new one is an output, below)
    let inputs: Vec<PathBuf> = [Some(&args.input), args.evidence.as_ref(), args.code_evidence.as_ref(), args.start_evidence.as_ref(),
        args.orf_evidence.as_ref(), args.frame_evidence.as_ref(), args.training.as_ref().filter(|t| t.exists()),
        profiles_file(args)]
    .into_iter()
    .flatten()
    .cloned()
    .collect();
    let inputs: Vec<(PathBuf, Option<(u64, u64)>, PathBuf)> = inputs.into_iter().map(|i| (norm(&i), inode(&i), i)).collect();
    let library = args.meta_library.as_ref().map(|l| norm(l));
    let files: Vec<&Option<PathBuf>> = record_outputs(args).into_iter().chain([&args.context_out, &args.mechanism_out]).collect();
    // a directory is no output (found now, not after training)
    if let Some(d) = files.iter().copied().flatten().find(|p| p.is_dir()) {
        die(&format!("Error: cannot write {}: it is a directory", d.display()), 7);
    }
    let mut outputs: Vec<PathBuf> = files.iter().copied().flatten().cloned().collect();
    // a new training file, and the staged names of the outputs
    if let Some(t) = args.training.as_ref().filter(|t| !t.exists()) {
        outputs.push(t.clone());
        outputs.push(staged(t));
    }
    for out in files.iter().copied().flatten() {
        let s = staged(out);
        if s != written(out) {
            outputs.push(s);
        }
    }
    let mut seen: Vec<(PathBuf, &PathBuf)> = Vec::new();
    for out in outputs.iter().filter(|o| !special(o)) {
        let (n, ino) = (norm(out), inode(out));
        if let Some((_, _, i)) = inputs.iter().find(|(m, mi, _)| *m == n || (ino.is_some() && *mi == ino)) {
            die(&format!("Error: output {} is also an input ({})", out.display(), i.display()), 7);
        }
        if let Some(lib) = library.as_ref().filter(|l| n.starts_with(l)) {
            die(&format!("Error: output {} lies inside the metagenome library {}", out.display(), lib.display()), 7);
        }
        if let Some((_, o)) = seen.iter().find(|(m, _)| *m == n) {
            die(&format!("Error: {} is given for two outputs ({})", out.display(), o.display()), 7);
        }
        seen.push((n, out));
    }
    // can each output be written? Its staged file is made and removed again; the output itself is not touched
    for out in files.iter().copied().flatten().filter(|o| !special(o)) {
        let s = staged(out);
        File::create(&s).unwrap_or_else(|e| die(&format!("Error: cannot write {}: {e}", out.display()), 7));
        if s != written(out) {
            let _ = std::fs::remove_file(&s);
        }
    }
    if let Some(t) = args.training.as_ref().filter(|t| !t.exists()) {
        let dir = t.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
        if !dir.is_dir() {
            die(&format!("Error: cannot write {}: no directory {}", t.display(), dir.display()), 7);
        }
        // and that the directory takes it: its staged file is made and removed again, so that a read-only directory
        // fails now, not after training
        let s = staged(t);
        File::create(&s).unwrap_or_else(|e| die(&format!("Error: cannot write {}: {e}", t.display()), 7));
        let _ = std::fs::remove_file(&s);
    }
}

/// A run that only trains (-t with a new file) leaves its outputs empty, as Prodigal does (it opens them at start-up).
fn create_empty_outputs(args: &Args) {
    for out in [&args.output, &args.proteins, &args.genes_dna, &args.starts].into_iter().flatten() {
        let _ = File::create(out);
    }
}

// a thread's copy of a record's nodes for scoring one library model after another (choose_library_model)
thread_local! {
    static NODE_BUF: std::cell::RefCell<Vec<node::Node>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Metagenome mode: the library model and genetic code for one record, and the start models (context model, initiation
/// mechanism) to use with it.
fn choose_library_model<'a>(
    rec: &seq::Record,
    library: &'a [LibModel],
    args: &Args,
    codes: &[u8],
    atyp: Option<&atypical::Atypical>,
    gr: &posterior::Grammar,
) -> (params::Params, Option<&'a context::ContextModel>, Option<&'a mechanism::Mechanism>) {
    // GC of the known bases: an unknown letter is stored as C, and counting it moved contigs with gaps to library
    // models of the wrong GC
    let known = rec.seq.unknown.iter().filter(|&&u| !u).count().max(1) as f64;
    let gc = rec.seq.fwd.iter().zip(&rec.seq.unknown).filter(|&(&b, &u)| !u && (b == 1 || b == 2)).count() as f64 / known;
    let mut order: Vec<usize> = (0..library.len()).collect();
    order.sort_by(|&a, &b| (library[a].gc - gc).abs().total_cmp(&(library[b].gc - gc).abs()));
    // a library model scored on this record under its own code, or under another one: log partition function
    // nodes, the sequence-only part of scoring and the posterior's candidate genes depend on the sequence and the code
    // only: built once per code, the nodes copied for each model
    let mut base_nodes: Vec<(u8, Vec<node::Node>, score::RecordCache, posterior::Lattice)> = Vec::new();
    for t in order.iter().take(args.meta_models).map(|&m| library[m].params.table).chain(codes.iter().copied()) {
        if !base_nodes.iter().any(|b| b.0 == t) {
            let nd = node::create_nodes_with(&rec.seq, t, args.closed, args.min_gene, node::MIN_EDGE_GENE);
            let cache = score::RecordCache::new(&nd, &rec.seq, t, args.closed, false);
            let lattice = posterior::Lattice::new(&nd);
            base_nodes.push((t, nd, cache, lattice));
        }
    }
    let evaluate = |m: usize, table: Option<u8>| -> f64 {
        let owned;
        let pm = match table {
            Some(t) if t != library[m].params.table => {
                let mut q = library[m].params.clone();
                q.table = t;
                owned = q;
                &owned
            }
            _ => &library[m].params,
        };
        let base = base_nodes.iter().find(|b| b.0 == pm.table).unwrap();
        // the record's nodes copied into the thread's buffer, not into a new copy per model
        NODE_BUF.with(|buf| {
            let mut tn = buf.borrow_mut();
            tn.clone_from(&base.1);
            score::score_record_cached(&mut tn, &rec.seq, pm, atyp, &base.2);
            // a value that is not a finite number ranks last (total_cmp would rank a NaN first or last by its sign bit,
            // which differs between CPUs)
            let lz = posterior::log_z_on(&base.3, &tn, pm.st_wt, gr);
            if lz.is_finite() { lz } else { f64::NEG_INFINITY }
        })
    };
    // the candidates are scored independently, in parallel (par::map); collected in candidate order, so the ranking (a
    // stable sort) is the same for any number of threads
    // prescreen: per model, the sum over ORFs of the positive part of its coding score over the ORF's longest extent;
    // only the best K by that go on to the full log partition function
    let quick = |m: usize, table: Option<u8>| -> f64 {
        let t = table.unwrap_or(library[m].params.table);
        let dc = &library[m].params.gene_dc;
        let hex = base_nodes.iter().find(|b| b.0 == t).unwrap().2.orfs().1;
        hex.iter().map(|orf| orf.iter().filter(|&&h| h != score::NEUTRAL_HEX).map(|&h| dc[h as usize]).sum::<f64>().max(0.0)).sum()
    };
    let rank_models = |table: Option<u8>| -> Vec<(f64, usize)> {
        let mut cand: Vec<usize> = order.iter().take(args.meta_models).copied().collect();
        if args.meta_prescreen > 0 && cand.len() > args.meta_prescreen {
            let mut q: Vec<(f64, usize)> = cand.iter().map(|&m| (quick(m, table), m)).collect();
            q.sort_by(|a, b| b.0.total_cmp(&a.0));
            let keep: Vec<usize> = q.iter().take(args.meta_prescreen).map(|x| x.1).collect();
            cand.retain(|m| keep.contains(m));
        }
        let mut r: Vec<(f64, usize)> = par::map(&cand, |&m| (evaluate(m, table), m));
        r.sort_by(|a, b| b.0.total_cmp(&a.0));
        r
    };
    let mut ranked = rank_models(None);
    // -g auto: model and genetic code chosen together, as the pair with the highest log partition function. Another
    // code is first tried on the 10 best models only and, where one of them beats the best pair so far, all models are
    // ranked under it (codes that agree on all starts and stops, such as 4 and 25, give identical scores and are tried
    // once; the first listed is kept)
    let mut rec_table: Option<u8> = None;
    if !codes.is_empty() {
        let mut tried: Vec<u8> = vec![library[ranked[0].1].params.table];
        for &c in codes {
            if tried.iter().any(|&t| tables::same_genes(t, c)) {
                continue;
            }
            tried.push(c);
            let top: Vec<usize> = ranked.iter().take(10).map(|r| r.1).collect();
            let probe = par::map(&top, |&m| evaluate(m, Some(c))).into_iter().fold(f64::NEG_INFINITY, f64::max);
            if probe > ranked[0].0 {
                let r = rank_models(Some(c));
                if r[0].0 > ranked[0].0 {
                    ranked = r;
                    rec_table = Some(c);
                }
            }
        }
    }
    // codes with the same ORFs (4 and 25) differ only in translation: the chosen model's own code decides between them
    // (a library model trained on a code-25 lineage carries 25)
    if rec_table.is_some_and(|c| tables::same_genes(c, library[ranked[0].1].params.table)) {
        rec_table = None;
    }
    // whose start models: those of the one among the K best coding models (--meta-start-select) whose context model,
    // added unnormalised to the coding model's start scores, gives the record the highest log partition function, i.e.
    // best explains its starts; its mechanism model comes with it. The coding model's start signals often do not match
    // the organism's: on 47 development genomes cut into contigs this lifts TSS-confirmed starts from 80.1% to 91.2%
    // (the genome's own models reach 91.6%) and every other start measure a little. (Scoring the mechanism models too
    // favoured them on SD genomes and cost N-terminal / Ribo-seq starts.)
    let mut start_src = ranked[0].1;
    if args.meta_start_select > 1 {
        let mut pc = library[ranked[0].1].params.clone();
        if let Some(t) = rec_table {
            pc.table = t;
        }
        let b = base_nodes.iter().find(|b| b.0 == pc.table).unwrap();
        let mut base = b.1.clone();
        score::score_record_cached(&mut base, &rec.seq, &pc, atyp, &b.2);
        let cands: Vec<usize> = ranked.iter().take(args.meta_start_select).map(|r| r.1).collect();
        let explain = |m: usize| -> f64 {
            NODE_BUF.with(|buf| {
                let mut tn = buf.borrow_mut();
                tn.clone_from(&base);
                if let Some(c) = library[m].ctx.as_ref().filter(|_| args.meta_context_weight > 0.0) {
                    for i in 0..tn.len() {
                        if tn[i].is_start() && !tn[i].edge {
                            tn[i].sscore += args.meta_context_weight * c.score(&rec.seq, &tn[i]);
                        }
                    }
                }
                posterior::log_z_on(&b.3, &tn, pc.st_wt, gr)
            })
        };
        // in parallel, collected in candidate order: the first best wins whatever the thread count
        let scores: Vec<f64> = par::map(&cands, |&m| explain(m));
        let mut best = (f64::NEG_INFINITY, start_src);
        for (&m, &lz) in cands.iter().zip(&scores) {
            if lz > best.0 {
                best = (lz, m);
            }
        }
        start_src = best.1;
    }
    let ctx = if args.meta_context_weight > 0.0 { library[start_src].ctx.as_ref() } else { None };
    let mech = if args.meta_mechanisms { library[start_src].mech.as_ref() } else { None };
    let mut p = library[ranked[0].1].params.clone();
    if let Some(t) = rec_table {
        p.table = t;
    }
    if let Some(v) = args.settings.trunc_scale {
        p.trunc_scale = v;
    }
    if let Some(v) = args.settings.long_orf_floor {
        p.long_floor = v;
    }
    (p, ctx, mech)
}

/// The genetic code (-g): 11, 4 or 25, or with "auto" the codes it chooses among.
fn resolve_genetic_code(args: &mut Args) {
    if args.table_arg == "auto" {
        args.settings.table = 11;
        if args.settings.code_select.is_none() {
            args.settings.code_select = Some("11,4,25".to_string());
        }
    } else {
        args.settings.table = args.table_arg.parse().unwrap_or_else(|_| die(&format!("Error: invalid genetic code {}", args.table_arg), 15));
        // the genetic codes Skuld calls with: the standard code and the two that read TGA as an amino acid
        if ![11, 4, 25].contains(&args.settings.table) {
            die("Error: -g must be 11, 4, 25 or auto", 15);
        }
    }
}

/// The evidence files, read and checked before any training: the genetic-code evidence (for -g auto), and the start, ORF
/// and frame evidence (the ORF evidence is the language model's, from the skuld command; the others are not part of
/// this version and are refused before this).
#[allow(clippy::type_complexity)]
fn load_evidence(args: &Args) -> (Vec<(u8, f64)>, Option<evidence::StartEvidence>, Option<evidence::OrfEvidence>, Option<evidence::FrameEvidence>) {
    let mut combined = args.evidence.as_ref().map(|p| evidence::load_combined(p).unwrap_or_else(|e| die(&format!("Error: evidence: {e}"), 5)));
    // every line a genetic code and a score; a first line that is not one is a header, any other such line an error
    let code_ev: Vec<(u8, f64)> = match &args.code_evidence {
        Some(path) => {
            let text = inputs::text(path).unwrap_or_else(|e| die(&format!("Error: code evidence: {}: {e}", path.display()), 5));
            let mut v: Vec<(u8, f64)> = Vec::new();
            // (the first line that is neither empty nor a comment may be a header; a code given twice is an error)
            let mut first = true;
            for (i, l) in text.lines().enumerate() {
                if l.trim().is_empty() || l.starts_with('#') {
                    continue;
                }
                match evidence::code_row(l) {
                    Some((tb, _)) if v.iter().any(|x| x.0 == tb) => die(&format!("Error: code evidence: {} line {}: genetic code {tb} given twice", path.display(), i + 1), 5),
                    Some(row) => v.push(row),
                    None if first => {}
                    None => die(&format!("Error: code evidence: {} line {}: expected a genetic code and a score (at most 1e4 in absolute value)", path.display(), i + 1), 5),
                }
                first = false;
            }
            v
        }
        None => combined.as_ref().map(|c| c.code.clone()).unwrap_or_default(),
    };
    // the evidence tables, read and checked before any training; a kind given in --evidence and in its own option is
    // refused (the --evidence lines of that kind would be dropped silently)
    for (kind, own, in_combined) in [
        ("start", args.start_evidence.is_some(), combined.as_ref().is_some_and(|c| c.start.is_some())),
        ("orf", args.orf_evidence.is_some(), combined.as_ref().is_some_and(|c| c.orf.is_some())),
        ("frame", args.frame_evidence.is_some(), combined.as_ref().is_some_and(|c| c.frame.is_some())),
    ] {
        if own && in_combined {
            die(&format!("Error: {kind} evidence is given in --evidence and in --{kind}-evidence; give it in one place"), 15);
        }
    }
    let start_ev = args
        .start_evidence
        .as_ref()
        .map(|p| evidence::StartEvidence::load(p).unwrap_or_else(|e| die(&format!("Error: start evidence: {e}"), 5)))
        .or_else(|| combined.as_mut().and_then(|c| c.start.take()));
    if let Some(n) = start_ev.as_ref().map(|e| e.n_flat()).filter(|&n| n > 0) {
        eprintln!("Warning: start evidence: {n} ORFs list one start, or the same p for every start listed, which leaves their starts as they were (p over two or more starts is needed)");
    }
    let orf_ev = args
        .orf_evidence
        .as_ref()
        .map(|p| evidence::OrfEvidence::load(p).unwrap_or_else(|e| die(&format!("Error: ORF evidence: {e}"), 5)))
        .or_else(|| combined.as_mut().and_then(|c| c.orf.take()));
    let frame_ev = args
        .frame_evidence
        .as_ref()
        .map(|p| evidence::FrameEvidence::load(p).unwrap_or_else(|e| die(&format!("Error: frame evidence: {e}"), 5)))
        .or_else(|| combined.as_mut().and_then(|c| c.frame.take()));
    // ORF evidence without a row would leave the calls without it, silently (the language model's evidence of the skuld
    // command, for one)
    if let (Some(ev), Some(path)) = (orf_ev.as_ref(), args.orf_evidence.as_ref())
        && ev.n_orfs() == 0 {
            die(&format!("Error: --orf-evidence {}: no evidence rows", path.display()), 5);
        }
    // what the ORF evidence can add to a coding score: at most 1e4 (a weight of 1e305 would give infinite scores)
    if let Some(ev) = orf_ev.as_ref()
        && (!(args.orf_evidence_weight * ev.max_abs()).is_finite() || (args.orf_evidence_weight * ev.max_abs()).abs() > 1e4) {
            die(&format!("Error: --orf-evidence-weight {} x the largest ORF evidence score ({}) is beyond +-1e4", args.orf_evidence_weight, ev.max_abs()), 15);
        }
    (code_ev, start_ev, orf_ev, frame_ev)
}

/// The settings of Skuld's model, set where the run uses it (Prodigal's model keeps the defaults: Prodigal's).
fn set_model_settings(args: &mut Args) {
    if args.settings.model == Model::Skuld {
        // the start-context model (K=4, weight 1.5), the posterior scale (tau) and the truncation scale
        args.settings.context_k = 4;
        args.settings.context_weight = 1.5;
        args.settings.tau = 0.3;
        args.settings.trunc_scale = Some(0.5);
        // the leaderless (promoter-box) mechanism, and the learned non-SD motif RBS model where the leaderless gate
        // stays off (the gate's restart calls the other genomes with Prodigal's SD test; gate_restart)
        args.settings.mechanisms = true;
        if motif_model(args) {
            args.force_nonsd = true;
        }
        // repeat-aware coding-model training, start terms that do not lower how gene-like an ORF is, and a prior on the
        // start-context model toward the genome's pooled start context
        args.settings.train_repeats = train::RepeatTraining::Tandem;
        args.settings.keep_gene_scores = true;
        args.settings.context_prior = 100.0;
        // no floor on long ORFs' coding scores, the atypical coding models and one round of coding-model EM
        args.settings.long_orf_floor = Some(f64::NEG_INFINITY);
        args.settings.coding_em = 1;
        args.settings.builtin_atypical = true;
        // the start-context model and Skuld's GeneMark-type coding statistic (imm::Spec::skuld) in the existence
        // decision, the statistic with its built-in library class
        args.settings.existence_mix = Some((0.75, 0.75, 0.5));
        args.settings.existence_imm = Some(imm::Spec::skuld());
        args.settings.builtin_imm_lib = true;
        // same-strand overlaps of up to 200 nt at a cost (10 plus 0.05 per nt beyond Prodigal's 63)
        args.settings.max_same_overlap = 200;
        args.settings.overlap_penalty = 0.05;
        args.settings.overlap_cost = 10.0;
        // the per-genome existence offset, calibrated on a decoy drawn from the genome's intergenic DNA (a second-order
        // chain, set below): at most 20 calls per Mb and at most 2.25 per 1,000 decoy ORFs of 150 nt and longer
        args.settings.calibrate_offset = Some((20.0, -4.0, 2.0, 2.0));
        // repeated sequence (stretches of at least 200 nt made of 32-nt words seen earlier) left out of training
        args.settings.train_dedup = Some(200);
        args.settings.calibrate_per_orf = Some((2.25, 150));
        // the decoy's calls counted over the DP's chain segments, the start tweak guarded, every ORF's threshold one
        // score unit above the calibrated offset
        args.settings.calibrate_segments = true;
        args.settings.tweak_guard = true;
        args.settings.existence_shift = Some(-1.0);
        // the ribosomal-protein rescue, its evidence at 80 score units for the stricter threshold that the existence
        // statistic's composition classes give short genes of small genomes (such as those of Patescibacteriota)
        // (--profiles none: none)
        args.settings.ribosomal_rescue = !profiles_none(args);
        args.settings.rescue_bonus = 80.0;
        // ORFs of 300 nt and longer held 3 score units further from being a gene
        args.settings.long_penalty = Some((3.0, 300));
        // the calibration decoy's second-order chain, and the rRNA mask at calling
        args.settings.calibrate_order = Some(2);
        args.settings.rrna_mask = true;
    }
}

/// The built-in models a run reads, parsed meanwhile on a spare thread, each once per process without copies: the
/// atypical library, the existence statistic's library, the rescue's profile set for the run's model and the rRNA
/// library.
fn warm_builtins(args: &Args) {
    let atypical_wanted = args.settings.builtin_atypical;
    let imm_wanted = args.settings.builtin_imm_lib;
    let profiles_wanted = args.settings.ribosomal_rescue && profiles_file(args).is_none();
    let profiles_full = args.settings.model == Model::Skuld;
    let rrna_wanted = args.settings.rrna_mask;
    if atypical_wanted || imm_wanted || profiles_wanted || rrna_wanted {
        let _ = par::spawn(move || {
            if atypical_wanted {
                atypical::Atypical::warm();
            }
            if imm_wanted {
                imm::Library::warm();
            }
            if profiles_wanted {
                if profiles_full {
                    profile::Library::builtin_full();
                } else {
                    profile::Library::builtin();
                }
            }
            if rrna_wanted {
                rrna::Library::builtin();
            }
        });
    }
}

/// Skuld's existence decision trained on the training sequence `t`: the existence mix's offset (the genome keeps its
/// number of likely genes), the coding statistic (imm.rs) trained on the mix's calls, with its count-matched offset, and
/// the offset calibrated on a decoy of the genome's intergenic DNA. Returns (the mix's offset, the statistic with its
/// offset, the calibrated offset). `ex_set`: the training nodes' lattice, when the calls use the default minimum gene
/// length.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn train_existence(
    args: &Args,
    t: &seq::TrainingInput,
    params: &params::Params,
    m: &context::ContextModel,
    (a, b): (f64, f64),
    mech: Option<&mechanism::Mechanism>,
    head_gap: i64,
    atyp: Option<&atypical::Atypical>,
    imm_lib: Option<&imm::Library>,
    gr: &posterior::Grammar,
    ex_set: Option<&TrainingNodes>,
    score_training_nodes: &dyn Fn(&params::Params, Option<&atypical::Atypical>, i64) -> Vec<node::Node>,
) -> (f64, Option<(imm::Model, f64)>, Option<f64>) {
    let set = &args.settings;
    let mut tn = score_training_nodes(params, atyp, args.min_gene);
    let orf_list = score::orfs(&tn);
    apply_start_models(&mut tn, &t.seq, &orf_list, params, &[(m, set.context_weight)], mech, head_gap, set.keep_gene_scores, |_| {});
    let post = match ex_set {
        Some(s) => posterior::infer_on(&s.lattice, &tn, params.st_wt, gr),
        None => posterior::infer(&tn, params.st_wt, gr),
    };
    let own_lattice = ex_set.is_none().then(|| posterior::Lattice::new(&tn));
    let lattice = ex_set.map_or_else(|| own_lattice.as_ref().unwrap(), |s| &s.lattice);
    let off = score::existence_mix_offset(&tn, &t.seq, m, a, b, &post, set.tau);
    let Some(spec) = set.existence_imm.as_ref() else {
        return (off, None, None);
    };
    // the calls on the training sequence with the existence mix alone (mix_nodes, mix_post): their posterior trains the
    // chains, and their number of likely genes is the target of the offset
    let mut mix_nodes = tn.clone();
    score::existence_mix(&mut mix_nodes, &orf_list, &t.seq, m, a, b, off);
    let mix_post = posterior::infer_on(lattice, &mix_nodes, params.st_wt, gr);
    let target = score::likely_genes(&mix_nodes, &mix_post);
    let model = imm::train(&t.seq, &mix_nodes, &mix_post, spec, params.table, imm_lib, args.quiet).unwrap_or_else(|e| die(&format!("Error: {e}"), 10));
    let ch = imm::changes(&tn, &t.seq, m, a, b, &model);
    // the per-genome offset (calibrate_offset): the most permissive one at which a decoy from the genome's intergenic DNA
    // gets at most the target number of calls per Mb (called as the record loop calls a record). The decoy and its
    // existence changes do not depend on the count-matched offset: made side by side with its search
    let decoy = |mb: f64| {
        let dseq = imm::intergenic_decoy(&t.seq, &mix_post, model.intergenic_counts(), set.calibrate_order.unwrap_or(5), spec.alpha, (mb * 1e6) as usize, 1);
        let mut dn = node::create_nodes_with(&dseq, params.table, args.closed, args.min_gene, node::MIN_EDGE_GENE);
        let orf_list = score::score_record_with(&mut dn, &dseq, params, args.closed, atyp);
        apply_start_models(&mut dn, &dseq, &orf_list, params, &[(m, set.context_weight)], mech, head_gap, set.keep_gene_scores, |_| {});
        let dch = imm::changes(&dn, &dseq, m, a, b, &model);
        (dseq, dn, dch)
    };
    let calib_set = set.calibrate_offset;
    let (ioff, decoy) = par::join(|| imm::count_matched_offset(&tn, lattice, &ch, &post, gr, params.st_wt, target), || calib_set.map(|c| decoy(c.3)));
    let calib_d = match (calib_set, decoy) {
        (Some((rate_max, lo, hi, _)), Some((dseq, dn, dch))) => Some(calibrate_offset(args, params, &dseq, &dn, &dch, ioff, (rate_max, lo, hi), set.calibrate_per_orf)),
        _ => None,
    };
    (off, Some((model, ioff)), calib_d)
}

/// The calibrated existence offset over the count-matched one (`ioff`): the largest offset in [lo, hi] at which the
/// calibration decoy (its sequence, nodes and existence changes) gets at most `rate_max` calls per Mb, a target capped at
/// TAU calls per 1,000 decoy ORFs of at least LEN nt (`per_orf`). Decoy calls rise with the offset: bisection to 1/64.
#[allow(clippy::too_many_arguments)]
fn calibrate_offset(args: &Args, params: &params::Params, dseq: &seq::Seq, dn: &[node::Node], dch: &[(Vec<usize>, f64)], ioff: f64, (rate_max, lo, hi): (f64, f64, f64), per_orf: Option<(f64, usize)>) -> f64 {
    let ovl = dp::Overlap { max_same: args.settings.max_same_overlap, pen: args.settings.overlap_penalty, base: args.settings.overlap_cost, opp_guard: args.settings.tweak_guard };
    let mbs = dseq.len() as f64 / 1e6;
    // the target per Mb capped at TAU calls per 1,000 gene-length decoy ORFs
    let rate_max = match per_orf {
        Some((tau, len)) => {
            let orfs = imm::orfs_at_least(dseq, params.table, len) as f64 / mbs;
            let cap = tau * orfs / 1000.0;
            rate_max.min(cap)
        }
        None => rate_max,
    };
    // the decoy's nodes copied into one buffer for each offset tried, not into a new copy each time, and each offset's
    // rate kept, also for the message below
    let buf: std::cell::RefCell<Vec<node::Node>> = std::cell::RefCell::new(Vec::new());
    let rates: std::cell::RefCell<Vec<(u64, f64)>> = std::cell::RefCell::new(Vec::new());
    let rate = |d: f64| -> f64 {
        let known = rates.borrow().iter().find(|r| r.0 == d.to_bits()).map(|r| r.1);
        if let Some(r) = known {
            return r;
        }
        let mut x = buf.borrow_mut();
        x.clear();
        x.extend_from_slice(dn);
        imm::apply(&mut x, dch, ioff + d);
        let chain = dp::dprog_with(&mut x, dp::Mode::Final, &params.bias, params.st_wt, &ovl);
        let r = if args.settings.calibrate_segments {
            dp::gene_count_all_segments(&x, &chain, params.st_wt) as f64 / mbs
        } else {
            dp::modifiers_and_elimination(&mut x, &chain, params.st_wt);
            dp::gene_list(&x, &chain).len() as f64 / mbs
        };
        rates.borrow_mut().push((d.to_bits(), r));
        r
    };
    // decoy calls rise with the offset: the largest offset in [lo, hi] at or below the target, by bisection to 1/64
    let d = if rate(hi) <= rate_max {
        hi
    } else if rate(lo) > rate_max {
        lo
    } else {
        let (mut a0, mut b0) = (lo, hi);
        while b0 - a0 > 1.0 / 64.0 {
            let mid = 0.5 * (a0 + b0);
            if rate(mid) <= rate_max { a0 = mid } else { b0 = mid }
        }
        a0
    };
    if !args.quiet {
        eprintln!("Threshold: calibrated on {mbs:.1} Mb of decoy DNA modelled on the genome's intergenic DNA: {:.1} false calls per Mb (at most {rate_max:.1})", rate(d));
    }
    d
}

fn run(mut args: Args) {
    resolve_genetic_code(&mut args);
    if args.meta_library.is_some() {
        // metagenome mode takes its models, start models included, from the library
        if args.training.is_some() {
            die("Error: -t cannot be used with --meta-library", 15);
        }
    }
    let (code_ev, start_ev, orf_ev, frame_ev) = load_evidence(&args);
    set_model_settings(&mut args);
    if !args.format.starts_with("gff") && !args.format.starts_with("GFF") && !args.format.starts_with('3') {
        die("Error: only -f gff is implemented", 15);
    }
    validate_options(&args);
    // the output files are checked and created once: a gate restart run ahead leaves them to the run that started it
    // (gate.rs)
    if args.state.ahead.is_none() {
        check_outputs(&args);
    }
    // a --profiles file is read now, before any training, so that a bad file fails at once
    if args.settings.ribosomal_rescue && profiles_file(&args).is_some() {
        rescue_library(&args);
    }
    warm_builtins(&args);
    let repeats = args.settings.train_repeats;
    // read once per process: the leaderless-gate restart runs this function again (inputs.rs)
    let data = inputs::bytes(&args.input).unwrap_or_else(|e| die(&format!("Error: cannot read {}: {e}", args.input.display()), 5));
    // the input checked before anything reads it (seq::check_input): FASTA only, not compressed, letters only, DNA,
    // unique record names; a byte-order mark and CR line ends are taken out
    let checked = seq::check_input(&data[..]).unwrap_or_else(|e| die(&e, 5));
    if checked.unknown > 0 && !args.quiet && !args.state.gate_restarted {
        eprintln!("Note: {} sequence letters other than A, C, G and T are read as unknown bases", checked.unknown);
    }
    let data: &[u8] = &checked.data;
    // a record the gene-finding reader would refuse fails now, not after training; a run that only trains (-t with a
    // new file) never reads records and goes on, as Prodigal does
    let training_only = args.training.as_ref().is_some_and(|t| !t.exists()) && args.meta_library.is_none();
    // (Prodigal mode stops at an empty record, as its record reader does)
    if !training_only && seq::longest_record(data, args.settings.model == Model::Prodigal) + 10_000 >= 32_000_000 {
        die("Error: Sequence too long (max 32000000 permitted).", 56);
    }

    // the training input (all records joined), parsed once on first use
    let training_input: std::cell::OnceCell<std::sync::Arc<seq::TrainingInput>> = std::cell::OnceCell::new();
    let training = || {
        training_input.get_or_init(|| {
            // the gate's restart: the training sequence of the run it restarts
            if let Some(t) = &args.state.training_input {
                return t.clone();
            }
            let t = seq::read_training(data, args.mask).unwrap_or_else(|e| die(&e, if e == seq::READ_FAILED { 9 } else { 10 }));
            if args.settings.model != Model::Skuld && t.seq.masks.len() > seq::MAX_MASKS {
                die(seq::TOO_MANY_MASKS, 52);
            }
            // repeated sequence cut out of the training sequence (train_dedup; seq::dedup_training)
            let t = match args.settings.train_dedup.map(|l| seq::dedup_training(&t, l, args.mask)) {
                Some(Ok(Some((d, nt, runs)))) => {
                    if !args.quiet {
                        say(&args.state.ahead, format!("Training: {nt} bp of repeated sequence ({runs} stretches) left out"));
                    }
                    d
                }
                Some(Err(_)) => {
                    say(&args.state.ahead, "Warning: leaving the repeated sequence out would leave too little to train on; training on the whole input".to_string());
                    t
                }
                _ => t,
            };
            std::sync::Arc::new(t)
        })
    };
    let library = args.meta_library.as_ref().map(|d| load_library(d)).unwrap_or_default();
    let mut library = library;
    // metagenome mode: an explicit numeric -g applies that genetic code to every library model; -g auto chooses the code
    // per record (below); otherwise each model keeps the code it was trained with
    let table_given = args.given("table_arg");
    if table_given && args.table_arg != "auto" {
        library.iter_mut().for_each(|m| m.params.table = args.settings.table);
    }
    // the long-ORF floor and the length term apply to model choice as well as calling
    if let Some(v) = args.settings.long_orf_floor {
        library.iter_mut().for_each(|m| m.params.long_floor = v);
    }
    // without -g, metagenome mode chooses the code per record (as -g auto): a metagenome mixes codes
    if !table_given && !library.is_empty() && args.settings.code_select.is_none() {
        args.settings.code_select = Some("11,4,25".to_string());
    }
    let library = library;
    let meta_codes: Vec<u8> = match (&args.settings.code_select, library.is_empty()) {
        (Some(list), false) => list.split(',').filter_map(|x| x.trim().parse::<u8>().ok()).filter(|c| tables::ACCEPTED.contains(c)).collect(),
        _ => Vec::new(),
    };
    // parameters: read a training file, or train
    let existing: Option<PathBuf> = args.training.clone().filter(|p| p.exists());
    let write_to: Option<PathBuf> = if library.is_empty() && existing.is_none() { args.training.clone() } else { None };
    let existing_file: Option<TrainingRead> = existing.as_ref().map(|p| read_training_file(p));
    // the leaderless gate's restart run ahead, when this run uses the motif model and a thread is spare (gate.rs)
    let mut restart: Option<gate::Restart> = None;
    let params = if !library.is_empty() {
        library[0].params.clone()
    } else if let Some(path) = &existing {
        if args.given("force_nonsd") {
            die("Error: -n cannot be used with an existing training file", 3);
        }
        let f = existing_file.as_ref().expect("read with existing");
        let p = params::Params::read(&mut &f.params[..]).unwrap_or_else(|_| die("Error: training file is too short or unreadable", 4));
        // a table skuld-core knows and finite model numbers
        if let Some(why) = params_problem(&p) {
            die(&format!("Error: {}: not a valid training file ({why})", path.display()), 4);
        }
        // the file's genetic code is used, as Prodigal does, which warns when -g disagrees
        if table_given && args.table_arg != "auto" && p.table != args.settings.table {
            eprintln!("Warning: -g {} does not match the translation table of {} ({}); using the training file's", args.settings.table, path.display(), p.table);
        }
        p
    } else {
        let t = training();
        // -n under Skuld's model (which sets it) trains with the motif model forced and keeps Prodigal's variant for a
        // possible gate restart; a restart uses the kept variant instead of training again (same parameters: training
        // is deterministic)
        let keep_alt = args.force_nonsd && args.settings.mechanisms && motif_model(&args);
        let pre = if args.force_nonsd { None } else { args.state.pretrained.take() };
        let (closed, force_nonsd) = (args.closed, args.force_nonsd);
        let train_code = |c: u8| -> (params::Params, Option<params::Params>) {
            if let Some(v) = pre.as_ref().and_then(|v| v.iter().find(|x| tables::same_genes(x.0, c))) {
                let mut q = v.1.clone();
                q.table = c;
                return (q, None);
            }
            if keep_alt {
                let (prodigal, forced) = train::train_both(t, c, closed, repeats);
                return (forced, Some(prodigal));
            }
            (train::train(t, c, closed, force_nonsd, repeats), None)
        };
        let mut alts: Vec<(u8, params::Params)> = Vec::new();
        let (table, selected) = match &args.settings.code_select {
            None => (args.settings.table, None),
            Some(list) => {
                // genetic code as a latent variable: train under each code and compare the log partition function of
                // the posterior model (log marginal likelihood ratio of the genome under the gene model versus
                // all-non-coding), per kb
                let mut best = (f64::NEG_INFINITY, args.settings.table);
                let mut report: Vec<(u8, f64)> = Vec::new();
                let codes: Vec<u8> = list.split(',').filter_map(|x| x.trim().parse::<u8>().ok()).filter(|c| tables::ACCEPTED.contains(c)).collect();
                // codes with the same starts and stops (4 and 25) give the same training and score: one of each class is
                // trained, the classes in parallel; the chosen code's parameters are kept (only the table field differs)
                let mut reps: Vec<u8> = Vec::new();
                for &c in &codes {
                    if !reps.iter().any(|&r| tables::same_genes(r, c)) {
                        reps.push(c);
                    }
                }
                let tr = t;
                let train_code = &train_code;
                // within --threads; the results do not depend on the number of threads
                let trained: Vec<(u8, params::Params, f64, Option<params::Params>)> = par::map(&reps, |&c| {
                    let (pc, alt) = train_code(c);
                    let mut tn = node::create_nodes(&tr.seq, c, closed);
                    score::score_record(&mut tn, &tr.seq, &pc, closed);
                    let post = posterior::infer(&tn, pc.st_wt, &posterior::Grammar::default());
                    (c, pc, post.log_z / (tr.seq.len() as f64 / 1000.0), alt)
                });
                alts.extend(trained.iter().filter_map(|r| r.3.clone().map(|a| (r.0, a))));
                let class = |c: u8| trained.iter().find(|r| tables::same_genes(r.0, c)).unwrap();
                for &c in &codes {
                    let per_kb = class(c).2;
                    report.push((c, per_kb));
                    if per_kb > best.0 {
                        best = (per_kb, c);
                    }
                }
                // tables that give identical ORFs (4 and 25 both read TGA as sense) tie exactly: homology evidence
                // (--code-evidence) decides among them; without it the first listed is kept and the tie reported
                let tied: Vec<u8> = report.iter().filter(|r| r.1 == best.0).map(|r| r.0).collect();
                let mut chosen_by = "";
                if tied.len() > 1 && !code_ev.is_empty() {
                    let ev = &code_ev;
                    let score = |t: u8| ev.iter().find(|e| e.0 == t).map(|e| e.1);
                    if let Some(&t) = tied.iter().filter(|&&t| score(t).is_some()).max_by(|&&a, &&b| score(a).unwrap().total_cmp(&score(b).unwrap())) {
                        best.1 = t;
                        chosen_by = ", chosen by homology evidence";
                    }
                }
                let names: Vec<String> = tied.iter().map(|t| t.to_string()).collect();
                // the gate's restart chooses again (with Prodigal's start model): it reports only a code other than the
                // one already reported
                let new = args.state.code_chosen != Some(best.1);
                if new && tied.len() > 1 && chosen_by.is_empty() {
                    // a tie settled without evidence (codes 4 and 25 give the same genes), reported under -q too: a
                    // code-25 genome would otherwise get code 4 without a word
                    let other: Vec<&str> = names.iter().map(String::as_str).filter(|n| *n != best.1.to_string()).collect();
                    say(&args.state.ahead, format!("Warning: -g auto: codes {} give the same genes; code {} kept (give -g {} if this genome uses code {})", names.join(" and "), best.1, other.join(","), other.join(",")));
                } else if new && !args.quiet {
                    let all: Vec<String> = codes.iter().map(|c| c.to_string()).collect();
                    say(&args.state.ahead, format!("Genetic code {} (-g auto, among {}){chosen_by}", best.1, all.join(", ")));
                }
                let mut p = class(best.1).1.clone();
                p.table = best.1;
                (best.1, Some(p))
            }
        };
        let p = selected.unwrap_or_else(|| {
            let (p, alt) = train_code(table);
            alts.extend(alt.map(|a| (table, a)));
            p
        });
        // an input of little but repeats or unknown bases leaves training nothing to count: no usable coding model
        if let Some(why) = params_problem(&p) {
            die(&format!("Error: training on this input gives no usable model ({why}): too little ordinary sequence; call it with a training file made from a related genome (-t)"), 10);
        }
        if keep_alt {
            args.state.pretrained = Some(alts);
            args.state.code_chosen = args.settings.code_select.as_ref().map(|_| table);
            // from here the gate's restart depends on nothing this run does (except dev outputs, written as it goes);
            // run ahead with 4 threads or more, so that it and this run keep their posteriors' two passes side by side
            if par::threads() >= 4 && args.context_out.is_none() && args.mechanism_out.is_none() {
                let restart_args = gate_restart(&args, t);
                restart = gate::Restart::start(move |ahead| {
                    let mut a = restart_args;
                    a.state.ahead = Some(ahead);
                    run(a)
                });
            }
        }
        p
    };
    // a new training file: Prodigal mode writes it at once and stops, as Prodigal does; Skuld's model first trains its
    // start models and keeps them beside it
    if let Some(path) = &write_to
        && args.settings.context_k == 0 && !args.settings.mechanisms && args.settings.coding_em == 0 {
            write_training(path, &args, &params, None, None, None, None, None);
            create_empty_outputs(&args);
            return;
        }
    let mut trained_params = write_to.as_ref().map(|_| params.clone());
    // an existing training file: the start models kept beside it replace training them on the input
    // the RBS model a training file's genome was called with (its header: the leaderless gate's SD test), for the GFF
    let mut trained_rbs: Option<String> = None;
    // the options that shaped its training, for the GFF header when the call's differ
    let mut trained_with_file: Option<String> = None;
    let (file_ctx, file_mech, file_exmix, file_imm, file_calib) = match &existing {
        Some(path) => {
            let (c, m, header) = read_training_models(path, existing_file.as_ref().expect("read with existing"));
            // only the leaderless gate's SD-test model carries over from the file
            trained_rbs = header.as_ref().and_then(|h| h.get("rbs_model").filter(|r| r.as_str() == "sd-test")).cloned();
            if let Some(h) = &header {
                let trained = h.get("model").map_or("none", String::as_str);
                if trained != model_name(args.settings.model) {
                    eprintln!("Warning: {} was trained with the {trained} model; calling with the {} model", path.display(), model_name(args.settings.model));
                }
            }
            let exmix = header.as_ref().and_then(|h| h.get("existence_mix")).map(|v| {
                let x: Vec<f64> = v.split(',').filter_map(|t| t.trim().parse().ok()).collect();
                if x.len() != 3 || !x.iter().all(|v| v.is_finite() && v.abs() <= 1e4) {
                    die(&format!("Error: {}: existence_mix", path.display()), 4);
                }
                (x[0], x[1], x[2])
            });
            // the existence statistic: its settings and offset (the chains are in the file's imm part)
            let imm = header.as_ref().and_then(|h| h.get("existence_imm")).map(|v| {
                let (spec, off) = v.rsplit_once('\t').unwrap_or_else(|| die(&format!("Error: {}: existence_imm", path.display()), 4));
                (spec.to_string(), off.parse::<f64>().ok().filter(|x| x.is_finite() && x.abs() <= 1e4).unwrap_or_else(|| die(&format!("Error: {}: existence_imm", path.display()), 4)))
            });
            // the calibration: its settings and the genome's calibrated offset
            let calib = header.as_ref().and_then(|h| h.get("existence_calib")).map(|v| {
                let msg = format!("Error: {}: existence_calib", path.display());
                let (set, d) = v.rsplit_once('\t').unwrap_or_else(|| die(&msg, 4));
                (set.to_string(), d.parse::<f64>().ok().filter(|x| x.is_finite() && x.abs() <= 1e4).unwrap_or_else(|| die(&msg, 4)))
            });
            // what the options need from the file, checked before any start model is trained on the input
            if args.settings.existence_mix.is_some() && exmix.is_none() {
                die(&format!("Error: {} was not trained with Skuld's model (it has no existence-mix offset); train a new file with the model you call with", path.display()), 4);
            }
            if args.settings.existence_imm.is_some() && imm.is_none() {
                die(&format!("Error: {} has no existence-statistic model{}", path.display(), trained_hint(path)), 4);
            }
            // leaving repeats out (train_dedup) changes what was trained on: a file and a call must agree on it
            if let Some(h) = header.as_ref() {
                let file = h.get("train_dedup").map(String::as_str);
                let want = args.settings.train_dedup.map(|l| l.to_string());
                if file != want.as_deref() {
                    match file {
                        Some(f) => die(&format!("Error: {} was trained with other settings (repeats of {f} nt or more left out){}", path.display(), trained_hint(path)), 4),
                        None => die(&format!("Error: {} was trained without leaving repeats out{}", path.display(), trained_hint(path)), 4),
                    }
                }
            }
            // the options that shaped training and the Skuld version that made the file: a call that differs does not
            // reproduce one run with its options
            if let Some(h) = header.as_ref() {
                let file = h.get("trained_with").map_or("none", String::as_str);
                let call = if args.state.trained_with.is_empty() { "none" } else { args.state.trained_with.as_str() };
                if file != call {
                    eprintln!(
                        "Warning: {} was trained with {file} and this call gives {call}, of the options a training file records (training and calling apart reproduce one run only with the same options)",
                        path.display()
                    );
                    trained_with_file = Some(file.to_string());
                }
                if let Some(v) = h.get("version").filter(|v| v.as_str() != VERSION) {
                    eprintln!("Warning: {} was made by Skuld {v}; this is Skuld {VERSION}", path.display());
                }
            }
            (c, m, exmix, imm, calib)
        }
        None => (None, None, None, None, None),
    };

    let gr = posterior::Grammar { tau: args.settings.tau, ..Default::default() };
    // gene finding's overlap rule in the calling-time posterior, so the posteriors reported with the calls follow the
    // calls; training (start models, the existence offset) keeps Prodigal's
    let gr_call = if args.settings.max_same_overlap > dp::MAX_SAM_OVLP {
        posterior::Grammar { max_same_ovlp: args.settings.max_same_overlap + 3, same_pen: args.settings.overlap_penalty, same_base: args.settings.overlap_cost, ..gr }
    } else {
        gr
    };
    let mut params = params;
    if let Some(v) = args.settings.trunc_scale {
        params.trunc_scale = v;
    }
    if let Some(v) = args.settings.long_orf_floor {
        params.long_floor = v;
    }
    // with the coding EM (Skuld's model): unknown letters are left out of the counts and score 0, not read as C as in
    // Prodigal
    params.neutral_unknown = args.settings.coding_em > 0 || args.settings.model == Model::Skuld;
    // the training sequence's nodes and the sequence-only part of scoring them (score::RecordCache), made once for the
    // coding EM, the context and mechanism models and the existence statistic, which score them with their own
    // parameters (a minimum gene length other than Prodigal's makes its own nodes)
    let training_nodes: std::cell::OnceCell<std::sync::Arc<TrainingNodes>> = std::cell::OnceCell::new();
    let training_set = |p: &params::Params| -> std::sync::Arc<TrainingNodes> {
        training_nodes
            .get_or_init(|| {
                let key = (p.table, args.closed, p.neutral_unknown);
                if let Some(h) = args.state.training_nodes.as_ref().filter(|h| h.key == key) {
                    return h.clone();
                }
                let t = training();
                let tn = node::create_nodes(&t.seq, p.table, args.closed);
                let cache = score::RecordCache::new(&tn, &t.seq, p.table, args.closed, p.neutral_unknown);
                let lattice = posterior::Lattice::new(&tn);
                std::sync::Arc::new(TrainingNodes { key, nodes: tn, cache, lattice })
            })
            .clone()
    };
    let score_training_nodes = |p: &params::Params, atyp: Option<&atypical::Atypical>, min_gene: i64| -> Vec<node::Node> {
        let t = training();
        if min_gene != node::MIN_GENE {
            let mut tn = node::create_nodes_with(&t.seq, p.table, args.closed, min_gene, node::MIN_EDGE_GENE);
            score::score_record_with(&mut tn, &t.seq, p, args.closed, atyp);
            return tn;
        }
        let set = training_set(p);
        let mut tn = set.nodes.clone();
        score::score_record_cached(&mut tn, &t.seq, p, atyp, &set.cache);
        tn
    };
    // coding EM is part of training: its hexamer table goes into a new training file, and calling with an existing
    // training file uses the table there instead of re-estimating it on the input
    if args.settings.coding_em > 0 && existing.is_none() {
        let t = training();
        for _ in 0..args.settings.coding_em {
            let tn = score_training_nodes(&params, None, node::MIN_GENE);
            let post = posterior::infer_on(&training_set(&params).lattice, &tn, params.st_wt, &gr);
            match em::reestimate_hexamers(&t.seq, &tn, &post) {
                Some(dc) => params.gene_dc = dc,
                None => eprintln!("Warning: coding EM: no likely gene on the training sequence; the coding table is kept as trained"),
            }
        }
        if let Some(tp) = trained_params.as_mut() {
            tp.gene_dc = params.gene_dc.clone();
        }
    }
    // a gate restart run ahead stops once the gate is off (gate.rs)
    if args.state.ahead.as_ref().is_some_and(|a| a.dropped()) {
        return;
    }
    let params = params;
    let atyp = args.settings.builtin_atypical.then(|| atypical::Atypical::builtin(args.settings.atypical_prior));
    let (ctx_model, mut ctx_nodes) = if args.settings.context_k > 0 {
        if let Some(m) = file_ctx {
            (Some(m), None)
        } else {
            // a training file of Skuld's model holds its context model: without it, the file is damaged
            if let Some(path) = &existing {
                die(&format!("Error: {}: not a complete training file (its context model is missing)", path.display()), 4);
            }
            let t = training();
            let mut tn = score_training_nodes(&params, atyp.as_ref(), node::MIN_GENE);
            let base: Vec<f64> = tn.iter().map(|n| n.sscore).collect();
            let orf_list = score::orfs(&tn);
            let set = training_set(&params);
            let lattice = &set.lattice;
            let mut model = None;
            for _ in 0..args.settings.context_rounds {
                let post = posterior::infer_on(lattice, &tn, params.st_wt, &gr);
                let mut w = vec![0.0f64; tn.len()];
                for (k, c) in post.cands.iter().enumerate() {
                    w[c.start] = post.p_gene[k];
                }
                let m = context::ContextModel::train(&t.seq, &tn, &w, args.settings.context_k, 10, args.settings.context_prior);
                context::apply(&m, &t.seq, &mut tn, &orf_list, Some(&base), args.settings.context_weight);
                model = Some(m);
            }
            if let (Some(path), Some(m)) = (&args.context_out, model.as_ref()) {
                std::fs::write(path, m.to_text()).unwrap_or_else(|e| die(&format!("Error: {e}"), 7));
            }
            // the training nodes with the final context model applied: exactly what mechanism training would rebuild
            (model, Some(tn))
        }
    } else {
        (None, None)
    };
    if args.state.ahead.as_ref().is_some_and(|a| a.dropped()) {
        return;
    }
    let mech_set = mechanism::Settings {
        domain: match args.domain.to_ascii_lowercase().as_str() {
            "bacteria" => mechanism::Domain::Bacteria,
            "archaea" => mechanism::Domain::Archaea,
            _ => die(&format!("Error: --domain {} (bacteria or archaea)", args.domain), 15),
        },
        ..Default::default()
    };
    // the leaderless gate's decision in the mechanism block: the restart runs after the block, once the first run's
    // training data are freed
    let mut gate_on = false;
    let mech = if !args.settings.mechanisms {
        None
    } else if let Some(m) = file_mech {
        if !args.quiet {
            say(&args.state.ahead, mechanism::describe(&m));
        }
        Some(m)
    } else {
        // as the context model above
        if let Some(path) = &existing {
            die(&format!("Error: {}: not a complete training file (its initiation-mechanism model is missing)", path.display()), 4);
        }
        let t = training();
        let tn = match ctx_nodes.take() {
            Some(tn) => tn,
            None => {
                let mut tn = score_training_nodes(&params, atyp.as_ref(), node::MIN_GENE);
                if let Some(m) = ctx_model.as_ref() {
                    let orf_list = score::orfs(&tn);
                    context::apply(m, &t.seq, &mut tn, &orf_list, None, args.settings.context_weight);
                }
                tn
            }
        };
        // the posterior and the gene heads (Viterbi) read the same nodes: side by side
        let set = training_set(&params);
        let (post, heads) = par::join(|| posterior::infer_on(&set.lattice, &tn, params.st_wt, &gr), || mechanism::head_flags(&tn, &viterbi_genes(&tn, &params), mech_set.head_gap));
        // with the motif RBS model, the leaderless gate reads the SD-bin scores, which Prodigal trains for every genome
        let sd_r: Option<Vec<f64>> = motif_model(&args).then(|| {
            par::map(&tn, |nd| {
                if !nd.is_start() || nd.edge {
                    return 0.0;
                }
                let (s, st) = score::strand_view(&t.seq, nd);
                let b = sd::rbs_bins(s, st, nd.fwd(), &params.rbs_wt);
                params.rbs_wt[b[0]].max(params.rbs_wt[b[1]]) * params.st_wt
            })
        });
        let m = mechanism::train(&t.seq, &tn, &post, &heads, args.settings.tau, &mech_set, sd_r.as_deref());
        // where the leaderless gate is on, the motif model and the mechanism would both model the upstream promoter
        // signal, which lost starts (Synechocystis, S. coelicolor): those genomes are called with Prodigal's SD test
        // and the mechanism instead (the gate's restart). Chosen after the per-genome results.
        if motif_model(&args) && m.on && existing.is_none() {
            if !args.quiet {
                eprintln!("Leaderless genes are common in this genome: calling with Prodigal's ribosome-binding-site model");
            }
            gate_on = true;
            None
        } else {
            if !args.quiet {
                say(&args.state.ahead, mechanism::describe(&m));
            }
            if let Some(path) = &args.mechanism_out {
                std::fs::write(path, m.to_text()).unwrap_or_else(|e| die(&format!("Error: {e}"), 7));
            }
            Some(m)
        }
    };
    if gate_on {
        // the restart is a run of its own, after the mechanism block: the first run's training nodes, posterior and
        // models are freed before it (the training nodes go with the restart when it runs now)
        let handed = training_nodes.into_inner();
        match restart.take() {
            Some(r) => {
                drop(handed);
                r.go()
            }
            None => {
                let mut a = gate_restart(&args, training());
                a.state.training_nodes = handed;
                run(a)
            }
        }
        return;
    }
    // the gate stayed off: its restart run ahead is not needed
    drop(restart);
    // a gate restart run ahead goes on from here, with its messages and files, only if the gate called for it
    if args.state.ahead.as_ref().is_some_and(|a| !a.wait()) {
        return;
    }
    // the existence mix: its offset is trained on the training sequence, called as the record loop calls a record
    // (single-genome mode, no evidence), and kept in the training header
    let exmix = args.settings.existence_mix;
    // Skuld's own coding statistic for existence: its settings, and the built-in GC-binned library
    let imm_spec: Option<imm::Spec> = args.settings.existence_imm.clone();
    let imm_lib: Option<&imm::Library> = args.settings.builtin_imm_lib.then(|| imm::Library::builtin().unwrap_or_else(|e| die(&format!("Error: {e}"), 5)));
    let mut imm_model: Option<(imm::Model, f64)> = None;
    let calib_set = args.settings.calibrate_offset;
    let long_pen = args.settings.long_penalty;
    let calib_text = |c: (f64, f64, f64, f64)| calib_settings(&args, c);
    // the calibrated existence offset (over the count-matched one), in place of the existence mix's D
    let mut calib_d: Option<f64> = None;
    let exmix_offset: Option<f64> = match (exmix, ctx_model.as_ref()) {
        (Some((a, b, _)), Some(m)) => match (&existing, file_exmix) {
            (Some(path), Some((fa, fb, off))) => {
                if fa != a || fb != b {
                    die(&format!("Error: {} was trained with another existence mix ({fa},{fb}){}", path.display(), trained_hint(path)), 4);
                }
                if let Some(spec) = imm_spec.as_ref() {
                    let Some((fspec, ioff)) = file_imm.as_ref() else {
                        die(
                            &format!("Error: {} has no existence-statistic model{}", path.display(), trained_hint(path)),
                            4,
                        )
                    };
                    if *fspec != spec.canonical() {
                        die(&format!("Error: {} was trained with other existence-statistic settings ({fspec}){}", path.display(), trained_hint(path)), 4);
                    }
                    let text = existing_file
                        .as_ref()
                        .and_then(|f| f.imm.as_ref())
                        .unwrap_or_else(|| die(&format!("Error: {} has no coding chains (its imm part){}", path.display(), trained_hint(path)), 4));
                    let model = imm::Model::from_text(text, spec, imm_lib).unwrap_or_else(|e| die(&format!("Error: {}: coding chains: {e}", path.display()), 4));
                    imm_model = Some((model, *ioff));
                }
                match (calib_set, file_calib.as_ref()) {
                    (Some(c), Some((fset, d))) if *fset == calib_text(c) => calib_d = Some(*d),
                    (None, None) => {}
                    (_, Some((fset, _))) => die(&format!("Error: {} was calibrated with other settings ({fset}){}", path.display(), trained_hint(path)), 4),
                    (Some(_), None) => die(&format!("Error: {} has no calibrated offset{}", path.display(), trained_hint(path)), 4),
                }
                Some(off)
            }
            (Some(path), None) => die(
                &format!("Error: {} was not trained with Skuld's model (it has no existence-mix offset); train a new file with the model you call with", path.display()),
                4,
            ),
            (None, _) => {
                // the training nodes' lattice serves every posterior on these nodes
                let ex_set = (args.min_gene == node::MIN_GENE).then(|| training_set(&params));
                let (off, imm, calib) =
                    train_existence(&args, training(), &params, m, (a, b), mech.as_ref(), mech_set.head_gap, atyp.as_ref(), imm_lib, &gr, ex_set.as_deref(), &score_training_nodes);
                imm_model = imm;
                calib_d = calib;
                Some(off)
            }
        },
        (Some(_), None) => unreachable!("Skuld's model trains the context model with the existence mix"),
        (None, _) => None,
    };
    // training is done: its nodes and their sequence-only scores are not read again, and are freed before calling
    drop(training_nodes);
    // a new training file with its start models (Skuld's model)
    if let (Some(path), Some(p)) = (&write_to, &trained_params) {
        write_training(
            path,
            &args,
            p,
            ctx_model.as_ref(),
            mech.as_ref(),
            exmix.zip(exmix_offset).map(|((a, b, _), off)| (a, b, off)),
            imm_model.as_ref().map(|(m, off)| (m, *off)),
            calib_set.zip(calib_d),
        );
        create_empty_outputs(&args);
        return;
    }
    // calling: what a record's calling reads, gathered once (call_genome, call_record)
    let calling = Calling {
        params,
        library,
        meta_codes,
        atyp,
        gr,
        gr_call,
        ctx_model,
        mech,
        head_gap: mech_set.head_gap,
        exmix,
        exmix_offset,
        imm_model,
        calib_d,
        long_pen,
        // the rescue's profiles (a --profiles file was read before training)
        rescue_lib: args.settings.ribosomal_rescue.then(|| rescue_library(&args)),
        start_ev,
        orf_ev,
        frame_ev,
        // the same-strand overlap rule of gene finding (Prodigal's, unless max_same_overlap is larger, as in Skuld's
        // model)
        // (the rule's values were checked before training: validate_options)
        ovl: dp::Overlap { max_same: args.settings.max_same_overlap, pen: args.settings.overlap_penalty, base: args.settings.overlap_cost, opp_guard: args.settings.tweak_guard },
        // every output names Skuld, its version, the gene model and the options that set the calls (output::Tag); with
        // Prodigal's model the files are otherwise as Prodigal 2.6.3 writes them
        tag: output::Tag {
            source: "Skuld".to_string(),
            version: format!("Skuld.v{}", env!("CARGO_PKG_VERSION")),
            header: format!(
                "# Skuld {VERSION}; model={}{}; options={}{}",
                model_name(args.settings.model),
                trained_rbs.as_deref().or(rbs_label(&args)).map_or(String::new(), |r| format!("; rbs_model={r}")),
                if args.state.settings_line.is_empty() { "none" } else { args.state.settings_line.as_str() },
                trained_with_file.as_ref().map_or(String::new(), |t| format!("; trained_with={t}"))
            ),
        },
    };
    call_genome(&args, &calling, data);
}

/// Calling the genome once training is done: its records read, each called on its own (call_record), side by side, their
/// outputs written in record order to staged files that are kept only when the run succeeds, and what the evidence, the
/// profiles and the rRNA search found reported.
fn call_genome(args: &Args, cl: &Calling, data: &[u8]) {
    let mut ev_used = 0usize;
    let mut ev_starts_unmatched = 0usize;
    let mut orf_ev_used = 0usize;
    let mut rescued_n = 0usize;
    let mut rescued_short = 0usize;
    let (mut rrna_genes_all, mut rrna_masked_all) = (0usize, 0usize);
    let mut frame_ev_used = 0usize;
    // an empty record: Prodigal mode stops there, as Prodigal does (and says so); Skuld's model and metagenome mode
    // skip it
    let prodigal_mode = args.settings.model == Model::Prodigal;
    let read = seq::read_records(data, args.mask, prodigal_mode).unwrap_or_else(|e| die(&format!("Error: {e}"), 56));
    if read.dropped > 0 {
        eprintln!(
            "Warning: an empty sequence record ends the input here, as in Prodigal; {} later record(s) were not called (remove the empty record; Skuld's model skips it)",
            read.dropped
        );
    }
    if read.skipped > 0 && !prodigal_mode && !args.quiet {
        eprintln!("Note: {} empty sequence record(s) skipped", read.skipped);
    }
    let records = read.recs;
    if prodigal_mode && records.iter().any(|r| r.seq.masks.len() > seq::MAX_MASKS) {
        die(seq::TOO_MANY_MASKS, 55);
    }
    if records.is_empty() {
        die("Error:  no input sequences to analyze.", 18);
    }
    // outside Prodigal mode: repeated record names make protein IDs and evidence keys ambiguous
    if !prodigal_mode {
        let mut seen = std::collections::HashSet::new();
        if let Some(dup) = records.iter().find(|r| !seen.insert(r.short_header.as_str())) {
            eprintln!("Warning: record name {} occurs more than once; protein IDs and evidence keyed by record name are ambiguous", dup.short_header);
        }
    }
    // written to their staged files and renamed when the run succeeds (staged, commit_outputs)
    let open = |p: &Option<PathBuf>| -> Option<BufWriter<File>> { p.as_ref().map(|p| BufWriter::new(File::create(stage(p)).unwrap_or_else(|e| die(&format!("Error: cannot write {}: {e}", p.display()), 7)))) };
    let mut gff: Box<dyn Write> = match open(&args.output) {
        Some(w) => Box::new(w),
        None => Box::new(BufWriter::new(std::io::stdout())),
    };
    let mut prot = open(&args.proteins);
    let mut dna = open(&args.genes_dna);
    let mut starts = open(&args.starts);
    let mut post_out = open(&args.posteriors);
    let mut feat_out = open(&args.features);
    if let Some(w) = feat_out.as_mut() {
        wrote(writeln!(w, "record\tseqid\tstrand\tstart\tstop\ttype\tcscore\trscore\tuscore\ttscore\tsscore\tctx\tp_start_given_orf\tp_orf"), "--features");
    }
    if let Some(w) = post_out.as_mut() {
        wrote(writeln!(w, "record\tseqid\tstrand\tbegin\tend\tstart_type\tscore\tp_gene\tp_orf\tp_start_given_orf"), "--posteriors");
    }
    // the records side by side, taken one at a time by the threads (par::map_ordered), their outputs written in record
    // order; at most 64 waiting, so that a large input's outputs are not all held at once
    let indexed: Vec<(usize, &seq::Record)> = records.iter().enumerate().collect();
    let take = |c: Called| {
        wrote(gff.write_all(&c.gff), "the GFF output");
        let files = [(&mut prot, c.prot), (&mut dna, c.dna), (&mut starts, c.starts), (&mut post_out, c.post_out), (&mut feat_out, c.feat_out)];
        for (w, b) in files {
            if let (Some(w), Some(b)) = (w.as_mut(), b) {
                wrote(w.write_all(&b), "an output");
            }
        }
        rescued_n += c.rescued_n;
        rescued_short += c.rescued_short;
        rrna_genes_all += c.rrna_genes;
        rrna_masked_all += c.rrna_masked;
        ev_used += c.ev_used;
        ev_starts_unmatched += c.ev_starts_unmatched;
        orf_ev_used += c.orf_ev_used;
        frame_ev_used += c.frame_ev_used;
    };
    par::map_ordered(&indexed, 64, |&(k, rec)| call_record(args, cl, k, rec), take);
    // what the evidence matched: reported also under -q when keys matched no ORF, and an error when a file's keys matched
    // none, before any output is kept (otherwise malformed keys would give a run without the evidence, silently)
    let mut unmatched_all = Vec::new();
    for (kind, n, used) in [
        ("start", cl.start_ev.as_ref().map(|e| e.n_orfs()), ev_used),
        ("ORF", cl.orf_ev.as_ref().map(|e| e.n_orfs()), orf_ev_used),
        ("frame", cl.frame_ev.as_ref().map(|e| e.n_orfs()), frame_ev_used),
    ] {
        let Some(n) = n else { continue };
        if n > 0 && used == 0 {
            unmatched_all.push(kind);
        } else if used < n || !args.quiet {
            let what = if kind == "frame" { "shadow ORFs" } else { "ORFs" };
            eprintln!("{}{kind} evidence: {n} {what} in file, {used} used{}", if used < n { "Warning: " } else { "" }, if used < n { format!("; {} match no ORF of the input", n - used) } else { String::new() });
        }
    }
    if ev_starts_unmatched > 0 {
        eprintln!("Warning: start evidence: {ev_starts_unmatched} listed starts are not candidate starts of their ORFs (no start codon there, or a gene below the minimum length) and were left out");
    }
    if !unmatched_all.is_empty() {
        discard_outputs(args);
        die(&format!("Error: no key of the {} evidence matches an ORF of the input (seqid, strand and stop as in --features); no output file kept", unmatched_all.join(" / ")), 5);
    }
    if let (Some(lib), false) = (cl.rescue_lib, args.quiet) {
        eprintln!("Profiles ({} families): {} ORFs with a hit, {} of them shorter than {} bp", lib.profiles.len(), rescued_n, rescued_short, args.min_gene);
    }
    if args.settings.rrna_mask && !args.quiet {
        eprintln!("rRNA genes: {rrna_genes_all} found; {rrna_masked_all} candidate genes inside them left out");
    }
    wrote(gff.flush(), "the GFF output");
    for w in [prot, dna, starts, post_out, feat_out].into_iter().flatten() {
        let mut w = w;
        wrote(w.flush(), "an output");
    }
    commit_outputs(args);
}

/// One record called on its own (call_genome runs the records side by side): its ORFs scored with the trained models and
/// the evidence, its genes found, and its outputs in buffers, with its counts.
fn call_record(args: &Args, cl: &Calling, k: usize, rec: &seq::Record) -> Called {
    let Calling {
        params, library, meta_codes, atyp, gr, gr_call, ctx_model, mech, head_gap, exmix, exmix_offset, imm_model, calib_d, long_pen, rescue_lib, start_ev,
        orf_ev, frame_ev, ovl, tag,
    } = cl;
    let prodigal_mode = args.settings.model == Model::Prodigal;
    let rec_no = k + 1;
    let buffer = |p: &Option<PathBuf>| p.as_ref().map(|_| Vec::new());
    let mut gff: Vec<u8> = Vec::new();
    let (mut prot, mut starts, mut post_out) = (buffer(&args.proteins), buffer(&args.starts), buffer(&args.posteriors));
    let (mut dna, mut feat_out) = (buffer(&args.genes_dna), buffer(&args.features));
    let (mut rrna_genes, mut rrna_masked) = (0, 0);
    let (mut rescued_n, mut rescued_short, mut ev_used, mut orf_ev_used, mut frame_ev_used) = (0, 0, 0, 0, 0);
    let mut ev_starts_unmatched = 0;
    let chosen;
    let (params, meta_ctx, meta_mech): (&params::Params, Option<&context::ContextModel>, Option<&mechanism::Mechanism>) = if library.is_empty() {
        (params, None, None)
    } else {
        let (p, c, m) = choose_library_model(rec, library, args, meta_codes, atyp.as_ref(), gr);
        chosen = p;
        (&chosen, c, m)
    };
    let mut nodes = node::create_nodes_with(&rec.seq, params.table, args.closed, args.min_gene, node::MIN_EDGE_GENE);
    // the ribosomal-protein rescue: ORFs a profile passes, found before scoring; they get their start nodes
    // down to the rescue's minimum gene length (short genes such as bL37) and are scored as any ORF
    let rescued = rescue_lib.map(|lib| {
        let (h, added) = rescue::scan(lib, &rec.seq, params.table, args.closed, args.settings.rescue_min_gene.min(args.min_gene), &mut nodes);
        rescued_short += added;
        h
    });
    // the record's ORFs, fixed from here on (made once, not again by each step below); the rRNA search, which reads
    // the sequence only, beside the scoring
    let want_rrna = args.settings.rrna_mask;
    let (orf_list, rrna_found) = par::join(
        || score::score_record_with(&mut nodes, &rec.seq, params, args.closed, atyp.as_ref()),
        || want_rrna.then(|| rrna::Library::builtin().find(&rec.seq)),
    );
    // the start models (a library model's own context model in metagenome mode too, which like the start terms of
    // Skuld's model leaves each ORF's best score, how gene-like it is, unchanged), with the start evidence
    let contexts: Vec<(&context::ContextModel, f64)> =
        ctx_model.as_ref().map(|m| (m, args.settings.context_weight)).into_iter().chain(meta_ctx.map(|m| (m, args.meta_context_weight))).collect();
    apply_start_models(&mut nodes, &rec.seq, &orf_list, params, &contexts, mech.as_ref().or(meta_mech), *head_gap, args.settings.keep_gene_scores || meta_ctx.is_some(), |nodes| {
        if let Some(ev) = start_ev.as_ref() {
            let (used, unmatched) = evidence::apply(ev, &rec.short_header, nodes, &orf_list, args.settings.evidence_weight);
            ev_used += used;
            ev_starts_unmatched += unmatched;
        }
    });
    if let (Some((a, b, d)), Some(off), Some(m)) = (*exmix, *exmix_offset, ctx_model.as_ref()) {
        match imm_model.as_ref() {
            // Skuld's own coding statistic in place of the coding score at each ORF's best start, with the
            // existence mix's start terms
            Some((im, ioff)) => {
                let ch = imm::changes(&nodes, &rec.seq, m, a, b, im);
                imm::apply(&mut nodes, &ch, ioff + calib_d.unwrap_or(d));
            }
            None => score::existence_mix(&mut nodes, &orf_list, &rec.seq, m, a, b, off + d),
        }
    }
    if let Some((d, len)) = *long_pen {
        score::long_penalty(&mut nodes, &orf_list, d, len);
    }
    // the existence shift: every ORF (any length, open-ended ones included) moved by X
    if let Some(x) = args.settings.existence_shift {
        score::existence_shift(&mut nodes, &orf_list, x);
    }
    if let Some(ev) = orf_ev.as_ref() {
        orf_ev_used += evidence::apply_orf(ev, &rec.short_header, &mut nodes, &orf_list, args.orf_evidence_weight);
    }
    if let Some(ev) = frame_ev.as_ref() {
        frame_ev_used += evidence::apply_frame(ev, &rec.short_header, &mut nodes, &orf_list, &rec.seq, &params.gene_dc);
    }
    // the rescue's evidence: after the existence statistic, before posteriors and the DP
    if let Some(h) = rescued.as_ref() {
        rescue::apply(h, &mut nodes, &orf_list, args.settings.rescue_bonus, args.settings.rescue_start_penalty, profiles_file(args).is_none());
        rescued_n += h.len();
    }
    // the rRNA mask: after every score, before posteriors and the DP
    if let Some(found) = rrna_found {
        rrna_genes += found.len();
        rrna_masked += rrna::apply(&found, &mut nodes);
    }
    if let Some(w) = starts.as_mut() {
        output::write_starts(w, rec, rec_no, &nodes, params, tag).unwrap();
    }
    // Skuld's model and metagenome mode report each gene's posterior probabilities in the GFF; Prodigal mode stays
    // Prodigal's
    let post = if post_out.is_some() || feat_out.is_some() || !prodigal_mode {
        Some(posterior::infer(&nodes, params.st_wt, gr_call))
    } else {
        None
    };
    // the context score of every non-edge start, made once for --features
    let ctx_now = ctx_model.as_ref().or(meta_ctx);
    let ctx_scores: Option<Vec<f64>> = ctx_now
        .filter(|_| feat_out.is_some())
        .map(|m| nodes.iter().map(|n| if n.is_start() && !n.edge { m.score(&rec.seq, n) } else { 0.0 }).collect());
    if let (Some(w), Some(p)) = (post_out.as_mut(), post.as_ref()) {
        posterior::write_table(w, rec, rec_no, &nodes, p).unwrap();
    }
    if let (Some(w), Some(p)) = (feat_out.as_mut(), post.as_ref()) {
        for (_, p_orf, ks) in posterior::orf_summaries(p) {
            for &k in &ks {
                let c = &p.cands[k];
                let s = &nodes[c.start];
                let t = if s.edge { "Edge" } else { ["ATG", "GTG", "TTG"][s.typ as usize] };
                // the context model that chose the starts: the trained one, or the library model's in metagenome mode
                let ctx = match (ctx_scores.as_ref(), s.edge) {
                    (Some(v), false) => format!("{:.4}", v[c.start]),
                    _ => "NA".to_string(),
                };
                let cond = if p_orf > 0.0 { p.p_gene[k] / p_orf } else { 0.0 };
                writeln!(
                    w,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{:.6e}\t{:.6e}",
                    rec_no,
                    rec.short_header,
                    if s.fwd() { '+' } else { '-' },
                    s.ndx + 1,
                    nodes[c.stop].ndx + 1,
                    t,
                    s.cscore,
                    s.rscore,
                    s.uscore,
                    s.tscore,
                    s.sscore,
                    ctx,
                    cond,
                    p_orf
                )
                .unwrap();
            }
        }
    }
    let chain = dp::dprog_with(&mut nodes, dp::Mode::Final, &params.bias, params.st_wt, ovl);
    dp::modifiers_and_elimination(&mut nodes, &chain, params.st_wt);
    let mut genes = dp::gene_list(&nodes, &chain);
    dp::tweak_starts_with(&nodes, &mut genes, params.st_wt, ovl);
    // metagenome mode: a sequence whose best model barely beats "all non-coding" gets no genes (on wholly
    // non-coding contigs this removes 89% of reversed-decoy and all shuffled-decoy calls; real contigs below 20 per
    // kb are 0.2%, mostly rRNA operons, holding < 0.05% of their genes)
    let mut emptied = None;
    if let (Some(p), false) = (post.as_ref(), library.is_empty()) {
        let per_kb = p.log_z / (rec.seq.len() as f64 / 1000.0);
        if per_kb < args.min_contig_logz && !genes.is_empty() {
            emptied = Some(per_kb);
            genes.clear();
        }
    }
    let probs = post.as_ref().filter(|_| !prodigal_mode).map(|p| posterior::gene_probabilities(p, &genes));
    // with the rescue, genes of ORFs with a passing profile hit carry the profile's name
    let homology: Option<Vec<Option<&str>>> = rescued.as_ref().zip(*rescue_lib).map(|(h, lib)| {
        genes
            .iter()
            .map(|g| h.get(&(nodes[g.start].partner, nodes[g.start].strand)).map(|x| lib.profiles[x.hit.profile].name.as_str()))
            .collect()
    });
    output::write_gff(&mut gff, rec, rec_no, &nodes, &genes, params, probs.as_deref(), homology.as_deref(), tag).unwrap();
    if let Some(v) = emptied {
        writeln!(gff, "# Skuld: no genes called: log partition function {v:.1} per kb < {} (the sequence does not look protein-coding)", args.min_contig_logz).unwrap();
    }
    if let Some(w) = prot.as_mut() {
        output::write_proteins(w, rec, rec_no, &nodes, &genes, params).unwrap();
    }
    if let Some(w) = dna.as_mut() {
        output::write_genes_dna(w, rec, rec_no, &nodes, &genes, params).unwrap();
    }
    Called { gff, prot, dna, starts, post_out, feat_out, rrna_genes, rrna_masked, rescued_n, rescued_short, ev_used, ev_starts_unmatched, orf_ev_used, frame_ev_used }
}

#[cfg(test)]
mod gate_restart_tests {
    use super::*;

    /// The default model's rescue profiles survive the leaderless gate's restart, which is recorded as rbs_model sd-test
    #[test]
    fn default_restart_keeps_its_profiles() {
        let fasta = [b">x\n".to_vec(), b"ATGAAACGTACGTAG".repeat(2000), b"\n".to_vec()].concat();
        let t = std::sync::Arc::new(seq::read_training(&fasta, false).unwrap());
        let args = Args::try_parse_from(["skuld-core", "-i", "x.fna"]).unwrap();
        assert_eq!(args.settings.model, Model::Skuld);
        let restart = gate_restart(&args, &t);
        assert!(restart.state.gate_restarted && restart.settings.model == args.settings.model && rbs_label(&restart) == Some("sd-test"));
        assert_eq!(rescue_library(&args).profiles.len(), 128);
        assert_eq!(rescue_library(&restart).profiles.len(), 128);
    }
}
