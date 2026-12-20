"""The command `skuld`: reads the options and runs the pipeline, for one genome (-i; pipeline.py) or many (--genomes;
many.py).

Exit codes: skuld-core's are passed on (0 done; 2 the command line cannot be read; 3 -n with an existing training file;
4 a training-file problem; 5 an input problem; 7 an output problem; 8 a numerical failure; 9 an input that holds no
sequence; 10 too little sequence to train on: give -t a training file of a related genome; 15 options that do not go
together; as in Prodigal, 18 no sequence to call and 56 a sequence too long, and with --model prodigal 52 and 55 too
many runs of N). The skuld command adds 1 (a part of Skuld missing, broken or of another version, or skuld-core stopped
by a signal), 6 (the language model cannot run: its weights, PyTorch, or a failure while scoring), 11 (with --genomes:
some genomes failed, each reported), 130 (stopped with Ctrl-C) and 143 (stopped by a termination signal). The README
lists them too.
"""
import argparse
import signal
import sys

from skuld import __version__, core, evidence, models, pipeline

# -a, -d and -s with --genomes: switches (the files are named after each genome)
SWITCH = True
MANY_OUTPUTS = (('-a', 'a', 'proteins', '.faa'), ('-d', 'd', 'genes\' DNA', '.fna'), ('-s', 's', 'candidate starts', '.starts'))


def parser():
    p = argparse.ArgumentParser(
        prog = 'skuld',
        # options spelled in full only (--pLM none exactly; no shortened option reaches a hidden one)
        allow_abbrev = False,
        description = 'Skuld: the protein-coding genes of bacterial and archaeal genomes. By default Skuld\'s gene model with the '
                      f'protein language model {models.DEFAULT} as evidence; --pLM none leaves the language model out; --model '
                      'prodigal uses Prodigal 2.6.3\'s gene model.',
        epilog = 'One genome (-i): all records of the file are one genome; the GFF goes to standard output unless -o is given. Many '
                 'genomes (--genomes): each FASTA file is one genome; its outputs go to --outdir, named after the file. Messages go '
                 'to standard error.')
    p.add_argument('-i', metavar = 'FASTA', help = 'the genome (FASTA, may be gzipped)')
    p.add_argument('--genomes', metavar = 'DIR|LIST', help = 'many genomes: a folder (each FASTA file in it, gzipped or not: .fna, .fa, '
                                                             '.fasta, .fas) or a text file listing FASTA files, one per line')
    p.add_argument('--outdir', metavar = 'DIR', help = 'with --genomes: the folder for the outputs, NAME.gff for a genome in NAME.fna '
                                                       '(and NAME.faa, NAME.fna, NAME.starts with -a, -d, -s)')
    p.add_argument('-o', metavar = 'GFF', help = 'the genes (GFF3; default: standard output)')
    p.add_argument('-a', metavar = 'FAA', nargs = '?', const = SWITCH, help = 'the proteins (FASTA); with --genomes a switch')
    p.add_argument('-d', metavar = 'FNA', nargs = '?', const = SWITCH,
                   help = 'the genes\' DNA (FASTA), each gene from its first base to the end of its stop codon; with --genomes a switch')
    p.add_argument('-s', metavar = 'FILE', nargs = '?', const = SWITCH, help = 'every candidate start with its scores; with --genomes a switch')
    p.add_argument('-t', metavar = 'FILE', help = 'training file: used if it exists; otherwise Skuld trains on the genome, writes it '
                                                  'and stops (as Prodigal). For a genome too small to train on, give one made from a related genome')
    p.add_argument('-g', metavar = 'CODE', choices = ['11', '4', '25', 'auto'],
                   help = 'the genetic code: 11 (the default, as in Prodigal), 4, 25, or auto (chosen from the genome)')
    p.add_argument('-c', action = 'store_true', help = 'closed ends: no genes running off the ends of a sequence')
    p.add_argument('-m', action = 'store_true', help = 'no genes across runs of N')
    p.add_argument('-n', action = 'store_true', help = 'with --model prodigal: skip the Shine-Dalgarno test (Prodigal\'s -n)')
    p.add_argument('-f', metavar = 'FORMAT', choices = ['gff'], help = 'the output format: gff (the only one)')
    p.add_argument('--domain', choices = ['bacteria', 'archaea'], help = 'bacteria (the default) or archaea: the promoter motif '
                                                                         'Skuld starts from for genes without a ribosome-binding site')
    p.add_argument('--min-gene', metavar = 'BP', type = int, help = 'the shortest gene in bp, stop codon included (default 90, as in Prodigal)')
    p.add_argument('--profiles', metavar = 'FILE', help = 'profile HMMs (HMMER3, with GA lines) as evidence for genes, in place of the '
                                                         'built-in ribosomal-protein profiles; none: no profile evidence')
    p.add_argument('--pLM', choices = ['none'], help = f'none: no language model (by default Skuld uses {models.DEFAULT})')
    p.add_argument('--model', choices = ['prodigal'], help = 'prodigal: Prodigal 2.6.3\'s gene model (no language model)')
    p.add_argument('--weights', metavar = 'FILE', help = 'the language model\'s weights file (default: downloaded once to Skuld\'s cache; '
                                                        '$SKULD_CACHE, else ~/.cache/skuld)')
    p.add_argument('--device', choices = ['auto', 'cuda', 'mps', 'cpu'], default = 'auto',
                   help = 'where the language model runs: an NVIDIA GPU (cuda), Apple\'s GPU (mps) or the CPU (default auto: the first available)')
    p.add_argument('--threads', metavar = 'N', type = int, help = 'one genome: threads for the gene model (default 1; 0: the available cores, at '
                                                                 'most 8) and for the language model on the CPU (default: PyTorch\'s choice). '
                                                                 '--genomes: genomes worked on at once (default 1; 0: one per core). The '
                                                                 'gene model\'s calls are the same for any number')
    p.add_argument('-q', action = 'store_true', help = 'no progress messages (warnings and errors are still shown)')
    p.add_argument('-V', '--version', action = 'version', version = f'skuld {__version__}')
    # for tests and checks: a table of the language model's scores made beforehand (columns id, n_residues, sum_logp;
    # with --genomes, for every genome), and a folder (new or empty) to keep the working files in
    p.add_argument('--scores', metavar = 'FILE', help = argparse.SUPPRESS)
    p.add_argument('--keep-work', metavar = 'DIR', help = argparse.SUPPRESS)
    return p


def check(p, opts):
    """Options that do not go together (exit 15, as skuld-core's)."""
    if opts.i is None and opts.genomes is None:
        p.error('give -i FASTA (one genome) or --genomes DIR|LIST (many)')
    if opts.i is not None and opts.genomes is not None:
        stop('-i and --genomes: one or the other', 15)
    if opts.genomes is not None:
        if opts.outdir is None:
            stop('--genomes needs --outdir, the folder for the outputs', 15)
        if opts.o is not None:
            stop('-o: one genome only; with --genomes each genome\'s GFF goes to --outdir', 15)
        if opts.t is not None:
            stop('-t: one genome at a time (-i); with --genomes every genome is trained on itself', 15)
        for flag, attr, what, ext in MANY_OUTPUTS:
            if isinstance(getattr(opts, attr), str):
                stop(f'{flag} takes no file name with --genomes: the {what} go to OUTDIR/NAME{ext}', 15)
    else:
        if opts.outdir is not None:
            stop('--outdir: only with --genomes', 15)
        for flag, attr, _, _ in MANY_OUTPUTS:
            if getattr(opts, attr) is SWITCH:
                stop(f'{flag} needs a file name (a switch only with --genomes)', 15)
    lm_only = [flag for flag, v in (('--weights', opts.weights), ('--scores', opts.scores)) if v is not None]
    if opts.device != 'auto':
        lm_only.append('--device')
    if lm_only and (opts.pLM == 'none' or opts.model == 'prodigal'):
        why = '--pLM none' if opts.pLM == 'none' else '--model prodigal'
        stop(f'{" and ".join(lm_only)}: only with the language model, not with {why}', 15)
    if opts.keep_work is not None and opts.model == 'prodigal':
        stop('--keep-work: not with --model prodigal (skuld-core runs alone, with no working files)', 15)
    if opts.threads is not None and opts.threads < 0:
        stop('--threads: 0 or more', 15)


def stop(msg, code):
    if msg:
        print(f'Error: {msg}', file = sys.stderr, flush = True)
    sys.exit(code)


def _terminated(signum, frame):
    raise core.Terminated()


def main(argv = None):
    p = parser()
    opts = p.parse_args(argv)
    check(p, opts)
    # a termination signal (a cluster's time limit, `kill`) stops the run as Ctrl-C does: skuld-core stopped, its
    # unfinished files and the work folder removed
    signal.signal(signal.SIGTERM, _terminated)
    try:
        if opts.genomes is not None:
            from skuld import many
            if many.call_many(opts):
                sys.exit(many.SOME_FAILED)
        else:
            pipeline.call(opts)
    except (core.CoreError, pipeline.PipelineError, evidence.EvidenceError) as e:
        # skuld-core's messages, when they were kept (a pass whose messages are shown only if it fails)
        for line in getattr(e, 'lines', ()):
            print(line, file = sys.stderr, flush = True)
        stop(str(e), e.code)
    except KeyboardInterrupt:
        stop('stopped', 130)
    except core.Terminated:
        stop('stopped by a termination signal', 143)
    except BrokenPipeError:
        sys.exit(1)
