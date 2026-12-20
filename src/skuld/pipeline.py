"""Skuld for one genome, the steps as in the paper: skuld-core trains on the genome (or reads a training file, -t) and,
in a first pass, lists the candidate genes; pLM-109Mf scores their proteins; the scores become evidence on the gene
model's scale (evidence.py, with the model's calibration); skuld-core calls the genes with that evidence (the second
pass). With --pLM none, skuld-core alone calls the genes with Skuld's model; with --model prodigal, with Prodigal's.
many.py runs the same steps (prepare, second_pass, alone) on many genomes.

The working files go to a new temporary folder, removed at the end: scores are never reused from another run."""
import dataclasses
import os
import pathlib
import re
import shutil
import stat
import sys
import tempfile
import time

from skuld import core, evidence, models, trainfile

# the second pass's messages that the training run has given already (when it ran here), or that only concern the
# pipeline's own evidence file
SECOND_PASS_DROP = ('ORF evidence:',)
TRAINED_HERE_DROP = ('Start sites:',)


class PipelineError(Exception):
    """A problem found by the skuld command itself: its message and the exit code to stop with."""

    def __init__(self, msg, code):
        super().__init__(msg)
        self.code = code


@dataclasses.dataclass
class Job:
    """One genome: its FASTA file, its outputs (gff None: standard output), a training file to call it with (None: train
    on it), and its work folder."""
    name: str
    fasta: str
    gff: str | None
    faa: str | None = None
    fna: str | None = None
    starts: str | None = None
    training: str | None = None
    work: str | None = None


@dataclasses.dataclass
class Prepared:
    """A genome after its first pass: its candidate genes (keys seqid, strand, stop; protein lengths; the proteins, None
    once scored), the null's sums over each protein after its first residue (log f0, log fc), the genome's GC band, the
    training file, and whether it was trained in this run."""
    keys: list
    lengths: list
    proteins: list | None
    s0: list
    sp: list
    band: int
    training: str
    trained_here: bool


@dataclasses.dataclass
class LanguageModel:
    """pLM-109Mf ready to score: the model, its calibration, `score` (a list of (key, protein) -> a list of (residues
    scored, summed log p*), in the same order, None where there is no score), where it runs, and the weights' file (None
    for a table of stored scores)."""
    model: models.Model
    cal: dict
    score: object
    where: str
    weights: str | None


def log_to_stderr(msg):
    print(msg, file = sys.stderr, flush = True)


def shaping_options(opts, many = False):
    """The options given that shape training and calling, passed on to every run of skuld-core as they were given (with
    --genomes, skuld-core runs with one thread: the genomes run side by side instead)."""
    out = []
    if opts.g is not None:
        out += ['-g', opts.g]
    for flag, on in (('-c', opts.c), ('-m', opts.m), ('-n', opts.n)):
        if on:
            out.append(flag)
    if opts.model == 'prodigal':
        out += ['--model', 'prodigal']
    if opts.domain is not None:
        out += ['--domain', opts.domain]
    if opts.min_gene is not None:
        out += ['--min-gene', str(opts.min_gene)]
    if opts.profiles is not None:
        out += ['--profiles', opts.profiles]
    if opts.threads is not None and not many:
        out += ['--threads', str(opts.threads)]
    return out


def quiet(opts, many = False):
    """skuld-core's -q: as given for one genome; with --genomes its messages are kept and only its warnings shown."""
    return ['-q'] if opts.q and not many else []


def file_outputs(job):
    """The outputs skuld-core writes itself: proteins (-a), the genes' DNA (-d), all candidate starts (-s)."""
    out = []
    for flag, path in (('-a', job.faa), ('-d', job.fna), ('-s', job.starts)):
        if path is not None:
            out += [flag, path]
    return out


def special(path):
    """An existing path that is not a plain file or a folder (a device such as /dev/null, a named pipe; through a link
    too): an output there is written as it is, never replaced, and several outputs may share it, as in skuld-core."""
    return os.path.exists(path) and not os.path.isfile(path) and not os.path.isdir(path)


def identity(path):
    """What makes two paths one file: the real path, and for an existing plain file its device and inode (a hard link
    has another path but the same inode)."""
    try:
        st = os.stat(path)
        inode = (st.st_dev, st.st_ino) if stat.S_ISREG(st.st_mode) else None
    except OSError:
        inode = None
    return os.path.realpath(path), inode


def same_file(a, b):
    return a[0] == b[0] or (a[1] is not None and a[1] == b[1])


def input_files(opts, genomes):
    """Every file a run reads, as (option, path): the genomes, an existing training file, the profiles, the weights given
    or kept in Skuld's cache, and a table of stored scores. No output may be one of them."""
    from skuld import weights
    out = [('-i' if opts.genomes is None else '--genomes', g) for g in genomes]
    if opts.t is not None and os.path.exists(opts.t):
        out.append(('-t', opts.t))
    for flag, path in (('--profiles', None if opts.profiles == 'none' else opts.profiles), ('--weights', opts.weights), ('--scores', opts.scores)):
        if path is not None:
            out.append((flag, path))
    cached = weights.cache_dir() / models.get().weights_file
    if cached.exists():
        out.append(('the cached weights', str(cached)))
    return out


def check_output(flag, path, inputs, seen, probed = None):
    """One output checked before any work: not a folder, in a folder that exists and takes a new file, not an input (under
    any name, a hard link too), not another output. `inputs`: [(option, path, identity)]; `seen`: [(option, identity)]
    of the outputs checked before, to which this one is added; `probed`: the folders already tried (a set)."""
    if os.path.isdir(path):
        raise PipelineError(f'{flag} {path}: a folder, not a file', 7)
    if special(path):
        return
    parent = pathlib.Path(path).parent
    folder = parent if str(parent) else pathlib.Path('.')
    if not folder.is_dir():
        raise PipelineError(f'{flag} {path}: no folder {parent}', 7)
    # every output is written through a new file beside it, renamed when complete: the folder must take one (tried
    # with a file made and removed, as skuld-core does; asking for permissions can be wrong on network file systems)
    if probed is None or folder.resolve() not in probed:
        try:
            fd, probe = tempfile.mkstemp(prefix = '.skuld-check-', dir = folder)
            os.close(fd)
            os.unlink(probe)
        except OSError as e:
            raise PipelineError(f'{flag} {path}: cannot write in {folder} ({e.strerror or e})', 7) from None
        if probed is not None:
            probed.add(folder.resolve())
    me = identity(path)
    for iflag, ipath, ident in inputs:
        if same_file(me, ident):
            raise PipelineError(f'{flag} {path} is also an input ({iflag} {ipath})', 7)
    for sflag, ident in seen:
        if same_file(me, ident):
            raise PipelineError(f'{flag} and {sflag} name the same file, {path}', 7)
    seen.append((flag, me))


def check_outputs(opts):
    """The output files checked before any work (the second pass writes them only after the language model has run)."""
    inputs = [(flag, p, identity(p)) for flag, p in input_files(opts, [opts.i])]
    seen = []
    for flag, p in (('-o', opts.o), ('-a', opts.a), ('-d', opts.d), ('-s', opts.s)):
        if p is not None:
            check_output(flag, p, inputs, seen)


HEADER = re.compile(r'^(# Skuld [^;]*; model=[^;]*(?:; rbs_model=[^;]*)?); options=(.*?)((?:; trained_with=.*)?)$')


def finish_gff(src, dest, plm):
    """skuld-core's GFF of the last pass to `dest` (None: standard output). Its header line names the language model
    (`plm`: the model's name, or 'none') and leaves out the options that only pass the pipeline's evidence file. Returns
    the number of genes."""
    lines = pathlib.Path(src).read_text().split('\n')
    for k, line in enumerate(lines[:4]):
        m = HEADER.match(line)
        if m:
            opts = re.sub(r'--orf-evidence-weight \S+', '', m.group(2))
            opts = re.sub(r'--orf-evidence \S+', '', opts)
            opts = ' '.join(opts.split()) or 'none'
            lines[k] = f'{m.group(1)}; pLM={plm}; options={opts}{m.group(3)}'
            break
    else:
        raise PipelineError(f'{src}: no "# Skuld" header line in skuld-core\'s GFF', 1)
    text = '\n'.join(lines)
    genes = text.count('\tCDS\t')
    if dest is None:
        sys.stdout.write(text)
        sys.stdout.flush()
        return genes
    # a device such as /dev/null or a named pipe (through a link too): written as it is, never replaced
    if special(dest):
        try:
            with open(dest, 'w') as f:
                f.write(text)
        except OSError as e:
            raise PipelineError(f'cannot write {dest}: {e.strerror or e}', 7) from None
        return genes
    # through a file beside the target, renamed when complete; a link stays a link (the file it names is replaced)
    target = pathlib.Path(os.path.realpath(dest))
    part = target.with_name(f'.{target.name}.skuld-{os.getpid()}')
    try:
        part.write_text(text)
        part.replace(target)
    except OSError as e:
        part.unlink(missing_ok = True)
        raise PipelineError(f'cannot write {dest}: {e.strerror or e}', 7) from None
    return genes


def count_genes(gff):
    with open(gff) as f:
        return sum(1 for line in f if '\tCDS\t' in line)


def calibration():
    """pLM-109Mf and its calibration, checked (a missing or damaged file stops the run with a message)."""
    model = models.get()
    try:
        return model, models.calibration(model)
    except (ValueError, OSError) as e:
        raise PipelineError(f'the language model\'s calibration: {e}', 1) from None


def language_model(opts, log = log_to_stderr, threads = None):
    """pLM-109Mf ready to score (or, with --scores, a table of stored scores in its place): its calibration, PyTorch, the
    weights (downloaded once; `log` says so), the device. `threads`: PyTorch's CPU threads (None: its own choice)."""
    model, cal = calibration()
    if opts.scores is not None:
        table = evidence.read_scores(opts.scores)

        def stored(items, log = None):
            return [table.get(evidence.orf_id(key)) for key, _ in items]

        return LanguageModel(model, cal, stored, f'scores read from {opts.scores}', None)
    try:
        from skuld.plm import score as plm
    except ImportError as e:
        raise PipelineError(f'the language model needs PyTorch and NumPy ({e}); --pLM none calls the genes without it', 6) from None
    from skuld import weights
    try:
        path = weights.locate(model, opts.weights, log)
    except weights.WeightsError as e:
        raise PipelineError(str(e), 6) from None
    try:
        device, dtype, max_tokens, exact = plm.device_and_dtype(opts.device)
    except RuntimeError as e:
        raise PipelineError(str(e), 15) from None
    try:
        scorer = plm.Scorer(path, threads, device, dtype)
    except Exception as e:  # noqa: BLE001 (any failure to load the model ends the run with its message)
        raise PipelineError(f'the language model cannot be loaded on {device}: {type(e).__name__}: {e}', 6) from None

    def score(items, log = None):
        return plm.score_with(scorer, [p for _, p in items], max_tokens, exact, log)

    return LanguageModel(model, cal, score, f'{device} ({dtype})', str(path))


def prepare(job, opts, many = False):
    """Training (unless the job has a training file) and the first pass: the candidate genes, their proteins and the
    null's sums. Returns (Prepared, skuld-core's messages if kept). With `many` skuld-core's messages are kept, not shown."""
    shape = shaping_options(opts, many)
    work = pathlib.Path(job.work)
    lines = []
    training, trained_here = job.training, job.training is None
    if trained_here:
        training = str(work / 'genome.trn')
        lines += core.run(['-i', job.fasta, '-t', training] + shape + quiet(opts, many), capture = many)
    pass1, features = work / 'pass1.gff', work / 'features.tsv'
    core.run(['-i', job.fasta, '-t', training] + shape + ['-q', '-o', pass1, '--features', features], capture = True)
    genome = evidence.read_genome(job.fasta)
    code = evidence.genetic_code(pass1)
    orfs = evidence.candidates(features, genome, code)
    # the amino-acid make-up and GC band the evidence compares with: with a training file given, its genome's, kept in
    # the file (a plasmid or a short contig called with a related genome's file rests on that genome, not on its own few
    # genes); otherwise, and for a file that lacks them (made by skuld-core alone), this genome's own
    reference = None if trained_here else trainfile.read_reference(training)
    if reference is not None:
        f0, fc, band = reference['f0'], reference['fc'], reference['band']
    else:
        f0, fc = evidence.frequencies(genome, pass1, code)
        band = evidence.gc_band(evidence.gc_percent(genome))
        if not trained_here:
            lines.append(f'Note: {training} holds no amino-acid make-up of its genome (made by skuld-core alone): the language '
                         'model\'s evidence takes it from this input')
    s0, sp = evidence.sums(orfs, *evidence.logs(f0, fc))
    prep = Prepared(keys = [k for k, _, _ in orfs], lengths = [n for _, _, n in orfs], proteins = [p for _, p, _ in orfs],
                    s0 = s0, sp = sp, band = band, training = training, trained_here = trained_here)
    if opts.keep_work is None:
        features.unlink()
        pass1.unlink()
    return prep, lines


def second_pass(job, opts, prep, ev, rows, model, many = False):
    """skuld-core's second pass with the language model's evidence (the file `ev`, `rows` rows), and the GFF finished.
    Returns (genes, skuld-core's messages without those the pipeline makes redundant)."""
    with_ev = ['--orf-evidence', ev, '--orf-evidence-weight', str(model.weight)] if rows else []
    out_gff = pathlib.Path(job.work) / 'calls.gff'
    lines = core.run(['-i', job.fasta, '-t', prep.training] + shaping_options(opts, many) + with_ev + ['-o', out_gff] + file_outputs(job)
                     + quiet(opts, many), capture = True)
    genes = finish_gff(out_gff, job.gff, model.name)
    drop = SECOND_PASS_DROP + (TRAINED_HERE_DROP if prep.trained_here else ())
    return genes, [line for line in lines if not line.startswith(drop)]


def alone(job, opts, many = False):
    """skuld-core alone, in one run: Prodigal's model (its outputs as it writes them), or Skuld's without the language
    model (--pLM none). Returns (genes, skuld-core's messages if kept)."""
    shape = shaping_options(opts, many)
    given = ['-t', job.training] if job.training is not None else []
    if opts.model == 'prodigal':
        lines = core.run(['-i', job.fasta] + given + shape + (['-o', job.gff] if job.gff else []) + file_outputs(job) + quiet(opts, many),
                         capture = many, stdout = job.gff is None)
        return (count_genes(job.gff) if job.gff else None), lines
    out_gff = pathlib.Path(job.work) / 'calls.gff'
    lines = core.run(['-i', job.fasta] + given + shape + ['-o', out_gff] + file_outputs(job) + quiet(opts, many), capture = many)
    return finish_gff(out_gff, job.gff, 'none'), lines


def keep_reference(opts, say, log):
    """After training (-t with a new file, Skuld's model): the first pass on the training genome, and the genome's
    amino-acid make-up and GC kept in the training file (its part 'reference'), for the language model's evidence when
    another genome is called with the file. They are what a run on the genome itself computes, so the genome called with
    its own file gets the same evidence as in one run."""
    work = pathlib.Path(tempfile.mkdtemp(prefix = 'skuld-'))
    try:
        pass1 = work / 'pass1.gff'
        core.run(['-i', opts.i, '-t', opts.t] + shaping_options(opts) + ['-q', '-o', pass1], capture = True)
        genome = evidence.read_genome(opts.i)
        f0, fc = evidence.frequencies(genome, pass1, evidence.genetic_code(pass1))
        gc = evidence.gc_percent(genome)
        trainfile.add_reference(opts.t, {'about': 'the training genome\'s amino-acid make-up and GC, for the language model\'s evidence',
                                         'f0': f0, 'fc': fc, 'gc_percent': gc, 'band': evidence.gc_band(gc)})
        say(f'Training file: the genome\'s amino-acid make-up and GC ({gc:.1f}%) kept for the language model\'s evidence')
    except evidence.EvidenceError as e:
        log(f'Warning: {opts.t} keeps no amino-acid make-up of its genome ({e}); a genome called with it takes its own')
    finally:
        shutil.rmtree(work, ignore_errors = True)


def work_folder(opts):
    """The run's work folder: a new temporary one, or --keep-work's (new or empty; kept)."""
    if opts.keep_work is None:
        return pathlib.Path(tempfile.mkdtemp(prefix = 'skuld-'))
    work = pathlib.Path(opts.keep_work)
    if work.exists() and any(work.iterdir()):
        raise PipelineError(f'--keep-work {work}: the folder is not empty', 15)
    work.mkdir(parents = True, exist_ok = True)
    return work


def call(opts, log = log_to_stderr):
    """One genome (-i), as the options say."""
    say = (lambda m: None) if opts.q else log
    # the input: a file (skuld-core checks what it holds)
    if opts.i == '-' or (os.path.exists(opts.i) and not os.path.isfile(opts.i) and not os.path.isdir(opts.i)):
        raise PipelineError(f'-i {opts.i}: the skuld command reads the genome from a file, not from standard input or a pipe', 5)
    if os.path.isdir(opts.i):
        raise PipelineError(f'-i {opts.i}: a folder, not a FASTA file (for the genomes in a folder: --genomes)', 5)
    if not os.path.isfile(opts.i):
        raise PipelineError(f'cannot read {opts.i}: no such file', 5)
    job = Job(name = os.path.basename(opts.i), fasta = opts.i, gff = opts.o, faa = opts.a, fna = opts.d, starts = opts.s, training = opts.t)
    # -t naming a file that does not exist: training only, as in Prodigal (the language model plays no part in training);
    # with Skuld's model the file then keeps the genome's amino-acid make-up for the language model's evidence
    if opts.t is not None and not os.path.exists(opts.t):
        core.run(['-i', opts.i, '-t', opts.t] + shaping_options(opts) + quiet(opts))
        if opts.model != 'prodigal':
            keep_reference(opts, say, log)
        return
    if opts.model == 'prodigal':
        alone(job, opts)
        return
    check_outputs(opts)
    use_lm = opts.pLM != 'none'
    if use_lm:
        calibration()
    work = work_folder(opts)
    job.work = str(work)
    try:
        if not use_lm:
            alone(job, opts)
            return
        # skuld-core reads the input first (training, the first pass): an input it refuses stops the run before the
        # language model's weights are fetched (a download of 438 MB the first time)
        prep, notes = prepare(job, opts)
        for line in notes:
            say(line)
        lm = language_model(opts, say, opts.threads or None)
        t0 = time.time()
        try:
            scores = lm.score(list(zip(prep.keys, prep.proteins)), None if opts.q else log)
        except Exception as e:  # noqa: BLE001 (the GPU out of memory, a fault in its library: exit 6, as with --genomes)
            raise PipelineError(f'the language model failed while scoring, on {lm.where}: {type(e).__name__}: {e}', 6) from None
        if lm.weights is not None:
            how = f'scored on {lm.where} in {time.time() - t0:.0f} s'
            evidence.write_scores(work / 'scores.tsv', {evidence.orf_id(k): s for k, s in zip(prep.keys, scores)},
                                  f'{lm.model.name} ({lm.weights}); {lm.where}')
        else:
            how = lm.where
        ev = work / 'evidence.tsv'
        rows = evidence.write_evidence(ev, prep, scores, lm.cal)
        say(f'Language model {lm.model.name}: {len(prep.keys):,} candidate proteins, {how}; evidence for {rows:,}')
        if not rows:
            say('Warning: no candidate gene has evidence from the language model; the calls are the gene model\'s alone')
        _, lines = second_pass(job, opts, prep, ev, rows, lm.model)
        for line in lines:
            print(line, file = sys.stderr, flush = True)
    finally:
        if opts.keep_work is None:
            shutil.rmtree(work, ignore_errors = True)
