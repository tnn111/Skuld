"""Skuld on many genomes in one run: skuld --genomes DIR|LIST --outdir DIR.

Each FASTA file is one genome, called as `skuld -i` calls one (pipeline.py: the same steps and rules), its outputs named
after the file: OUTDIR/NAME.gff, and with -a, -d and -s (switches here) NAME.faa, NAME.fna and NAME.starts. Several
genomes are worked on at once (--threads), each in a process of its own: training and the first pass, then, once the
language model has scored its candidate proteins, the evidence and the second pass. One language-model worker, in this
process, scores the candidates of all the genomes waiting for it together (each distinct protein once), so that the GPU
gets large batches; while it scores, the other genomes' gene-model passes go on. A genome that fails is reported and
left out, the others are called, and the run ends with exit code 11.
"""
import concurrent.futures
import concurrent.futures.process
import dataclasses
import multiprocessing
import os
import pathlib
import queue
import shutil
import signal
import threading
import time

from skuld import core, evidence, pipeline
from skuld.pipeline import PipelineError

FASTA_EXTENSIONS = ('.fna', '.fa', '.fasta', '.fas')
SOME_FAILED = 11
# the most residues the language model takes in one go: more genomes waiting for it make larger batches, up to this
GPU_RESIDUES = 2_000_000


def is_fasta(name):
    """A FASTA file by its name: .fna, .fa, .fasta or .fas, gzipped or not (any case)."""
    low = name.lower()
    if low.endswith('.gz'):
        low = low[:-3]
    return low.endswith(FASTA_EXTENSIONS)


def genome_name(path):
    """A genome's name for its outputs: its file's name without .gz and the FASTA extension."""
    name = pathlib.Path(path).name
    if name.lower().endswith('.gz'):
        name = name[:-3]
    for ext in FASTA_EXTENSIONS:
        if name.lower().endswith(ext):
            return name[:-len(ext)]
    return name


def genome_files(spec):
    """The genomes' FASTA files: every FASTA file in the folder `spec` (not its subfolders; hidden files left aside), or
    the files a text file `spec` lists, one path per line (blank lines and lines starting with # left aside; a relative
    path is read from the current folder). Returns (files, the number of the folder's other files)."""
    p = pathlib.Path(spec)
    if p.is_dir():
        entries = sorted(x for x in p.iterdir() if not x.name.startswith('.'))
        files = [str(x) for x in entries if x.is_file() and is_fasta(x.name)]
        if not files:
            raise PipelineError(f'--genomes {spec}: no FASTA files in the folder (.fna, .fa, .fasta or .fas, gzipped or not)', 5)
        return files, len(entries) - len(files)
    if p.is_file():
        with open(p, 'rb') as f:
            head = f.read(4096)
        if head[:2] == b'\x1f\x8b' or head.lstrip().startswith(b'>'):
            raise PipelineError(f'--genomes {spec}: a FASTA file; give one genome with -i, or a list of genome files, one per line', 5)
        try:
            text = p.read_text(encoding = 'utf-8-sig')
        except UnicodeDecodeError:
            raise PipelineError(f'--genomes {spec}: not a text file listing genome files', 5) from None
        files = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith('#')]
        if not files:
            raise PipelineError(f'--genomes {spec}: the list names no files', 5)
        missing = [f for f in files if not os.path.isfile(f)]
        if missing:
            raise PipelineError(f'--genomes {spec}: {len(missing):,} listed file(s) not found, such as {missing[0]}', 5)
        return files, 0
    raise PipelineError(f'--genomes {spec}: no such folder or file', 5)


def make_jobs(opts, files):
    """One job per file, its outputs in --outdir; checked before any work: names unique (as a file system that ignores
    case sees them), no output an input."""
    seen = {}
    for f in files:
        key = genome_name(f).casefold()
        if key in seen:
            raise PipelineError(f'--genomes: {seen[key]} and {f} would give the same output names ({genome_name(f)}); rename one', 5)
        seen[key] = f
    outdir = pathlib.Path(opts.outdir)
    try:
        outdir.mkdir(parents = True, exist_ok = True)
    except OSError as e:
        raise PipelineError(f'--outdir {outdir}: {e.strerror or e}', 7) from None
    if not outdir.is_dir():
        raise PipelineError(f'--outdir {outdir}: not a folder', 7)

    def out(name, ext, on):
        return str(outdir / f'{name}{ext}') if on else None

    jobs = [pipeline.Job(name = genome_name(f), fasta = f, gff = out(genome_name(f), '.gff', True), faa = out(genome_name(f), '.faa', opts.a),
                         fna = out(genome_name(f), '.fna', opts.d), starts = out(genome_name(f), '.starts', opts.s)) for f in files]
    # no output a folder, an input (a genome, the profiles, the weights, stored scores; a hard link too) or another output
    inputs = [(flag, p, pipeline.identity(p)) for flag, p in pipeline.input_files(opts, files)]
    seen, probed = [], set()
    for j in jobs:
        for p in (j.gff, j.faa, j.fna, j.starts):
            if p is not None:
                try:
                    pipeline.check_output('--outdir', p, inputs, seen, probed)
                except PipelineError as e:
                    raise PipelineError(f'{e}; choose another --outdir', 7) from None
    return jobs


# ---------------------------------------------------------------- the work in the worker processes

def _worker_start():
    """Ctrl-C is handled by the main process: a worker only lets it pass to skuld-core (a handler, not SIG_IGN, so that
    skuld-core's processes are still stopped by it)."""
    signal.signal(signal.SIGINT, lambda signum, frame: None)


def _failure(e):
    """('failed', exit code, message) for a genome's error."""
    if isinstance(e, core.CoreError):
        errors = [line for line in e.lines if line.startswith('Error')] or e.lines[-3:] or [f'skuld-core stopped with exit code {e.code}']
        return 'failed', e.code, ' '.join(errors)
    if isinstance(e, (evidence.EvidenceError, PipelineError)):
        return 'failed', e.code, f'Error: {e}'
    return 'failed', 1, f'Error: {type(e).__name__}: {e}'


def _notes(lines):
    """skuld-core's warnings and notes among its messages."""
    return [line for line in lines if line.startswith(('Warning', 'Note'))]


def _done_with(job, opts):
    if opts.keep_work is None:
        shutil.rmtree(job.work, ignore_errors = True)


def prepare_task(job, opts):
    """Training and the first pass (pipeline.prepare)."""
    try:
        os.makedirs(job.work, exist_ok = True)
        prep, lines = pipeline.prepare(job, opts, many = True)
        return 'ok', prep, _notes(lines)
    except Exception as e:  # noqa: BLE001 (one genome's failure must not stop the others)
        _done_with(job, opts)
        return _failure(e)


def finish_task(job, opts, prep, scores, cal, model):
    """The language model's evidence and the second pass (pipeline.second_pass)."""
    try:
        ev = pathlib.Path(job.work) / 'evidence.tsv'
        rows = evidence.write_evidence(ev, prep, scores, cal)
        genes, lines = pipeline.second_pass(job, opts, prep, ev, rows, model, many = True)
        notes = ([] if rows else ['Warning: no candidate gene has evidence from the language model; the calls are the gene model\'s alone'])
        return 'ok', genes, notes + _notes(lines)
    except Exception as e:  # noqa: BLE001
        return _failure(e)
    finally:
        _done_with(job, opts)


def alone_task(job, opts):
    """skuld-core alone (pipeline.alone): --pLM none or --model prodigal."""
    try:
        os.makedirs(job.work, exist_ok = True)
        genes, lines = pipeline.alone(job, opts, many = True)
        return 'ok', genes, _notes(lines)
    except Exception as e:  # noqa: BLE001
        return _failure(e)
    finally:
        _done_with(job, opts)


# ---------------------------------------------------------------- the run

def _language_model_worker(lm, todo, events):
    """Takes the prepared genomes waiting (up to GPU_RESIDUES residues at a time), scores their candidates together and
    hands each genome its scores. Stops at None."""
    while True:
        first = todo.get()
        if first is None:
            return
        batch, size = [first], sum(first[1].lengths)
        while size < GPU_RESIDUES:
            try:
                nxt = todo.get_nowait()
            except queue.Empty:
                break
            if nxt is None:
                todo.put(None)
                break
            batch.append(nxt)
            size += sum(nxt[1].lengths)
        try:
            items = [(k, p) for _, prep in batch for k, p in zip(prep.keys, prep.proteins)]
            scores = lm.score(items)
            at = 0
            for i, prep in batch:
                events.put(('scored', i, scores[at:at + len(prep.keys)]))
                at += len(prep.keys)
        except Exception as e:  # noqa: BLE001 (reported by the main loop, which stops the run)
            events.put(('language model failed', None, f'{type(e).__name__}: {e}'))
            return


def call_many(opts, log = pipeline.log_to_stderr):
    """Every genome of --genomes, its outputs in --outdir. Returns the names of the genomes that failed."""
    say = (lambda m: None) if opts.q else log
    files, others = genome_files(opts.genomes)
    jobs = make_jobs(opts, files)
    core.binary()
    # genomes at a time: --threads (default 1; 0: one per available core)
    if opts.threads is None:
        workers = 1
    elif opts.threads == 0:
        workers = os.cpu_count() or 1
    else:
        workers = opts.threads
    use_lm = opts.pLM != 'none' and opts.model != 'prodigal'
    lm = pipeline.language_model(opts, say) if use_lm else None
    work = pipeline.work_folder(opts)
    for j in jobs:
        j.work = str(work / j.name)
    aside = f' ({others:,} other file{"s" if others != 1 else ""} left aside)' if others else ''
    model_text = (f'language model {lm.model.name}, {lm.where}' if lm else 'Prodigal\'s model' if opts.model == 'prodigal'
                  else 'no language model')
    say(f'Skuld: {len(jobs):,} genome{"s" if len(jobs) != 1 else ""} from {opts.genomes}{aside}; {model_text}; '
        f'{workers} at a time; outputs in {opts.outdir}')
    t0 = time.time()
    events = queue.Queue()
    pool = concurrent.futures.ProcessPoolExecutor(workers, mp_context = multiprocessing.get_context('spawn'), initializer = _worker_start)
    todo = queue.Queue()
    lm_thread = None
    if lm is not None:
        lm_thread = threading.Thread(target = _language_model_worker, args = (lm, todo, events), daemon = True)
        lm_thread.start()
    # genomes started and not yet finished, at most: enough to keep the workers and the language model busy, few enough
    # that the proteins waiting for the language model stay a modest amount of memory
    limit = 2 * workers + 2 if lm is not None else len(jobs)
    waiting = list(range(len(jobs)))[::-1]
    started = finished = 0
    failed = []
    preps = {}

    def submit(kind, i, fn, *args):
        try:
            fut = pool.submit(fn, *args)
        except (concurrent.futures.process.BrokenProcessPool, RuntimeError) as e:
            raise PipelineError(f'a worker process failed: {type(e).__name__}: {e}', 1) from None
        fut.add_done_callback(lambda f: events.put((kind, i, f)))

    def start_more():
        nonlocal started
        while waiting and started - finished < limit:
            i = waiting.pop()
            started += 1
            if lm is not None:
                submit('prepared', i, prepare_task, jobs[i], opts)
            else:
                submit('called', i, alone_task, jobs[i], opts)

    def result(fut):
        try:
            return fut.result()
        except Exception as e:  # noqa: BLE001 (a worker process died: the run cannot go on)
            raise PipelineError(f'a worker process failed: {type(e).__name__}: {e}', 1) from None

    def notes(name, lines):
        """skuld-core's warnings and notes for a genome (with -q its warnings only)."""
        for line in lines:
            if not (opts.q and line.startswith('Note')):
                log(f'{name}: {line}')

    def report(i, r):
        nonlocal finished
        finished += 1
        job = jobs[i]
        if r[0] == 'ok':
            notes(job.name, r[2])
            say(f'{job.name}: {r[1]:,} genes ({finished:,} of {len(jobs):,})')
        else:
            failed.append(job.name)
            # the GFF is written last, so one there now is from an earlier run, not a result of this one
            old = f'; {job.gff} is from an earlier run' if os.path.exists(job.gff) else ''
            log(f'{job.name}: failed (exit {r[1]}): {r[2]}{old} ({finished:,} of {len(jobs):,})')

    try:
        start_more()
        while finished < len(jobs):
            kind, i, payload = events.get()
            if kind == 'language model failed':
                raise PipelineError(f'the language model failed: {payload}', 6)
            if kind == 'prepared':
                r = result(payload)
                if r[0] != 'ok':
                    report(i, r)
                    start_more()
                    continue
                prep = r[1]
                notes(jobs[i].name, r[2])
                preps[i] = prep
                todo.put((i, prep))
            elif kind == 'scored':
                prep = dataclasses.replace(preps.pop(i), proteins = None)
                submit('called', i, finish_task, jobs[i], opts, prep, payload, lm.cal, lm.model)
            else:
                report(i, result(payload))
                start_more()
    finally:
        # the work folder is removed even when the wait for the workers is itself stopped (a second Ctrl-C)
        try:
            todo.put(None)
            pool.shutdown(wait = True, cancel_futures = True)
        finally:
            if opts.keep_work is None:
                shutil.rmtree(work, ignore_errors = True)
    secs = time.time() - t0
    took = f'{secs:.0f} s' if secs < 100 else f'{secs / 60:.1f} min' if secs < 6000 else f'{secs / 3600:.1f} h'
    summary = f'{len(jobs):,} genome{"s" if len(jobs) != 1 else ""} in {took}: {len(jobs) - len(failed):,} called'
    if failed:
        shown = ', '.join(failed[:10]) + (f' and {len(failed) - 10:,} more' if len(failed) > 10 else '')
        log(f'{summary}, {len(failed):,} failed: {shown}')
    else:
        say(summary)
    return failed
