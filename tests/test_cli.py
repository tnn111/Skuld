"""The skuld command on TM7x: the default (Skuld's gene model with pLM-109Mf's evidence, from the model's stored scores),
--pLM none and --model prodigal against the expected files; a training file; the GFF on standard output; many genomes in
one run (--genomes); inputs and options refused. skuld-core must be built first ($SKULD_CORE, else
skuld-core/target/release/skuld-core).

With $SKULD_TEST_INSTALLED naming the skuld command of an installed package, the tests run that instead of the source
tree, with the skuld-core installed beside it (CI tests the built wheel this way). With $SKULD_WEIGHTS naming pLM-109Mf's
weights and PyTorch installed, one more test runs the language model itself."""
import csv
import gzip
import importlib.util
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / 'tests' / 'data'
GENOME = DATA / 'tm7x.fna.gz'
SCORES = DATA / 'tm7x.pLM-109Mf.scores.tsv'
CORE = os.environ.get('SKULD_CORE') or str(ROOT / 'skuld-core' / 'target' / 'release' / 'skuld-core')
INSTALLED = os.environ.get('SKULD_TEST_INSTALLED')


def command(extra = None):
    """The skuld command and its environment: the source tree's, or with $SKULD_TEST_INSTALLED an installed package's
    (its own skuld-core, nothing from the source tree); `extra`: more environment variables."""
    if INSTALLED:
        env = {k: v for k, v in os.environ.items() if k not in ('SKULD_CORE', 'PYTHONPATH')}
        cmd = [INSTALLED]
    else:
        assert pathlib.Path(CORE).is_file(), f'skuld-core not built: {CORE} (cargo build --release in skuld-core)'
        env = dict(os.environ, SKULD_CORE = CORE, PYTHONPATH = str(ROOT / 'src') + os.pathsep + os.environ.get('PYTHONPATH', ''))
        cmd = [sys.executable, '-m', 'skuld']
    return cmd, dict(env, **(extra or {}))


def skuld(*args, code = 0, env = None):
    """The skuld command with `args`; its exit code must be `code`. Returns (standard output, standard error)."""
    cmd, full_env = command(env)
    r = subprocess.run(cmd + [str(a) for a in args], capture_output = True, text = True, env = full_env)
    assert r.returncode == code, f'skuld {" ".join(map(str, args))}: exit {r.returncode}, expected {code}\n{r.stderr}'
    if code != 0:
        assert 'Error:' in r.stderr or code == 2, f'no error message: {r.stderr}'
    return r.stdout, r.stderr


def unstamped(text):
    """The text without the build stamp ' (git ...)' of the header line."""
    out, rest = [], text
    while ' (git ' in rest:
        i = rest.index(' (git ')
        j = rest.find(')', i)
        if j < 0:
            break
        out.append(rest[:i])
        rest = rest[j + 1:]
    return ''.join(out) + rest


def close(a, b):
    """Two printed numbers that are equal, or differ by one unit of their last digit (both with a decimal point and the
    same number of digits after it), as in skuld-core's tests."""
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    d = len(a) - a.index('.') - 1 if '.' in a else 0
    db = len(b) - b.index('.') - 1 if '.' in b else 0
    return d > 0 and d == db and 'e' not in a.lower() and 'e' not in b.lower() and abs(x - y) <= 1.000001 * 10 ** -d


def same_calls(got, want, what):
    """The same lines, the build stamp aside; in a gene line, numbers may differ by one unit of their last printed digit."""
    g, w = unstamped(got).splitlines(), unstamped(want).splitlines()
    assert len(g) == len(w), f'{what}: {len(g)} lines, expected {len(w)}'
    for k, (a, b) in enumerate(zip(g, w)):
        if a == b:
            continue
        ca, cb = a.split('\t'), b.split('\t')
        ok = not a.startswith('#') and len(ca) == len(cb) == 9 and all(ca[i] == cb[i] or (i == 5 and close(ca[i], cb[i])) for i in range(8))
        if ok:
            fa, fb = ca[8].split(';'), cb[8].split(';')
            ok = len(fa) == len(fb) and all(x == y or (x.split('=')[0] == y.split('=')[0] and '=' in x and close(x.split('=', 1)[1], y.split('=', 1)[1]))
                                           for x, y in zip(fa, fb))
        assert ok, f'{what}, line {k + 1}:\n  got      {a}\n  expected {b}'


def gene_lines(text):
    return ''.join(line + '\n' for line in text.splitlines() if not line.startswith('#'))


def header(text):
    return next(line for line in unstamped(text).splitlines() if line.startswith('# Skuld '))


def expected(name):
    return (DATA / 'expected' / name).read_text()


def test_default_from_stored_scores(tmp_path):
    """Skuld's default, the language model's scores read from the stored table: the expected calls, proteins and genes'
    DNA, and the expected evidence."""
    gff, faa, fna, work = tmp_path / 'tm7x.gff', tmp_path / 'tm7x.faa', tmp_path / 'tm7x.fna', tmp_path / 'work'
    _, err = skuld('-i', GENOME, '--scores', SCORES, '-o', gff, '-a', faa, '-d', fna, '--keep-work', work)
    assert 'Language model pLM-109Mf: 752 candidate proteins' in err and 'evidence for 752' in err
    got = gff.read_text()
    assert header(got) == '# Skuld 0.1.0; model=skuld; rbs_model=sd-test; pLM=pLM-109Mf; options=none'
    same_calls(gene_lines(got), gene_lines(expected('tm7x.default.gff')), 'default')
    for out, name in ((faa, 'tm7x.default.faa.gz'), (fna, 'tm7x.default.fna.gz')):
        assert out.read_text() == gzip.open(DATA / 'expected' / name, 'rt').read(), name
    ev = [r for r in csv.reader(open(work / 'evidence.tsv'), delimiter = '\t')]
    want = [r for r in csv.reader(open(DATA / 'tm7x.evidence.tsv'), delimiter = '\t')]
    assert len(ev) == len(want) == 753
    assert all(a[:3] == b[:3] and close(a[3], b[3]) for a, b in zip(ev, want))


def test_training_file_then_calls(tmp_path):
    """-t with a new file trains and stops (as Prodigal), keeping the genome's amino-acid make-up and GC in the file;
    called from that file, the same evidence and calls as one run."""
    from skuld import trainfile
    trn, gff, work = tmp_path / 'tm7x.trn', tmp_path / 'tm7x.gff', tmp_path / 'work'
    out, _ = skuld('-i', GENOME, '-t', trn, '-q')
    assert trn.is_file() and out == ''
    reference = trainfile.read_reference(trn)
    assert reference['band'] == 1 and 44 < reference['gc_percent'] < 45
    assert abs(sum(reference['f0'].values()) - 1) < 1e-4 and abs(sum(reference['fc'].values()) - 1) < 1e-4
    skuld('-i', GENOME, '-t', trn, '--scores', SCORES, '-o', gff, '-q', '--keep-work', work)
    same_calls(gene_lines(gff.read_text()), gene_lines(expected('tm7x.default.gff')), 'default from a training file')
    assert (work / 'evidence.tsv').read_bytes() == (DATA / 'tm7x.evidence.tsv').read_bytes()


def test_small_input_with_a_training_file(tmp_path, monkeypatch):
    """A 30-kb piece of TM7x called with the whole genome's training file: the language model's evidence rests on the
    whole genome's amino-acid make-up and GC band, kept in the file, not on the piece's own few genes. With a training
    file made by skuld-core alone (no make-up in it), the piece's own, and a note says so."""
    from skuld import cli, core, evidence, pipeline, trainfile
    if INSTALLED:
        monkeypatch.delenv('SKULD_CORE', raising = False)
    else:
        monkeypatch.setenv('SKULD_CORE', CORE)
    trn = tmp_path / 'tm7x.trn'
    skuld('-i', GENOME, '-t', trn, '-q')
    reference = trainfile.read_reference(trn)
    piece = tmp_path / 'piece.fna'
    piece.write_text('>piece part of TM7x\n' + gzip.open(GENOME, 'rt').read().split('\n', 1)[1].replace('\n', '')[200_000:230_000] + '\n')

    def prepared(training, work):
        opts = cli.parser().parse_args(['-i', str(piece), '-t', str(training), '--keep-work', str(work)])
        work.mkdir()
        job = pipeline.Job(name = 'piece', fasta = str(piece), gff = None, training = str(training), work = str(work))
        prep, notes = pipeline.prepare(job, opts)
        genome = evidence.read_genome(str(piece))
        code = evidence.genetic_code(work / 'pass1.gff')
        return prep, notes, genome, code, evidence.candidates(work / 'features.tsv', genome, code)

    prep, notes, genome, code, orfs = prepared(trn, tmp_path / 'w1')
    assert notes == [] and prep.band == reference['band'] and len(orfs) > 10
    assert (prep.s0, prep.sp) == evidence.sums(orfs, *evidence.logs(reference['f0'], reference['fc']))
    # the file as skuld-core alone writes it, without the make-up
    bare = tmp_path / 'bare.trn'
    subprocess.run([core.binary(), '-i', str(GENOME), '-q', '-t', str(bare)], check = True)
    prep2, notes2, genome, code, orfs2 = prepared(bare, tmp_path / 'w2')
    own = evidence.frequencies(genome, tmp_path / 'w2' / 'pass1.gff', code)
    assert (prep2.s0, prep2.sp) == evidence.sums(orfs2, *evidence.logs(*own)) and prep2.s0 != prep.s0
    assert len(notes2) == 1 and 'holds no amino-acid make-up' in notes2[0]


def test_gff_to_standard_output():
    """Without -o the GFF goes to standard output, and nothing else does."""
    out, err = skuld('-i', GENOME, '--scores', SCORES)
    assert out.startswith('##gff-version')
    same_calls(gene_lines(out), gene_lines(expected('tm7x.default.gff')), 'default on standard output')
    assert 'Language model' in err


def test_quiet():
    _, err = skuld('-i', GENOME, '--scores', SCORES, '-q')
    assert err == ''


def test_without_the_language_model(tmp_path):
    gff = tmp_path / 'tm7x.gff'
    skuld('-i', GENOME, '--pLM', 'none', '-o', gff, '-q')
    got = gff.read_text()
    assert header(got) == '# Skuld 0.1.0; model=skuld; rbs_model=sd-test; pLM=none; options=none'
    same_calls(gene_lines(got), gene_lines(expected('tm7x.pLM_none.gff')), '--pLM none')


def test_prodigal_model():
    """--model prodigal: skuld-core's output as it writes it."""
    out, _ = skuld('-i', GENOME, '--model', 'prodigal', '-q')
    same_calls(out, expected('tm7x.model_prodigal.gff'), '--model prodigal')


def test_options_refused(tmp_path):
    gff = tmp_path / 'x.gff'
    skuld('-i', GENOME, '--pLM', 'none', '--weights', tmp_path / 'w.pt', '-o', gff, code = 15)
    skuld('-i', GENOME, '--model', 'prodigal', '--scores', SCORES, '-o', gff, code = 15)
    skuld('-i', GENOME, '--pLM', 'none', '--device', 'cpu', '-o', gff, code = 15)
    skuld('-i', GENOME, '-g', '5', '-o', gff, code = 2)
    skuld('-i', GENOME, '--pLM', 'nothing', '-o', gff, code = 2)
    skuld('-i', GENOME, '--scores', SCORES, '-o', tmp_path, code = 7)
    skuld('-i', GENOME, '--scores', SCORES, '-o', gff, '-a', gff, code = 7)
    skuld('-i', GENOME, '--scores', SCORES, '-o', tmp_path / 'nowhere' / 'x.gff', code = 7)
    skuld('-i', tmp_path / 'no_such.fna', '-o', gff, code = 5)
    assert not gff.exists()


def test_special_outputs(tmp_path):
    """An output that is a device is written as it is, never replaced (-o /dev/null to keep only the proteins); several
    outputs may share it, as in skuld-core."""
    faa = tmp_path / 'tm7x.faa'
    skuld('-i', GENOME, '--scores', SCORES, '-o', '/dev/null', '-a', faa, '-q')
    assert faa.read_text() == gzip.open(DATA / 'expected' / 'tm7x.default.faa.gz', 'rt').read()
    skuld('-i', GENOME, '--pLM', 'none', '-o', '/dev/null', '-a', '/dev/null', '-q')
    assert os.path.exists('/dev/null') and not os.path.isfile('/dev/null')


def test_outputs_never_inputs(tmp_path):
    """No output may be a file the run reads: the training file, the profiles, the table of stored scores, the input
    under another name (a hard link). Refused before any work (exit 7), the file unchanged."""
    trn = tmp_path / 'tm7x.trn'
    skuld('-i', GENOME, '-t', trn, '-q')
    before = trn.read_bytes()
    _, err = skuld('-i', GENOME, '-t', trn, '--pLM', 'none', '-o', trn, code = 7)
    assert 'is also an input (-t' in err and trn.read_bytes() == before
    hmm = tmp_path / 'L36.hmm'
    shutil.copy(DATA / 'Ribosomal_L36.hmm', hmm)
    skuld('-i', GENOME, '--profiles', hmm, '--scores', SCORES, '-o', hmm, code = 7)
    assert hmm.read_bytes() == (DATA / 'Ribosomal_L36.hmm').read_bytes()
    scores = tmp_path / 'scores.tsv'
    shutil.copy(SCORES, scores)
    skuld('-i', GENOME, '--scores', scores, '-a', scores, code = 7)
    genome = tmp_path / 'tm7x.fna.gz'
    shutil.copy(GENOME, genome)
    os.link(genome, tmp_path / 'link.gff')
    skuld('-i', genome, '--pLM', 'none', '-o', tmp_path / 'link.gff', code = 7)
    assert genome.read_bytes() == GENOME.read_bytes()


def test_headers(tmp_path):
    """A record's name is read as skuld-core reads it, quotes included; a header with no name right after '>' (or with a
    character that is not ASCII, release.rs) is refused by skuld-core before any work (exit 5)."""
    seq = gzip.open(GENOME, 'rt').read().split('\n', 1)[1]
    quoted = tmp_path / 'quoted.fna'
    quoted.write_text('>"tm7x a name with a quote\n' + seq)
    scores = tmp_path / 'scores.tsv'
    scores.write_text(SCORES.read_text().replace('NZ_CP007496.1|', '"tm7x|'))
    gff = tmp_path / 'quoted.gff'
    skuld('-i', quoted, '--scores', scores, '-o', gff, '-q')
    want = gene_lines(expected('tm7x.default.gff')).replace('NZ_CP007496.1\t', '"tm7x\t')
    same_calls(gene_lines(gff.read_text()), want, 'a name with a quote')
    spaced = tmp_path / 'spaced.fna'
    spaced.write_text('> tm7x\n' + seq)
    _, err = skuld('-i', spaced, '--scores', SCORES, '-o', tmp_path / 'x.gff', code = 5)
    assert "no name right after '>'" in err


def fake_core(path, body, version = None):
    """A stand-in for skuld-core: a Python script that answers --version as skuld-core does (with this package's version,
    or `version`), and otherwise first leaves an unfinished file beside each output it is given (as skuld-core does
    while it writes), then runs `body`."""
    if version is None:
        from skuld import __version__ as version
    path.write_text(f"""#!{sys.executable}
import os, signal, sys, time
a = sys.argv
if a[1:] == ['--version']:
    print('skuld-core {version}')
    sys.exit(0)
for flag in ('-o', '-a'):
    if flag in a:
        open(a[a.index(flag) + 1] + '.skuld-tmp.' + str(os.getpid()), 'w').write('unfinished')
{body}
""")
    path.chmod(0o755)
    return str(path)


def test_skuld_core_stopped(tmp_path):
    """skuld-core killed (the out-of-memory killer, say): a message and exit 1, its unfinished files and the work folder
    removed. $SKULD_CORE naming no program: a message and exit 1."""
    core = fake_core(tmp_path / 'killed', 'os.kill(os.getpid(), signal.SIGKILL)')
    temp = tmp_path / 'tmp'
    temp.mkdir()
    _, err = skuld('-i', GENOME, '--pLM', 'none', '-o', tmp_path / 'x.gff', '-a', tmp_path / 'x.faa', code = 1,
                   env = {'SKULD_CORE': core, 'TMPDIR': str(temp)})
    assert 'skuld-core was stopped by SIGKILL (out of memory?)' in err
    assert sorted(f.name for f in tmp_path.iterdir()) == ['killed', 'tmp'] and not any(temp.iterdir())
    _, err = skuld('-i', GENOME, '--pLM', 'none', '-o', tmp_path / 'x.gff', code = 1, env = {'SKULD_CORE': str(tmp_path / 'nothing')})
    assert 'is not a program that can be run' in err


def test_skuld_core_of_another_version(tmp_path):
    """A skuld-core of another version than the package's is refused before any work (exit 1), with both versions."""
    from skuld import __version__
    core = fake_core(tmp_path / 'old', 'sys.exit(0)', version = '0.0.9')
    _, err = skuld('-i', GENOME, '--pLM', 'none', '-o', tmp_path / 'x.gff', code = 1, env = {'SKULD_CORE': core})
    assert f'is skuld-core 0.0.9, but this skuld is {__version__}' in err
    assert not (tmp_path / 'x.gff').exists()


def test_termination_signal(tmp_path):
    """A termination signal (a cluster's time limit) stops the run with exit 143: skuld-core stopped, its unfinished
    files and the work folder removed."""
    core = fake_core(tmp_path / 'slow', 'time.sleep(60)')
    temp = tmp_path / 'tmp'
    temp.mkdir()
    faa = tmp_path / 'x.faa'
    cmd, env = command({'SKULD_CORE': core, 'TMPDIR': str(temp)})
    proc = subprocess.Popen(cmd + ['-i', str(GENOME), '--pLM', 'none', '-o', str(tmp_path / 'x.gff'), '-a', str(faa)],
                            stdout = subprocess.DEVNULL, stderr = subprocess.PIPE, text = True, env = env)
    for _ in range(100):
        unfinished = list(tmp_path.glob('x.faa.skuld-tmp.*'))
        if unfinished:
            break
        time.sleep(0.1)
    assert unfinished, 'the stand-in for skuld-core did not start'
    pid = int(unfinished[0].name.rsplit('.', 1)[1])
    proc.send_signal(signal.SIGTERM)
    _, err = proc.communicate(timeout = 30)
    assert proc.returncode == 143 and 'stopped by a termination signal' in err
    assert not list(tmp_path.glob('x.faa*')) and not any(temp.iterdir())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.skipif(os.geteuid() == 0, reason = 'a folder cannot be closed to root')
def test_unwritable_folder(tmp_path):
    """An output folder that takes no new file is refused before any work, for one genome and for many (exit 7)."""
    closed = tmp_path / 'closed'
    closed.mkdir()
    closed.chmod(0o555)
    try:
        _, err = skuld('-i', GENOME, '--scores', SCORES, '-o', closed / 'x.gff', code = 7)
        assert 'cannot write in' in err
        g = genomes_folder(tmp_path / 'genomes', ['a.fna.gz'])
        skuld('--genomes', g, '--outdir', closed, '--pLM', 'none', code = 7)
    finally:
        closed.chmod(0o755)


def test_input_checked_before_the_weights(tmp_path):
    """skuld-core reads the input before the language model's weights are looked for: a protein file is refused as an
    input (exit 5), not as missing weights (exit 6)."""
    protein = tmp_path / 'protein.fa'
    protein.write_text('>p1\n' + 'MKVLAAGIVGLSLSAQAQEWTRDGHPKLLYIFE' * 3 + '\n')
    skuld('-i', protein, '--weights', tmp_path / 'no_weights.pt', '-o', tmp_path / 'x.gff', code = 5)


def test_inputs_named_clearly(tmp_path):
    """-i must be a file: standard input and a folder are refused with what is wrong; an empty file holds no sequence."""
    _, err = skuld('-i', '-', '--pLM', 'none', code = 5)
    assert 'not from standard input' in err
    _, err = skuld('-i', tmp_path, '--pLM', 'none', code = 5)
    assert 'a folder, not a FASTA file' in err
    empty = tmp_path / 'empty.fna'
    empty.write_text('')
    _, err = skuld('-i', empty, '--pLM', 'none', '-o', tmp_path / 'x.gff', code = 9)
    assert 'holds no sequence' in err


def test_options_in_full():
    """Options are spelled in full: shortened ones are refused (exit 2), so none reaches a hidden option."""
    skuld('-i', GENOME, '--pL', 'none', code = 2)
    skuld('-i', GENOME, '--s', 'starts.txt', code = 2)


def test_many_genomes_messages(tmp_path):
    """With --genomes: a failed genome's GFF from an earlier run is named as such; skuld-core's notes are shown, and
    with -q not."""
    g = genomes_folder(tmp_path / 'genomes', [])
    seq = gzip.open(GENOME, 'rt').read().split('\n', 1)[1]
    (g / 'small.fa').write_text('>small\n' + seq[:12000] + '\n')
    (g / 'with_n.fa').write_text('>with_n\nNNNN' + seq)
    out = tmp_path / 'calls'
    out.mkdir()
    (out / 'small.gff').write_text('# from an earlier run\n')
    _, err = skuld('--genomes', g, '--outdir', out, '--pLM', 'none', code = 11)
    assert f'{out / "small.gff"} is from an earlier run' in err
    assert 'with_n: Note:' in err
    _, err = skuld('--genomes', g, '--outdir', out, '--pLM', 'none', '-q', code = 11)
    assert 'Note:' not in err and 'small: failed' in err


def test_records_codes_domains(tmp_path):
    """The default, with the language model's evidence, on a genome of four records (one of 600 bp), as given, and with
    -g 4 and --domain archaea. The scores are made up here: one for each candidate the first pass lists (the stored ones
    are for TM7x's candidates alone)."""
    from skuld import evidence
    seq = gzip.open(GENOME, 'rt').read().split('\n', 1)[1].replace('\n', '')
    parts = [seq[:300_000], seq[300_000:600_000], seq[600_000:], seq[100:700]]
    genome = tmp_path / 'records.fna'
    genome.write_text(''.join(f'>rec{k} part {k} of TM7x\n{p}\n' for k, p in enumerate(parts, 1)))
    empty = tmp_path / 'empty.tsv'
    empty.write_text('id\tn_residues\tsum_logp\n')
    for opts in ([], ['-g', '4', '--domain', 'archaea']):
        work = tmp_path / ('work' + '_'.join(opts))
        # a first run lists the candidates and stops at the missing scores; its work folder is kept
        skuld('-i', genome, '--scores', empty, '--keep-work', work, '-o', tmp_path / 'x.gff', *opts, code = 5)
        code = evidence.genetic_code(work / 'pass1.gff')
        orfs = evidence.candidates(work / 'features.tsv', evidence.read_genome(str(genome)), code)
        made_up = tmp_path / 'made_up.tsv'
        made_up.write_text('id\tn_residues\tsum_logp\n' + ''.join(f'{evidence.orf_id(k)}\t{len(p) - 1}\t{-3.0 * (len(p) - 1):.4f}\n'
                                                                  for k, p, _ in orfs))
        gff = tmp_path / 'records.gff'
        skuld('-i', genome, '--scores', made_up, '-o', gff, '-q', *opts)
        text = gff.read_text()
        assert all(sum(line.startswith(f'rec{k}\t') for line in text.splitlines()) > 50 for k in (1, 2, 3)), opts
        assert header(text).endswith('options=' + (' '.join(['--domain', 'archaea', '-g', '4']) if opts else 'none'))
        assert f'transl_table={code};' in text and code == ('4' if opts else '11')


def test_scores_must_fit(tmp_path):
    """A score table made for other candidates is refused (exit 5); a score that is not a number stops the run (exit 8)
    and is never turned into evidence."""
    rows = SCORES.read_text().splitlines()
    missing, nan = tmp_path / 'missing.tsv', tmp_path / 'nan.tsv'
    missing.write_text('\n'.join(rows[:-1]) + '\n')
    k = next(i for i, r in enumerate(rows) if r.count('\t') == 2 and not r.startswith(('#', 'id')))
    rows[k] = '\t'.join(rows[k].split('\t')[:2] + ['nan'])
    nan.write_text('\n'.join(rows) + '\n')
    gff = tmp_path / 'x.gff'
    _, err = skuld('-i', GENOME, '--scores', missing, '-o', gff, code = 5)
    assert 'made for other candidates' in err
    _, err = skuld('-i', GENOME, '--scores', nan, '-o', gff, code = 8)
    assert 'not a number' in err
    assert not gff.exists()


def genomes_folder(where, names):
    """A folder of copies of TM7x under the given file names (plain FASTA for names without .gz)."""
    where.mkdir(parents = True)
    for n in names:
        if n.endswith('.gz'):
            shutil.copy(GENOME, where / n)
        else:
            (where / n).write_text(gzip.open(GENOME, 'rt').read())
    return where


def test_many_genomes(tmp_path):
    """--genomes with a folder: each FASTA file a genome, its outputs named after it; other files left aside; a genome too
    small to train on reported and left out (exit 11), the others called."""
    g = genomes_folder(tmp_path / 'genomes', ['a.fna.gz', 'b.fasta.gz'])
    (g / 'notes.txt').write_text('not a genome\n')
    (g / 'small.fa').write_text(gzip.open(GENOME, 'rt').read()[:12000] + '\n')
    out = tmp_path / 'calls'
    _, err = skuld('--genomes', g, '--outdir', out, '--scores', SCORES, '-a', '--threads', '2', code = 11)
    assert '3 genomes' in err and '1 other file left aside' in err, err
    assert 'small: failed (exit 10)' in err, err
    for n in ('a', 'b'):
        got = (out / f'{n}.gff').read_text()
        assert header(got) == '# Skuld 0.1.0; model=skuld; rbs_model=sd-test; pLM=pLM-109Mf; options=none'
        same_calls(gene_lines(got), gene_lines(expected('tm7x.default.gff')), f'--genomes, {n}')
        assert (out / f'{n}.faa').read_text() == gzip.open(DATA / 'expected' / 'tm7x.default.faa.gz', 'rt').read(), n
    assert sorted(f.name for f in out.iterdir()) == ['a.faa', 'a.gff', 'b.faa', 'b.gff']


def test_many_genomes_from_a_list(tmp_path):
    """--genomes with a text file listing the genomes; --pLM none and --model prodigal as for one genome."""
    g = genomes_folder(tmp_path / 'genomes', ['x.fna.gz'])
    listed = tmp_path / 'list.txt'
    listed.write_text(f'# the genomes\n{g / "x.fna.gz"}\n\n')
    out = tmp_path / 'calls'
    _, err = skuld('--genomes', listed, '--outdir', out, '--pLM', 'none', '-q')
    assert err == '', err
    got = (out / 'x.gff').read_text()
    assert header(got) == '# Skuld 0.1.0; model=skuld; rbs_model=sd-test; pLM=none; options=none'
    same_calls(gene_lines(got), gene_lines(expected('tm7x.pLM_none.gff')), '--genomes --pLM none')
    skuld('--genomes', listed, '--outdir', tmp_path / 'prodigal', '--model', 'prodigal', '-q')
    same_calls((tmp_path / 'prodigal' / 'x.gff').read_text(), expected('tm7x.model_prodigal.gff'), '--genomes --model prodigal')


def test_many_genomes_refused(tmp_path):
    """Options that do not go together with --genomes (exit 15), and inputs and outputs refused before any work."""
    g = genomes_folder(tmp_path / 'genomes', ['a.fna.gz'])
    out = tmp_path / 'calls'
    skuld('--genomes', g, code = 15)
    skuld('--genomes', g, '--outdir', out, '-o', tmp_path / 'x.gff', code = 15)
    skuld('--genomes', g, '--outdir', out, '-t', tmp_path / 'x.trn', code = 15)
    skuld('--genomes', g, '--outdir', out, '-a', tmp_path / 'x.faa', code = 15)
    skuld('-i', GENOME, '--genomes', g, '--outdir', out, code = 15)
    skuld('-i', GENOME, '--outdir', out, code = 15)
    skuld('-i', GENOME, '-o', tmp_path / 'x.gff', '-a', code = 15)
    skuld(code = 2)
    # a FASTA file given as the list; a listed file missing; two files with one name; a folder without FASTA files
    skuld('--genomes', GENOME, '--outdir', out, code = 5)
    listed = tmp_path / 'list.txt'
    listed.write_text(f'{tmp_path / "missing.fna"}\n')
    skuld('--genomes', listed, '--outdir', out, code = 5)
    twice = genomes_folder(tmp_path / 'twice', ['a.fna.gz', 'a.fasta'])
    _, err = skuld('--genomes', twice, '--outdir', out, code = 5)
    assert 'same output names' in err
    (tmp_path / 'empty').mkdir()
    skuld('--genomes', tmp_path / 'empty', '--outdir', out, code = 5)
    assert not out.exists()
    # an output that would overwrite an input genome: x.fna, with -d, into its own folder
    h = genomes_folder(tmp_path / 'here', ['x.fna'])
    _, err = skuld('--genomes', h, '--outdir', h, '-d', '--pLM', 'none', code = 7)
    assert 'is also an input' in err
    assert sorted(f.name for f in h.iterdir()) == ['x.fna']


@pytest.mark.skipif(not os.environ.get('SKULD_WEIGHTS') or importlib.util.find_spec('torch') is None,
                    reason = 'the language model itself: needs $SKULD_WEIGHTS (pLM-109Mf\'s weights) and PyTorch')
def test_language_model(tmp_path):
    """pLM-109Mf itself on TM7x's candidates: in fp32 (Apple's GPU, the CPU) the stored scores to within 0.001 and the
    expected calls; in bf16 (CUDA) the stored scores to within 0.02 per residue (on NVIDIA GPUs bf16 and fp32 differed by
    at most 0.017 per residue for pLM-109M, by about 0.003 on average)."""
    gff, work = tmp_path / 'tm7x.gff', tmp_path / 'work'
    _, err = skuld('-i', GENOME, '--weights', os.environ['SKULD_WEIGHTS'], '-o', gff, '--keep-work', work)

    def read(path):
        rows = csv.DictReader((line for line in open(path) if not line.startswith('#')), delimiter = '\t')
        return {r['id']: (int(r['n_residues']), float(r['sum_logp'])) for r in rows}

    got, want = read(work / 'scores.tsv'), read(SCORES)
    assert set(got) == set(want) and all(got[k][0] == want[k][0] for k in want)
    bf16 = '(bf16)' in err
    off = [k for k in want if abs(got[k][1] - want[k][1]) > (0.02 * want[k][0] + 0.01 if bf16 else 0.001)]
    assert not off, f'{len(off)} scores differ from the stored ones, such as {off[0]}: {got[off[0]]} against {want[off[0]]}'
    if not bf16:
        same_calls(gene_lines(gff.read_text()), gene_lines(expected('tm7x.default.gff')), 'the language model itself')
