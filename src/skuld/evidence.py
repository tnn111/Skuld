"""From skuld-core's first pass to the language model's evidence: the candidate proteins, the genome's amino-acid null
model, and each candidate's evidence on the gene model's scale (pLM-109Mf's calibration).

  - candidates: every candidate ORF with p_orf >= 0.01 in the first pass, at its most probable start, translated with the
    genome's genetic code (the first codon as M);
  - the null: amino-acid frequencies of the genome's non-coding translations (all six frames, less the codons of the
    first pass's genes in their own frames) and of the first pass's proteins;
  - per candidate, two log-likelihood ratios over its residues after the first: the model's (sum log p* - sum log f0)
    and the composition's (sum log fc - sum log f0), each rounded to 3 decimals;
  - the evidence: the calibration of the candidate's length bin and the genome's GC band turns them into a score in the
    gene model's units, capped at +-9,999 (the form "offcal").
"""
import csv
import gzip
import math
import re

import numpy as np

AA = 'ACDEFGHIKLMNPQRSTVWY'
STD = 'FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG'
# the calibration's length bins (residues)
BINS = ((0, 59), (60, 99), (100, 199), (200, 399), (400, 10 ** 7))
CAP = 9999.0
COMP = str.maketrans('ACGT', 'TGCA')
# the characters skuld-core trims from a line's end, and the characters that end a record's name
LINE_END = ' \t\n\x0c\r'
NAME_END = re.compile('[ \t]')
MIN_P = 0.01


class EvidenceError(Exception):
    """A problem with the language model's scores, with the exit code to stop with."""

    def __init__(self, msg, code):
        super().__init__(msg)
        self.code = code


def read_genome(path):
    """{record name: sequence}, read as skuld-core reads it, after its input check has passed (headers of printable ASCII,
    each with a name): the name from right after '>' up to the first space or tab (not any other whitespace), the
    sequence in capitals; gzip read through, a byte-order mark and CR line ends left aside."""
    with open(path, 'rb') as f:
        gz = f.read(2) == b'\x1f\x8b'
    opener = gzip.open if gz else open
    seqs, name, buf = {}, None, []
    with opener(path, 'rt', encoding = 'utf-8-sig') as f:
        for line in f:
            line = line.rstrip('\r\n')
            if line.startswith('>'):
                if name is not None:
                    seqs[name] = ''.join(buf).upper()
                # what skuld-core trims from a line's end (Rust's trim_ascii_end), then the name
                name, buf = NAME_END.split(line.rstrip(LINE_END)[1:], maxsplit = 1)[0], []
            elif name is not None:
                buf.append(line.strip())
    if name is not None:
        seqs[name] = ''.join(buf).upper()
    return seqs


def code_table(code):
    t = {'TCAG'[i // 16] + 'TCAG'[(i // 4) % 4] + 'TCAG'[i % 4]: a for i, a in enumerate(STD)}
    if code in ('4', '25'):
        t['TGA'] = 'W' if code == '4' else 'G'
    return t


def genetic_code(gff):
    """The genetic code skuld-core called with: the transl_table of its GFF's first "# Model Data" line (written for every
    record, with or without genes)."""
    for line in open(gff):
        if 'transl_table=' in line:
            return line.split('transl_table=')[1].split(';')[0].strip()
    raise EvidenceError(f'{gff}: no genetic code (transl_table) in skuld-core\'s first pass', 1)


def candidates(features, genome, code, min_p = MIN_P):
    """[(key, protein, length)] for ORFs at their most probable start with p_orf >= min_p (5'-edge starts left out),
    ordered by key (seqid, strand, stop)."""
    best = {}
    # read as written: no quote characters taken out (a record name may start with one)
    for r in csv.DictReader(open(features), delimiter = '\t', quoting = csv.QUOTE_NONE):
        if r['type'] == 'Edge':
            continue
        key = (r['seqid'], r['strand'], int(r['stop']))
        p = float(r['p_start_given_orf'])
        if key not in best or p > best[key][1]:
            best[key] = (int(r['start']), p, float(r['p_orf']))
    table = code_table(code)
    stops = {c for c, a in table.items() if a == '*'}
    out = []
    for key, (start, _, p_orf) in sorted(best.items()):
        if p_orf < min_p:
            continue
        seqid, strand, stop = key
        left, right = (start, stop + 2) if strand == '+' else (stop - 2, start)
        dna = genome[seqid][left - 1:right]
        if strand == '-':
            dna = dna.translate(COMP)[::-1]
        if len(dna) != right - left + 1 or len(dna) % 3 or set(dna) - set('ACGT') or dna[-3:] not in stops:
            continue
        prot = 'M' + ''.join(table[dna[i:i + 3]] for i in range(3, len(dna) - 3, 3))
        if '*' not in prot:
            out.append((key, prot, len(prot)))
    return out


def orf_id(key):
    """A candidate's name for the scorer: seqid|strand|stop."""
    return f'{key[0]}|{key[1]}|{key[2]}'


def frequencies(genome, gff, code):
    """The genome's amino-acid make-up the evidence compares with, from skuld-core's calls in `gff`: f0, of the
    non-coding translations (all six frames, less the codons of the called genes in their own frame), and fc, of the
    called proteins; {amino acid: frequency}, each to six decimals."""
    table = code_table(code)
    aa_of = np.full(64, -1, dtype = np.int16)
    for i, c in enumerate(f'{a}{b}{d}' for a in 'TCAG' for b in 'TCAG' for d in 'TCAG'):
        aa_of[i] = AA.find(table[c]) if table[c] != '*' else -1
    base = np.full(256, 4, dtype = np.uint8)
    for i, b in enumerate('TCAG'):
        base[ord(b)] = i
    marks = {k: (np.zeros(len(s), dtype = bool), np.zeros(len(s), dtype = bool)) for k, s in genome.items()}
    for line in open(gff):
        c = line.rstrip('\n').split('\t')
        if line.startswith('#') or len(c) < 9 or c[2] != 'CDS' or c[0] not in marks:
            continue
        n = len(genome[c[0]])
        left, right = max(1, int(c[3])), min(n, int(c[4]))
        fwd, rev = marks[c[0]]
        if c[6] == '+':
            fwd[left - 1:right - 2:3] = True
        else:
            rev[n - right:n - left - 1:3] = True
    total, coding = np.zeros(20, dtype = np.int64), np.zeros(20, dtype = np.int64)
    for k, s in genome.items():
        fwd = base[np.frombuffer(s.encode(), dtype = np.uint8)]
        rev = (fwd ^ 2)[::-1].copy()
        rev[fwd[::-1] == 4] = 4
        for seq, mark in ((fwd, marks[k][0]), (rev, marks[k][1])):
            if len(seq) < 3:
                continue
            idx = 16 * seq[:-2].astype(np.int16) + 4 * seq[1:-1] + seq[2:]
            ok = (seq[:-2] < 4) & (seq[1:-1] < 4) & (seq[2:] < 4)
            for want, acc in ((~mark[:len(seq) - 2], total), (mark[:len(seq) - 2], coding)):
                aa = aa_of[idx[ok & want]]
                acc += np.bincount(aa[aa >= 0], minlength = 20)
    too_little = ('too little sequence for the language model\'s evidence (an amino acid never occurs in the genes called '
                  'without the model, or in the rest of the translations): call it with a related genome\'s training file '
                  '(-t, made by the skuld command), or without the language model (--pLM none)')
    if total.sum() == 0 or coding.sum() == 0:
        raise EvidenceError(too_little, 10)
    # six decimals, as the null behind the calibration was written, with Python's decimal rounding ('.6f')
    f0, fc = ({a: float(f'{x:.6f}') for a, x in zip(AA, v / v.sum())} for v in (total, coding))
    if min(f0.values()) <= 0 or min(fc.values()) <= 0:
        raise EvidenceError(too_little, 10)
    return f0, fc


def logs(f0, fc):
    """log f0 and log fc, {amino acid: log}, from the frequencies (frequencies, or a training file's reference)."""
    return {a: math.log(f0[a]) for a in AA}, {a: math.log(fc[a]) for a in AA}


def gc_percent(genome):
    """The genome's GC content in percent (of its A, C, G and T)."""
    seq = ''.join(genome.values())
    return 100 * sum(seq.count(b) for b in 'GC') / max(1, sum(seq.count(b) for b in 'ACGT'))


def gc_band(gc):
    """The calibration's GC band for a GC content in percent: 0 below 40%, 1 below 60%, 2 from 60%."""
    return 0 if gc < 40 else 1 if gc < 60 else 2


def offcal(m, c, length, band, cal):
    """The evidence of a candidate of `length` residues: m and c its model and composition log-likelihood ratios, `cal`
    the model's calibration (models.calibration); None where the calibration has no row or a slope at or below 0."""
    n = max(length - 1, 1)
    x = (m - c) / n
    b = next(i for i, (lo, hi) in enumerate(BINS) if lo <= length <= hi)
    if ('beyondband', band, b) not in cal:
        return None
    a, slope, lp = cal[('beyondband', band, b)]
    s = (x - (lp - a) / slope) * n if slope > 0 else None
    return None if s is None else max(-CAP, min(CAP, s))


def sums(orfs, lognull, logprot):
    """For each candidate (key, protein, length): the sums of log f0 and of log fc over its residues after the first, the
    null's parts of its evidence (made before the scores, so that only these numbers wait for the language model)."""
    s0, sp = [], []
    for _, prot, _ in orfs:
        res = prot[1:]
        s0.append(sum(map(lognull.__getitem__, res)))
        sp.append(sum(map(logprot.__getitem__, res)))
    return s0, sp


def write_evidence(path, prep, scores, cal):
    """The --orf-evidence file for skuld-core's second pass: one row per candidate with evidence. `prep`: the genome's
    candidates after the first pass (pipeline.Prepared: keys, lengths, the null's sums s0 and sp, the GC band); `scores`:
    the language model's (residues scored, summed log p*) for each candidate, in the same order (None: no score). A
    candidate without a score, or with a score that is not a finite number, stops the run. Returns the number of rows."""
    if len(scores) != len(prep.keys):
        raise EvidenceError(f'{len(scores)} scores for {len(prep.keys)} candidates', 1)
    rows = 0
    with open(path, 'w') as f:
        f.write('seqid\tstrand\tstop\tscore\n')
        for key, length, s0, sp, got in zip(prep.keys, prep.lengths, prep.s0, prep.sp, scores):
            if got is None:
                raise EvidenceError(f'the language model\'s scores have none for the candidate {orf_id(key)}: they were made for other '
                                    'candidates', 5)
            n, logp = got
            if not math.isfinite(logp):
                raise EvidenceError(f'the language model\'s score of {orf_id(key)} is not a number ({logp})', 8)
            if n != length - 1:
                raise EvidenceError(f'the language model\'s score of {orf_id(key)} covers {n} residues, not the protein\'s {length - 1}', 5)
            # three decimals, as the ratios behind the calibration were written
            m, c = round(logp - s0, 3), round(sp - s0, 3)
            s = offcal(m, c, length, prep.band, cal)
            if s is not None:
                f.write(f'{key[0]}\t{key[1]}\t{key[2]}\t{s:.4f}\n')
                rows += 1
    return rows


def read_scores(path):
    """A table of the language model's scores made beforehand (columns id, n_residues and sum_logp; lines starting with
    '#' are comments)."""
    with open(path) as f:
        rows = csv.DictReader((line for line in f if not line.startswith('#')), delimiter = '\t', quoting = csv.QUOTE_NONE)
        return {r['id']: (int(r['n_residues']), float(r['sum_logp'])) for r in rows}


def write_scores(path, scores, source):
    """The language model's scores as a table that read_scores (--scores) reads back."""
    with open(path, 'w') as f:
        f.write(f'# {source}\n')
        f.write('id\tn_residues\tsum_logp\n')
        for k, (n, logp) in scores.items():
            f.write(f'{k}\t{n}\t{logp:.4f}\n')
