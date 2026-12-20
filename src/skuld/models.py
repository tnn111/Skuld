"""The protein language models Skuld can use, each tied to the calibration fitted for it.

A model's calibration turns its scores into evidence on the scale of Skuld's gene model: fitted once, on development
genomes, by GC band and protein length. A calibration belongs to the weights it was fitted with, so both are checked by
their SHA-256 and a mismatch is refused: a wrong pair would give wrong evidence without any other sign. pLM-109Mf is the
default and, in this version, the only model; --pLM none runs without one.
"""
import csv
import dataclasses
import hashlib
import pathlib

DATA = pathlib.Path(__file__).resolve().parent / 'data'


@dataclasses.dataclass(frozen = True)
class Model:
    """A language model: its weights file, their SHA-256 and the address they are downloaded from (the GitHub release
    that first published them, kept for every later version of Skuld until the model changes), its calibration file (in
    this package) and its SHA-256, and how its evidence enters the gene model (the form of the calibrated score and its
    weight)."""
    name: str
    weights_file: str
    weights_sha256: str
    weights_url: str
    calibration_file: str
    calibration_sha256: str
    form: str
    weight: float


MODELS = {
    'pLM-109Mf': Model(
        name = 'pLM-109Mf',
        weights_file = 'pLM-109Mf.pt',
        weights_sha256 = 'c6ec2dcb0817724d01e506eb0cdace8236288f648d4507f1297b5772b39255b2',
        weights_url = 'https://github.com/tnn111/Skuld/releases/download/v0.1.0/pLM-109Mf.pt',
        calibration_file = 'pLM-109Mf_calibration.tsv',
        calibration_sha256 = '6c15463e1cc7bf0ed64bbb7224b3d129c411ae092addb35ef72b54fd2aa66492',
        form = 'offcal',
        weight = 0.3,
    ),
}
DEFAULT = 'pLM-109Mf'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def get(name = DEFAULT):
    """The model of that name (by default pLM-109Mf)."""
    try:
        return MODELS[name]
    except KeyError:
        raise ValueError(f'unknown language model {name!r}; this version has {", ".join(MODELS)}') from None


def check_weights(model, path):
    """Raise ValueError unless the file at `path` holds this model's weights (by SHA-256)."""
    got = sha256(path)
    if got != model.weights_sha256:
        raise ValueError(f'{path} is not the weights of {model.name} (SHA-256 {got[:16]}..., expected {model.weights_sha256[:16]}...)')


def calibration(model):
    """This model's calibration, checked by SHA-256: (kind, GC band, length bin) -> (a, b, logit prior)."""
    path = DATA / model.calibration_file
    got = sha256(path)
    if got != model.calibration_sha256:
        raise ValueError(f'{path} is not the calibration of {model.name} (SHA-256 {got[:16]}..., expected {model.calibration_sha256[:16]}...)')
    cal = {}
    with open(path) as f:
        for r in csv.DictReader(f, delimiter = '\t'):
            cal[(r['kind'], int(r['band'] or -1), int(r['bin']))] = (float(r['a']), float(r['b']), float(r['logit_prior']))
    return cal
