"""The language model's weights: a file given with --weights, or the copy in Skuld's cache, downloaded once from the
address the model names (models.py: the GitHub release that first published them, v0.1.0 for pLM-109Mf, whatever the
version of Skuld). Either way the file is checked against the model's SHA-256 before it is used, and a download is kept
only when it passes."""
import os
import pathlib
import shutil
import sys
import urllib.request

from skuld import models


class WeightsError(Exception):
    """The weights cannot be used (not found, not the model's, or not downloaded)."""


def cache_dir():
    """Where Skuld keeps the weights: $SKULD_CACHE, else $XDG_CACHE_HOME/skuld, else ~/.cache/skuld."""
    if os.environ.get('SKULD_CACHE'):
        return pathlib.Path(os.environ['SKULD_CACHE'])
    base = os.environ.get('XDG_CACHE_HOME') or os.path.join(os.path.expanduser('~'), '.cache')
    return pathlib.Path(base) / 'skuld'


def download(url, dest, log):
    """`url` to `dest`, through a temporary file beside it (renamed when complete). The partial file is removed when the
    download fails or is stopped (Ctrl-C, a termination signal)."""
    dest.parent.mkdir(parents = True, exist_ok = True)
    part = dest.with_name(dest.name + f'.part.{os.getpid()}')
    log(f'Downloading the language model\'s weights (about 438 MB) from {url} to {dest}')
    try:
        with urllib.request.urlopen(url, timeout = 60) as r, open(part, 'wb') as f:
            shutil.copyfileobj(r, f, length = 1 << 20)
    except BaseException as e:
        part.unlink(missing_ok = True)
        if isinstance(e, Exception):
            raise WeightsError(f'cannot download {url}: {e}; give a copy of the weights with --weights FILE') from None
        raise
    return part


def locate(model, given = None, log = None):
    """The path of `model`'s weights, checked: `given` (--weights), else the cache's copy, downloaded first if missing."""
    log = log or (lambda m: print(m, file = sys.stderr, flush = True))
    if given is not None:
        path = pathlib.Path(given)
        if not path.is_file():
            raise WeightsError(f'{path}: no such file')
        try:
            models.check_weights(model, path)
        except ValueError as e:
            raise WeightsError(str(e)) from None
        return path
    path = cache_dir() / model.weights_file
    if not path.is_file():
        part = download(model.weights_url, path, log)
        try:
            models.check_weights(model, part)
        except BaseException as e:
            part.unlink(missing_ok = True)
            if isinstance(e, ValueError):
                raise WeightsError(f'the downloaded file is not the weights of {model.name}: {e}') from None
            raise
        part.replace(path)
        return path
    try:
        models.check_weights(model, path)
    except ValueError as e:
        raise WeightsError(f'{e}; remove it to download it again') from None
    return path
