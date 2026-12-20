"""skuld-core, Skuld's gene model: finding the program and running it."""
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import sysconfig

from skuld import __version__

# skuld-core's options that name a file it writes through an unfinished file beside it, '<path>.skuld-tmp.<its pid>',
# renamed when the run ends well (main.rs: staged); a run stopped by a signal leaves that file behind
STAGED_OUTPUTS = ('-o', '-a', '-d', '-s', '-t', '--features', '--posteriors')


class CoreError(Exception):
    """skuld-core stopped (or was not found): a message (empty when skuld-core gave its own), the exit code to stop with,
    and skuld-core's messages when they were kept (run with capture)."""

    def __init__(self, msg, code, lines = ()):
        super().__init__(msg)
        self.code = code
        self.lines = list(lines)


class Terminated(BaseException):
    """The run was told to stop by a termination signal (SIGTERM: a cluster's time limit, `kill`): raised by the skuld
    command's handler, so that the clean-up runs (a BaseException, like Ctrl-C's KeyboardInterrupt, so that no handler
    of ordinary errors takes it)."""


def _candidates():
    """Where an installed skuld-core lies, most likely first: the package's wheel puts it in the scripts folder ('bin') of
    the environment the package is installed in. That is the running Python's own scripts folder, or, when the package
    lies in another environment than the Python running it, the 'bin' folder above that environment's site-packages (or
    beside the package, with pip install --target); last, the user's scripts folder (pip install --user)."""
    here = pathlib.Path(__file__).resolve().parent
    out = [sysconfig.get_path('scripts'), sysconfig.get_path('scripts', vars = {'base': sys.base_prefix})]
    site = here.parent
    if site.name == 'site-packages':
        out.append(site.parent.parent.parent / 'bin')  # <prefix>/lib/pythonX.Y/site-packages -> <prefix>/bin
    out.append(site / 'bin')
    try:
        out.append(sysconfig.get_path('scripts', f'{os.name}_user'))
    except KeyError:
        pass
    # running from Skuld's source tree: the program cargo built there
    out.append(site.parent / 'skuld-core' / 'target' / 'release')
    return [pathlib.Path(p) / 'skuld-core' for p in out if p]


# the skuld-core programs whose version this process has found right
_VERSION_CHECKED = set()


def check_version(path):
    """skuld-core must be of this package's version: another version's gene model would make other calls without a word.
    Asked once per program and process (skuld-core --version: "skuld-core 0.1.0", perhaps with a build stamp)."""
    if path in _VERSION_CHECKED:
        return path
    try:
        r = subprocess.run([path, '--version'], stdin = subprocess.DEVNULL, capture_output = True, text = True, timeout = 60)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise CoreError(f'cannot run skuld-core ({path}): {e}', 1) from None
    words = r.stdout.split()
    got = words[1] if r.returncode == 0 and len(words) >= 2 and words[0] == 'skuld-core' else None
    if got != __version__:
        what = f'skuld-core {got}' if got else 'not skuld-core (it does not answer --version as skuld-core does)'
        raise CoreError(f'{path} is {what}, but this skuld is {__version__}: the two must be of one version (reinstall Skuld, or let '
                        f'$SKULD_CORE name a skuld-core {__version__})', 1)
    _VERSION_CHECKED.add(path)
    return path


def binary():
    """The skuld-core program: $SKULD_CORE, else the one installed with this package, else the one on the PATH; in each
    case of this package's version (check_version)."""
    given = os.environ.get('SKULD_CORE')
    if given:
        if not (os.path.isfile(given) and os.access(given, os.X_OK)):
            raise CoreError(f'$SKULD_CORE names {given}, which is not a program that can be run', 1)
        return check_version(given)
    for p in _candidates():
        if p.is_file() and os.access(p, os.X_OK):
            return check_version(str(p))
    found = shutil.which('skuld-core')
    if found:
        return check_version(found)
    raise CoreError('skuld-core, Skuld\'s gene model, was not found (not installed with this package, not on the PATH; $SKULD_CORE can '
                    'name it)', 1)


def _remove_unfinished(args, pid):
    """The unfinished files skuld-core (process `pid`) leaves beside its outputs when a signal stops it: removed."""
    for flag, value in zip(args, args[1:]):
        if flag in STAGED_OUTPUTS:
            for path in {value, os.path.realpath(value)}:
                try:
                    os.unlink(f'{path}.skuld-tmp.{pid}')
                except OSError:
                    pass


def run(args, capture = False, stdout = False):
    """skuld-core with `args`. Its messages go straight to standard error, or with `capture` are kept and returned (a list
    of lines). `stdout`: its standard output passed on (its GFF when -o is not given); otherwise it is dropped. A non-zero
    exit raises CoreError with skuld-core's exit code (and its messages, when kept); skuld-core stopped by a signal (the
    system's out-of-memory killer, for one) raises CoreError with a message and exit code 1. When skuld-core stops this way,
    or the skuld command is stopped while skuld-core runs, skuld-core's unfinished output files are removed."""
    args = [str(a) for a in args]
    cmd = [binary()] + args
    try:
        proc = subprocess.Popen(cmd, stdin = subprocess.DEVNULL, stdout = None if stdout else subprocess.DEVNULL,
                                stderr = subprocess.PIPE if capture else None, text = True)
    except OSError as e:
        raise CoreError(f'cannot run skuld-core ({cmd[0]}): {e.strerror or e}', 1) from None
    try:
        err = proc.communicate()[1]
    except BaseException:
        # the skuld command stopped (Ctrl-C, a termination signal): skuld-core stopped as well, and its files removed
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout = 10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        _remove_unfinished(args, proc.pid)
        raise
    lines = err.splitlines() if capture and err else []
    if proc.returncode < 0:
        _remove_unfinished(args, proc.pid)
        sig = -proc.returncode
        try:
            name = signal.Signals(sig).name
        except ValueError:
            name = f'signal {sig}'
        why = ' (out of memory?)' if sig == signal.SIGKILL else ''
        raise CoreError(f'skuld-core was stopped by {name}{why}', 1, lines)
    if proc.returncode != 0:
        raise CoreError('', proc.returncode, lines)
    return lines
