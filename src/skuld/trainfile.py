"""Skuld's training file, read and extended by the skuld command. skuld-core writes the file (skuld-core/src/trainfile.rs
describes the format: a text header, parts with their lengths, and an end line with the CRC-32 of everything before it).
The skuld command adds the part 'reference': the training genome's amino-acid make-up and GC, which the language model's
evidence compares with. When another genome is called with the file (a plasmid or a short contig with a related
genome's file), the evidence then rests on the training genome, not on the few genes of the small input. skuld-core
keeps the part and does not use it."""
import json
import os
import pathlib
import zlib

MAGIC = b'skuld-training 1\n'
END = b'end\tcrc32\t'


class TrainingFileError(Exception):
    """A training file that cannot be read (skuld-core refuses it too, with exit code 4)."""


def decode(data):
    """(header, [(part name, bytes)]) of a training file of Skuld's model, its checksum checked first."""
    if not data.startswith(MAGIC):
        raise TrainingFileError('not a training file of Skuld\'s model')
    if not data.endswith(b'\n'):
        raise TrainingFileError('it is cut short')
    start = data[:-1].rfind(b'\n') + 1
    line = data[start:-1]
    if not (line.startswith(END) and len(line) == len(END) + 8):
        raise TrainingFileError('it is cut short or damaged (its last line is not the end line with the checksum)')
    if int(line[len(END):], 16) != zlib.crc32(data[:start]):
        raise TrainingFileError('it was changed or damaged (its checksum does not match its contents)')
    body = data[:start]
    pos = 0
    while pos < len(body) and not body[pos:].startswith(b'part\t'):
        pos = body.index(b'\n', pos) + 1
    header, parts = body[:pos], []
    while pos < len(body):
        nl = body.index(b'\n', pos)
        _, name, length = body[pos:nl].decode().split('\t')
        first, last = nl + 1, nl + 1 + int(length)
        if body[last:last + 1] != b'\n':
            raise TrainingFileError(f'its part {name} is cut short')
        parts.append((name, body[first:last]))
        pos = last + 1
    return header, parts


def encode(header, parts):
    """The file's bytes, as skuld-core writes them: the header, each part with its length, the end line with the
    checksum."""
    out = bytearray(header)
    for name, payload in parts:
        out += f'part\t{name}\t{len(payload)}\n'.encode() + payload + b'\n'
    return bytes(out) + END + f'{zlib.crc32(out):08x}\n'.encode()


def add_reference(path, reference):
    """Adds the part 'reference' (a dict, kept as JSON) to the training file at `path`, in place of one it has; written
    through a file beside it, renamed when complete."""
    target = pathlib.Path(os.path.realpath(path))
    header, parts = decode(target.read_bytes())
    payload = json.dumps(reference, sort_keys = True, indent = 1).encode()
    parts = [(name, p) for name, p in parts if name != 'reference'] + [('reference', payload)]
    part = target.with_name(f'.{target.name}.skuld-{os.getpid()}')
    try:
        part.write_bytes(encode(header, parts))
        part.replace(target)
    except BaseException:
        part.unlink(missing_ok = True)
        raise


def read_reference(path):
    """The part 'reference' of a training file of Skuld's model, or None: a file without it (made by skuld-core alone)
    or Prodigal's training file."""
    data = pathlib.Path(path).read_bytes()
    if not data.startswith(MAGIC):
        return None
    for name, payload in decode(data)[1]:
        if name == 'reference':
            return json.loads(payload)
    return None
