"""pLM-109Mf's weights for the release: the model's shape ('config') and numbers ('model') alone, with the text
'pLM-109Mf' ('source'), saved from the weights file the paper's runs used, which also held development notes and
training details. The numbers are not changed: every tensor is checked equal to the original's, and so is the shape. The
file is named pLM-109Mf.pt (PyTorch names the folder inside the file after it). Prints the new file's SHA-256, for
src/skuld/models.py.

    python dev/clean_weights.py ORIGINAL.pt FOLDER        (needs PyTorch)
"""
import hashlib
import pathlib
import sys
import zipfile

import torch


def main():
    original, folder = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    w = torch.load(original, map_location = 'cpu', weights_only = True)
    folder.mkdir(parents = True, exist_ok = True)
    out = folder / 'pLM-109Mf.pt'
    torch.save({'config': w['config'], 'model': w['model'], 'source': 'pLM-109Mf'}, out)
    back = torch.load(out, map_location = 'cpu', weights_only = True)
    assert list(back) == ['config', 'model', 'source'] and back['config'] == w['config'] and back['source'] == 'pLM-109Mf'
    assert list(back['model']) == list(w['model'])
    for name, t in w['model'].items():
        u = back['model'][name]
        assert u.dtype == t.dtype and u.shape == t.shape and torch.equal(u, t), name
    folders = sorted({n.split('/')[0] for n in zipfile.ZipFile(out).namelist()})
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    numbers = sum(t.numel() for t in w['model'].values())
    print(f'{out}: {out.stat().st_size:,} bytes, SHA-256 {sha}')
    print(f'{len(w["model"])} tensors, {numbers:,} numbers, all equal to the original\'s; the folder inside: {folders}; '
          f'PyTorch {torch.__version__}')


if __name__ == '__main__':
    main()
