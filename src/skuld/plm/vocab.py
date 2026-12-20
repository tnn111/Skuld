"""pLM-109Mf's alphabet: five special tokens, the 22 residues it predicts, and four ambiguity codes (input only). Residue
ids are contiguous, so a residue's class among the model's outputs is its id - FIRST_RESIDUE."""
import numpy as np

SPECIALS = ['<pad>', '<cls>', '<eos>', '<mask>', '<CUT>']
RESIDUES = list('LAGVSERTIDPKQNFYMHWC') + ['U', 'O']
AMBIGUOUS = ['B', 'Z', 'J', 'X']
VOCAB = SPECIALS + RESIDUES + AMBIGUOUS
PAD, CLS, EOS, MASK, CUT = range(len(SPECIALS))
FIRST_RESIDUE = len(SPECIALS)

# a residue letter's token id (any other byte reads as X)
BYTE_TO_ID = np.full(256, VOCAB.index('X'), dtype = np.int64)
for _tok in RESIDUES + AMBIGUOUS:
    BYTE_TO_ID[ord(_tok)] = VOCAB.index(_tok)
