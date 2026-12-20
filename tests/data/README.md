# Test data

- `tm7x.fna.gz`: the genome of *Nanosynbacter lyticus* TM7x (Patescibacteriota), NCBI RefSeq GCF_000803625.1: one
  chromosome, NZ_CP007496.1, 705,138 bp; gzip.
- `tm7x.pLM-109Mf.scores.tsv`: pLM-109Mf's scores of TM7x's 752 candidate ORFs (each ORF with p_orf >= 0.01 in the gene
  model's first pass, from its most probable start, translated with code 11): the number of residues scored and the sum
  of their log-probabilities. Computed in fp32 with the released weights (SHA-256 in the file's first line). An ORF's id
  is seqid|strand|stop.
- `tm7x.evidence.tsv`: the evidence made from those scores with pLM-109Mf's calibration
  ([src/skuld/data/pLM-109Mf_calibration.tsv](../../src/skuld/data/pLM-109Mf_calibration.tsv)), as skuld-core reads it in
  Skuld's default second pass (weight 0.3).
- `Ribosomal_L36.hmm`: the Pfam family Ribosomal_L36 (PF00444.24, with its GA line), from skuld-core's built-in profiles
  ([skuld-core/models/ribosomal_pfam.hmm](../../skuld-core/models/ribosomal_pfam.hmm)). Pfam is CC0.
- `expected/`: skuld-core 0.1.0's outputs for TM7x: the default (`tm7x.default.gff`, its proteins `.faa.gz` and genes'
  DNA `.fna.gz`), `--pLM none`, `--model prodigal`, `--profiles Ribosomal_L36.hmm` and `--profiles none` (made on macOS;
  Linux gives the same).

When they were made (2026-12-11), the default's 711 genes were checked against Skuld's calls on TM7x in the paper's
Patescibacteriota analysis: the same genes, with the same starts and scores.
