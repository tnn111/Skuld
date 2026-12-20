# Changelog

## 0.1.0 (2026-12-20)

The first release: the version in the paper.

- `skuld`, one command for one genome (`-i`) or many (`--genomes`), with the protein language model pLM-109Mf built in
  (`--pLM none` turns it off). The model runs on an NVIDIA GPU, Apple's GPU or the CPU; its weights are downloaded on
  first use and checked against their SHA-256.
- Skuld's gene model, skuld-core: trained on each genome, with a threshold calibrated for each genome on decoy DNA
  modelled on its intergenic DNA; evidence from profile HMMs (128 built-in ribosomal-protein families, or your own with
  `--profiles`); Prodigal 2.6.3's gene model with `--model prodigal`.
- Outputs: the genes in GFF3, in Prodigal's layout with the probability of each gene and of its start (`p_orf`,
  `p_start`); the proteins (`-a`), the genes' DNA (`-d`) and every candidate start (`-s`).
- Linux (x86-64) and macOS (Apple silicon).
