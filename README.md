<p align="center">
  <img src="https://raw.githubusercontent.com/tnn111/Skuld/main/docs/images/skuld_logo.png" alt="Skuld logo" width="300">
</p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25467220"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25467220.svg" alt="DOI"></a>
</p>

Skuld finds the protein-coding genes in bacterial and archaeal genomes.

```bash
skuld -i genome.fna -o genes.gff -a proteins.faa
```

Skuld treats a gene call as a decision on evidence: does an open reading frame (ORF) hold a gene, and where does the gene
start? Each piece of evidence enters one probabilistic model as a term on one scale, so that it is weighed against the
rest, and Skuld reports the probability of each gene and of its start. By default the evidence comes from the genome
itself, from profiles of ribosomal-protein families, and from a protein language model, pLM-109Mf.

In the paper ([Citation](#citation)), on 611 complete genomes of species not used in its development, Skuld missed fewer
conserved genes and fewer ribosomal-protein genes than Prodigal and GeneMarkS-2, made fewer false calls in DNA that should
hold no genes, and chose fewer wrong starts on genes with experimentally determined N-termini.

## How it works

- **Training on the genome.** Skuld learns from the genome it calls: Markov chains of coding and intergenic DNA, and
  models of the start (the ribosome-binding motif, the sequence around the start codon and, where the genome has them,
  the promoter boxes of leaderless genes).
- **A threshold for each genome.** How much evidence a gene needs is set by calling a decoy: random DNA modelled on the
  genome's own intergenic DNA. A genome whose non-coding DNA looks coding gets a stricter threshold.
- **Evidence from known proteins.** A hit of a profile HMM that passes the profile's gathering threshold adds a fixed
  amount of evidence; the built-in profiles are 128 ribosomal-protein families (125 from Pfam, 3 built from RefSeq
  proteins). The language model scores whether an ORF's amino-acid sequence looks like a protein and adds a graded
  amount, in a second pass over the ORFs the first pass found worth scoring.
- **The genes.** Skuld chooses each gene's start and the genome's set of genes by dynamic programming over all start and
  stop codons. It builds on Prodigal (Hyatt et al. 2010) for this and for the training of its start model. Genes that lie at
  least half inside a detected rRNA gene are left out, unless they lie in an insertion of the rRNA.

New kinds of evidence can enter the model as further terms.

## Install

Skuld runs on Linux (x86-64) and macOS (Apple silicon).

```bash
uv tool install skuld-genes      # or: pip install skuld-genes
```

The package holds the command `skuld` and Skuld's gene model, skuld-core (a Rust program). The language model runs with
PyTorch, on an NVIDIA GPU, an Apple GPU or the CPU (the slowest; see [Time and memory](#time-and-memory)). Its weights
(about 438 MB) are downloaded once, on first use, from this repository's release v0.1.0, kept in `~/.cache/skuld` (or the folder
`$SKULD_CACHE` names), and checked against their SHA-256 before every run; `--weights FILE` gives a copy of your own.

### From source

```bash
git clone https://github.com/tnn111/Skuld && cd Skuld
conda env create -f environment.yml
conda activate skuld
pip install --no-deps .
skuld --version
```

The environment holds the versions Skuld 0.1.0 was tested with, and Rust, which builds skuld-core during the install.
GPUs, the weights on a machine without internet access, installing without conda, and checking an install:
**[docs/install.md](https://github.com/tnn111/Skuld/blob/main/docs/install.md)**.

## Usage

```bash
skuld -i genome.fna -o genes.gff                                   # the genes
skuld -i genome.fna.gz -o genes.gff -a proteins.faa -d genes.fna   # also the proteins and the genes' DNA
skuld -i genome.fna -o genes.gff --pLM none                        # the gene model alone: faster, no GPU needed
skuld -i genome.fna -o genes.gff -g 4                              # genetic code 4 (Mycoplasma and relatives)
skuld -i archaeon.fna -o genes.gff --domain archaea                # an archaeal genome
skuld --genomes genomes/ --outdir calls/ --threads 8               # many genomes (below)
```

| Option | |
|---|---|
| `-i FILE` | The genome: FASTA, plain or gzip; one record or several (the chromosomes, plasmids or contigs of one genome). Header lines are plain ASCII text and start with the record's name right after `>`; record names (a header's first word) must be unique. |
| `--genomes DIR` or `--genomes LIST` | Many genomes: every FASTA file in a folder, or the files a text file lists, one per line ([Many genomes](#many-genomes)). |
| `--outdir DIR` | With `--genomes`: the folder for the outputs. |
| `-o FILE` | The genes (GFF3; without `-o`, standard output). |
| `-a FILE` | The proteins (FASTA). |
| `-d FILE` | The genes' DNA (FASTA), each gene from its first base to the end of its stop codon, on its own strand. |
| `-s FILE` | Every candidate start with its scores (Prodigal's start file). |
| `-g CODE` | The genetic code: 11 (the default), 4 or 25, or `auto` to let Skuld choose among them. Codes 4 and 25 differ only in what TGA codes for (tryptophan or glycine), which `auto` cannot tell apart: it keeps 4, so give `-g 25` for a code-25 genome. |
| `--domain archaea` | For an archaeal genome (the default is `bacteria`): the promoter boxes of leaderless genes are sought as archaeal ones. |
| `-c` | No partial genes (genes that run off a sequence end). |
| `-m` | No genes across runs of N. |
| `--min-gene BP` | The shortest gene, in bp, stop codon included (default 90, as in Prodigal). |
| `-t FILE` | A training file: if it does not exist, Skuld trains on the genome, writes the file and stops; if it exists, Skuld calls the genome with it. |
| `--pLM none` | Without the language model. |
| `--profiles FILE` | Profile HMMs of your own (HMMER3 text, each with a GA line: its gathering thresholds), in place of the built-in ribosomal-protein profiles. `--profiles none`: no profile evidence. |
| `--model prodigal` | Prodigal 2.6.3's gene model, without the language model or profiles. |
| `-n` | With `--model prodigal`: skip the Shine-Dalgarno test (Prodigal's `-n`). |
| `--device D` | Where the language model runs: `cuda` (an NVIDIA GPU), `mps` (an Apple GPU) or `cpu`. The default, `auto`, takes the first of them that is available. |
| `--weights FILE` | The language model's weights, instead of the copy Skuld downloads. |
| `--threads N` | Threads for the gene model (default 1; the calls are the same for any number) and for the language model on the CPU (default: PyTorch's choice). With `--genomes`: genomes worked on at once. |
| `-f gff` | The output format; GFF3 is the only one. |
| `-q` | No progress messages (warnings and errors are still shown). |

`skuld --help` lists every option; [docs/options.md](https://github.com/tnn111/Skuld/blob/main/docs/options.md) describes them.

### Many genomes

```bash
skuld --genomes genomes/ --outdir calls/ --threads 8         # every FASTA file in genomes/
skuld --genomes list.txt --outdir calls/ -a --threads 8      # the files listed, one per line; also the proteins
```

Each FASTA file (`.fna`, `.fa`, `.fasta` or `.fas`, plain or gzip) is one genome, called as `-i` calls one. Its outputs
are named after the file: `calls/NAME.gff`, and with `-a`, `-d` and `-s` (switches here) `NAME.faa`, `NAME.fna` and
`NAME.starts`. `--threads N` works on N genomes at once, and the language model scores the candidate proteins of all the
genomes waiting for it together, on one GPU. A genome that fails (one too small to train on, for example) is reported
and left out; the others are called, and Skuld ends with exit code 11.

### Small genomes and plasmids

Skuld trains on the genome it calls. Training needs at least 20,000 bases and works best on a whole genome. Call a
smaller sequence (a plasmid or phage on its own, a short contig) with a training file made from a related genome; the
file also keeps that genome's amino-acid make-up and GC, which the language model's evidence then rests on:

```bash
skuld -i related_genome.fna -t related.trn
skuld -i plasmid.fna -t related.trn -o plasmid.gff
```

## Output

The GFF3 file has one line per gene, in Prodigal's layout. Its header lines give Skuld's version, the gene model, the
language model and the options used: `pLM=pLM-109Mf` by default, `pLM=none` with `--pLM none`, and no `pLM=` with
`--model prodigal`, which uses no language model ([docs/output.md](https://github.com/tnn111/Skuld/blob/main/docs/output.md) describes every field). The gene
lines' attributes:

| Attribute | |
|---|---|
| `ID` | The record's number and the gene's number in it, such as `1_49`. |
| `partial` | Whether the gene runs off an end of its sequence: `00` complete; `10` it runs off the left end, `01` the right end, `11` both. |
| `start_type` | The start codon (`ATG`, `GTG` or `TTG`), or `Edge` when the gene has no start codon because it runs off a sequence end. |
| `rbs_motif`, `rbs_spacer` | The ribosome-binding motif upstream of the start, and its distance from the start codon. |
| `gc_cont` | The gene's GC content. |
| `score`, `cscore`, `sscore` | The gene's score, and its coding and start parts. |
| `rscore`, `uscore`, `tscore` | Parts of the start's score: the ribosome-binding site, the sequence upstream, the start codon. |
| `conf` | The confidence Prodigal computes from the score. |
| `p_orf` | The probability that the ORF holds a gene. |
| `p_start` | The probability of this start, given that the ORF holds a gene. |
| `homology` | The profile family whose hit supports the gene, if there is one. |

The proteins (`-a`) and the genes' DNA (`-d`) are FASTA files whose headers, as in Prodigal's, give each gene's ID, its
coordinates and strand, and the attributes from `ID` to `gc_cont`.

Skuld treats every sequence as linear, as Prodigal does. A gene that runs off an end of its sequence is written and marked
(`partial`), as in Prodigal; `-c` leaves such genes out.

## Exit codes

| Code | |
|---|---|
| 0 | Done. |
| 1 | A part of Skuld is missing or of another version, or skuld-core was stopped by a signal (the system's out-of-memory killer, for one). |
| 2 | The command line cannot be read. |
| 3 | `-n` with an existing training file. |
| 4 | A training file that cannot be used (unreadable, damaged, or made with other settings). |
| 5 | An input that cannot be used (not FASTA, not DNA, a header that is not plain ASCII, a profile file in error). |
| 6 | The language model cannot run (its weights, PyTorch, or a failure while scoring). |
| 7 | An output that cannot be written. |
| 8 | A numerical failure. |
| 9 | An input that holds no sequence. |
| 10 | Too little sequence to train on: call it with a training file made from a related genome (`-t`). |
| 11 | With `--genomes`: some genomes failed; each is reported, and the others are called. |
| 15 | Options that do not go together. |
| 18, 56 | As in Prodigal: no sequence to call (an empty input called with a training file); a sequence longer than Prodigal's limit (just under 32 million bases). |
| 52, 55 | With `--model prodigal`: too many runs of N for Prodigal's mask. |
| 130, 143 | Stopped with Ctrl-C, or by a termination signal (a cluster's time limit, for one). |

## Time and memory

Per genome, on four genomes of 1.8 to 7.1 Mb:

| | Time per genome |
|---|---|
| The gene model alone (`--pLM none`), one thread of an Apple M5 Max | 1 to 8 s |
| The gene model alone (`--pLM none`), one thread of an AMD Threadripper PRO 7975WX | 1 to 11 s |
| With the language model on an NVIDIA RTX 6000 Ada GPU | 7 to 25 s |
| With the language model on an Apple M5 Max GPU | 19 to 73 s |
| With the language model on the CPU only, 18 threads of an Apple M5 Max | 104 to 412 s |
| With the language model on the CPU only, 16 threads of an AMD Threadripper PRO 7975WX | 203 to 901 s |

The times include loading the language model, once per run. The gene model needs less than 1 GB of memory for a 9-Mb
genome.

## Reproducibility

- Skuld 0.1.0 is the version in the paper: its gene model, pLM-109Mf and pLM-109Mf's calibration.
- The gene model's calls are the same for any number of threads. Linux and macOS give the same genes; a printed score
  can differ by one in its last digit.
- The language model computes in bf16 on NVIDIA GPUs, about three times as fast as in fp32, and in fp32 on Apple's GPU
  and on the CPU; the paper's scores and the calibration were made in fp32. Its scores differ slightly between GPUs and
  between these number formats, and now and then a borderline call changes with them (between two setups on NVIDIA A100
  GPUs, 15 of 476,592 genes).
- The GFF's header names Skuld's version, the gene model, the language model and the options used.

## Documentation

- [Installing Skuld](https://github.com/tnn111/Skuld/blob/main/docs/install.md): conda, pip, from source; GPUs; the language model's weights.
- [Skuld's options](https://github.com/tnn111/Skuld/blob/main/docs/options.md): every option, its default and what it changes.
- [Skuld's output](https://github.com/tnn111/Skuld/blob/main/docs/output.md): the GFF3 file, the proteins, the genes' DNA, the starts file.
- [How to use Skuld](https://github.com/tnn111/Skuld/blob/main/docs/how_to_use.md): a first run, the settings worth knowing, many genomes, reading the results.

## Use of AI

This work was done with Claude (Anthropic; model Claude Opus 5.5, used through Claude Code) under the authors'
direction. The authors take full responsibility for its content.

## Citation

If you use Skuld, please cite the paper:

Lui LM, Nielsen TN. Skuld: a prokaryotic gene caller that weighs evidence from the genome, protein profiles and a protein
language model. arXiv:2612.25540 (2026). https://doi.org/10.48550/arXiv.2612.25540

Please also cite the version of Skuld you used; each release is archived at Zenodo with its own DOI. Skuld 0.1.0 is
[10.5281/zenodo.25467221](https://doi.org/10.5281/zenodo.25467221), and
[10.5281/zenodo.25467220](https://doi.org/10.5281/zenodo.25467220) always leads to the newest version.
[CITATION.cff](https://github.com/tnn111/Skuld/blob/main/CITATION.cff) gives the citation in the form GitHub and Zenodo read.

## License

Skuld is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as
published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version
([LICENSE](https://github.com/tnn111/Skuld/blob/main/LICENSE)). [NOTICE](https://github.com/tnn111/Skuld/blob/main/NOTICE) lists the third-party material in Skuld.
