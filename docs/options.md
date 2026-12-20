# Skuld's options

`skuld --help` lists them; here each is described with its default. Options are spelled in full (`--pLM none`, not
`--pL none`).

## The genome, or many genomes

| Option | |
|---|---|
| `-i FASTA` | One genome: a FASTA file, plain or gzip. All its records (chromosomes, plasmids, contigs) are one genome, trained on together. Header lines are plain ASCII text and start with the record's name right after `>` (the name ends at the first space or tab); names must be unique. Sequence lines hold letters; letters other than A, C, G and T are read as unknown bases. The file is read more than once, so it cannot be standard input or a pipe. |
| `--genomes DIR` | Many genomes: every FASTA file in the folder (named `.fna`, `.fa`, `.fasta` or `.fas`, gzipped or not; its subfolders and hidden files left aside). Each file is one genome, called as `-i` calls one. |
| `--genomes LIST` | Many genomes: the FASTA files a text file lists, one per line (blank lines and lines starting with `#` left aside; a path that is not absolute is read from the current folder). |
| `--outdir DIR` | With `--genomes`: the folder for the outputs, made if it does not exist. A genome in `NAME.fna` gets `NAME.gff` there. Two files that would give the same name are refused, as is an output that would overwrite an input. |

## The outputs

| Option | |
|---|---|
| `-o GFF` | The genes, GFF3. Without `-o`, standard output. Not with `--genomes`. |
| `-a FAA` | The proteins, FASTA. With `--genomes` a switch: `NAME.faa` in `--outdir`. |
| `-d FNA` | The genes' DNA, FASTA: each gene from its first base to the end of its stop codon, on its own strand, under the same header as its protein. With `--genomes` a switch: `NAME.fna`. |
| `-s FILE` | Every candidate start with its scores, in Prodigal's start-file layout. With `--genomes` a switch: `NAME.starts`. |
| `-f gff` | The output format; GFF3 is the only one. |

An output may not be a file the run reads (the genome, a training file, the profiles, the weights) and no two outputs
may be one file; such a run is refused before any work. An output that is a device or a pipe (`-o /dev/null`) is
written as it is. Every other output is written to a new file beside it and renamed when complete, so a run that fails
leaves an existing file as it was.

## The gene model

| Option | |
|---|---|
| `-g CODE` | The genetic code: `11` (the default, as in Prodigal), `4` or `25`, or `auto` to choose among them from the genome. Codes 4 and 25 differ only in what TGA codes for (tryptophan or glycine), which `auto` cannot tell apart: it keeps 4, and says so; give `-g 25` for a code-25 genome. |
| `-c` | Closed ends: no gene may run off the end of a sequence. Without `-c`, such genes are written and marked (`partial`), as in Prodigal. |
| `-m` | No genes across runs of N. |
| `--domain DOMAIN` | `bacteria` (the default) or `archaea`: the promoter motif Skuld starts from when it models genes without a ribosome-binding site. |
| `--min-gene BP` | The shortest gene, in bp, stop codon included (default 90, as in Prodigal). With Skuld's model the same length is used in its training as well. |
| `--profiles FILE` | Profile HMMs (HMMER3 text) as evidence for genes, in place of the 128 built-in ribosomal-protein profiles. Each profile needs a GA line (its gathering thresholds): a hit that passes them is strong evidence that its ORF is a gene. `--profiles none`: no profile evidence. With Skuld's model only. |
| `-t FILE` | A training file. If it exists, Skuld calls the genome with it. If not, Skuld trains on the genome, writes the file and stops, as Prodigal does. For a sequence too small to train on (under 20,000 bases), give a training file made from a related genome. The file records the options that shaped its training (a call that gives others is warned) and, made by the skuld command, the genome's amino-acid make-up and GC, which the language model's evidence uses for any genome called with the file. A checksum in the file refuses a file that was cut short, damaged or changed (exit 4). Not with `--genomes`. |
| `--model prodigal` | Prodigal 2.6.3's gene model, without the language model or profile evidence. Its outputs are Prodigal's, apart from the names Skuld puts in them; its training file is Prodigal's own. |
| `-n` | With `--model prodigal`: skip the Shine-Dalgarno test and train the other motif model (Prodigal's `-n`). Not with an existing training file. |

## The language model

| Option | |
|---|---|
| `--pLM none` | No language model: Skuld's gene model alone, in one run. Faster, and needs no GPU and no weights. |
| `--device DEVICE` | Where the language model runs: `cuda` (an NVIDIA GPU, computing in bf16), `mps` (Apple's GPU, fp32) or `cpu` (fp32). The default, `auto`, takes the first of them that is available. |
| `--weights FILE` | The language model's weights, in place of the copy in Skuld's cache. Checked against the model's SHA-256 like the cached copy. |

## Running

| Option | |
|---|---|
| `--threads N` | One genome: threads for the gene model (default 1; 0: the available cores, at most 8) and for the language model on the CPU (default: PyTorch's own choice). With `--genomes`: genomes worked on at once (default 1; 0: one per core). The gene model's calls are the same for any number. |
| `-q` | No progress messages. Warnings and errors are still shown. |
| `-V`, `--version` | Skuld's version. |
| `-h`, `--help` | The options, briefly. |

## Environment variables

| Variable | |
|---|---|
| `SKULD_CACHE` | The folder for the language model's weights (else `$XDG_CACHE_HOME/skuld`, else `~/.cache/skuld`). |
| `SKULD_CORE` | The skuld-core program to run, in place of the one installed with the package (for development; it must be of the same version). |

The exit codes are listed in the [README](../README.md#exit-codes).
