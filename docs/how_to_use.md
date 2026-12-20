# How to use Skuld

A walk through Skuld: a first run, the settings worth knowing, many genomes at once, and how to read the results.
Every option is described in [options.md](options.md), every output field in [output.md](output.md), and installing in
[install.md](install.md).

## Check the install

```bash
skuld --version
skuld-core --version
```

Both print the same version. Skuld is two programs: `skuld`, the command you run, and `skuld-core`, its gene model, which
`skuld` runs for you. The first run that uses the language model downloads its weights (about 438 MB) into
`~/.cache/skuld`; later runs use that copy. A machine without internet access needs a copy made elsewhere (install.md).

## One genome

```bash
skuld -i genome.fna -o genes.gff -a proteins.faa
```

The genome is a FASTA file, plain or gzip, with all the genome's records in it: the chromosome, plasmids or contigs are
called together, as one genome. The genes go to `genes.gff`, their proteins to `proteins.faa`.

While it runs, Skuld reports what it finds on standard error (`-q` keeps it quiet). For TM7x, the genome of the tests,
on a Mac:

```
Training: 1198 bp of repeated sequence (3 stretches) left out
Leaderless genes are common in this genome: calling with Prodigal's ribosome-binding-site model
Start sites: leaderless genes, with the promoter box TATAAT 6 to 8 bp before the start codon
Coding statistic: 8 composition classes
Threshold: calibrated on 2.0 Mb of decoy DNA modelled on the genome's intergenic DNA: 4.0 false calls per Mb (at most 11.6)
Language model pLM-109Mf: 752 candidate proteins, scored on mps (fp32) in 7 s; evidence for 752
Profiles (128 families): 46 ORFs with a hit, 18 of them shorter than 90 bp
rRNA genes: 3 found; 94 candidate genes inside them left out
```

What the lines say:

- **Training.** Skuld learns from the genome it calls: what its coding and intergenic DNA look like, and how its genes
  start. Long repeats are left out, so that a repeated element does not count as typical DNA.
- **Leaderless genes**, in some genomes only. Many of this genome's genes start without a ribosome-binding site. Skuld
  then models their starts by the promoter box it finds before them (here TATAAT), and the other genes' starts with
  Prodigal's ribosome-binding-site model.
- **Coding statistic.** Coding DNA is modelled in classes of genes with a similar composition (here 8), so that genes
  unlike the genome's typical ones are still recognized.
- **Threshold.** Skuld calls a decoy, random DNA modelled on the genome's own intergenic DNA, which should hold no genes.
  It sets the evidence a gene needs so that the decoy gets no more false calls per Mb than a target (in brackets); the
  first figure is how many it got. A genome whose intergenic DNA looks coding gets a stricter threshold.
- **Language model.** A first pass finds the candidate genes worth a closer look. The language model scores their
  proteins (does the amino-acid sequence look like a protein?), here on Apple's GPU, and a second pass adds that
  evidence and makes the final calls.
- **Profiles.** Every open reading frame (ORF) of at least 60 bases is searched with the built-in profiles of 128
  ribosomal-protein families. A hit that passes its profile's threshold is evidence that the ORF is a gene; Skuld still
  chooses the gene's start. A hit also lets Skuld call a gene shorter than its usual minimum of 90 bp, as some
  ribosomal-protein genes are; the line counts those hits.
- **rRNA genes.** Candidate genes that lie mostly inside one of the genome's rRNA genes are left out.

## Settings worth knowing

| Situation | |
|---|---|
| An archaeal genome | `--domain archaea`. The default is `bacteria`. |
| *Mycoplasma*, *Spiroplasma* and others that read TGA as tryptophan | `-g 4`. |
| Gracilibacteria and Absconditabacteria, which read TGA as glycine | `-g 25`. |
| A genome whose genetic code you do not know | `-g auto` chooses among 11, 4 and 25. It cannot tell 4 from 25 (they differ only in what TGA codes for); it keeps 4 and says so. |
| Contigs: no genes that run off an end | `-c`. By default such genes are kept and marked `partial`. |
| Assemblies with runs of N | `-m`: no genes across them. |
| No GPU, or thousands of genomes | `--pLM none`: the gene model alone, much faster (see below). |

The default genetic code is 11, as in Prodigal.

## Without a GPU

The language model runs on an NVIDIA GPU, on Apple's GPU, or on the CPU, in that order of preference (`--device`
chooses). On the CPU a genome takes about five times as long as on a Mac's GPU (the README's "Time and memory" gives
the times). For many genomes on
machines without a GPU, `--pLM none` calls with the gene model alone: it needs no GPU and no weights, and takes seconds
per genome. The language model's evidence improves the calls; leave it out only when time matters
more.

## Small genomes and plasmids

Skuld trains on the genome it calls, and training needs at least 20,000 bases. Call a smaller sequence (a plasmid or a
phage on its own, a short contig) with a training file made from a related genome:

```bash
skuld -i related_genome.fna -t related.trn          # trains on the related genome, writes related.trn, stops
skuld -i plasmid.fna -t related.trn -o plasmid.gff  # calls the plasmid with it
```

## Many genomes

```bash
skuld --genomes genomes/ --outdir calls/ -a --threads 8
```

Every FASTA file in `genomes/` (`.fna`, `.fa`, `.fasta` or `.fas`, plain or gzip) is one genome. `--genomes` also takes
a text file that lists the files, one per line. The outputs are named after each file: `calls/NAME.gff`, and with the
switches `-a`, `-d` and `-s` also `NAME.faa`, `NAME.fna` and `NAME.starts`. `--threads 8` works on eight genomes at
once; the language model scores the proteins of all the genomes waiting for it together, on one GPU.

A genome that fails (one too small to train on, for example) is reported and left out; the others are called, and Skuld
ends with exit code 11. Run again on the failed ones with the settings they need.

## Reading the results

The GFF file has one line per gene, in Prodigal's layout with a few attributes added. For each gene it gives its
record, its first and last base, its strand and its score, then the attributes. The ones to know:

- `ID`: the record's number and the gene's number in it (`1_49`). The proteins in `-a` carry the same ID.
- `partial`: `00` for a complete gene; otherwise the gene runs off an end of its sequence (`10` the left end, `01` the
  right end).
- `p_orf`: the probability that the ORF holds a gene. A call with a low `p_orf` has less evidence behind it.
- `p_start`: the probability of this start, given that the ORF holds a gene. A low `p_start` means Skuld was unsure
  of the start: other starts in the same ORF share the rest of the probability.
- `homology`: the profile family whose hit supports the gene, where there is one.

The proteins (`-a`) are translated with the genome's genetic code, the start codon as M; a complete gene's protein ends
with `*`. The genes' DNA (`-d`) runs from each gene's first base to the end of its stop codon, on its own strand.

The GFF's second line records the run: Skuld's version, the gene model, how starts were modelled, the language model and
the options given. Keep it with the results: it says how they were made.

## When something goes wrong

Skuld stops with a message and an exit code; the README lists the codes. The common ones:

- **5**: the input is not a FASTA file of DNA, or a header line is not plain ASCII text.
- **6**: the language model cannot run: no weights (no internet on the first run, see install.md), PyTorch missing, or a
  failure while scoring. `--pLM none` calls without it.
- **10**: too little sequence to train on: use a training file made from a related genome (`-t`, above).

Questions and problems: [github.com/tnn111/Skuld/issues](https://github.com/tnn111/Skuld/issues).
