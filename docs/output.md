# Skuld's output

The examples are from TM7x (*Nanosynbacter lyticus*, NZ_CP007496.1), the genome of the tests. With `--genomes`, each
genome's files are named after its FASTA file, in `--outdir`: `NAME.gff`, `NAME.faa`, `NAME.fna`, `NAME.starts`.

## The GFF3 file (`-o`)

Prodigal's layout: a few header lines, then one line per gene.

```
##gff-version  3
# Skuld 0.1.0; model=skuld; rbs_model=sd-test; pLM=pLM-109Mf; options=none
# Sequence Data: seqnum=1;seqlen=705138;seqhdr="NZ_CP007496.1 Nanosynbacter lyticus strain TM7x chromosome, complete genome"
# Model Data: version=Skuld.v0.1.0;run_type=Single;model="Ab initio";gc_cont=44.44;transl_table=11;uses_sd=1
NZ_CP007496.1	Skuld	CDS	1602	2699	261.5	+	0	ID=1_2;partial=00;start_type=ATG;rbs_motif=AGGA;rbs_spacer=5-10bp;gc_cont=0.393;conf=99.99;score=261.46;cscore=170.02;sscore=91.44;rscore=7.74;uscore=5.44;tscore=4.56;p_orf=1.0000;p_start=1.0000;
```

The second line describes the run:

| Field | |
|---|---|
| `Skuld 0.1.0` | Skuld's version. |
| `model` | The gene model: `skuld`, or `prodigal` with `--model prodigal`. |
| `rbs_model` | With Skuld's model, how the start sites were modelled: `motif`, Skuld's learned model of the ribosome-binding motif, or `sd-test`, Prodigal's Shine-Dalgarno test, which Skuld uses for genomes where genes without a ribosome-binding site are common. |
| `pLM` | The language model: `pLM-109Mf`, or `none` with `--pLM none`. Absent with `--model prodigal`, which uses none. |
| `options` | The options given that set the calls, as typed (files by their names); `none` when there are none. The input, the outputs, the training file, `-f`, `-q` and `--threads` are left out: they do not change the calls. |
| `trained_with` | Only when a training file (`-t`) was made with other options than the call's: the options it was made with. |

Then each record (sequence) of the input has two lines: `# Sequence Data` (its number, length and header) and
`# Model Data` (the model's GC content in percent, the genetic code `transl_table`, and `uses_sd`: 1 when the start
model uses the Shine-Dalgarno motif).

Each gene line has nine tab-separated columns: the record's name, `Skuld`, `CDS`, the gene's first and last base
(counted from 1, the first number the smaller on both strands), its score rounded to one decimal, its strand, `0`, and
the attributes:

| Attribute | |
|---|---|
| `ID` | The record's number and the gene's number in it, such as `1_49`. |
| `partial` | Whether the gene runs off an end of its sequence: `00` complete; `10` it runs off the left end, `01` the right end, `11` both. |
| `start_type` | The start codon (`ATG`, `GTG` or `TTG`), or `Edge` when the gene has no start codon because it runs off a sequence end. |
| `rbs_motif`, `rbs_spacer` | The ribosome-binding motif upstream of the start, and its distance from the start codon (`None` when there is none). |
| `gc_cont` | The gene's GC content. |
| `conf` | The confidence Prodigal computes from the score, in percent. |
| `score`, `cscore`, `sscore` | The gene's score, and its coding and start parts. |
| `rscore`, `uscore`, `tscore` | Parts of the start's score: the ribosome-binding site, the sequence upstream, the start codon. |
| `p_orf` | With Skuld's model: the probability that the ORF holds a gene. |
| `p_start` | With Skuld's model: the probability of this start, given that the ORF holds a gene. |
| `homology` | With profile evidence: the profile family whose hit supports the gene. |

With `--genomes`, a genome that fails gets no GFF from the run: its failure is reported, and an older GFF of its name, from an earlier run, is named as such.

## The proteins (`-a`) and the genes' DNA (`-d`)

FASTA files, with the headers Prodigal writes:

```
>NZ_CP007496.1_3 # 2689 # 3336 # -1 # ID=1_3;partial=00;start_type=ATG;rbs_motif=AGGAG;rbs_spacer=5-10bp;gc_cont=0.279
```

The record's name with the gene's number, the gene's first and last base, its strand (`1` or `-1`), and the attributes
from `ID` to `gc_cont`. A protein is translated with the genome's genetic code, its start codon as M; a complete gene's
protein ends with `*` for its stop codon. The genes' DNA runs from each gene's first base to the end of its stop codon,
on the gene's own strand.

## The starts file (`-s`)

Prodigal's start file: for each record a `# Sequence Data` and a `# Run Data` line, then every candidate start with its
scores, one per line:

```
Beg	End	Std	Total	CodPot	StrtSc	Codon	RBSMot	Spacer	RBSScr	UpsScr	TypeScr	GCCont
2	61	-	-28.46	-7.95	-20.51	ATG	None	None	-2.43	-1.74	4.56	0.417
```

The gene's first and last base and strand, its total score, its coding and start parts, the start codon, the
ribosome-binding motif and its spacer, the parts of the start's score (ribosome-binding site, upstream sequence, start
codon) and the gene's GC content.

## Messages

Progress messages, warnings and errors go to standard error, so that the GFF can go to standard output. The exit codes
are listed in the [README](../README.md#exit-codes).
