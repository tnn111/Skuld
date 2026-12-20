# skuld-core's built-in models

These files are compiled into skuld-core; nothing is downloaded when it runs.

| File | What it is | Source |
|---|---|---|
| `ribosomal_pfam.hmm` | 125 profile HMMs of ribosomal-protein families: evidence for genes (`--profiles` replaces them) | Pfam 38.2 |
| `ribosomal_extra.hmm` | 3 profile HMMs of short ribosomal proteins that Pfam covers poorly: bS22, bL37 (its 29-40-residue form) and THX | built from NCBI RefSeq proteins |
| `rrna_rfam.hmm` | 5 nucleotide profile HMMs of rRNA genes: candidate genes inside detected rRNA genes are left out | Rfam 15.1 |
| `atypical_library.txt` | hexamer frequencies of genes, by GC: the atypical coding models | 529 NCBI RefSeq genomes |
| `imm_library.txt` | six-mer counts of genes, by GC: the library class of Skuld's coding statistic | the same 529 genomes |
| `library_genomes.tsv` | the 529 genomes of the two libraries | |

## ribosomal_pfam.hmm

The families of Pfam-A.hmm, Pfam 38.2 (EBI's release downloaded on 2026-10-06; its MD5 matched the release's), whose
name begins with "Ribosom" or whose description names a ribosomal protein. Left out: enzymes and other factors, four
families that are not ribosomal proteins, 31 families found only in mitochondria or eukaryotes, and eL41. The models are
Pfam's, unchanged (built by Pfam with HMMER 3.3), each with Pfam's gathering thresholds (GA lines). Pfam is CC0.

## ribosomal_extra.hmm

Three short ribosomal proteins that no Pfam family detects well. Their RefSeq protein sequences (NCBI E-utilities,
2026-10-18: the titles "bS22", "bL37" and "30S ribosomal protein THX" among RefSeq proteins; 569, 1,972 and 2,799
records) were kept at lengths of 28-40, 29-40 and 34-46 residues, without the proteins of the genomes Skuld was tested
on, clustered with MMseqs2 (at 90, 90 and 80% identity: 30, 85 and 403 sequences), aligned with MAFFT (L-INS-i), and
built into profiles with HMMER 3.4. Their gathering thresholds (18.1, 21.2 and 23.3 bits) lie 2 bits above the best
score of an ORF that is not a gene, in development genomes and in decoys of them.

## rrna_rfam.hmm

Five Rfam 15.1 families: SSU_rRNA_bacteria (RF00177), SSU_rRNA_archaea (RF01959), LSU_rRNA_bacteria (RF02541),
LSU_rRNA_archaea (RF02540) and 5S_rRNA (RF00001), each built from its Rfam seed alignment (Rfam.seed, downloaded on
2026-10-17) with HMMER 3.4 (`hmmbuild --dna --enone`). Rfam is CC0.

## atypical_library.txt and imm_library.txt

Statistics of the genes of 529 complete NCBI RefSeq reference genomes, 421 bacteria and 108 archaea, one per genus and
spread over GC content (at most 8 bacteria and 3 archaea per 1% of GC), drawn on 2026-09-29 from 7,185 complete
reference genomes. `library_genomes.tsv` lists them: accession, domain (taxon 2, bacteria; 2157, archaea), organism,
taxon, GC percent, length and genus. The genes are the calls of development versions of Skuld: with Prodigal's model for
the atypical library, and with an earlier version of Skuld's model (`-g auto`, complete genes only) for the coding
statistic's library. Eleven of the 529 genome sequences contain letters other than A, C, G and T (12,250 in all); these
were counted as C.
