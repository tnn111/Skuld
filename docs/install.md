# Installing Skuld

Skuld runs on Linux (x86-64) and macOS (Apple silicon). It is one package: the command `skuld` (Python), Skuld's gene
model `skuld-core` (a Rust program, built for each platform and installed beside the command), and the language model
pLM-109Mf, which runs with PyTorch.

## With pip or uv

```bash
pip install skuld-genes
uv tool install skuld-genes      # the command in an environment of its own
```

PyTorch comes with it. On Linux, PyPI's PyTorch is the build for NVIDIA GPUs, a download of several GB. On a machine
without an NVIDIA GPU, install PyTorch's CPU build first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install skuld-genes
```

## From source

With conda and the versions Skuld 0.1.0 was tested with ([environment.yml](../environment.yml)), which include Rust:

```bash
git clone https://github.com/tnn111/Skuld && cd Skuld
conda env create -f environment.yml
conda activate skuld
pip install --no-deps .
```

Without conda, install Rust 1.97 or newer ([rustup.rs](https://rustup.rs)), then run `pip install .` in the folder.
Either way the install builds skuld-core, which takes a minute or two, and puts it beside the command.

## Where the language model runs

`--device` chooses: `cuda` (an NVIDIA GPU), `mps` (Apple's GPU) or `cpu`. The default, `auto`, takes the first of them
that is available. On an NVIDIA GPU the model computes in bf16, about three times as fast as in fp32; on Apple's GPU and
on the CPU it computes in fp32, as the scores behind Skuld's calibration were made. The CPU is much the slowest (the
README's "Time and memory"). `--pLM none` runs the gene model alone; it needs no GPU and no weights.

## The language model's weights

The weights (about 438 MB) are downloaded on first use, from this repository's release v0.1.0, and kept in Skuld's
cache: the folder `$SKULD_CACHE` names, else `$XDG_CACHE_HOME/skuld`, else `~/.cache/skuld`. Before every run Skuld
checks them against their SHA-256; a download that fails the check is not kept.

On machines without internet access (a cluster's compute nodes, for example), download the weights where there is
access, and either put them in the cache folder or name them with `--weights`:

```bash
curl -LO https://github.com/tnn111/Skuld/releases/download/v0.1.0/pLM-109Mf.pt
skuld -i genome.fna -o genes.gff --weights pLM-109Mf.pt
```

## Checking an install

```bash
skuld --version
skuld-core --version      # the same version: skuld refuses a skuld-core of another version
skuld -i genome.fna -o genes.gff
```

From the source folder, the tests check an install against expected outputs ([tests/README.md](../tests/README.md)).
