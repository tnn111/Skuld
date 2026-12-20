# Tests

GitHub runs all of them on Linux (x86-64) and macOS (Apple silicon) for every change
([.github/workflows/tests.yml](../.github/workflows/tests.yml)).

## skuld-core

```bash
cd skuld-core
cargo test --release
```

The unit tests, and the release's tests on a small public genome, TM7x ([skuld-core/tests/release.rs](../skuld-core/tests/release.rs)):

- Skuld's default: the gene model with pLM-109Mf's evidence, taken from the model's stored scores (no GPU and no weights needed);
- the gene model alone (`--pLM none`), with 1, 4 and all threads;
- a training file (`-t`): one file, written and then called from; one cut short, and one of Prodigal's model given to
  Skuld's, refused;
- Prodigal's model (`--model prodigal`), in one step and through a training file;
- profiles of one's own (`--profiles`), no profile evidence (`--profiles none`), and a profile without a GA line refused;
- `-g auto`, `-c` (no partial genes), gzip input;
- inputs and options that are refused, each with its message and exit code, among them FASTA headers that are not plain
  ASCII or have no name right after `>`;
- an input with too little ordinary sequence to train on (exit 10), and ORF evidence without rows (exit 5);
- outputs: a directory refused at once; a link to a file kept as a link, the file unchanged when the run fails;
- the diagnostic tables left out of the help (`--features`, `--posteriors`) still written.

The calls are compared with expected files ([data/expected](data/expected)). Linux and macOS give the same genes, but the
systems' maths libraries can differ in a value's last bit, which can change a printed number by one in its last digit. So
numbers in the gene lines may differ by one unit of their last printed digit, and nothing else may differ.

After a change that is meant to change the calls, remake the expected files, and check their differences before committing them:

```bash
SKULD_BLESS=1 cargo test --release --test release
```

## The skuld package

```bash
PYTHONPATH=src uv run --no-project --with pytest --with numpy --with torch python -m pytest tests
```

(Without PyTorch the scorer's tests are skipped; GitHub's tests set `SKULD_REQUIRE_TORCH`, so that there they must run.)

The language model and its calibration ([test_models.py](test_models.py)): pLM-109Mf is the default and only model; its
calibration is the one fitted for it; other weights are refused.

The language model's code, without its weights:

- the windows a long protein is scored in, against the paper's scorer's version (the same windows, the same window for
  every residue), and a protein of 300,000 residues planned in little memory ([test_windows.py](test_windows.py));
- the scorer, with PyTorch on the CPU, on a tiny model with random weights saved as the real ones are: each protein's
  sum as made from the model's outputs directly, one window at a time; padded and equal-length batches alike; a protein
  given twice scored once; a weights file that holds anything but tensors refused ([test_scorer.py](test_scorer.py));
- the weights: downloaded once into the cache (from a web server on the test machine), a wrong file refused and not
  kept, no partial file left, a damaged copy in the cache refused, a file given with `--weights` checked
  ([test_weights.py](test_weights.py)).

The skuld command on TM7x ([test_cli.py](test_cli.py)), with the skuld-core that `cargo test --release` built (or the one
`$SKULD_CORE` names), and with NumPy:

- Skuld's default, the language model's scores taken from the stored table
  ([data/tm7x.pLM-109Mf.scores.tsv](data/tm7x.pLM-109Mf.scores.tsv)): the expected calls, proteins, genes' DNA and
  evidence; the same through a training file (`-t`), and on standard output;
- `--pLM none` and `--model prodigal` against their expected files;
- options that do not go together, and outputs that cannot be written, refused before any work;
- a score table made for other candidates refused (exit 5), and a score that is not a number stopping the run (exit 8);
- many genomes in one run (`--genomes`): a folder (other files left aside; a genome too small to train on reported and
  left out, exit 11) and a list, the outputs named after each file; `--pLM none` and `--model prodigal` there too; the
  options, inputs and outputs it refuses before any work;
- outputs: `/dev/null` written as it is (`-o /dev/null -a proteins.faa`), and no output allowed to be a file the run
  reads (the training file, the profiles, stored scores, the input under another name);
- record names read as skuld-core reads them (a name that starts with a quote), and a header without a name refused;
- a genome of four records, as given and with `-g 4 --domain archaea`, through the language model's path (with scores
  made up for the candidates the first pass lists);
- skuld-core killed (a message, exit 1), a termination signal (exit 143), each with skuld-core's unfinished files and
  the work folder removed; an output folder that takes no file refused before any work; the input checked by
  skuld-core before the weights are looked for; `-i` given standard input, a folder, an empty file; shortened options
  refused; with `--genomes`, an older GFF of a failed genome named as such, and skuld-core's notes hidden by `-q`.

The same tests run against an installed package when `SKULD_TEST_INSTALLED` names its `skuld` command; GitHub builds the
wheel, installs it in a new environment (without PyTorch) and runs them that way:

```bash
uv build --wheel --out-dir dist
uv venv --python 3.12 /tmp/skuld-env
uv pip install --python /tmp/skuld-env/bin/python --no-deps dist/*.whl
uv pip install --python /tmp/skuld-env/bin/python numpy pytest
SKULD_TEST_INSTALLED=/tmp/skuld-env/bin/skuld /tmp/skuld-env/bin/python -m pytest tests
```

With pLM-109Mf's weights and PyTorch, one more test runs the language model itself on TM7x's 752 candidates. In fp32
(Apple's GPU, the CPU) its scores must match the stored ones to within 0.001 and its calls the expected ones; in bf16 (an
NVIDIA GPU) its scores must match to within 0.02 per residue:

```bash
SKULD_WEIGHTS=/path/to/pLM-109Mf.pt PYTHONPATH=src uv run --no-project --with pytest --with numpy --with torch python -m pytest tests
```
