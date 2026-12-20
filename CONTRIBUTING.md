# Contributing to Skuld

Questions, bug reports and suggestions are welcome as GitHub issues. For a bug, give the command, Skuld's version
(`skuld --version`) and, if you can, a public genome that shows it.

## Building and testing

```bash
cd skuld-core && cargo build --release && cargo test --release && cd ..
PYTHONPATH=src uv run --no-project --with pytest --with numpy --with torch python -m pytest tests
uv build    # the source archive and the wheel
```

skuld-core needs Rust 1.97 or newer. [tests/README.md](tests/README.md) says what the tests check, and how to run them
against an installed package. GitHub runs them on Linux and macOS for every change.

## The rule for changes

No change may alter Skuld's output unless that is its purpose. A change that alters the calls says so in its
description and in [CHANGELOG.md](CHANGELOG.md), remakes the expected test files (`SKULD_BLESS=1 cargo test --release
--test release`; see tests/README.md) and shows how the calls changed. Every other change leaves the expected files as
they are.

## Licence

Skuld is under the GNU General Public License, version 3 or later ([LICENSE](LICENSE)); contributions are accepted under
the same licence.
