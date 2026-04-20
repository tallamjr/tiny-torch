# tiny-torch

A Rust + [PyO3](https://pyo3.rs) port of Harvard's educational ML framework
[TinyTorch](https://mlsysbook.ai/tinytorch), built alongside the
[Machine Learning Systems](https://mlsysbook.ai) textbook. The Python API is
identical to what the book teaches (`from tinytorch.core.tensor import Tensor`);
the implementation underneath is Rust, compiled by
[maturin](https://www.maturin.rs) into a native extension module.

The project treats upstream's Python test suite as its conformance oracle:
if the book's tests pass against the Rust implementation, the port is
behaviourally equivalent to the reference. This is a learning repository,
not a production framework — PyTorch, Candle, Burn, and dfdx exist for the
latter.

## Relationship to the book

| Upstream (harvard-edge/cs249r_book)             | This repository                                           |
| ----------------------------------------------- | --------------------------------------------------------- |
| Implementation lives in literate Python files   | Implementation lives in `src/*.rs`                        |
| `tito dev export` flattens notebooks to modules | `maturin develop` compiles Rust into `tinytorch._rust`    |
| `tinytorch.core.tensor.Tensor` (NumPy-backed)   | `tinytorch.core.tensor.Tensor` (Rust-backed, same API)    |
| `tests/NN_module/*.py` drive each module        | Same tests, mirrored via [`bin/update-upstream.sh`](bin/update-upstream.sh) |

The Python import path is kept identical so the book's prose and notebooks
work unchanged against this implementation.

## Setup

Requires [`uv`](https://docs.astral.sh/uv/), a Rust toolchain (stable 1.85+
or a nightly with edition 2024 support), and `rsync`. `uv` manages the
Python interpreter, the virtualenv, and dependency resolution; the Rust
extension is built automatically by maturin via the PEP 517 build-backend
declared in `pyproject.toml`.

```sh
git clone https://github.com/harvard-edge/cs249r_book lib/cs249r_book
uv sync --extra dev
uv run pytest tests/01_tensor/
```

`uv sync --extra dev` creates `.venv/`, installs the runtime and dev
dependencies from `pyproject.toml`, and uses maturin to compile the Rust
crate and install `tinytorch` as an editable package in one step.

## Workflow

Each module follows the same two-step loop: refresh the upstream test suite,
then implement the Rust code that turns those tests green.

### Sync upstream tests

```sh
bin/update-upstream.sh             # mirror every numbered module
bin/update-upstream.sh 02_activations   # mirror a single module
```

The script fast-forwards the clone at `lib/cs249r_book/` and rsyncs the
selected module test directory into `tests/NN_module/`. There is no SHA
pinning; each run picks up whatever upstream looks like at that moment.
New test files added upstream appear on the next sync automatically;
upstream's `conftest.py` and `test_utils.py` at the `tests/` root are
deliberately not mirrored because they encode assumptions about upstream's
`tito`-based layout that this port does not share.

### Run the tests

```sh
uv run pytest tests/NN_module/ -v
```

Failures describe behaviour the Rust side does not yet satisfy; upstream
writes test docstrings in a consistent `WHAT:` / `WHY:` format that
documents what each test exercises and why the concept matters.

### Rebuild after Rust changes

```sh
uv run maturin develop
```

`maturin develop` performs an editable install, so Python-side changes do
not require a rebuild; only Rust-side changes do. `uv run` ensures the
command executes inside the project virtualenv, which maturin then uses
as its target interpreter.

## Repository layout

```
tiny-torch/
├── Cargo.toml                Rust crate: cdylib, pyo3 0.22 abi3-py310, edition 2024
├── pyproject.toml            maturin mixed-layout build, pytest config
├── src/
│   ├── lib.rs                #[pymodule] tinytorch._rust entry point
│   └── tensor.rs             Module 01: Tensor
├── python/tinytorch/
│   ├── __init__.py
│   └── core/
│       ├── __init__.py
│       └── tensor.py         re-exports Tensor from tinytorch._rust
├── bin/
│   └── update-upstream.sh    sync upstream clone and rsync per-module tests
├── tests/
│   ├── conftest.py           repo-level pytest configuration and layout-only skips
│   ├── 01_tensor/            mirrored from upstream; do not hand-edit
│   ├── 02_activations/
│   ├── ...
│   └── 20_capstone/
└── lib/
    └── cs249r_book/          upstream plain clone (gitignored, not tracked)
```

`lib/cs249r_book/` is a plain clone rather than a submodule: upstream's SHA
is not tracked here, and the update script pulls fast-forward only so any
divergence surfaces as an error rather than a silent merge.

Two upstream tests assert the student-project layout
(`src/NN_module/NN_module.py`, `tito` CLI) rather than any `Tensor`
behaviour. They are skipped by `tests/conftest.py` with a reason string so
they remain visible in pytest output without blocking progress.

## Module status

| #  | Module        | Status                                       |
|----|---------------|----------------------------------------------|
| 01 | tensor        | 33 / 33 behavioural passing (2 layout skips) |
| 02 | activations   | not started                                  |
| 03 | layers        | not started                                  |
| 04 | losses        | not started                                  |
| 05 | dataloader    | not started                                  |
| 06 | autograd      | not started                                  |
| 07 | optimizers    | not started                                  |
| 08 | training      | not started                                  |
| 09 | convolutions  | not started                                  |
| 10 | tokenization  | not started                                  |
| 11 | embeddings    | not started                                  |
| 12 | attention     | not started                                  |
| 13 | transformers  | not started                                  |
| 14 | profiling     | not started                                  |
| 15 | quantization  | not started                                  |
| 16 | compression   | not started                                  |
| 17 | acceleration  | not started                                  |
| 18 | memoization   | not started                                  |
| 19 | benchmarking  | not started                                  |
| 20 | capstone      | not started                                  |

## References

- Machine Learning Systems textbook: <https://mlsysbook.ai>
- TinyTorch module index: <https://mlsysbook.ai/tinytorch>
- Upstream source repository: <https://github.com/harvard-edge/cs249r_book>
- PyO3 user guide: <https://pyo3.rs>
- maturin user guide: <https://www.maturin.rs>
- `uv` documentation: <https://docs.astral.sh/uv/>
- `ndarray` crate: <https://docs.rs/ndarray>

## Licence

MIT, matching upstream's `tinytorch/` subdirectory. The copyright notice in
the upstream `LICENSE.md` applies to mirrored test files under
`tests/NN_module/`.
