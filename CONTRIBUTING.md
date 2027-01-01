# Contributing to ANTIBIOTIC

Thanks for your interest in improving this project! ANTIBIOTIC packages two
ready-to-run Basalt builds (RTX 40-Series and general Ada Lovelace) plus
launcher scripts for the Qwen4-35B-A3B pack. Contributions of all kinds are
welcome: kernels and serving fixes, documentation, benchmarks, and model-pack
support.

## Ground rules

- Search existing issues and pull requests before opening a new one.
- Keep changes focused: one bug fix or one feature per pull request.
- Match the style of the surrounding code (see `serve/` for the Python
  serving stack and `tools/` for converters).
- All changes are licensed under the [MIT License](LICENSE) that ships with
  this repository.

## Development setup

1. Clone the repository and fetch the LFS binaries:

   ```sh
   git clone https://github.com/tkazantipov05/ANTIBIOTIC.git
   cd ANTIBIOTIC
   git lfs pull        # only needed if you want the prebuilt binaries
   ```

2. Set up the Python environment of the build you work on (Python 3.12–3.14,
   [uv](https://github.com/astral-sh/uv)):

   ```sh
   cd basalt-rtx40/basalt-rtx40-v0.3.20-windows-x64
   uv sync
   ```

3. Run the server locally:

   ```sh
   .\bin\basalt.exe serve <path-to-model>.basalt --python .venv\Scripts\python.exe
   ```

## Running the tests

```sh
uv sync --group test
uv run pytest                      # full suite
uv run pytest tools/quality_suite  # quality-suite only
```

## Benchmarks

If your change affects performance, please attach results from
`Basalt-RTX40-offline-bench-v1.ps1` (or `Run-Basalt-RTX40-Bench.bat`) with the
GPU model, driver version, KV format and context length. Reference numbers on
an RTX 4080 16 GB are in the build README.

## Reporting bugs

Use the bug report template and include:

- GPU model and driver version
- Build used (`basalt-rtx40` or `basalt-ada`) and its version
- Model pack and quantization
- Server flags and the exact error output

## Pull request checklist

- [ ] The change builds and the test suite passes
- [ ] Documentation updated where behaviour changed
- [ ] No secrets, tokens or machine-specific paths committed
- [ ] Large binaries (>100 MB) go through Git LFS (see `.gitattributes`)