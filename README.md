# ANTIBIOTIC — Local LLM Inference Stack for NVIDIA Ada Lovelace (RTX 40-Series)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python: 3.12–3.14](https://img.shields.io/badge/python-3.12%E2%80%933.14-blue.svg)](https://www.python.org/downloads/)
[![CUDA 13](https://img.shields.io/badge/CUDA-13-76B900.svg)](https://developer.nvidia.com/cuda-zone)
[![Platform: Windows x64](https://img.shields.io/badge/platform-Windows%20x64-0078D6.svg)](https://github.com/tkazantipov05/ANTIBIOTIC)
[![API: OpenAI & Anthropic compatible](https://img.shields.io/badge/API-OpenAI%20%2B%20Anthropic%20compatible-8A2BE2.svg)](#quick-start-qwen4-35b-a3b)

Production-ready, self-contained inference servers for NVIDIA **Ada Lovelace (`sm_89`)** GPUs,
packaged as two ready-to-run Windows x64 builds with a tuned **Qwen4-35B-A3B** model pack and
one-command launchers. The servers speak **OpenAI-compatible** and **Anthropic-compatible** APIs,
so any standard client (OpenAI SDK, Anthropic SDK, Continue, Cline, …) works out of the box.

![Basalt web console — live decode/prefill throughput, expert heatmap and request log](docs/screenshots/web-console-en.png)

*Built-in web console: live decode/prefill throughput, per-request expert-usage heatmap,
request log, slots and hardware views. More UI languages (Arabic RTL, …) in the server menu.*

| Build | Version | Path | Focus |
|---|---|---|---|
| **Basalt-RTX40** | v0.3.20 | `basalt-rtx40/basalt-rtx40-v0.3.20-windows-x64/` | RTX 40-Series tuned build, bundled offline benchmark runner |
| **Basalt-Ada** | v0.12.0-ada.2 | `basalt-ada/basalt-v0.12.0-ada.2-windows-x64/` | General Ada Lovelace fork of Basalt v0.10.0 |

Both builds are independent Ada Lovelace adaptations of
[Basalt](https://github.com/jesdga95/basalt) and share the same serving stack:

- **Model families**: Qwen4 / Qwen3.x, DeepSeek 4.1, Gemma 4, Mistral 5, Inkling 2, GLM-5.x,
  ERNIE 5.5, Hy4-Flash, Muse Glimmer (see `serve/models/` and `docs/models/`).
- **Speculative decoding**: MTP / DFlash 2 drafting paths with RAM-backed expert LRU cache.
- **Flexible KV cache**: 6 cache formats (`int8`, `fp8`, `k8v4`, …) to fit long context on 8–16 GB cards.
- **Vision & video input** on supported packs, tool calling, thinking controls.
- **Web console** (English + Arabic RTL) served by the same process.
- **Local-only telemetry**: hardware sampling via NVML/psutil — no external endpoints.

## Repository layout

```
ANTIBIOTIC/
├── ensure-qwen4.ps1                  # launcher: probes :8080, then serves Qwen4 pack
├── start-qwen4.cmd                   # launcher: same flags, console window
├── Qwen4-35B-A3B-Uncensored-STQ-2.750bpw-12GB.basalt   # model pack (27.5 GB, see below)
├── basalt-rtx40/…-v0.3.20-windows-x64/
│   ├── bin/                          # basalt.exe + CUDA 13 runtime (cublasLt64_13.dll)
│   ├── serve/                        # Python serving stack (api, engine, models, util, web)
│   ├── tools/                        # converters, quality suite, MTP fetch
│   ├── data/                         # flags.toml (portable defaults), profiles/, …
│   ├── docs/                         # running, configuration, models, building, benchmark
│   └── Basalt-RTX40-offline-bench-v1.ps1 + Run-Basalt-RTX40-Bench.bat
└── basalt-ada/…-v0.12.0-ada.2-windows-x64/
    ├── bin/ · serve/ · tools/ · data/ · docs/ · uv/
    └── …
```

## Requirements

- Windows 10 1903+ x64 (Linux builds available from the upstream forks), NVIDIA driver **R580+**,
  CUDA 13 runtime (bundled in `bin/`), an Ada Lovelace GPU (`sm_89`).
- Python **3.12–3.14** managed by [uv](https://github.com/astral-sh/uv); the RTX 40 build ships a
  ready `.venv/` — for a clean checkout run `uv sync` inside the build directory.
- System RAM for MoE experts that do not fit in VRAM.

## Quick start (Qwen4-35B-A3B)

1. Place the model pack at the repository root:
   `Qwen4-35B-A3B-Uncensored-STQ-2.750bpw-12GB.basalt` (27.5 GB, STQ 2.75 bpw, 12 GB VRAM class).
   Download it from the public Uncensored STQ lineup on Hugging Face (ships with `SHA256SUMS`):

   ```bash
   hf download svpak/Qwen4-35B-A3B-Uncensored-STQ-12GB-16GB-Basalt Qwen4-35B-A3B-Uncensored-STQ-2.750bpw-12GB.basalt --local-dir .
   ```
2. Run one of the launchers (they probe port 8080 first and only start if it is free):

   ```powershell
   .\ensure-qwen4.ps1        # or double-click start-qwen4.cmd
   ```

   Equivalent manual command (RTX 40 build):

   ```powershell
   cd basalt-rtx40\basalt-rtx40-v0.3.20-windows-x64
   .\bin\basalt.exe serve ..\..\Qwen4-35B-A3B-Uncensored-STQ-2.750bpw-12GB.basalt `
     --python .venv\Scripts\python.exe `
     --max-context 65536 --kv int8 --ple-io direct --vision dynamic `
     --max-running 1 --idle-unload 180 --fit-max-tokens --lazy
   ```

3. Open the web console at **http://127.0.0.1:8080**, or call the API:

   ```bash
   curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\": \"qwen4\", \"messages\": [{\"role\": \"user\", \"content\": \"Hello!\"}]}"
   ```

   By default the server binds to `127.0.0.1` only; pass `--host 0.0.0.0 --api-key <key>` to
   expose it on the network (see `data/flags.toml` for every flag).

## Benchmarking

`Basalt-RTX40-offline-bench-v1.ps1` (wrapper: `Run-Basalt-RTX40-Bench.bat`) runs an offline
prefill/decode benchmark across conversation / prose / structured / code prompts and writes
markdown reports under `data/bench/`. Reference numbers on an RTX 4080 16 GB are in the
[RTX 40 README](basalt-rtx40/basalt-rtx40-v0.3.20-windows-x64/README.md).

## Model files & Git LFS

- The 27.5 GB `*.basalt` model pack is **not** committed (`.gitignore`); download it from
  [svpak/Qwen4-35B-A3B-Uncensored-STQ-12GB-16GB-Basalt](https://huggingface.co/svpak/Qwen4-35B-A3B-Uncensored-STQ-12GB-16GB-Basalt)
  (public Uncensored STQ lineup, 2.0–4.0 bpw tiers, with `SHA256SUMS`) and place it at the
  repository root.
- Prebuilt binaries above GitHub's 100 MB limit (`bin/basalt.exe`, `bin/cublasLt64_13.dll`) are
  tracked with **Git LFS** (`.gitattributes`) — clone with `git lfs install` / `git clone` normally.
- Building from source instead of using the prebuilt binaries: see
  [docs/building.md](basalt-rtx40/basalt-rtx40-v0.3.20-windows-x64/docs/building.md).

## Documentation

| Doc | Contents |
|---|---|
| [RTX 40 README](basalt-rtx40/basalt-rtx40-v0.3.20-windows-x64/README.md) | Features, benchmarks, full flag reference |
| [Ada README](basalt-ada/basalt-v0.12.0-ada.2-windows-x64/README.md) | Ada fork specifics, requirements, release notes |
| [Configuration](basalt-rtx40/basalt-rtx40-v0.3.20-windows-x64/docs/configuration/index.md) | All flags, config files, examples |
| [Models](basalt-rtx40/basalt-rtx40-v0.3.20-windows-x64/docs/models/index.md) | Model packs, capabilities, compatibility |
| [Offline benchmark](basalt-rtx40/basalt-rtx40-v0.3.20-windows-x64/docs/offline-benchmark.md) | Benchmark runner and outputs |

## Credits & license

MIT License — see [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES](basalt-rtx40/basalt-rtx40-v0.3.20-windows-x64/THIRD_PARTY_LICENSES).

Built on the work of the upstream projects:

- [Basalt](https://github.com/jesdga95/basalt) — the original inference engine
- [Basalt-Ada (KurrynDev13)](https://github.com/KurrynDev13/Basalt-Ada) — Ada Lovelace fork v0.10/v0.12
- [Basalt-RTX40 (FahadAlAlawi)](https://github.com/FahadAlAlawi/Basalt-RTX40) — RTX 40-Series adaptation
- [Strata](https://github.com/Niko1221/Strata), [Infernix](https://github.com/Infernix) and the projects listed in `THIRD_PARTY_LICENSES`