# IXTLAN

**Qwen4-35B-A3B NVFP4 on the RTX 5060 Ti 16 GB**

![Version](https://img.shields.io/badge/1.3-release_candidate-8754ba) ![Target](https://img.shields.io/badge/CUDA-sm__120-527c16) ![Context](https://img.shields.io/badge/context-128K-126582)

IXTLAN combines a patched Basalt inference engine with Buckwell Full8 routing and a single-user runtime profile. It targets long conversations, image inputs and structured generation on a GPU with 16 GB of VRAM. The model uses both system memory and GPU memory; the entire pack does **not** fit in VRAM.

[Quick start](#quick-start) · [Performance](#reference-performance) · [Architecture](#architecture) · [Compression offloading](#context-and-compression-offloading) · [Troubleshooting](#troubleshooting)

> **Release status:** The bundled source matches the development engine tree. The reference system ran this profile, but a clean CUDA build and GPU validation of the packaged release are still pending. This is source code, not a prebuilt application. Weights are separate.

## Reference performance

Historical development results on a 16 GB RTX 5060 Ti with a Thunderbolt 4 eGPU and 32 GB LPDDR5X-8533 system memory. These are matched median decode rates in tokens per second, not guaranteed end-to-end speeds.

| Workload | Partition 12 | IXTLAN 1.3 · partition 16 |
|---|---:|---:|
| Creative writing | 149.2 | 151.6 |
| Structured JSON | 420.8 | 441.2 |
| Long context (~115K) | 143.35 | 144.25 |
| Creative, reverse order | 149.4 | 148.5 |
| JSON, reverse order | 396.9 | 422.7 |
| Long context, reverse order | 143.55 | 144.4 |

The comparison changed CPU partitioning from 12 to 16 with four workers, then reversed the run order. Matched workloads included three creative prompts, five structured prompts and four long-context prompts per run. The structured tasks produced predictable tokens that are easier to draft and verify; **do not use the JSON rate to forecast chat speed**.

The clearest improvement was in predictable structured output, not everyday conversation. These historical development runs used different workloads from the bundled smoke benchmark. Memory bandwidth, link speed and prompt reuse affect results.

## Quick start

Run commands from the extracted repository root. On Windows, use a Linux shell inside WSL2 and keep the project and model on its Linux filesystem.

| Component | Reference target or prerequisite |
|---|---|
| GPU | RTX 5060 Ti 16 GB, Blackwell `sm_120` |
| CPU | x86-64 with AVX2 |
| Host memory | 32 GB recommended starting point; no lower minimum validated |
| Storage | Local SSD with room for a 34.4 GB model, build files and caches |
| Toolchain | CUDA 13.x with `nvcc`, compatible driver and C++ compiler, CMake 3.24+, Ninja, Git, Python 3.12 with `venv` |

The reference system used Thunderbolt **4**, not Thunderbolt 5. Its LPDDR5X-8533 memory offered about 136.5 GB/s theoretical bandwidth. A desktop can have a faster GPU link but different host memory throughput. Measure both before comparing results.

### 1. Verify and build

```bash
sudo apt install build-essential git cmake ninja-build python3-venv
nvidia-smi && nvcc --version
python3 ixtlan.py doctor
bash build.sh --source-only
bash build.sh
```

The package command assumes an Ubuntu environment with Python 3.12; install CUDA separately. Source-only checks the bundled patched engine against SOURCE.sha256 and stages it in `.work/basalt` without downloading engine code. Do not apply ixtlan.patch again. Full build creates a private venv, compiles the engine, vision sidecar and reader test, then runs the GPU reader self-test. Re-run for incremental builds. Set `JOBS=1` to limit compilation parallelism. If a pin fails, stop rather than substituting the newest upstream.

### 2. Obtain the model and start the server

Review the [model card and access terms](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/fde27ca96fb02865c677d689a453ae23e826ddfb) first. If authorized, download the indicated file in a browser or with the separately installed Hugging Face CLI. Keep it outside the repository.

```bash
hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --revision fde27ca96fb02865c677d689a453ae23e826ddfb --local-dir "$HOME/models"
PACK="$HOME/models/Qwen4-35B-A3B-NVFP4.basalt"
python3 ixtlan.py plan --model "$PACK"
python3 ixtlan.py serve --model "$PACK"
```

`plan` prints local paths; redact before sharing. The foreground service binds to loopback only, with no authentication. Do not expose it through a public proxy. Use a trusted single-user host.

### 3. Check the server

In a second terminal, from the same directory:

```bash
curl -fsS http://127.0.0.1:8080/health
python3 ixtlan.py bench
```

Set your client’s base URL to `http://127.0.0.1:8080/v1` and model name to `ixtlan`. Stop the server with **Ctrl-C**.

## Architecture

```mermaid
flowchart TD
    A[Local chat client or agent] --> B[Loopback API]
    B --> C[Basalt + Buckwell Full8]
    C --> D[CPU workers and system RAM]
    C --> E[Blackwell GPU and INT8 KV cache]
    C --> F[DFlash2 draft and verification]
    B --> G[Vision sidecar for image inputs]
```

| Setting | Default | Purpose |
|---|---|---|
| Expert routing | Full8 | Keep all eight selected expert routes rather than pruning them for speed. |
| Context | 131,072 tokens | Shared budget for input, history, tool results and generated output. |
| KV cache | INT8 | Reduce memory used by cached attention state. |
| Running slots | 2 | Favor prefix reuse for a single interactive user. |
| Resident budget | 10 GiB | Budget for resident engine data, not a cap on all GPU allocations. |
| DFlash2 | Depth 8, NVFP4 mode 1, overlap 2 | Draft candidate tokens for verification. Gains depend on acceptance. |
| CPU scheduling | 4 workers, partition 16 | Tune task subdivision separately from thread count. |
| Vision and grammar | Dynamic vision, grammar enabled | Support image inputs and constrained output. |

## Context and compression offloading

**IXTLAN does not automatically summarize or forward conversations.** The KV cache speeds up reuse of prior computation. It does not shorten the transcript or extend the 128K limit. Compression here means replacing older turns with a shorter summary, not changing weight precision.

If your client supports summarization, choose where it runs:

| Strategy | Where the summary runs | Trade-off |
|---|---|---|
| Same local model | The existing IXTLAN endpoint | No second model required; summarization competes with generation. |
| Secondary local model | A separate trusted endpoint | Can free the primary engine if the helper runs on separate hardware. |
| External model | A provider explicitly selected in the client | Sends selected conversation content outside the local environment. Review privacy terms first. |

**Recommended client policy, not a bundled feature:** reserve room for the next reply and tool results before the window fills. Keep recent turns, active constraints and exact identifiers intact. Summarize older material, then verify the summary before dropping anything. If a helper fails, retain the original history and retry locally or ask the user. Never silently switch to a cloud provider.

## Tune for your machine

Start with four CPU workers, partition 16, a 10 GiB resident budget (not total VRAM), INT8 KV, two slots and eight speculative tokens. `full8.json` holds the experimental switches. The source delta disables CPU activation reuse and prefetches the known anchor before speculative verification; it includes reader parity coverage. See [Basalt #2655](https://github.com/jesdga95/basalt/pull/2655) for the prefetch idea.

Stop with Ctrl-C before changing settings. Compare `--workers 2`, `4`, `6` one at a time, then compare `--partition 12` against `16`. Repeat in reverse order. Start with fewer workers on a small CPU. CPU bandwidth and PCIe link width matter; an external enclosure may differ from a desktop. The benchmark excludes one warmup and reports wall-clock completion throughput, **not** engine decode speed. Check responses for quality. Compare a long conversation, an image prompt and a tool call separately before adopting a profile. Short synthetic prompts alone cannot qualify 128K behavior.

To revert the partition change, restart with `--partition 12`. For a clean rebuild stop the server and move `.work` aside. No startup service, driver update or global configuration is installed by IXTLAN.

## Troubleshooting

| Symptom | First check |
|---|---|
| GPU visible but `nvcc` missing | The driver alone is not the compiler. Check the CUDA toolkit and shell `PATH`. |
| Source checksum mismatch | Extract a clean copy. The patches are already applied; do not apply them twice. |
| Compiler runs out of host memory | Retry with `JOBS=1 bash build.sh`. This changes build parallelism, not inference. |
| Server fails to start | Check the model path, available GPU memory and whether another service owns port 8080. |
| Long follow-ups are slow | Check that the client preserves the prompt prefix. Compare warm and cold requests separately. |

## Roadmap

- Qualify a clean GPU build, including vision, tool calls and long-context reuse.
- Automate worker and partition calibration across different memory and PCIe configurations.
- Publish an optional client integration for local summarization and explicitly selected helpers.

## Contributing

Run `python3 -m unittest -v` and `bash build.sh --source-only` from a clean checkout. For speed changes, report the baseline, GPU, CPU, memory configuration, prompt length, output length and cache state. Include unsuccessful runs and distinguish decode throughput from end-to-end latency. Share synthetic examples, not private conversations or unredacted logs.

## Repository map

- `engine/` — full patched Basalt source, CUDA kernels, server, vision and tests
- `build.sh` and `SOURCE.sha256` — verify, stage and compile the bundled source
- `ixtlan.py` and `full8.json` — local launcher, hardware diagnostics and tuning
- `ixtlan.patch` and `PROVENANCE.md` — source changes and upstream pins
- `test_profile.py` — offline checks for the launch profile and rollback

## Provenance and checks

[Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo and [Buckwell](https://github.com/fawnster/buckwell-v1) by fawnster are included under `engine/` with patches already applied. See `PROVENANCE.md` for immutable pins and `THIRD_PARTY` for MIT notices. Preserve upstream third-party notices if redistributing a build. Upstream licenses do not grant rights to the model. No separate licensing grant is made here for original project files.

Run `python3 -m unittest -v` without a GPU. Do not commit `.work`, private logs, credentials or model files.
