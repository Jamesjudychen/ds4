# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

DwarfStar 4 (`ds4`) is a **DeepSeek V4 Flash-specific** inference engine written in C. It is not a generic GGUF runner — it hard-codes the DeepSeek V4 Flash tensor layout, quantization formats, and chat template. The goal is a small, readable, high-performance codebase with Metal (macOS) and CUDA (Linux) GPU backends.

## Build Commands

```sh
make                  # macOS Metal (primary target)
make cuda-spark       # Linux CUDA, DGX Spark / GB10 (no explicit -arch)
make cuda-generic     # Linux CUDA, other GPUs (CUDA_ARCH=native)
make cuda CUDA_ARCH=sm_120  # explicit arch
make cpu              # CPU-only diagnostics build (no GPU)
make clean
```

The CPU path **must not be used for inference on macOS** — a kernel VM bug causes system crashes with large mappings. Use it only for portability build checks on Linux.

On Linux, `make` with no arguments prints help (no default target). On macOS, `make` builds the Metal binaries.

## Testing

```sh
make test                     # build ds4_test and run all tests (./ds4_test --all)
./ds4_test --server           # server, prompt rendering, tool-call parsing, KV cache bookkeeping
./ds4_test --logprob-vectors  # compare token bytes and logprobs against official vectors
./ds4_test --long-context     # long-context fact-recall regression
./ds4_test --tool-call-quality # DSML tool-call emission correctness
./ds4_test --metal-kernels    # isolated Metal kernel numeric checks
```

Override default paths with environment variables:

```sh
DS4_TEST_MODEL=/path/to/model.gguf ./ds4_test --logprob-vectors
DS4_TEST_VECTOR_FILE=/path/to/official.vec ./ds4_test --logprob-vectors
DS4_TEST_LONG_PROMPT=/path/to/prompt.txt ./ds4_test --long-context
```

`--server` is the best quick check for API and prompt-rendering changes since it does not require a model. `--logprob-vectors` catches tokenizer, template, attention, and logits regressions against official DeepSeek API outputs.

For CUDA changes: `make cuda-regression` on a CUDA machine.

## Key Source Files

| File | Responsibility |
|---|---|
| `ds4.c` | GGUF loading (mmap), tokenizer, CPU reference kernels, Metal graph scheduling, sessions, disk-cache payload serialization |
| `ds4.h` | Public engine API: `ds4_engine`, `ds4_session`, all extern declarations. Keep it narrow — CLI/server code must not depend on tensor internals |
| `ds4_gpu.h` | GPU tensor and command abstraction shared between Metal and CUDA backends |
| `ds4_cli.c` | CLI binary, linenoise REPL, interactive multi-turn transcript |
| `ds4_server.c` | HTTP server: OpenAI + Anthropic + Responses API endpoints, worker queue, SSE streaming, tool-call DSML↔JSON mapping, disk KV cache policy |
| `ds4_metal.m` | Objective-C Metal runtime and kernel wrappers (macOS only) |
| `ds4_cuda.cu` | CUDA backend kernels (Linux only) |
| `metal/*.metal` | GPU compute kernels (attention, MoE, norms, rope, etc.) |
| `rax.c / rax.h` | Radix tree (used by server for exact DSML tool-ID replay map) |
| `linenoise.c / linenoise.h` | Line-editing library for the CLI REPL |
| `tests/ds4_test.c` | All tests; includes `ds4_server.c` directly via `#define DS4_SERVER_TEST` |
| `gguf-tools/` | Offline GGUF generation and quantization (standalone, does not link ds4) |
| `dir-steering/` | Directional steering vector extraction and runtime use |
| `speed-bench/` | CSV benchmarks and SVG graph generation |

## Architecture: Engine and Session Model

The public boundary is `ds4_engine` (loaded model, read-only) and `ds4_session` (one mutable inference timeline with live KV cache and logits). Callers pass a full token prefix to `ds4_session_sync()`, which reuses, extends, or rebuilds GPU state. The CLI and server must not know tensor internals.

Loading is mmap-backed. The GGUF header and tensor directory are parsed; tensor data stays in the kernel page cache until inference or Metal wraps slices as no-copy MTLBuffers.

The model shape is **not configurable** — every validation step fails early if a GGUF does not match the single expected layout.

## Architecture: Server and KV Cache

The server (`ds4-server`) holds **one live in-memory KV checkpoint**. Requests are serialized through a single graph worker; concurrent requests queue. There is no batching of independent requests.

**Prefix reuse strategy**: stateless clients resend whole transcripts each turn. The server first tries an exact token-prefix match, then compares rendered prompt bytes with the decoded checkpoint bytes, then falls back to the disk KV cache (SHA1-keyed `.kv` files).

**Exact DSML tool replay**: tool calls are generated as DSML text. When a client sends JSON tool results back, the server looks up the original DSML bytes by an unguessable tool ID (stored in a radix-tree-backed in-memory map and optionally in `.kv` files). This ensures the KV checkpoint prefix stays valid across multi-turn agent sessions. Canonicalization from JSON to DSML is only the fallback path.

**Sampling during tool call generation**: DSML protocol structure (tags, delimiters, JSON punctuation) is forced to `temperature=0` (greedy). Argument payloads use the request's normal sampling settings — important to avoid repetition on long code or file content.

## Architecture: Supported API Endpoints

The server speaks three wire protocols simultaneously:

- `/v1/chat/completions` — OpenAI-style
- `/v1/responses` — OpenAI Responses API (preferred for Codex CLI)
- `/v1/messages` — Anthropic-compatible (used by Claude Code)
- `/v1/completions` and `/v1/models`

All three support SSE streaming. Thinking-mode reasoning is streamed in the native shape for each protocol.

## Code Conventions

- Pure C99 (`-std=c99`) throughout. **Do not introduce C++**.
- No GGML dependency — quantization formats and CPU kernels are self-contained.
- GPU backend is selected at compile time via `#ifdef`/`DS4_NO_GPU`. The CPU path is compiled from `ds4.c` with `-DDS4_NO_GPU`.
- Comment important inference code where model mechanics, cache lifetime, memory policy, or API orchestration are not obvious locally. Explain *why* shapes, orderings, and boundaries exist, not *what* the code does.
- Keep public APIs narrow. Add diagnostic flags only; do not add permanent semantic variants behind flags.
- The instance lock is intentional — do not run multiple huge model processes concurrently.

## Debugging

```sh
./ds4 --dump-tokens -p "..."             # tokenize only, inspect token boundaries
./ds4 --dump-logprobs /tmp/out.json \
      --logprobs-top-k 20 --temp 0 -p "..."  # greedy run + top-k logprob dump
./ds4-server --trace /tmp/ds4-trace.txt ...  # full server session trace
```

For correctness issues, `--dump-logprobs` separates sampling choices from logit/model issues. `--trace` logs rendered prompts, cache decisions, generated text, and tool-parser events.

## Quantization Tooling (`gguf-tools/`)

Offline only — does not link against `ds4.c`. Build the quantizer:

```sh
make -C gguf-tools
```

Build the quality scorer (requires a compiled ds4 backend):

```sh
make -C gguf-tools quality-score
```

Score a GGUF against official continuations:

```sh
gguf-tools/quality-testing/score_official OLD.gguf \
  gguf-tools/quality-testing/data/manifest.tsv /tmp/old.tsv 4096
python3 gguf-tools/quality-testing/compare_scores.py /tmp/old.tsv /tmp/new.tsv
```

Lower `avg_nll` is better.

## Directional Steering

Runtime activation edit: subtracts a scaled direction from attention or FFN outputs per layer. The direction file is a `43 × 4096` `f32` matrix (one normalized vector per layer). Positive scale removes the direction; negative scale amplifies it.

```sh
--dir-steering-file FILE --dir-steering-ffn F --dir-steering-attn F
```

Build a direction from paired prompt sets with `python3 dir-steering/tools/build_direction.py`.

## Speed Benchmarking

`ds4-bench` reports instantaneous prefill and generation throughput at context frontiers, not a single whole-run average:

```sh
./ds4-bench -m ds4flash.gguf \
  --prompt-file speed-bench/promessi_sposi.txt \
  --ctx-start 2048 --ctx-max 65536 --step-incr 2048 \
  --gen-tokens 128 --csv /tmp/ds4-speed.csv
python3 speed-bench/plot_speed.py /tmp/ds4-speed.csv --title "Machine t/s"
```

Use identical machine, backend, model, context sweep, and thermal state for before/after comparisons.

## PR Requirements

Per `CONTRIBUTING.md`: **do not send PRs affecting an inference backend without verifying correctness and speed**. Include the test commands run, machine/backend, model quant, and any failures in the PR notes. The only acceptable speed regression is when fixing a correctness bug that requires a speed penalty.
