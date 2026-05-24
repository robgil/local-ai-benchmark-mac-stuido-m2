# Ollama Performance Tuning for Mac Studio M2 Max (64 GB)

This guide provides instructions for optimizing Ollama on Mac Studio M2 Max with 64GB RAM for coding tasks, focusing on performance improvements and model selection. The setup allows running multiple models simultaneously while maintaining optimal memory usage.

## Repository layout

```
ollama-bench/
├── README.md                    # this file
├── CLAUDE.md                    # AI tooling instructions
├── bench/                       # benchmark scripts
│   ├── bench.sh                 # short/long single-shot throughput per model
│   ├── swap_bench.sh            # cold-start latency when swapping models
│   ├── compare.sh               # diff two benchmark CSVs
│   └── coding_bench.py          # full coding speed benchmark (3 modes)
├── docs/
│   └── ENVIRONMENT_VARIABLES_AND_PARAMETERS.md   # parameter reference
├── fixtures/                    # benchmark prompt fixtures (gitignored)
└── results/                     # benchmark output CSVs (gitignored)
```

Modelfiles for the tuned `my-*` models live outside this repo at
`~/ollama-modelfiles/` — see [Build All Models](#build-all-models) below.

## Setup

This is a one-time setup on a fresh Mac Studio. Skip any step you've already done.

### 1. Install prerequisites

```bash
# Ollama
brew install --cask ollama
open -a Ollama   # launches the daemon and seeds launchctl env

# OrbStack (only needed if you plan to run agent harnesses that require Docker)
brew install --cask orbstack

# pyenv + Python 3.12 for the Python benchmark
brew install pyenv
pyenv install 3.12.13

# CLI helpers
brew install jq
```

### 2. Apply the Ollama server config

See the [Performance Configuration](#performance-configuration) section for
the `launchctl setenv` commands and a restart. These must be set before
any benchmark runs to ensure consistent results.

### 3. Pull and build the tuned models

```bash
# Pull base tags (about 80 GB combined for the full lineup; +40 GB for MLX)
ollama pull qwen3:8b
ollama pull qwen3-coder:30b
ollama pull qwen2.5-coder:32b
ollama pull devstral:24b
ollama pull glm-4.7-flash:latest
ollama pull qwen3.6:27b
ollama pull deepseek-r1:32b

# MLX variants — Apple Silicon native, ≥32 GB unified memory required.
# Recommended default lineup as of 2026-05-24.
ollama pull qwen3.6:27b-mlx
ollama pull qwen3.6:35b-mlx

# Build the my-* derivatives with our Modelfile parameter tuning
cd ~/ollama-modelfiles && make
ollama list | grep '^my-'
```

### 4. Set up the Python environment for `coding_bench.py`

```bash
cd /path/to/ollama-bench
pyenv local 3.12.13         # writes .python-version
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
# coding_bench.py uses only the standard library, no extra deps required
```

### 5. Verify

```bash
# Confirm server config took effect
launchctl getenv OLLAMA_FLASH_ATTENTION   # should print 1
ollama ps                                 # should be empty if nothing is loaded

# Smoke test the benchmark
source .venv/bin/activate
python bench/coding_bench.py --mode coldstart --models my-qwen3:8b --iters 1
```

A coldstart number near 2–3 s for `my-qwen3:8b` confirms the setup is working.

## Performance Configuration

### Server-side Environment Variables

Apply these environment variables once on your machine; they affect every model:

```bash
launchctl setenv OLLAMA_FLASH_ATTENTION 1
launchctl setenv OLLAMA_KV_CACHE_TYPE q8_0
launchctl setenv OLLAMA_KEEP_ALIVE -1
launchctl setenv OLLAMA_MAX_LOADED_MODELS 2
launchctl setenv OLLAMA_NUM_PARALLEL 1
```

Each environment variable serves a specific purpose:

- **OLLAMA_FLASH_ATTENTION=1**: Enables experimental flash attention for performance improvements, which can significantly boost generation speed on compatible hardware. Flash attention is an optimization technique for transformer attention mechanisms that reduces memory usage and increases computational efficiency, particularly for models with large context windows.
- **OLLAMA_KV_CACHE_TYPE=q8_0**: Sets the quantization type for Key/Value cache to 8-bit quantization (q8_0), which reduces memory usage while maintaining good performance
- **OLLAMA_KEEP_ALIVE=-1**: Keeps models loaded indefinitely until manually unloaded, preventing the need to reload models between requests and maintaining faster response times
- **OLLAMA_MAX_LOADED_MODELS=2**: Limits the number of simultaneously loaded models to 2 for memory management, preventing the system from running out of memory when running multiple models
- **OLLAMA_NUM_PARALLEL=1**: Processes only 1 parallel request at a time to avoid resource contention and prevent performance degradation due to excessive parallelism

Restart Ollama for the changes to take effect:
```bash
osascript -e 'quit app "Ollama"' && sleep 2 && open -a Ollama
```

Verify the settings:
```bash
ollama ps
log show --predicate 'process == "ollama"' --last 5m | grep -iE 'flash|kv|cache'
```

You should see flash-attention referenced in the load log. If absent, check with:
```bash
launchctl getenv OLLAMA_FLASH_ATTENTION
```

## Model Configuration with Modelfiles

Create a directory for modelfiles:
```bash
mkdir -p ~/ollama-modelfiles/
```

### Individual Modelfiles

Each model needs a specific modelfile with optimized parameters. These configurations are based on M2 Max's 12-core CPU (8P + 4E) and 64GB unified memory.

The modelfile parameters have specific purposes for optimizing performance:

#### `Modelfile.qwen3-4b`

```
FROM qwen3:4b
PARAMETER num_ctx 16384
PARAMETER num_batch 2048
PARAMETER num_thread 8
PARAMETER num_predict 2048
PARAMETER temperature 0.7
PARAMETER top_p 0.95
PARAMETER top_k 20
PARAMETER repeat_penalty 1.05
```

#### `Modelfile.qwen3-8b`

```
FROM qwen3:8b
PARAMETER num_ctx 32768
PARAMETER num_batch 2048
PARAMETER num_thread 8
PARAMETER num_predict 4096
PARAMETER temperature 0.7
PARAMETER top_p 0.95
PARAMETER top_k 20
PARAMETER repeat_penalty 1.05
```

#### `Modelfile.qwen3-coder-30b`

```
FROM qwen3-coder:30b
PARAMETER num_ctx 65536
PARAMETER num_batch 1024
PARAMETER num_thread 8
PARAMETER num_predict 8192
PARAMETER temperature 0.7
PARAMETER top_p 0.8
PARAMETER top_k 20
PARAMETER repeat_penalty 1.05
```

#### `Modelfile.qwen3.6-27b`

```
FROM qwen3.6:27b
PARAMETER num_ctx 32768
PARAMETER num_batch 1024
PARAMETER num_thread 8
PARAMETER num_predict 4096
PARAMETER temperature 1
PARAMETER top_p 0.95
PARAMETER top_k 20
PARAMETER min_p 0
PARAMETER presence_penalty 1.5
PARAMETER repeat_penalty 1
```

#### `Modelfile.qwen3.6-latest`

```
FROM qwen3.6:latest
PARAMETER num_ctx 32768
PARAMETER num_batch 1024
PARAMETER num_thread 8
PARAMETER num_predict 4096
PARAMETER temperature 1
PARAMETER top_p 0.95
PARAMETER top_k 20
PARAMETER min_p 0
PARAMETER presence_penalty 1.5
PARAMETER repeat_penalty 1
```

#### `Modelfile.qwen3.6-27b-mlx`

MLX-backend variant. Identical sampling/context params to
`Modelfile.qwen3.6-27b`; only `FROM` differs so the comparison is
apples-to-apples.

```
FROM qwen3.6:27b-mlx
PARAMETER num_ctx 32768
PARAMETER num_batch 1024
PARAMETER num_thread 8
PARAMETER num_predict 4096
PARAMETER temperature 1
PARAMETER top_p 0.95
PARAMETER top_k 20
PARAMETER min_p 0
PARAMETER presence_penalty 1.5
PARAMETER repeat_penalty 1
```

#### `Modelfile.qwen3.6-35b-mlx`

The new recommended default coding model. NVFP4-quantized 35B-A3B
mixture-of-experts running on the MLX backend. Same sampling/context
params as the 27B-mlx variant.

```
FROM qwen3.6:35b-mlx
PARAMETER num_ctx 32768
PARAMETER num_batch 1024
PARAMETER num_thread 8
PARAMETER num_predict 4096
PARAMETER temperature 1
PARAMETER top_p 0.95
PARAMETER top_k 20
PARAMETER min_p 0
PARAMETER presence_penalty 1.5
PARAMETER repeat_penalty 1
```

#### `Modelfile.deepseek-r1-32b`

```
FROM deepseek-r1:32b
PARAMETER num_ctx 32768
PARAMETER num_batch 1024
PARAMETER num_thread 8
PARAMETER num_predict 16384
PARAMETER temperature 0.6
PARAMETER top_p 0.95
PARAMETER repeat_penalty 1
```

#### Parameter Descriptions:

- **num_ctx**: Sets the context length (number of tokens considered in the prompt). Higher values allow more context but use more memory.
- **num_batch**: Sets the batch processing size for inference. Larger batches can improve throughput.
- **num_thread**: Specifies the number of CPU threads to use for processing. This is tuned for the M2 Max's 12-core CPU.
- **num_predict**: Sets the maximum number of tokens to generate in the response.
- **temperature**: Controls the randomness of the output. Lower values (0.0-1.0) make outputs more deterministic.
- **top_p**: Implements nucleus sampling - limits the tokens considered to those with cumulative probability greater than this value.
- **top_k**: Implements top-k sampling - only considers the top-k tokens at each step.
- **repeat_penalty**: Applies penalties to repeated tokens to reduce repetition in outputs.
- **min_p**: Sets a minimum probability threshold for tokens to be considered.
- **presence_penalty**: Adds penalties for tokens already present in the input prompt.

### Build All Models

Create a Makefile in `~/ollama-modelfiles/`:

```make
.PHONY: all mlx clean clean-mlx list
all: mlx
	ollama create my-qwen3:4b         -f Modelfile.qwen3-4b
	ollama create my-qwen3:8b         -f Modelfile.qwen3-8b
	ollama create my-qwen3-coder:30b  -f Modelfile.qwen3-coder-30b
	ollama create my-qwen3.6:27b      -f Modelfile.qwen3.6-27b
	ollama create my-qwen3.6:latest   -f Modelfile.qwen3.6-latest
	ollama create my-deepseek-r1:32b  -f Modelfile.deepseek-r1-32b

mlx:
	ollama create my-qwen3.6:27b-mlx  -f Modelfile.qwen3.6-27b-mlx
	ollama create my-qwen3.6:35b-mlx  -f Modelfile.qwen3.6-35b-mlx

list:
	@ollama list | grep '^my-' || echo "no my-* tags built yet"

clean:
	-ollama rm my-qwen3:4b my-qwen3:8b my-qwen3-coder:30b my-qwen3.6:27b my-qwen3.6:latest my-deepseek-r1:32b

clean-mlx:
	-ollama rm my-qwen3.6:27b-mlx my-qwen3.6:35b-mlx
```

Then build all models:
```bash
cd ~/ollama-modelfiles && make
```

## Model Selection for Coding Tasks

| Use case | Model | Why |
|---|---|---|
| Daily code generation, refactors, language Q&A | **`my-qwen3.6:35b-mlx`** | Fastest decode in the lineup (67.8–71.3 t/s across prompt sizes), near-flat with context length. MLX backend + 35B-A3B MoE — see [2026-05-24 re-bench](#coding-speed-benchmarks-2026-05-24--mlx-backend-re-bench). |
| Agentic coding (Aider, Cline, Continue.dev, tool use) | **`my-qwen3.6:35b-mlx`** | Same model. Tool-call capable per `ollama show` capabilities. Multiturn 5-turn total 23.7 s — effectively matches `my-qwen3:8b` despite 4× the parameters. |
| Hard algorithmic / math-heavy problems | **`my-deepseek-r1:32b`** | Long CoT often correct where coder confidently wrong. ~5–10× slower; use selectively. |
| Quick syntax / one-liners / fast iteration | **`my-qwen3:8b`** | Stays resident in Slot A. 50 t/s short decode, 23 s multiturn total with `think: false`. |
| Legacy GGUF coding fallback | `my-qwen3-coder:30b` | Previous default, still useful for cross-checking outputs against the MLX model. 41–68 t/s decode. |

**Default for coding on this machine (2026-05-24 onward):** bind your
IDE / hotkey to `my-qwen3.6:35b-mlx`, keep `my-qwen3:8b` permanently in
the other slot for quick questions. The previous default
`my-qwen3-coder:30b` is now demoted to fallback / cross-check duty.

## Benchmarking Setup

All benchmark scripts live in [bench/](bench/) and write CSVs to `results/`.

### [bench/bench.sh](bench/bench.sh) — single-shot throughput

Runs each model 3 times against a short prompt ("write a function") and a
long prompt (8K-token text fixture). Records `prompt_eval_rate` (prefill
tok/s), `eval_rate` (decode tok/s), `total_duration`, and resident memory.

```bash
./bench/bench.sh before                                    # default model list
./bench/bench.sh after my-qwen3-coder:30b my-qwen3:8b      # specific models
```

Output: `results/<label>.csv`.

### [bench/swap_bench.sh](bench/swap_bench.sh) — model-swap latency

Alternates between a small and a large model for 5 cycles, measuring
total round-trip time for a trivial "OK" prompt — exercises Ollama's
model-eviction and reload path.

```bash
./bench/swap_bench.sh before qwen3:8b qwen3.6:27b
./bench/swap_bench.sh after  my-qwen3:8b my-qwen3.6:27b
```

Output: `results/swap_<label>.csv` plus `results/swap_<label>_ps.txt`.

### [bench/compare.sh](bench/compare.sh) — diff two CSVs

Prints a side-by-side comparison of two CSVs produced by `bench.sh`,
useful for evaluating config changes:

```bash
./bench/compare.sh before after
```

### [bench/coding_bench.py](bench/coding_bench.py) — comprehensive coding benchmark

The main benchmark used for the rankings in [Coding Speed Benchmarks](#coding-speed-benchmarks-2026-05-15).
Three modes (`coldstart`, `single`, `multiturn`) and a `--think true/false`
flag for reasoning models. Output is a single CSV plus printed summary
tables ranked per mode.

```bash
source .venv/bin/activate
python bench/coding_bench.py \
  --mode all \
  --models my-qwen3:8b my-qwen3-coder:30b my-devstral:24b \
  --iters 3 --num-predict 256

# Re-bench reasoning models with thinking disabled
python bench/coding_bench.py \
  --mode all --think false \
  --models my-qwen3.6:27b my-deepseek-r1:32b
```

### Installation requirements

```bash
mkdir -p fixtures results
chmod +x bench/*.sh
# Place an 8K text fixture at fixtures/long_prompt_8k.txt (any prose works)
```

`coding_bench.py` uses only the Python standard library — `.venv` only
needs `pip install --upgrade pip` after `python -m venv .venv`.

## Memory Management and KV Quantization

### Memory Budget for Two Resident Models

| Pair | Resident total | Verdict |
|---|---|---|
| **8B + qwen3.6:35b-mlx (current default)** | **~26 GB** | ✅ comfortable, ~38 GB headroom for KV |
| 8B + qwen3.6:27b-mlx | ~24 GB | ✅ comfortable |
| 8B + qwen3.6:27b (GGUF) | ~27 GB | ✅ comfortable, ~13–21 GB headroom |
| 8B + qwen3-coder:30b | ~30 GB | ✅ comfortable, ~10–18 GB |
| 8B + qwen3.6:latest | ~33 GB | ✅ ok, ~7–15 GB |
| 8B + deepseek-r1:32b | ~29 GB | ✅ comfortable |
| coder:30b + qwen3.6:27b (no 8B) | ~43 GB | ⚠️ tight, close other GPU users |
| qwen3.6:35b-mlx + qwen3.6:27b-mlx | ~40 GB | ⚠️ tight, both MLX |
| three large models | — | ❌ don't try |

Default pattern: 8B permanent in one slot; rotate big models through the other.

### Window Context and KV Quantization Recommendations

| VRAM Size | Recommended Context | KV Quantization | Notes |
|---|---|---|---|
| 8GB | 4096-8192 | q4_0 | Minimal performance, suitable for basic tasks |
| 16GB | 8192-16384 | q4_0 | Good balance for most tasks |
| 32GB | 16384-32768 | q4_0 | Optimal for most coding tasks |
| 64GB | 32768-65536 | q8_0 | Full resolution for complex coding tasks |
| 128GB+ | 65536+ | q8_0 | Highest performance with maximum context |

## Coding Speed Benchmarks (2026-05-15)

This section documents a head-to-head speed comparison across the candidate
coding models on this machine. The goal was to pick the fastest model for
day-to-day coding work and to identify configuration knobs that matter.

### Models tested

Seven `my-*` Modelfile-tuned models, all running under Q4_K_M quantization
with the Ollama server config from the [Performance Configuration](#performance-configuration)
section (flash attention on, Q8 KV cache, single concurrent request,
`KEEP_ALIVE=-1`):

- `my-qwen3:8b`
- `my-devstral:24b`
- `my-qwen3-coder:30b`
- `my-qwen2.5-coder:32b`
- `my-qwen3.6:27b`
- `my-glm-4.7-flash:latest`
- `my-deepseek-r1:32b`

### Methodology

All measurements use the Ollama HTTP API directly (`/api/generate`,
`/api/chat`) — no agent framework, no Docker overhead, no SWE-bench harness.
The runner is [coding_bench.py](bench/coding_bench.py).

Three benchmark modes run sequentially against each model:

**Mode 1 — Cold-start latency (`coldstart`)**

For each model, repeat 3 times:
1. Send a `keep_alive: 0` request to force unload of the model.
2. Wait 2 seconds for the unload to settle.
3. Time a `/api/generate` request with prompt `"Reply: OK"` and `num_predict=4`.
4. Record the wallclock from request start to response.

This measures time-to-first-token after the model has been evicted — the
worst case for hot-swap workflows.

**Mode 2 — Single-shot throughput (`single`)**

For each model and each of three prompt sizes (short / medium / long), run 3
iterations with `num_predict=256`, `seed=42`, all other params from the
Modelfile. Prompts are coding-shaped:

- `short` (~50 tokens): "Write a Python function that reverses a linked list."
- `medium` (~2K tokens): paste a 150-line module, ask for a refactor.
- `long` (~4–6K tokens): paste a multi-file rate-limiter codebase, ask to
  find a concurrency bug.

Each response yields `prompt_eval_count`, `prompt_eval_duration`,
`eval_count`, `eval_duration`, and `total_duration` from Ollama. We compute:

- `prefill_tok_s = prompt_eval_count / prompt_eval_duration` — how fast the
  model ingests the user's prompt.
- `decode_tok_s = eval_count / eval_duration` — how fast the model emits
  output tokens.

Note: prefill rates above ~5000 t/s on iterations 2 and 3 indicate Ollama
served from its KV cache (identical prompts), so the iteration-1 prefill is
the only meaningful prefill measurement. Decode rate is consistent across
iterations.

**Mode 3 — Multi-turn latency (`multiturn`)**

A single 5-turn coding conversation per model, using `/api/chat` to preserve
context across turns. Each user turn adds a new requirement to the previous
function. We record per-turn wallclock and the cumulative 5-turn time.

This tests realistic agent / IDE workflows where context grows and KV cache
reuse matters.

### Testing criteria

A model wins on "speed" if it produces user-visible output the fastest.
Three rankings matter for different scenarios:

| Scenario | Metric |
|---|---|
| IDE auto-complete, quick one-shot | single-shot `short_decode` |
| Refactoring an open file | single-shot `medium_decode` |
| Reading a whole codebase | single-shot `long_prefill` + `long_decode` |
| Multi-turn agent / chat | `multiturn` 5-turn total |
| Hot-swap between models | `coldstart` median |

### Results

Raw CSV: `results/coding_bench_*.csv`.

**Cold-start (post-unload, median ms):**

| Rank | Model | ms |
|---:|---|---:|
| 1 | my-deepseek-r1:32b | 2397 |
| 2 | my-qwen2.5-coder:32b | 2491 |
| 3 | my-qwen3:8b | 2576 |
| 4 | my-glm-4.7-flash | 8377 |
| 5 | my-qwen3.6:27b | 8892 |
| 6 | my-devstral:24b | 9723 |
| 7 | my-qwen3-coder:30b | 10175 |

The 2.4–2.6 s tier benefits from OS filesystem cache after the prior
benchmark phase loaded each model. The 8–10 s tier represents genuine cold
load from disk.

**Single-shot decode (tokens/sec; bigger = faster):**

| Rank | Model | short | medium | long |
|---:|---|---:|---:|---:|
| 1 | **my-qwen3-coder:30b** | **67.9** | **50.3** | **41.0** |
| 2 | my-qwen3:8b | 50.0 | 42.1 | 36.2 |
| 3 | my-glm-4.7-flash | 33.6 | 13.8 | 10.0 |
| 4 | my-devstral:24b | 18.7 | 17.4 | 16.3 |
| 5 | my-deepseek-r1:32b | 14.1 | 12.7 | 11.6 |
| 6 | my-qwen2.5-coder:32b | 14.1 | 12.7 | 11.6 |
| 7 | my-qwen3.6:27b | 9.8 | 9.3 | 8.8 |

**Multi-turn 5-turn total (default config):**

| Rank | Model | total |
|---:|---|---:|
| 1 | my-qwen3:8b | 29.7 s |
| 2 | **my-qwen3-coder:30b** | **32.8 s** |
| 3 | my-glm-4.7-flash | 48.1 s |
| 4 | my-devstral:24b | 64.3 s |
| 5 | my-qwen2.5-coder:32b | 75.1 s |
| 6 | my-deepseek-r1:32b | 104.6 s |
| 7 | my-qwen3.6:27b | 145.8 s |

### Reasoning ("thinking") models

Four of the seven models have the `thinking` capability per `ollama show`:

| Model | Architecture | Thinking |
|---|---|---|
| my-qwen3:8b | qwen3 | yes |
| my-qwen3.6:27b | qwen35 | yes |
| my-glm-4.7-flash | glm4moelite | yes |
| my-deepseek-r1:32b | qwen2 (R1) | yes |

When thinking is enabled (the default), the model emits internal reasoning
tokens into a separate `thinking` field of the response before producing the
user-visible `response`. Under a `num_predict` cap, the model can consume
its entire token budget on thinking and return an empty response — exactly
what happened to `my-qwen3.6:27b` in our initial run (1999 chars in
`thinking`, 0 chars in `response`, `done_reason: length`).

**The `/no_think` prompt marker did not reliably disable thinking on any of
the four models.** The correct mechanism is the request-level field
`"think": false` (not inside `options`). Confirmed working on all four
models, including DeepSeek-R1.

| Model | think=on | think=false | Speedup |
|---|---:|---:|---:|
| my-qwen3:8b | 5.2 s | 0.5 s | 10× |
| my-qwen3.6:27b | 60.6 s | 2.3 s | 26× |
| my-glm-4.7-flash | 17.3 s | 0.6 s | 29× |
| my-deepseek-r1:32b | 47.2 s | 1.4 s | 34× |

Speedups apply when the model would naturally stop early (short responses).
For maxed-out generation (hitting `num_predict`), `think: false` does not
change wallclock — it changes the *content* of the tokens (real answer
versus reasoning trace), not the *rate* of token emission. Decode tokens/sec
is identical with or without thinking.

### Surprises

- **`my-qwen3-coder:30b` beats `my-qwen2.5-coder:32b` by 3.6× on decode**
  despite the same size class. Newer architecture (qwen3moe vs. qwen2)
  matters more than parameter count on this hardware.
- **Devstral underperforms on M2 Max** at 18.7 tok/s decode despite being
  marketed as a top SWE-bench small model. The strong SWE-bench results
  reported by Mistral do not translate to fast local inference on Apple
  Silicon.
- **`my-qwen3.6:27b` is the slowest in the lineup** even in coldstart-adjusted
  ranking. The qwen35 architecture is unusually expensive at Q4_K_M.
- **GPU placement is not the issue** for the slow models. Every model in
  the test shows `100% GPU` in `ollama ps` with the full weights in unified
  memory. Slow decode is inherent to the architecture and quantization
  level, not a CPU-fallback artifact.

### Recommendations

| Role | Model | Thinking mode | Why |
|---|---|---|---|
| Default coding model (always resident) | **`my-qwen3-coder:30b`** | Non-thinking (no capability) | Fastest decode in every prompt size; code-trained; nothing to disable |
| Quick-response companion (Slot A) | **`my-qwen3:8b`** | Thinking-capable → **disable** | 50 t/s short-prompt decode; 20.6 s multi-turn total when thinking is off; small enough to coexist |
| Agentic / tool-use rotation | `my-glm-4.7-flash` | Thinking-capable → **disable** | Best non-coder model at the 19 GB tier; native tool support; 29× faster with thinking off |
| Avoid for raw speed work | `my-devstral:24b`, `my-qwen2.5-coder:32b`, `my-qwen3.6:27b`, `my-deepseek-r1:32b` | mixed | All slower than `my-qwen3:8b` despite being 3–4× larger; reasoning models in this group don't get fast even with thinking disabled |

### Reproducing these numbers

The benchmarks above were produced with a specific three-layer
configuration. Replicate all three to get equivalent decode/multiturn
results on M2 Max 64 GB.

**Layer 1 — Ollama server (set once, persists across reboots):**

```bash
launchctl setenv OLLAMA_FLASH_ATTENTION 1
launchctl setenv OLLAMA_KV_CACHE_TYPE q8_0
launchctl setenv OLLAMA_KEEP_ALIVE -1
launchctl setenv OLLAMA_MAX_LOADED_MODELS 2
launchctl setenv OLLAMA_NUM_PARALLEL 1
osascript -e 'quit app "Ollama"' && sleep 2 && open -a Ollama
```

Confirm with `launchctl getenv OLLAMA_FLASH_ATTENTION` (should print `1`).
Full reference in [docs/ENVIRONMENT_VARIABLES_AND_PARAMETERS.md](docs/ENVIRONMENT_VARIABLES_AND_PARAMETERS.md).

**Layer 2 — Per-model Modelfile (build once with `make` in `~/ollama-modelfiles/`):**

The rightmost column shows the *observed* decode rate from
`coding_bench.py --mode single` (median of 3 iterations per scenario) at
short / medium / long prompt sizes. Use these as your sanity-check after
applying the config — your numbers should land within ±10 % on the same
hardware.

| Model | num_ctx | num_batch | num_predict | temperature | top_p | extras | Observed decode tok/s (short / med / long) |
|---|---:|---:|---:|---:|---:|---|---:|
| my-qwen3-coder:30b | 65536 | 1024 | 8192 | 0.7 | 0.8 | top_k 20, repeat_penalty 1.05 | **67.9 / 50.3 / 41.0** |
| my-qwen3:8b | 32768 | 2048 | 4096 | 0.7 | 0.95 | top_k 20, repeat_penalty 1.05 | 50.0 / 42.1 / 36.2 |
| my-glm-4.7-flash | 65536 | 1024 | 4096 | 0.3 | 0.9 | repeat_penalty 1.0 | 33.6 / 13.8 / 10.0 |

The full Modelfile content for each is in the [Model Configuration with
Modelfiles](#model-configuration-with-modelfiles) section above.

**Layer 3 — Per-request options (set by the client every call):**

For non-thinking models (`my-qwen3-coder:30b`, `my-devstral:24b`,
`my-qwen2.5-coder:32b`):

```json
{
  "model": "my-qwen3-coder:30b",
  "prompt": "...",
  "stream": false,
  "options": {
    "num_predict": 1024,
    "seed": 42
  }
}
```

For thinking-capable models (`my-qwen3:8b`, `my-qwen3.6:27b`,
`my-glm-4.7-flash`, `my-deepseek-r1:32b`), add `"think": false` at the
top level (NOT inside `options`):

```json
{
  "model": "my-qwen3:8b",
  "prompt": "...",
  "stream": false,
  "think": false,
  "options": {
    "num_predict": 1024,
    "seed": 42
  }
}
```

### Why each setting matters

1. **`"think": false`** at the request top level is essential when calling
   any thinking-capable model under a `num_predict` budget — without it
   the model can return an empty response (entire budget consumed by
   internal reasoning). The `/no_think` prompt marker is unreliable; the
   request-level field is the only mechanism that works on every model
   tested.
2. **`num_predict` (client `max_tokens`)** caps response length and is the
   dominant factor in per-turn wallclock once the model is loaded. The
   Modelfile defaults of 4096–8192 are too high for agent / IDE use;
   client-side `1024` is more predictable. Reduce further to `256–512`
   for IDE completion / single-shot.
3. **`num_ctx`** above 32K costs measurable KV cache memory but does not
   change decode rate on resident context. Match it to the actual
   workload rather than always running at 64K+.
4. **`OLLAMA_FLASH_ATTENTION=1`** and **`OLLAMA_KV_CACHE_TYPE=q8_0`** are
   already on the right setting for this hardware. No model in the test
   showed evidence of incompatibility with either flag.
5. **`OLLAMA_MAX_LOADED_MODELS=2`** + **`OLLAMA_KEEP_ALIVE=-1`** keep
   your primary and companion models permanently resident, avoiding the
   8–10 s reload penalty between requests.
6. **`OLLAMA_NUM_PARALLEL=1`** serializes requests. On a single-user
   workstation this is correct — parallel decode on the same GPU hurts
   per-request latency without throughput benefit.

## Coding Speed Benchmarks (2026-05-24) — MLX backend re-bench

Ollama 0.19 (March 2026) introduced a native MLX runner for Apple Silicon
Macs with ≥32 GB unified memory. This section re-benches the daily-driver
lineup with the MLX backend engaged for the qwen3.6 family and compares
against the existing GGUF / llama.cpp Metal numbers from the
[2026-05-15 baseline](#coding-speed-benchmarks-2026-05-15).

The 2026-05-15 numbers are preserved unchanged as the historical record
of the llama.cpp-Metal era on this hardware.

### Headline

`my-qwen3.6:35b-mlx` wins every metric and replaces `my-qwen3-coder:30b`
as the recommended default. Same-model MLX-vs-llama.cpp on the qwen3.6
27B yields a **~1.9× decode speedup**.

### Apples-to-apples comparison matrix

Five models, picked so every pairwise comparison isolates exactly one
variable:

| # | Model | Arch | Bits | Backend | Role |
|---|---|---|---:|---|---|
| 1 | `my-qwen3-coder:30b` | qwen3-coder MoE | 4 (Q4_K_M) | llama.cpp | Previous default — bar to beat |
| 2 | `my-qwen3:8b` | qwen3 | 4 (Q4_K_M) | llama.cpp | Companion — control |
| 3 | `my-qwen3.6:27b` | qwen35 | 4 (Q4_K_M) | llama.cpp | **Backend A/B baseline** |
| 4 | `my-qwen3.6:27b-mlx` | qwen35 | 4 (NVFP4) | **MLX** | Same model as #3, MLX backend |
| 5 | `my-qwen3.6:35b-mlx` | qwen35 MoE | 4 (NVFP4) | MLX | Candidate replacement for #1 |

**#3 vs #4** isolates backend (llama.cpp Q4_K_M vs MLX NVFP4 on the same
architecture). **#1 vs #5** is the practical "should the default
change?" decision.

### Methodology changes vs the 2026-05-15 run

Two methodology improvements landed alongside this re-bench. Both are
now part of [bench/coding_bench.py](bench/coding_bench.py).

1. **Single-model residency enforcement.** The bench now calls a new
   `unload_all()` helper before each `(mode × model)` combination and
   at the start of each coldstart iteration. Previously, with
   `OLLAMA_MAX_LOADED_MODELS=2` + `OLLAMA_KEEP_ALIVE=-1`, the model
   most recently tested would remain resident while the next model was
   being measured, eating ~20 GB of unified memory that the active
   model would otherwise have available for KV cache. The 2026-05-15
   numbers were taken without this guard; new numbers are not strictly
   comparable to old numbers in absolute terms, only in relative
   ordering.
2. **Pre-flight verification uses a model in the bench list.** The
   `qwen3.6:27b-mlx` orphan from a smoke test before the run is exactly
   the kind of artifact the single-model-residency change is designed
   to prevent. Don't introduce tags during pre-flight that are not in
   the `--models` argument.

Server env vars and per-request options match the
[Layer 1 / Layer 3 settings](#reproducing-these-numbers) from
2026-05-15 exactly: flash attention on, q8_0 KV cache, `KEEP_ALIVE=-1`,
`MAX_LOADED_MODELS=2`, `NUM_PARALLEL=1`, `think: false`, `seed=42`,
`num_predict=256`. Modelfile parameters for the two new MLX builds are
**identical** to `Modelfile.qwen3.6-27b`; only the `FROM` line differs.

### Results

Raw CSV: `results/mlx_shootout_v3_20260524_111919.csv`.

**Cold-start (post-unload, median ms):**

| Rank | Model | ms |
|---:|---|---:|
| 1 | my-qwen3:8b | 1250 |
| 2 | **my-qwen3.6:35b-mlx** | **1592** |
| 3 | my-qwen3-coder:30b | 1792 |
| 4 | my-qwen3.6:27b-mlx | 1955 |
| 5 | my-qwen3.6:27b (GGUF) | 7478 |

The MLX models cold-load in 1.1–1.3 s on iter-2/3 (filesystem cache
warm); iter-1 from a true cold cache is 6.2–6.9 s. The GGUF qwen3.6:27b
stays slow even when warm, indicating a runtime-init cost that MLX's
mmap path avoids.

**Single-shot decode (tokens/sec; bigger = faster):**

| Rank | Model | short | medium | long |
|---:|---|---:|---:|---:|
| 1 | **my-qwen3.6:35b-mlx** | **71.3** | **69.3** | **67.8** |
| 2 | my-qwen3-coder:30b | 68.6 | 50.8 | 41.2 |
| 3 | my-qwen3:8b | 50.2 | 42.2 | 36.3 |
| 4 | my-qwen3.6:27b-mlx | 17.2 | 17.0 | 16.8 |
| 5 | my-qwen3.6:27b (GGUF) | 9.8 | 9.3 | 8.8 |

Notice the **decode rate of the 35B MLX model barely degrades with
prompt length** (71.3 → 67.8, a 5 % drop from short to long) while
`my-qwen3-coder:30b` drops 40 % over the same range (68.6 → 41.2). This
is the MoE active-parameter advantage on top of MLX's memory bandwidth
efficiency.

**Multi-turn 5-turn total (default config):**

| Rank | Model | turn1 ms | turn5 ms | total |
|---:|---|---:|---:|---:|
| 1 | my-qwen3:8b | 4814 | 6281 | 23.1 s |
| 2 | **my-qwen3.6:35b-mlx** | **8916** | **4397** | **23.7 s** |
| 3 | my-qwen3-coder:30b | 14472 | 4732 | 32.4 s |
| 4 | my-qwen3.6:27b-mlx | 12420 | 18414 | 68.6 s |
| 5 | my-qwen3.6:27b (GGUF) | 21004 | 34771 | 134.5 s |

The 35B MLX model effectively matches the 8B model's 5-turn total
despite being 4× larger. KV cache reuse across turns is highly
effective on MLX — turn5 wallclock (4.4 s) is shorter than turn1
(8.9 s) because prefill rate scales massively once the cache is warm.

### Backend isolation: same model, two backends

The cleanest measurement in this set is **#3 vs #4** — `my-qwen3.6:27b`
(GGUF Q4_K_M / llama.cpp) vs `my-qwen3.6:27b-mlx` (NVFP4 / MLX).
Identical architecture, identical 4-bit tier (different format), only
the backend changes.

| Metric | GGUF (llama.cpp) | MLX (NVFP4) | Speedup |
|---|---:|---:|---:|
| Coldstart median | 7478 ms | 1955 ms | **3.8×** |
| Decode short | 9.8 t/s | 17.2 t/s | **1.76×** |
| Decode medium | 9.3 t/s | 17.0 t/s | **1.83×** |
| Decode long | 8.8 t/s | 16.8 t/s | **1.91×** |
| Multiturn 5-turn total | 134.5 s | 68.6 s | **1.96×** |

The qwen3.6 family was the slowest in the 2026-05-15 lineup under
llama.cpp. MLX cuts that disadvantage roughly in half. The architecture
was not the bottleneck — the GGUF backend was.

### Surprises

- **The 35B MoE is *faster* than the 27B dense at the same backend.**
  35B-MLX averages 69.5 t/s decode; 27B-MLX averages 17 t/s. 4× faster
  despite 30% more parameters. This is the active-parameter advantage
  of mixture-of-experts: 35B-A3B activates roughly 3B params per token,
  making it bandwidth-equivalent to a small dense model while keeping
  the representational capacity of a 35B model.
- **MLX wins coldstart cleanly.** 35B-MLX at 1.6 s median beats the
  smaller, GGUF-quantized `my-qwen3-coder:30b` at 1.8 s. The MLX
  loader uses mmap'd weights with lazy paging; llama.cpp re-tokenizes
  more aggressively at load.
- **Decode rate is nearly flat over context length on MLX.** Comparing
  short → long on the 35B-MLX, decode degrades only 5 %. On the 30B
  GGUF model, decode degrades 40 %. MLX's attention implementation is
  more cache-efficient.
- **Prefill iter-2/3 numbers are not meaningful** for either backend.
  They show 80K–160K t/s because Ollama short-circuits identical
  prompts via its KV cache. Use iter-1 prefill only.
- **The 27B GGUF coldstart is anomalously slow** (7.5 s median vs
  1.8–2.0 s for similarly-sized models). This regression was not
  present in the 2026-05-15 run — likely an Ollama 0.24 change in how
  the GGUF qwen35 architecture initializes.

### Recommendations

| Role | Model | Why |
|---|---|---|
| **Default coding model (always resident)** | **`my-qwen3.6:35b-mlx`** | Fastest in every metric. Decode 67.8–71.3 t/s, near-flat with context length. 21 GB resident. Replaces `my-qwen3-coder:30b`. |
| Quick-response companion (Slot A) | `my-qwen3:8b` | Unchanged. 50 t/s short decode, 23 s multiturn, 5 GB resident. Pairs well with the 35B MLX (28 GB total → 36 GB headroom). |
| Long-context refactors | `my-qwen3-coder:30b` | Still useful as a non-MLX fallback. Has been demoted from primary but is the fastest GGUF model in the lineup at 41–68 t/s decode. Keep around for cross-checking outputs against the MLX default. |
| MLX backend, smaller footprint | `my-qwen3.6:27b-mlx` | If you need a third slot tag for rotation, 27B-MLX is 2× faster than its GGUF twin. Not as fast as 35B-MLX but uses 2 GB less memory. |
| Retire from active rotation | `my-qwen3.6:27b` (GGUF) | Strictly dominated by `my-qwen3.6:27b-mlx`. Same architecture, same 4-bit tier, MLX backend is faster by 1.8–1.9× on every metric. |

### Memory footprint update

Observed resident sizes from `ollama ps` during the run, paired with
`my-qwen3:8b` (5 GB) as the companion in the other slot:

| Pair | Resident total | Verdict |
|---|---:|---|
| 8B + my-qwen3.6:35b-mlx | ~26 GB | ✅ comfortable, ~38 GB headroom for KV |
| 8B + my-qwen3.6:27b-mlx | ~24 GB | ✅ comfortable |
| 8B + my-qwen3-coder:30b (legacy default) | ~25 GB | ✅ comfortable |
| my-qwen3.6:35b-mlx + my-qwen3.6:27b-mlx | ~40 GB | ⚠️ tight, no other GPU users |
| Three MLX models | — | ❌ exceeds budget |

### Reproducing these numbers

Same three-layer config as the 2026-05-15 section (env vars, Modelfiles,
per-request options), plus:

1. **Ollama version**: 0.19 or newer (this run used 0.24.0). MLX backend
   silently falls back to llama.cpp on older builds.
2. **Pull both MLX tags**:
   ```bash
   ollama pull qwen3.6:27b-mlx
   ollama pull qwen3.6:35b-mlx
   ```
3. **Build the `my-*` MLX variants** with `make mlx` in
   `~/ollama-modelfiles/` (Modelfiles documented in
   [Model Configuration with Modelfiles](#model-configuration-with-modelfiles)).
4. **Verify the MLX runner is actually engaged** before running the
   bench:
   ```bash
   ps aux | grep 'ollama runner' | grep -v grep
   # Expect: "ollama runner --mlx-engine --model ... --port ..."
   ```
   If `--mlx-engine` is absent, MLX did not engage. Check Ollama version
   and that the model tag is an `-mlx` variant.
5. **Run the shootout** (single command, single CSV):
   ```bash
   source .venv/bin/activate
   python bench/coding_bench.py --mode all \
     --models my-qwen3-coder:30b my-qwen3:8b my-qwen3.6:27b \
              my-qwen3.6:27b-mlx my-qwen3.6:35b-mlx \
     --think false --iters 3 --num-predict 256
   ```

Expected wallclock: ~45–60 min for the full 5-model sweep on M2 Max
64 GB.

## Why we don't use SWE-bench here

Early in this effort we attempted to benchmark these models against
[SWE-bench Lite](https://www.swebench.com/) using
[mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) as the
scaffold and OrbStack-backed evaluation containers. The plan was to use
SWE-bench resolve rate as the figure-of-merit. We abandoned that approach.
This section is a post-mortem so future work doesn't repeat the same
detours.

### What went wrong

**1. `mini-extra swebench` hangs indefinitely with local Ollama models.**

The harness would log `INFO: Started container ...` and then produce zero
further output for 15+ minutes — no agent steps, no trajectory file, no
LLM response. The Python process sat in a condvar wait with two
ESTABLISHED TCP connections to Ollama; Ollama itself was idle (0 % CPU,
no generation activity). We searched the upstream GitHub repo and found
four closed-with-no-resolution Ollama issues showing the same symptom
([#303](https://github.com/SWE-agent/mini-swe-agent/issues/303),
[#630](https://github.com/SWE-agent/mini-swe-agent/issues/630),
[#707](https://github.com/SWE-agent/mini-swe-agent/issues/707),
[#798](https://github.com/SWE-agent/mini-swe-agent/issues/798)). None
had a documented fix.

**2. The default `LitellmModel` always sends `tools=[BASH_TOOL]`.**

`mini-swe-agent/models/litellm_model.py:68` hardcodes
`tools=[BASH_TOOL]` in every `litellm.completion()` call regardless of
config. Devstral's GGUF chat template handles OpenAI-style tool schemas
unpredictably via Ollama's `/v1/chat/completions` endpoint and the request
appeared to hang. The fix is to switch to `LitellmTextbasedModel`, which
parses bash commands from triple-backtick blocks instead. That requires
both `--model-class litellm_textbased` and `-c swebench_backticks.yaml`
on the CLI — passing one without the other silently does the wrong
thing.

**3. Even after the textbased switch, the harness still hung.**

The `LitellmTextbasedModel` class works fine when invoked directly —
we benchmarked it at 16.6 s for a 2611-token prompt to Devstral. But
running the same class through `mini-extra swebench`'s `ThreadPoolExecutor`
+ `rich.live.Live` wrapper still produced the original hang. The hang
lives somewhere in the harness scaffolding, not in the model client.

**4. We wrote our own runner; it worked but exposed the real problem.**

We bypassed `mini-extra swebench` entirely with a ~150-line script that
drove `DefaultAgent` + `LitellmTextbasedModel` + `DockerEnvironment`
sequentially. Each instance ran to completion. But average step
latency was 130 s — at 40-step max-iter × 300 instances × 4 models,
that's a multi-week wallclock. Investigation showed two compounding
issues:

- **Devstral's verbose output.** The Modelfile defaults to
  `num_predict 4096`. Devstral often filled the budget with
  explanation, costing ~130 s per step at its measured 16–19 tok/s
  decode rate. Capping `max_tokens=1024` cut step latency to 35 s
  average.
- **Internal retry storms on `FormatError`.** Local models sometimes
  produce output that doesn't match the action regex exactly. The
  default retry config (`MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT=10`,
  exponential backoff up to 60 s) silently burns ~5 minutes per malformed
  response. Setting `MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT=1` and letting
  the `DefaultAgent` catch loop handle `FormatError` (which feeds the
  error template back to the model so it self-corrects) is the right
  pattern.

**5. SWE-bench was the wrong tool for the question we cared about.**

SWE-bench measures *resolve rate* — does the agent's patch make the
hidden test suite pass — over many days of wallclock. We wanted to know
which model is *fastest on this hardware*. Those are different
questions, and the speed signal in SWE-bench wallclock is buried under
agent-loop overhead, Docker container startup, and instance variance.

### What we did instead

We wrote [bench/coding_bench.py](bench/coding_bench.py), which talks
directly to the Ollama HTTP API and measures the three things that
actually matter for picking a coding model: cold-start latency,
single-shot tokens/sec at various prompt sizes, and multi-turn
conversation wallclock. Results and methodology are in the [Coding
Speed Benchmarks](#coding-speed-benchmarks-2026-05-15) section above.

### If you do want to run SWE-bench against Ollama

We don't recommend it on this hardware for this purpose, but if you want
to try, the working configuration we landed on was:

- Use `mini-extra swebench` with `--model-class litellm_textbased` AND
  `-c swebench_backticks.yaml` together.
- Set `MSWEA_COST_TRACKING=ignore_errors` (local models have no litellm
  cost registry).
- Set `MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT=1` to avoid the silent retry
  storm.
- Set client-side `max_tokens=1024` in `model_kwargs` to bound per-step
  decode time.
- Expect ~30–60 s per step on Devstral / Qwen3-Coder, with high variance
  per instance.

The harness still occasionally hung for us under that configuration.
We didn't pursue a root-cause fix because the metric wasn't worth the
investment.

## Best Practices

1. Keep **`my-qwen3.6:35b-mlx`** as the primary coding model, permanently
   resident; bind IDE / hotkey to it. (Was `my-qwen3-coder:30b` prior to
   the 2026-05-24 MLX re-bench.)
2. Keep `my-qwen3:8b` in the other slot with `"think": false` set in your
   client for quick one-shots and tab-complete.
3. Set `OLLAMA_MAX_LOADED_MODELS=2` and `OLLAMA_KEEP_ALIVE=-1` so neither
   model pays the 8–10 s reload cost mid-session.
4. For any thinking-capable model, always send `"think": false` unless you
   specifically need the reasoning trace, otherwise responses can come back
   empty under a `num_predict` cap.
5. Monitor memory with `ollama ps` and confirm `PROCESSOR=100% GPU` for any
   model added later.
6. Re-run [coding_bench.py](bench/coding_bench.py) after pulling a new model or
   changing Ollama / OrbStack versions to confirm rankings haven't shifted.
5. Always save benchmark results to a secure location before updating Ollama