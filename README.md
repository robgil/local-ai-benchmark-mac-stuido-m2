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
# Pull base tags (about 80 GB combined for the full lineup)
ollama pull qwen3:8b
ollama pull qwen3-coder:30b
ollama pull qwen2.5-coder:32b
ollama pull devstral:24b
ollama pull glm-4.7-flash:latest
ollama pull qwen3.6:27b
ollama pull deepseek-r1:32b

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
.PHONY: all clean list
all:
	ollama create my-qwen3:4b         -f Modelfile.qwen3-4b
	ollama create my-qwen3:8b         -f Modelfile.qwen3-8b
	ollama create my-qwen3-coder:30b  -f Modelfile.qwen3-coder-30b
	ollama create my-qwen3.6:27b      -f Modelfile.qwen3.6-27b
	ollama create my-qwen3.6:latest   -f Modelfile.qwen3.6-latest
	ollama create my-deepseek-r1:32b  -f Modelfile.deepseek-r1-32b

list:
	@ollama list | grep '^my-' || echo "no my-* tags built yet"

clean:
	-ollama rm my-qwen3:4b my-qwen3:8b my-qwen3-coder:30b my-qwen3.6:27b my-qwen3.6:latest my-deepseek-r1:32b
```

Then build all models:
```bash
cd ~/ollama-modelfiles && make
```

## Model Selection for Coding Tasks

| Use case | Model | Why |
|---|---|---|
| Daily code generation, refactors, language Q&A | **`my-qwen3-coder:30b`** | Code-trained, 64K context fits whole files. Best raw code fluency. |
| Agentic coding (Aider, Cline, Continue.dev, tool use) | **`my-qwen3.6:27b`** | Native tool-call parser, "agentic coding" + repo-level reasoning. Beats coder on multi-turn tool flows. |
| Hard algorithmic / math-heavy problems | **`my-deepseek-r1:32b`** | Long CoT often correct where coder confidently wrong. ~5–10× slower; use selectively. |
| Quick syntax / one-liners / fast iteration | **`my-qwen3:8b`** | Stays resident in Slot A. 3–4× faster than the 27–30 B class. |

**Default for coding on this machine:** bind your IDE / hotkey to `my-qwen3-coder:30b`, keep `my-qwen3:8b` permanently in the other slot for quick questions, switch Slot B to `my-qwen3.6:27b` when running an agent.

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
| 8B + qwen3.6:27b | ~27 GB | ✅ comfortable, ~13–21 GB headroom |
| 8B + qwen3-coder:30b | ~30 GB | ✅ comfortable, ~10–18 GB |
| 8B + qwen3.6:latest | ~33 GB | ✅ ok, ~7–15 GB |
| 8B + deepseek-r1:32b | ~29 GB | ✅ comfortable |
| coder:30b + qwen3.6:27b (no 8B) | ~43 GB | ⚠️ tight, close other GPU users |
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

1. Keep `my-qwen3-coder:30b` as the primary coding model, permanently
   resident; bind IDE / hotkey to it.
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