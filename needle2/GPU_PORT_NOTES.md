# Needle 2 CUDA port — running measurement log

Mirrors `GPU_NOTES.md` (which covers Needle 1). Target: **batched throughput** on an RTX 4090
(SM 8.9, 24 GB). Plan staged JAX/XLA-first, reference kept as the parity oracle.

Every GPU run goes through `needle2/extract/gpu.sh`, which fixes the `LD_LIBRARY_PATH` trap
documented at `GPU_NOTES.md:23-44`.

---

## Stage 0 — durable foundation (done)

The reference implementation (`upstream/v2` @ `741ee89`) previously existed **only** in a session
scratchpad, hardcoded into `run_forward.py` and `bench_constrained.py`. It now has a worktree:

```bash
git worktree add --detach /home/john/Development/needle-v2ref upstream/v2
```

`needle2/extract/v2ref.py` resolves it (`$NEEDLE_V2_SRC` → sibling worktree → `git worktree list`)
and raises with fix instructions rather than failing at import. The worktree was verified
**byte-identical** to the old scratchpad tree (`diff -rq`, only `__pycache__` differs).

`compare_binary.py` also wrote its tools JSON into the scratchpad; now `tempfile.gettempdir()`.

`.gitignore` additionally excludes `needle2/trace/` (364 MB), `needle2/needle` and
`needle2/libneedle.a` (34 MB of shipped binaries — the RE subject, provenance in
`REVERSE_ENGINEERING_REPORT.md` §1). Committed tree is 432 KB.

---

## Correction: the binary is not a token-level oracle (`compare_binary.py` is 3/6, not 6/6)

The port plan asserted `compare_binary.py` was 6/6 against the shipped binary. **It is 3/6**, and
it was 3/6 before any change here — the worktree and scratchpad source trees are provably identical,
so the Stage 0 path change cannot have altered behaviour.

Measured (JAX CPU f32, unjitted, 20.4 s/query; binary self-reports 507.7 decode tok/s):

| query | agree |
|---|---|
| What is the capital of France? | YES |
| What is the capital of Japan? | YES |
| Convert 250 dollars to euros | NO |
| Set a timer for 15 minutes | NO |
| How much is 1000 GBP in JPY? | NO |
| What's the capital city of Brazil? | YES |

All three mismatches are **argument-key substitutions**, and nothing else:

| | binary | reference |
|---|---|---|
| convert_currency | `from`, `to` | `from_currency`, `to_currency` |
| set_timer | `minutes: 15` | `time_human: "15 minutes"` |

Tool names, argument *values*, and structure agree everywhere. The binary's emitted keys are
exactly the schema's declared property names.

**Attribution:** the binary constrains argument keys during decoding — §11.1 records the
`Matcher::match_key` / `admits` / `feed` symbols and the rollout-plus-rewind design — while the JAX
reference runs unconstrained greedy. The two are running *different decoding algorithms*, so the
binary cannot serve as a token-level oracle for unconstrained greedy. Consistent with §11.2/§11.4,
where unconstrained ("stock") schema-validity is 4–5/10 and rises to 9–10/10 under llguidance.

This is attribution from three converging pieces of evidence, not a proof; the decisive test would
be re-running `compare_binary` with `needle2_llg.py` constraints active and checking that agreement
rises. Not yet run.

**Consequence for the port's correctness gate** — this makes the gate *stricter*, not weaker:

- The golden oracle is the **CPU f32 reference's own token IDs**, which is self-consistent and
  exactly what a port must reproduce.
- The shipped binary is a **partial, documented anchor at 3/6 under unconstrained greedy** — useful
  context, not a gate. Do not report a port as "matching the binary" on this basis.

---

## Stage 1 — GPU baseline (done)

**The first Needle 2 GPU measurement.** Reference `_forward_cached`, unmodified, RTX 4090,
f32, batch 1, `PAD_TO=64`, `max_len=192` (`bench_decode_speed.py` via `gpu.sh`):

| | prefill (64 tok) | decode | compile |
|---|---|---|---|
| **4090** | 11.3 ms → 5,649 tok/s | **7.38 ms/token → 135.5 tok/s** | 25.0 s |
| CPU reference | 733 tok/s | 34.6 ms/token → 29.6 tok/s | 31 s |

Backend confirmed `gpu` / `CudaDevice(id=0)`; the "JAX CPU" string in that script's banner is
hardcoded and backend-unaware (Needle 1's harness is backend-aware; this one is not).

**The headline: a naive JAX-on-CUDA port is 4x SLOWER than the shipped CPU binary** (135.5 vs
540 tok/s), on a $1,600 GPU versus a 6-core i5. GPU beats the *CPU reference* by 4.7x, which is
the misleading comparison. This is the trap the plan predicted, and it is worse than predicted
(I extrapolated ~490 tok/s from Needle 1's efficiency).

### Why: launch-bound, quantified

`count_hlo.py` on the **GPU** backend, versus the CPU-backend figures the plan was built on:

| | CPU backend | GPU backend |
|---|---|---|
| HLO instructions | 459,560 | **53,631** (1,986/layer) |
| fusion nodes | 3,715 | **1,230** (46/layer) |
| dots | 383 | 83 |
| flops | 137.1 MFLOP | 136.2 MFLOP |
| bytes accessed | 609.5 MB | **314.4 MB** |
| null-dispatch floor | 0.22 ms | **0.06 ms** |

XLA's GPU backend fuses far better than its CPU backend — 3x fewer fusion nodes and half the
traffic. So the plan's arithmetic (3,715 x 4 µs = 14.9 ms) was wrong in both terms.

The real decomposition:

- 7.38 ms ÷ 1,230 fusion nodes = **6.0 µs per launch**
- bandwidth floor at 1008 GB/s = **0.312 ms/token** → the step is **23.7x above it**
- dispatch floor 0.06 ms → not the jit boundary

So the decode step is ~1,230 kernel launches of ~6 µs each, doing 136 MFLOP that a 4090 could
retire in ~2 µs. Launch-bound, confirmed quantitatively rather than assumed.

### Command buffers alone are a *regression* (measured)

`bench_decode_speed.py`, same shapes, median of 40 steps:

| `--xla_gpu_enable_command_buffer` | decode ms/token | tok/s |
|---|---|---|
| (JAX default) | 7.33 | 136 |
| `` (explicitly off) | 7.77 | 129 |
| `FUSION,CUBLAS,CUBLASLT,CUDNN,CUSTOM_CALL,WHILE` + `graph_min_graph_size=1` | **11.38** | **88** |

Turning command buffers fully on made it **1.55x slower**, not faster.

**Cause:** the reference returns `jnp.stack(new_k), jnp.stack(new_v)` (`decode.py:244`) — a
*freshly allocated* KV cache every step, with no `donate_argnums`. Buffer addresses therefore
change every step, so a captured CUDA graph has to be re-instantiated or updated each time, and
that cost exceeds the launch overhead it saves. `graph_min_graph_size=1` makes it worse by
capturing many tiny graphs.

This inverts the plan's Stage 3-before-everything instinct and confirms its actual ordering:
**the in-place carried KV cache (Stage 2) is a prerequisite for graph capture to pay at all.**
Re-test command buffers only after the cache stops being reallocated per step.

### Correctness gate built

`needle2/gpu/golden.py` + `needle2/extract/golden_tokens.json` — 24 cases (12 tool-call, 12
plain/adversarial incl. empty, whitespace-only, 200-char runs, repetition, SQL-injection text,
emoji), greedy, `max_new=96`, generated on **CPU f32** through `driver.Decoder`. Gate is
token-ID equality with first-divergence reporting.

Note the model is heavily tool-call post-trained: even plain prompts decode into `<think>` +
tool-call reasoning. That is the reference's true behaviour and is what the port must reproduce.
