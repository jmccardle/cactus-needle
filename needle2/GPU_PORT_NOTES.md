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

**Golden sets are per-backend, and the prefill pad length is part of the gate.** Two things
were learned the hard way:

1. *CPU vs GPU split on one near-tie.* Reference on GPU f32 scores 23/24 against the CPU-built
   golden, diverging on `plain01` at step 24. Measured top-2 relative gap there: **5.7e-03,
   the smallest gap in that entire generation** (neighbouring steps 20-45; steps 26-27 diverge
   only as downstream trajectory drift). That is a coin flip resolved differently by two
   reduction orders, the same class of flip `GPU_NOTES.md` recorded for Needle 1 — not a defect.
   Rather than smear this into a fuzzy tolerance that would also hide real bugs, each backend
   gets its own golden file and is gated **exactly**.
2. *Padding changes results at near-ties.* Building the CPU golden with buckets
   `(128, 256, 384)` and the GPU golden with `(256, 384)` sent a 32-token prompt to different
   pad lengths, changing the shapes XLA reduces over and flipping a tie on `plain11` — a
   spurious "divergence" with nothing to do with the code under test. `PAD_BUCKET = 256` is now
   fixed and single-valued (longest golden prompt is 215 tokens).

---

## Stage 2 — scan over layers + in-place KV carry (done)

`needle2/gpu/model.py::forward_scan`, drop-in for `_forward_cached`:

- `lax.scan` over the 27 layers. Every per-layer weight already carries a leading `L=27` axis
  (training used `nn.scan`), so the reference's `[i]` indexing was taking apart a stack that was
  already in scan form.
- One 5-D `(L,B,KV,ML,hd)` KV cache carried through the scan, written with a 5-D
  `dynamic_update_slice` at `(i,0,0,pos,0)` — replacing `jnp.stack(new_k)` (`decode.py:244`),
  which rebuilt the whole cache array every step.
- Engram as a zero-padded `(L,B,S,C)` scan input instead of a branch on `i in (2,15)`. Correct
  by construction: at a non-site layer `_rms_unit(0)=0`, the gate einsum is 0,
  `alpha=sigmoid(0)=0.5`, `bx = u + 0.5*0 = u`. One scan body, one compile, one command buffer.

Measured (4090, f32, batch 1, `max_len=320`, pad 128):

| | compile | step ms | tok/s |
|---|---|---|---|
| reference | 43.0 s | 7.81 | 128 |
| **scan** | **2.5 s** | **4.32** | **231** |

**1.81x on step time, 17x on compile.** Gate: reference 24/24 and scan 24/24 against the GPU
golden — identical token IDs, so the speedup costs nothing in behaviour.

231 tok/s is still 2.3x below the shipped CPU binary's 540. Batch is where this is meant to pay.

---

## Stage 3 — batched throughput (in progress)

`needle2/gpu/bench_batched.py`, f32, `max_len=320`, prompt 15 tok, 32 timed steps after 3 warm,
on-device argmax, issued tok/s (every stream runs every step):

| batch | reference tok/s | scan tok/s | scan speedup | scan step ms |
|---|---|---|---|---|
| 1 | 131 | **255** | 1.94x | 3.93 |
| 8 | 789 | **1,582** | 2.01x | 5.06 |
| 32 | 2,687 | **4,438** | 1.65x | 7.21 |
| 64 | 4,148 | **6,029** | 1.45x | 10.62 |
| 128 | 4,142 | **7,155** | 1.73x | 17.89 |
| 256 | OOM | OOM | — | — |

**7,155 tok/s at B=128 — 13x the shipped CPU binary (540), 53x the batch-1 GPU reference.**
The reference arm plateaus hard (4,148 → 4,142 from B=64 to B=128) while scan keeps climbing;
its compile time also grows with batch (42.7 s → 103.7 s) where scan stays flat (2.7 → 5.3 s).

Two flaws in this run, both mine:

1. **I violated the harness rule from the plan — one fresh process per config.** Both arms ran
   in one process, so `peak_bytes_in_use` is a process-lifetime peak (it reports 9,788 MB even
   for scan at B=1, inherited from the reference arm) and is **not usable per-row**. Allocator
   fragmentation from the reference arm also contributed to the B=256 OOM.
2. **No buffer donation.** `Decoder` gained a `donate=` option (donating the two cache arguments)
   but this sweep did not use it, so the old and new caches are live simultaneously.

B=256 OOM'd asking for 6.27 GiB (reference) / 2.11 GiB (scan). Re-running per-config in fresh
processes with donation.

## Stage 3b — Where the batch-1 step actually goes

Motivating question: a 43.63M model was running at 232 tok/s while well-optimised 3B
models reach comparable single-stream rates. That gap is real and it is not the model.

### The first attribution run was wrong, and the way it was wrong is the finding

`ablate_gpu.py` on the per-step driver said *nothing costs anything*: removing all 27
attention blocks moved the step 0.4%, removing Sinkhorn entirely made it **slower**, and
the iteration sweep was not even monotonic. Noise floor ±0.4 ms on a 4.3 ms step.

That table is not evidence that the model is free. It is evidence that the *driver* was
host-bound, so GPU savings had nowhere to show up. `probe_b1.py` decomposes it:

| arm | ms/token | tok/s | what it isolates |
|---|---|---|---|
| `host_arrays` (the shipped `time_steps` path) | 4.93 | 203 | — |
| `device_res` | 3.90 | 257 | **1.03 ms** = 3 host->device transfers/token |
| `frozen` | 4.01 | 249 | bookkeeping is free |
| `fused` (K=64 steps in one jit) | 2.42 | 413 | **1.37 ms** = per-step host round-trip |

`jnp.asarray(hist/hv/kvalid)` rebuilt from numpy every step costs 21% of the step, and
per-token host dispatch costs another 28%. **Half the batch-1 step was never on the GPU.**

Lesson, and it generalises: *ablate on the arm where the resource you are attributing is
the binding one.* A cost attribution taken on a host-bound driver measures nothing.

### Command buffers were never the lever, and the earlier measurement was invalid

Stage 1 recorded command buffers as a 1.55x regression. That measurement is void:

- `command_buffer` appears **0 times** in the optimized HLO — but in this XLA build the
  conversion is a *thunk-level* pass, not an HLO pass, so grepping HLO was the wrong check.
  (`xla_gpu_experimental_enable_command_buffer_on_thunks` is `Unknown flag` here; it is a
  leftover string in the binary, not a usable option.)
- nsys ground truth on the **default** config: **5,407 `cuGraphLaunch` vs 3,721
  `cuLaunchKernel`**. CUDA graphs are already on by default, one graph per layer body,
  ~27 graph launches per token.

So the Stage 1 A/B was adding command-buffer *types* to an already-graphed baseline. There
is no untapped 3-5x here. Close this item.

### The real cost, from nsys (`--cuda-graph-trace=node`)

**~2,100 kernel launches per token at a 1.55 us mean duration.** The GPU is busy, but busy
paying fixed per-kernel cost on work that does not fill a kernel. Top two by instance count
are `input_reduce_fusion_19` (46,656) and `input_reduce_subtract_fusion_16` (44,064) —
together **45% of all launches**, ~1 us each. Those are logsumexp reductions: Sinkhorn.

Re-running attribution on the **fused** (GPU-bound) arm, the table is monotonic and clean:

| component | ms/token | share of 2.482 ms |
|---|---|---|
| **Sinkhorn** | **0.934** | **37.6%** |
| all 27 attention blocks | 0.778 | 31.3% |
| Hadamard MLP | 0.109 | 4.4% |
| Engram | 0.026 | 1.1% |
| everything else (mHC einsums, norms, embed, lm_head) | ~0.635 | ~25.6% |

Linear in iteration count at **47.5 us per Sinkhorn iteration** = 54 kernels at ~0.9 us.

**A 4x4 matrix normalisation with essentially zero FLOPs is the most expensive component
in the model — more than all 27 attention blocks combined.** The cost is structural:
`logsumexp` over a length-4 axis lowers to an HLO *reduce*, a fusion boundary, so
20 iters x 2 axes x 27 layers = 1,080 kernels per token to process 16 floats.

This is the GPU-backend answer to the CPU-backend claim that "Sinkhorn is 0.4%". It also
retroactively explains the CPU reference: the same 1,080-op chain, cheap per op, is why
ablating the entire transformer block moved that step <1% too.

### Landed: `_sinkhorn_unrolled`

Same algorithm, same fixed point; the length-4 reductions written as four explicit slices
so every op stays elementwise and XLA fuses the chain. **Gated 24/24 exact.** Worth 13.4%.

Rejected on the gate, not on the clock: the **linear domain** (exp once, then divide by
sums) measured a larger 18% win but **fails outright** — trained `b_res` is large enough
that `exp` overflows to inf and the first normalisation yields NaN. It diverged at step 0
on multiple prompts. The log domain is load-bearing. Timing arms are not candidate
implementations until they pass the gate.

### The gate is nondeterministic across processes — pin autotune

Chasing an apparent 23/24 regression: base scan gave **23/24 twice, then 24/24 twice**,
same prompt (`plain11`), same step (17). Nothing in the model changed. Cause is XLA GEMM
**autotuning**, which selects algorithms by measured timing and so varies run to run,
flipping a near-tie.

`plain11` step 17 is a genuine near-tie, and a ~1-in-24 flake rate means any future
"regression" to 23/24 could be noise. **Run the gate with
`XLA_FLAGS=--xla_gpu_autotune_level=0`** — verified 24/24 three consecutive times. Without
this pin the gate cannot distinguish a real regression from algorithm selection.

### Batch-1 standing

| | ms/token | tok/s | vs CPU binary (540) |
|---|---|---|---|
| Stage 2 baseline | 4.32 | 231 | 0.43x |
| + unrolled Sinkhorn | 3.85 | 260 | 0.48x |
| + fused K-step decode | **2.08** | **482** | **0.89x** |

**2.08x over Stage 2**, and batch-1 is now within 11% of the shipped CPU binary.

### What it would take to reach ~8k tok/s single-stream

Roofline: 43.63M params at bf16 = 87 MB, /1008 GB/s = **87 us/token = ~11.5k tok/s**. So
8k tok/s is ~75% of the weight-bandwidth roofline — the right order of magnitude, not
fantasy. But 8k tok/s is 125 us/token, and at the measured ~1.55 us per kernel that is a
budget of **~80 kernels per token**. We are at ~2,100.

The binding constraint is kernel *count*, not FLOPs, not bandwidth, not launch latency
(already graphed). XLA will not fuse across the reduce boundaries and control flow that
produce those 2,100. Getting to ~80 means expressing a layer as a handful of Pallas
kernels — a fused mHC+Sinkhorn block and a fused attention+MLP block — i.e. the megakernel
direction, which is Stage 6 with a much sharper target than "measurement-gated maybe".

Ordered by measured value:
1. **Productise the fused K-step decode loop** into the driver (1.74x, already measured,
   no numerics change). Currently only in `probe_b1.py`.
2. **Fused Pallas Sinkhorn** — 20 iterations on a 4x4 in registers, one kernel. Ceiling is
   the full 0.934 ms; `sink0` measured 1.547 ms/token = 646 tok/s.
3. **bf16** — halves the 87 MB and unlocks the cuDNN flash path for prefill.
4. **Fused attention** (0.778 ms) once Sinkhorn is gone.
