# Needle 2 CUDA port — running measurement log

Mirrors `GPU_NOTES.md` (which covers Needle 1). Target: **batched throughput** on an RTX 4090
(SM 8.9, 24 GB). Plan staged JAX/XLA-first, reference kept as the parity oracle.

Every GPU run goes through `needle2/extract/gpu.sh`, which fixes the `LD_LIBRARY_PATH` trap
documented at `GPU_NOTES.md:23-44`.

**How to read this file.** It is a chronological log, appended stage by stage, and it
contains measurements that later sections *overturn* — that is deliberate, because how a
number turned out to be wrong is usually worth more than the number. The consequence is
that no individual section is authoritative on its own. **The section immediately below is
the only one that describes the current state**; everything after it is history, in order.

---

## Current state (top of tree)

Shipped defaults: **f32 weights, bf16 KV cache, scan forward, chunk 16, Pallas Sinkhorn on,
`max_len` sized to `pad + max_new`.** One consistent sweep, `bench_serving`:

| batch | TTFT ms | step ms | per-stream tok/s | aggregate tok/s |
|---|---|---|---|---|
| 1 | 4.5 | 1.69 | **592** | 592 |
| 32 | 7.0 | 2.17 | 462 | 14,775 |
| 256 | 49.5 | 4.30 | 233 | **59,537** |

Against the plan's own targets: prefill 60k tok/s **met**; batched landing zone 37–50k
**exceeded** (59.5k issued). The 8,000 tok/s single-stream target was **retired** — it is
not reachable in JAX on this architecture, and the reasoning is under "The batch-1 target
should be restated". Single-stream went 136 → 592 tok/s, and the CPU binary's 540 tok/s is
now behind us on the same axis.

*Issued*, not useful: the decode scan has a fixed length, so every stream runs every step.
On the tool-call workload only **41%** of issued tokens are useful (55.7% across the mixed
golden set). Continuous batching is the fix and is open item 1.

**Reproducing the gate and the numbers:**

```bash
./needle2/extract/gpu.sh -m needle2.gpu.golden check          # 24/24 token-exact
./needle2/extract/gpu.sh -m needle2.gpu.bench_serving         # the table above
./needle2/extract/gpu.sh -m needle2.gpu.compare_outputs cmp   # 48-prompt output diff
```

`needle2/gpu/README.md` maps every module to the question it answers.

**Decoding-side levers** (grammar jump-ahead, prompt-lookup speculation) are measured at
the end of this file and written up in `REVERSE_ENGINEERING_REPORT.md` §11.5–§11.7. Short
version: 1.66x combined, not the 1.92x the two factors suggest, because the two are
redundant inside the tool call and only speculation touches the think block. After host
cost the grammar arms land at 1.22–1.36x against speculation's 1.41x — so the grammar
costs throughput rather than earning it, and buys 40% -> 86% schema validity with it.

**Prompt-side levers** (ToolRAG, prefix reuse) are at the end of this file under "ToolRAG,
and whether a fixed tool prefix can be cached", with the retriever itself written up in
`REVERSE_ENGINEERING_REPORT.md` §14. Short version: the shipped binary's tool retriever is
`contrastive_head`, which is already in our weights; keeping the top 3 of 10 tools is 1.07x
at B=1 and **1.75x at B=32**, and 99.5% of queries keep their tool. The shipped engine
gives up prefix caching to get it (`demo/README.md`); a port need not, and that is the
open design item.

**Two standing caveats a reader will otherwise trip on:**

1. **The gate is not comparable across processes.** XLA autotunes per process and that
   moves the golden score by ±2 cases out of 24 — larger than most effects being
   measured. Any claim here of the form "arm A is 23/24, arm B is 24/24" should be read as
   *indistinguishable* unless the two shared a process or pinned autotune. See "The gate is
   too noisy to compare arms across processes".
2. **Near-tie flips are expected and are not bugs.** Divergences land on the smallest
   top-2 logit gap in a generation, typically 3–4 orders of magnitude below the run median.
   CPU and GPU legitimately split on these. The instrument that *is* sensitive enough to
   decide a kernel is `compare_outputs.py` — 48 prompts, 256 tokens, compared at the
   tool-call level.

**Open, highest value first** (full reasoning under "Open, in the order the measurements
now support"):

1. Per-row `pos` → continuous batching — **2.4x useful throughput**, and the same change
   unlocks mixed-length prompt batches.
2. Right-size `max_len` in the shipped path (free, ~2x at B=256), then chunked bucketed
   decode.
3. **ToolRAG** — 1.75x at B=32, and it is a special case of item 2: retrieval shortens the
   prompt, which shortens `max_len`, which is where the win comes from. The retriever is
   `contrastive_head`, already extracted and verified (§14); what is missing is the ranking
   loop in the serving path, not a model. Costs 0.5% of requests their tool at top-3. Do it
   with a canonical tool order so it can coexist with prefix caching — the shipped engine
   cannot, and pays 4.4x per turn at the switchover.
4. Restore the prefill flash branch for `S > 1` — 1.5–1.8x batched prefill, and it removes
   the score tensor that actually caps batch size. **Needs a call**; note its 23/24 was
   measured across processes, so caveat 1 applies to it.
5. Device-side prompt-lookup speculation — ~1.4x single-stream, output-identical by
   construction.
6. KV cache reorder (7%), Pallas fused decode attention (1.53x ceiling), fused mHC block.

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

---

## Stage 3c — Fused decode loop, Pallas Sinkhorn, and the prefill number was wrong

### Productised the fused K-step loop (`driver.Decoder(chunk=K)`)

Moved out of `probe_b1.py` into the driver. Greedy is what makes it legal: the next token
is `argmax` of the current logits, so the whole chain lives on device and the host never
has to see a token to produce the next one. Sampling would need the RNG inside the scan;
constrained decoding would need the grammar mask, which is host state. Neither is covered.

EOS cannot break a `lax.scan`, so `_greedy_fused` overruns to the end of the block and
truncates on the host — waste bounded by K. Block sizes are `[K]*q + [r]` with
`r = (max_new-1) % K`, which does not depend on the prompt, so at most two graphs compile
no matter how many prompts are decoded.

Issued tok/s, donated KV, `max_len=320`:

| batch | per-token | chunk=16 | delta |
|---|---|---|---|
| 1 | 262 | **443** | +69% |
| 8 | 2,262 | 3,011 | +33% |
| 32 | 7,239 | 9,898 | +37% |
| 64 | 9,367 | 13,249 | +41% |
| 128 | 10,509 | 13,447 | +28% |
| 256 | 11,600 | **14,167** | +22% |

**I predicted this would be a batch-1-only win and was wrong.** The reasoning was that
batching amortises host cost, so at B=256 — an 18 ms step — a ~1.4 ms round trip should be
noise. It is worth 22% there anyway. Whatever the per-step host path costs, it is not a
fixed 1.4 ms that batching dilutes.

End-to-end greedy (96 tokens, prefill included): 3.62 → 2.53 ms/token.

Gate: `golden check scan 16` is 24/24 exact, same as `golden check scan`.

### Re-attribution after the unroll: attention is now #1, not Sinkhorn

The Stage 3b table is stale — it was measured before `_sinkhorn_unrolled` landed. Re-run
on the fused arm (base 2.320 ms/token):

| component | ms/token | share |
|---|---|---|
| all 27 attention blocks | **0.899** | **38.7%** |
| Sinkhorn (still) | 0.661 | 28.5% |
| Hadamard MLP | 0.253 | 10.9% |
| Engram | 0.158 | 6.8% |
| everything else | ~0.35 | ~15% |

The `sink_ref` arm — the old `logsumexp` form — is 9.1% *slower* than base, which is the
unroll's win measured from the other direction.

**A trap worth recording:** `ablate_gpu.py` was still patching `gm._sinkhorn`, which
`model.py` only re-exports for the harness. Every Sinkhorn arm had been ablating nothing.
A no-op ablation does not fail — it reports 0% and reads as "this component is free",
which is indistinguishable from a real finding. The arms now patch `_sinkhorn_unrolled`,
and `_patch_sink` takes the function from `_ORIG` rather than keeping a local copy, so it
cannot silently stop tracking `model.py`.

### Landed (opt-in): Pallas-Triton fused Sinkhorn

nsys after the unroll, `--cuda-graph-trace=node`: 81 distinct kernels (was 132),
~1,600 launches/token (was ~2,100). The top line:

    kernel                    launches   avg us   total ms   share
    loop_subtract_fusion_1      46,710     1.37      64.12    27.0%

519 launches per token = 27 layers x ~19 of the 20 iterations. XLA fuses each iteration's
arithmetic but not *across* iterations: each length-4 slice is consumed four times, so
merging would duplicate the operand chain. That is why the unroll helped but did not
finish the job.

`kernels.py::sinkhorn_pallas` runs all 20 iterations in registers on 16 floats — 540
launches per token collapse to 27.

| batch | XLA | Pallas | speedup |
|---|---|---|---|
| 1 | 2.294 ms / 436 tok/s | **1.737 ms / 576 tok/s** | 1.32x |
| 32 | 3.312 ms / 9,662 | 2.907 ms / 11,009 | 1.14x |
| 256 | 19.552 ms / 13,093 | 19.030 ms / 13,452 | 1.03x |

Ablation put the ceiling for removing Sinkhorn *entirely* at 1.659 ms, so the kernel
captures 95% of what is available. The win shrinking with batch is what a launch-bound
cost should do.

**Off by default.** Max deviation 6e-08 on the decode shape, and that flips exactly one
token: `plain11` step 17, top-2 relative gap **8.8e-04** — the narrowest tie in the whole
24-prompt set, with neighbouring steps at 0.1 to 7. That is the declared near-tie class,
but the plan declares that relaxation for the bf16 stage only, so this is a decision to
take explicitly rather than a default to slip in. `golden check pallas [chunk]` gates it.

**A/B methodology trap:** building both arms in one process reused the first arm's compiled
executable and reported pallas as 24/24. Every arm needs its own `Decoder`, and ideally its
own process.

### The prefill number was measuring padding, not prefill

Prior note: "prefill 5,648 tok/s against a 60k target." That number is not a prefill speed.
It is a 27-token prompt padded to a 256 bucket. `bench_prefill.py`, `max_len=1024`:

| S | ms | tok/s | TFLOP/s |
|---|---|---|---|
| 32 | 4.07 | 7,869 | 0.69 |
| 64 | 4.25 | 15,048 | 1.31 |
| 128 | 4.96 | 25,797 | 2.25 |
| 256 | 5.93 | 43,180 | 3.77 |
| 512 | 6.89 | **74,347** | 6.49 |

**Prefill already exceeds the 60k tok/s target**, at S>=512. The graph is nearly flat in S
(4.07 → 6.89 ms for 16x the tokens), so prefill is dominated by the same fixed per-layer
launch overhead as decode — roughly 4 ms of it — not by the tokens. That is also why
TFLOP/s is 6.5 against an 82 TFLOP/s f32 peak: prefill is nowhere near FLOP-bound.

The actionable consequence is padding, not speed. Useful tok/s for a 27-token prompt:

| bucket | useful tok/s | waste |
|---|---|---|
| 32 | 6,639 | 1.2x |
| 64 | 6,349 | 2.4x |
| 128 | 5,441 | 4.7x |
| 256 | 4,554 | 9.5x |
| 512 | 3,921 | 19.0x |

Finer buckets are free and worth 1.46x on a short prompt. The gate deliberately pins one
256 bucket (`golden.PAD_BUCKET`) because pad length changes reduction shapes and flips
near-ties — that pin is a gate property, not a serving default.

### Autotune pinning costs ~8% at large batch

`--xla_gpu_autotune_level=0` is required for a deterministic gate. It is not free: B=256
measures 14,167 tok/s with autotuning on and 13,093 with it off. Gate with the pin,
benchmark without it, and never compare across the two.

### Standing

| | batch 1 | B=256 |
|---|---|---|
| Stage 2 baseline | 231 tok/s | — |
| + unrolled Sinkhorn | 260 | 11,600 |
| + fused K-step decode | 443 | **14,167** |
| + Pallas Sinkhorn (opt-in) | **576** | 13,452* |

\* measured with autotune pinned; not comparable to the 14,167 row.

Batch 1 is **2.5x** over Stage 2 and now **1.07x the shipped CPU binary** (540 tok/s).

### Revised view of the 8k tok/s target

Ablation says the whole remaining model is: attention 0.899, Sinkhorn 0.661, Hadamard
0.253, Engram 0.158. Zeroing attention *and* Sinkhorn together leaves ~0.76 ms/token =
~1,300 tok/s. So even two perfect fused kernels do not get past ~1.3k. The residue is mHC
einsums, norms, embedding, lm_head, and per-layer scan overhead — spread thin across
~1,000 remaining launches, with no single dominant line to attack.

That is the real answer to "what would 8k take": not a faster Sinkhorn or a faster
attention, but **one kernel per layer**. 27 launches/token at ~1.5 us is 40 us, leaving
85 us of the 125 us budget for actual work. Everything short of that is bounded by the
launch count, and the launch count is set by how many distinct HLO fusions a layer emits.

Next, ordered by measured value:
1. **bf16** — halves the 87 MB weight read, unlocks the cuDNN flash path, and is the only
   remaining item that helps decode *and* prefill *and* batch.
2. **Fused attention** (0.899 ms, now the largest single component).
3. **Fused mHC block** — norms + gates + Sinkhorn + the two einsums as one kernel. Bigger
   than the Sinkhorn kernel alone and on the path to one-kernel-per-layer.
4. **Finer prefill buckets** in the serving path (1.46x useful prefill on short prompts).

### Prefill confirms Stage 5: `max_len` is a first-order cost

Same S=512 prefill, only the cache size changed:

| max_len | S=512 tok/s |
|---|---|
| 1024 | 74,347 |
| 4096 | 33,233 |

**2.2x slower for identical work.** `_attn_5d` einsums against the whole `max_len` cache
and masks, so the score tensor is `(B, KV, reps, S, max_len)` and grows with the buffer
rather than with the valid prefix. Longer sequences partly recover on tok/s terms
(S=1024 37,784; S=2048 44,364) because S grows into the cost, but the waste is real at
every point. This is the plan's Stage 5 and it is now measured rather than argued.

**Matmul precision is a dead lever for prefill (null result, recorded so it is not
retried).** `jax_default_matmul_precision=tensorfloat32` at `max_len=4096`:

| S | default | tensorfloat32 |
|---|---|---|
| 512 | 33,233 | 31,351 |
| 1024 | 37,784 | 37,431 |
| 2048 | 44,364 | 43,734 |

No difference beyond noise (marginally worse, and 3x the compile time). Consistent with
prefill running at 2.9-3.9 TFLOP/s against an 82 TFLOP/s f32 peak: tensor cores are not
the constraint, so making them faster changes nothing. The prefill levers are cache
sizing and traffic, not FLOP rate — which also means bf16 would help prefill for its
bandwidth, not its tensor-core throughput.

---

## Stage 4 — dtype policy (bf16)

`needle2/gpu/model.py` now derives its compute dtype from the weights
(`compute_dtype(params)` reads `q_proj.kernel.dtype`), so `Decoder(dtype=...)` is the only
knob and the weight dtype and activation dtype cannot drift apart. The KV cache has its own
`Decoder(kv_dtype=...)`, defaulting to `dtype` — deliberately separate, because the two are
different traffic and, as it turns out, wildly different accuracy.

**At f32 every expression is bit-identical to what it was before.** The casts and
`preferred_element_type=` arguments are all no-ops there. That is the regression test for
this change and it is the first thing that was run: `check scan 16` stayed **24/24 exact**.

### The result: the KV cache is the entire win

`--donate --chunk 16`, `max_len=320`, issued tok/s, autotuning left on:

| weights / KV | B=1 | B=32 | B=256 | gate (24 cases) |
|---|---|---|---|---|
| f32 / f32 | 452 | 9,643 | 14,180 | **24/24** |
| f32 / **bf16** | 441 | 11,319 | **26,060** | 22/24 |
| bf16 / bf16 | 440 | 11,786 | 26,671 | 17/24 |

**bf16 KV alone is 1.84x at B=256** — the largest single win of the port so far, and it
clears Needle 1's 21,635 tok/s anchor on this box. Making the *weights* bf16 as well adds
**2.3%** on top and costs five more gate cases. That is a bad trade and the default stays
f32 weights.

Two things worth stating plainly because they contradict the plan's expectations:

- **bf16 does nothing at batch 1** (452 -> 440, marginally *worse*). The plan expected
  1.3-1.8x "at batch" without distinguishing. Batch 1 is launch-bound — ~1,600 launches per
  token at ~1.63 us — so halving bytes moves nothing and the extra convert ops cost a little.
  This is the same conclusion the Stage 3c re-attribution reached from the other direction:
  batch 1 needs *fewer kernels*, not fewer bytes.
- **Peak memory barely moved** (10,651 -> 10,333 -> 10,222 MB at B=256). The f32 KV cache at
  B=256/max_len=320 is 2.26 GB, so halving it should have shown up. It did not, which means
  peak is set by something else in the prefill graph, not by the cache. Not chased here;
  recorded so the next person does not assume the cache is the allocator's high-water mark.

### Where the precision actually goes

The plan listed f32 islands by intuition. Measured attribution (48 decode steps, logits
compared against the all-f32 run; `err/gap` is the perturbation of the top-2 *difference*
expressed as a fraction of that step's own gap, which is the only thing that decides a token):

| arm | rel L2 | max abs dlogit | err/gap median | err/gap p90 |
|---|---|---|---|---|
| bf16 everything | 4.41e-03 | 4.72 | 0.006 | 0.040 |
| bf16 weights, f32 KV | 3.91e-03 | 4.16 | 0.007 | 0.025 |
| **f32 weights, bf16 KV** | **4.95e-04** | 0.54 | 0.001 | 0.005 |
| bf16, Hadamard forced f32 | 4.41e-03 | 4.72 | 0.006 | 0.040 |

**The bf16 KV cache costs 8x less error than bf16 weights** while buying essentially all of
the throughput. That is the whole finding.

**Forcing the Hadamard MLP to f32 changes the logits by nothing at all** — the row is
identical to five significant figures. Not a broken probe: bf16 GEMMs on the tensor cores
already accumulate in f32, so an "f32 Hadamard" whose result is rounded back to bf16 on the
way out is the same computation XLA was already emitting. Useful negative result — it rules
out the plan's ranked-#1 Stage 6 kernel as a *precision* lever, whatever it is worth for
speed.

### Two wrong turns, recorded

1. **The reference's `_zcrms` is a real bf16 bug, but not this one.** `decode._zcrms` reduces
   `mean(x**2)` in the input dtype while `_rms_unit` casts to f32 — so the reference's own
   bf16 path drifts. `model._norm` fixes it (f32 reduction, explicit output dtype at every
   call site). Necessary, but it was not what was costing the gate.
2. **Keeping the mHC lane state in f32 did not help.** The `(B,S,4,512)` scan carry is the
   model's only long-lived accumulator, so rounding it 27 times looked like the obvious
   culprit. It is now f32 end to end — which is nearly free, since `x` is never an operand of
   a weight GEMM — and the gate stayed at **17/24**, just on a different set of cases. The
   error is distributed bf16 weight rounding, not one leaking component. Kept anyway: it is
   free and it is the right structure.

### Prefill: the opposite answer

Same harness, `max_len=1024`, tok/s (the f32 column is the Stage 3c baseline, unchanged):

| S | f32 / f32 | f32 / bf16 | bf16 / bf16 |
|---|---|---|---|
| 32 | 7,869 | 7,396 | 8,776 |
| 64 | 15,048 | 13,790 | 17,113 |
| 128 | 25,797 | 27,583 | 31,569 |
| 256 | 43,180 | 48,233 | 56,451 |
| 512 | **74,347** | 64,735 | **88,412** |

**Prefill wants the weights in bf16, decode-at-batch wants the cache in bf16.** All-bf16 is
1.19x on prefill at S=512 and uniformly better at every S; the mixed config is *worse* than
f32 at S=512 (64,735 vs 74,347) — a cross-dtype attention read that XLA handles well in the
decode shape and badly in the prefill shape. Both directions are measured, neither is
explained here.

Useful tok/s for a real 27-token prompt also improves: bucket 32 goes 6,639 -> 7,405.

Consistent with the TF32 null result: bf16 helps prefill for its **bandwidth**, not its
tensor-core throughput. TFLOP/s only reaches 7.71 against an ~82 TFLOP/s f32 peak (and far
more in bf16), so this is still nowhere near FLOP-bound.

**The plan's cuDNN prediction is falsified.** Stage 4 claimed bf16 "unlocks the existing
`flash=True` cudnn path for prefill for free". It does not, and cannot: `__cudnn$fmha` does
not appear anywhere in the optimized HLO of a bf16 prefill, because `model._attn_5d` has no
flash branch at all. The flash path lives in the reference's `_attn_cached`, which the scan
model replaced in Stage 2 in order to carry a 5-D cache. Adding a flash branch to `_attn_5d`
is a real, separate piece of work — not a dtype consequence.

### Correctness: what bf16 actually costs

The plan's declared relaxation was "at most 1 divergence per 96x64 tokens, and only where the
top-2 gap is <1e-2 relative". Measured against it:

| config | gate | divergences |
|---|---|---|
| f32 / f32 | 24/24 | — |
| f32 / bf16 | 22/24 | `plain01` step 24, gap 3.09e-03 (that generation's own minimum — a coin flip); `plain03` step 36, gap **4.90e-02** (11x its own minimum — a real flip) |
| bf16 / bf16 | 17/24 | 6 of 7 at wide gaps |

So **bf16 KV does not satisfy the declared gate** — two divergences where one was allowed, and
one of them at a gap five times the threshold. It is not a coin flip that got unlucky. Stated
plainly rather than relaxing the rule after the fact.

That is a workload judgement, not a correctness bug: 1.84x at B=256 against 2 changed tokens
in 2,304 on an adversarial prompt set. **The defaults therefore stay f32** (`Decoder(dtype=)`
and `kv_dtype=` both default to f32, gated 24/24); bf16 is opt-in per configuration:

```bash
# decode at batch — the 1.84x
-m needle2.gpu.bench_batched --arms scan --donate --chunk 16 --kv-dtype bf16
# prefill — the 1.19x
-m needle2.gpu.bench_prefill --dtype bf16
# gate any configuration, with the near-tie allowance explicit
-m needle2.gpu.golden check scan 16 <weights> <allow_near_ties> <kv>
```

### Where this leaves the targets

| | target | now (f32, gated) | now (best bf16) |
|---|---|---|---|
| prefill | 60,000 tok/s | 74,347 | 88,412 |
| decode B=256 | — | 14,180 | 26,060 |
| decode B=1 | 8,000 tok/s | 452 | 440 |

Prefill was already past target and is now 1.5x past it. Batch throughput has passed Needle
1's 21,635 anchor. **Batch 1 has not moved and will not move on bytes** — it is launch-bound,
and the remaining item that addresses it is fused attention (0.899 ms/token, 38.7%), on the
way to one kernel per layer.

---

## Pallas on SM 8.9 — is the backend choice a problem? (audit, prompted by upstream guidance)

Guidance circulating for newer JAX says Pallas now lowers to Mosaic GPU, that Mosaic targets
Hopper and newer, and that the Triton GPU backend is best-effort and not recommended for new
use — which would leave Ada (SM 8.9) served only by the deprecated path. Checked against the
installed toolchain rather than the release notes.

**On jax/jaxlib 0.10.2, the version this project is pinned to, it is the other way round.**
The only registered Pallas deprecations are `jax-pallas-call-mgpu` and
`jax-pallas-mgpu-shapes-types` — both **Mosaic**. `pl.pallas_call` + Mosaic emits "Using
``pl.pallas_call`` for Mosaic GPU kernels is deprecated … migrate to ``plgpu.kernel``".
There is **no** deprecation notice anywhere on the Triton backend. Re-check on upgrade; the
guidance may well be true of a later JAX, but it does not describe what is installed.

Confirmed true: `JAX_PALLAS_USE_MOSAIC_GPU` defaults to `True`, so a bare `pl.pallas_call`
does go to Mosaic, and Mosaic **cannot compile our kernel on this card**. The previously
recorded error was wrong, though — it is not the TMA rejection:

    Only copies transferring a number of bytes divisible by the warpgroup size are
    supported. Got bytes=64

64 bytes is one 4x4 f32 tile. This is Hopper warpgroup granularity, structural for our tile
size rather than a missing Ada instruction. Second escape hatch found and recorded:
`JAX_PALLAS_USE_MOSAIC_GPU=0` selects Triton process-wide, independently of
`compiler_params`.

### The kernel itself is healthy; the toolchain has one landmine

Max |diff| against the XLA form is **1.8e-07..3.6e-07 f32 at every block size and every n** —
no correctness cliff, nothing Ada-specific. The gate divergence recorded for the `pallas` arm
is reduction order, consistent with this.

The real problem is ptxas, not Pallas. The 20 Sinkhorn iterations are a Python loop, so the
body is fully unrolled and grows with `block`:

| block | 1 | 2 | 4 | 8 | 16 | 32 | 256 |
|---|---|---|---|---|---|---|---|
| compile | 0.3 s | 0.3 s | 0.3 s | 0.6 s | 1.3 s | 5.3 s | **7 m 40 s** |
| speedup (n=256) | 2.03x | 2.13x | 1.95x | 2.05x | 1.43x | 0.69x | 0.07x |
| speedup (n=4096) | 2.76x | 2.93x | 3.04x | 2.96x | 2.13x | 1.02x | — |

Superlinear compile blowup and a runtime collapse at the same point — register spilling
(ptxas runs `--warn-on-spills`). We ship `block=1` so we never hit it, and `block=1` is within
~5% of the best block at every shape the model uses (n = B*S per layer: 1 at batch-1 decode,
256 at B=256, 512 at prefill S=512). Tuning `block` is worth 5-10% of a kernel that is 28.5%
of the step — not worth spending the compile budget on.

### What this means for Stage 6 (fused attention)

- **No reason to move the Sinkhorn kernel.** It works, it is numerically clean, and it is
  already 2-3x over the XLA form standalone.
- **Raw Triton would not dodge the ptxas cliff.** Pallas-Triton and hand-written Triton lower
  through the same Triton compiler to the same `ptxas -arch sm_89`. The cliff is a property of
  a large unrolled body on this card, not of Pallas.
- **Raw Triton is a real new dependency here.** The `triton` pip package and torch are *not*
  installed; jaxlib bundles its own Triton MLIR (`_triton_ext.so`, `jax_cuda12_plugin/_triton.so`)
  with no torch. The plan explicitly rejected dragging torch in for `fast-hadamard-transform`,
  and the same objection applies. Pallas-Triton is the already-working path.
- **The thing to actually watch** when writing fused attention is body size: keep the
  sequential loop as a Pallas/Triton `for` over blocks rather than a Python unroll, or ptxas
  compile time becomes the bottleneck long before runtime does.

---

## Stage 6 recon — what fused attention is actually worth, and what Stage 2 cost it

Motivating claim: *"`__cudnn$fmha` being absent means XLA's fused-MHA rewrite never fires, and
attention is your #1 line at 38.7%. Stage 2 bought 1.81x and 17x compile — and closed the door
on a fused attention kernel you'd otherwise have gotten for free from the pattern matcher."*

Both halves are wrong, in opposite directions, and the measurements that show why also relocate
the whole opportunity. Probes: `attn_probe.py` (standalone core), `attn_split.py` (in-model
split ablation), `prefill_flash.py` (restored flash branch), all in the session scratchpad.

### The flash path was never a pattern matcher, and never touched decode

`decode._attn_cached:92-96` is an **explicit** `jax.nn.dot_product_attention(...,
implementation="cudnn")` call, not a pattern XLA rewrites into. `__cudnn$fmha` is absent from
our HLO for the simple reason that nothing calls it — there is no rewrite that "never fires".

More important, that branch is gated `if flash and S > 1` (`decode.py:79`), and `flash=True` is
passed from exactly one site, `_make_rollout`'s prefill call (`decode.py:316`). It attends the
freshly computed `q/k/v` with an `S x S` mask and never reads `k_cache_l` at all. So it could
not have applied to the decode step under any circumstances. **Stage 2 closed a prefill door,
not the decode one**, and the 0.899 ms / 38.7% decode-attention line was never eligible.

### The 38.7% headline overstates the fusable prize by 2.6x

`ablate_gpu.py`'s `no_attn` arm removes the whole block — q/k/v/o GEMMs, the gate projection,
rope, the q/k norms, both cache writes, *and* the score/softmax/AV core. A fused attention
kernel replaces only the last of those. Splitting it (batch 1, f32, `max_len=320`, fused
K=16 loop, base 2.331 ms):

| arm | ms/step | delta | share |
|---|---|---|---|
| base | 2.331 | — | — |
| `no_softmax` — mask + softmax removed | 2.161 | 0.170 | 7.3% |
| `read_only` — full cache read, no attention math | 2.120 | 0.211 | 9.1% |
| `cudnn` — real `dot_product_attention`, bf16 | 2.285 | 0.046 | 2.0% |
| `no_core` — scores + softmax + AV removed | 1.982 | 0.349 | **15.0%** |
| `no_attn` — whole block removed | 1.425 | 0.906 | 38.9% |

**At batch 1 a perfect fused attention kernel is worth 15%, not 38.7%.** The other 24 points are
GEMMs and elementwise work it does not touch. cuDNN captures 2 of the 15 — it is one launch
either way, and batch 1 is launch-bound, which is the same conclusion bf16 reached in Stage 4.

### At batch the ablation inverts — and then dissolves

B=256, `max_len=320`, 30 steps, donated, chunk 16 (prompt 8 tok / 64 bucket; the 256 bucket
asks for 8.95 GiB at prefill and OOMs before a step runs):

| arm | f32 KV ms | bf16 KV ms | bf16 KV tok/s |
|---|---|---|---|
| base | 18.045 | 9.919 | 25,810 |
| `no_softmax` | 17.951 | — | — |
| `cudnn` (transposing the cache each layer) | — | 9.141 | 28,004 |
| `cudnn_lay` (layout-native timing probe) | — | 8.491 | 30,151 |
| `read_only` | 9.320 | 6.484 | 39,483 |
| `no_core` | 3.583 | — | — |
| `no_attn` | 2.353 | — | — |

The attention core is 80% of the f32 step. But `read_only` — which reads both caches end to end
and does no attention math — is already 65% of the bf16 step. So the removable *arithmetic* is
9.919 - 6.484 = 3.4 ms, and cuDNN captures 1.4 of it. The rest is traffic, and traffic is not an
attention problem:

**Same work, only the buffer size changes** (B=256, bf16 KV, every row has 94 valid slots):

| `max_len` | 128 | 192 | 320 | 512 |
|---|---|---|---|---|
| ms/step | 4.884 | 6.199 | 9.980 | 15.244 |
| tok/s | **52,411** | 41,299 | 25,650 | 16,794 |

Dead linear: **1.43 ms of real work + 0.0270 ms per cache slot.** At `max_len=320`, 86% of the
step is scanning slots that are masked out and contribute nothing.

**52,411 tok/s is 2x the best number this port has recorded (26,060) and needs no new code** —
only sizing the cache to the workload, which is Stage 5(a), listed in the plan as free and still
not done. It is a workload knob, not a free lunch: 128 fits *this* row (64 pad + 30 steps) and
nothing longer.

The strategic point: **a prefix-aware fused kernel and right-sizing `max_len` chase the same
gigabytes.** Right-sizing gets them for nothing but needs the length known up front; a kernel
gets them dynamically, which is what a mixed-length serving path actually needs. Do the free one
first — it also tells you how much is left to win.

### Restoring the prefill flash branch: measured, 1.5-1.8x at batch

Re-added to `_attn_5d` for `S > 1` (`prefill_flash.py`, ~25 lines). The mask equivalence holds
because the prompt occupies cache slots `[0, n)` and the query block starts at cache position 0,
so causal-plus-`key_valid` is exactly cuDNN's `PADDING_CAUSAL` with `q_seqlen = kv_seqlen = n`.
That equivalence is what would break for a chunked extend, where the block starts at `pos > 0`
and cuDNN's top-left causal alignment is wrong.

bf16, `max_len=1024`, tok/s:

| | S=128 | S=256 | S=512 | S=1024 |
|---|---|---|---|---|
| B=1 base | 34,408 | 60,096 | 98,529 | 151,874 |
| B=1 +flash | 38,435 | 69,657 | 99,840 | 156,281 |
| B=16 base | 143,703 | 145,545 | 141,243 | — |
| B=16 +flash | **228,043** | **259,324** | **214,333** | — |

**1.5-1.8x at B=16, 1.01-1.13x at B=1.** Batch 1 prefill is launch-bound like everything else
here; the win is the `(B,KV,reps,S,max_len)` score tensor, which is 537 MB at B=32/S=512 and
which cuDNN never materialises.

Gate: **23/24**, diverging only on `plain11` step 17 — the documented 8.8e-04 near-tie that the
Pallas Sinkhorn arm flips and that flakes under autotuning. Not token-exact, but not a new
failure either; it is the same single coin flip, and it is the declared near-tie class.

### Two API traps worth writing down

1. **Never pass cuDNN a boolean `mask=`.** `combine_bias_and_mask` turns it into a materialised
   `(B,N,T,S)` *bias* — re-creating the score-sized tensor the kernel exists to avoid. Standalone
   core at B=32/S=512: 288.4 us with `key_value_seq_lengths`, 1223.6 us with the equivalent
   boolean mask. **4.2x for using the obvious argument.** Our masks are always a contiguous
   prefix `[0, pos]`, so `key_value_seq_lengths` expresses them exactly, with no tensor at all.
2. **Layout is a Stage-2 decision that does cost something.** cuDNN wants BSNH; our 5-D cache is
   `(L,B,KV,max_len,hd)` — heads before sequence — so every layer transposes. Measured at 0.65 ms
   of a 9.14 ms step (7%), by comparing against a reshape-instead-of-transpose timing probe.
   Storing the cache as `(L,B,max_len,KV,hd)` removes it; the DUS becomes `(i,0,pos,0,0)`, still
   a contiguous write. This is the one previous architecture decision that genuinely constrains a
   fused attention kernel, and it is cheap to undo.

### cuDNN on Ada: available everywhere we need it

`check_is_flash_attention` (`jax/_src/cudnn/fused_attention_stablehlo.py:353`) requires only
head dim `<= 128` on pre-Hopper and `% 8 == 0`; ours is 64. Verified running at S=1 decode and
S=512 prefill with GQA 8/4. Standalone attention core, us:

| shape | xla einsum f32 | xla einsum bf16 | dpa cudnn bf16 |
|---|---|---|---|
| decode B=1 | 30.2 | 21.1 | 35.7 |
| decode B=256 | 196.8 | 193.6 | 296.0 |
| prefill B=1 S=512 | 42.6 | 36.3 | 40.0 |
| prefill B=32 S=512 | 2,786.9 | 2,207.8 | **288.4** |

cuDNN wins the prefill shape by 9.7x and *loses* the decode shape. That is the expected shape of
flash attention: it removes an `S x S` intermediate, and at decode S is 1 so there is nothing to
remove. Note also that `key_value_seq_lengths` did not buy prefix-proportional decode reads —
`cudnn` at 9.141 ms sits above `read_only` at 6.484, so whatever it skips does not become a win.

### Revised ordering

1. **Right-size `max_len`** — free, 2x at B=256, no numerics change. Nothing else on this list
   competes.
2. **Restore the flash branch for `S > 1`** — 1.5-1.8x batched prefill, ~25 lines, 23/24 on the
   known tie. Needs bf16 q/k/v, which is a per-call cast, not a model dtype change.
3. **Reorder the KV cache to `(L,B,max_len,KV,hd)`** — 7%, and a prerequisite for anything
   cuDNN-shaped being efficient later.
4. **Pallas fused decode attention** — honest ceiling is base to `read_only`: 1.53x at B=256,
   1.10x at batch 1. Only worth more than that if it is *prefix-aware*, and then it is competing
   with item 1 for the same gigabytes.
5. **Batch 1 remains a kernel-count problem.** cuDNN moved it 2%. Nothing in this section changes
   the Stage 3c conclusion that the only lever there is one kernel per layer.

---

## Where the port actually stands (one consistent sweep)

Everything above was measured across many runs with different `max_len`, pad buckets,
prompts and autotune settings, so those rows cannot be read against each other.
`needle2/gpu/bench_serving.py` reports TTFT, prefill and decode from a single process
with one configuration, so these can. RTX 4090, chunk 16, donated KV, autotune on,
27-token chat prompt padded to 32, `max_new=96`, **`max_len=128`** (= pad + max_new,
right-sized per the Stage 6 recon rather than left at a round number).

### f32 weights / f32 KV — the gated default, 24/24 exact

| batch | TTFT ms | prefill tok/s | step ms | per-stream tok/s | aggregate tok/s | e2e tok/s | peak MB |
|---|---|---|---|---|---|---|---|
| 1 | 4.7 | 6,763 | 2.15 | **465** | 465 | 460 | 313 |
| 8 | 5.5 | 46,835 | 2.44 | 411 | 3,285 | 3,243 | 380 |
| 32 | 7.8 | 131,573 | 2.89 | 346 | 11,078 | 10,886 | 921 |
| 64 | 12.0 | 170,252 | 3.46 | 289 | 18,520 | 18,053 | 1,567 |
| 128 | 22.2 | 184,439 | 4.51 | 222 | 28,396 | 27,280 | 2,973 |
| 256 | 70.5 | 116,226 | 7.98 | 125 | **32,090** | 29,669 | 5,535 |

### f32 weights / bf16 KV — opt-in, 22/24 (two near-tie flips, one at 4.9e-02)

| batch | TTFT ms | prefill tok/s | step ms | per-stream tok/s | aggregate tok/s | e2e tok/s | peak MB |
|---|---|---|---|---|---|---|---|
| 1 | 4.8 | 6,635 | 2.14 | 467 | 467 | 461 | 306 |
| 8 | 5.3 | 48,092 | 2.42 | 413 | 3,308 | 3,267 | 384 |
| 32 | 7.3 | 140,510 | 2.75 | 363 | 11,621 | 11,425 | 742 |
| 64 | 11.6 | 175,981 | 3.12 | 321 | 20,537 | 19,968 | 1,423 |
| 128 | 21.6 | 189,712 | 3.55 | 282 | 36,068 | 34,254 | 2,472 |
| 256 | 50.4 | 162,690 | 4.82 | 207 | **53,105** | 48,348 | 4,249 |
| 512 | 143.6 | 114,110 | 9.40 | 106 | 54,478 | 47,425 | 7,983 |

**Right-sizing `max_len` from 320 to 128 is worth 2.26x on its own** — the f32 B=256 row
was 14,180 tok/s in Stage 4 and is 32,090 here with no code change. Stacked with the bf16
cache it is 53,105, roughly 2x the 26,060 Stage 4 recorded as its headline. Both levers
are traffic, and they compose because they cut the same array from different directions.

**B=512 is the plateau, not the ceiling being raised**: +2.6% aggregate for 1.5x the
per-stream latency. B=1024 OOMs asking 4.31 GiB, and it OOMs in the *prefill* graph, which
matches the unexplained Stage 4 note that peak memory barely moved when the cache halved.
Peak is set by prefill, not by the cache.

### Long-sequence prefill, single stream, `max_len=1024`

| S | f32 tok/s | bf16 tok/s |
|---|---|---|
| 128 | 30,703 | 34,408 |
| 256 | 51,746 | 60,096 |
| 512 | 80,987 | 98,529 |
| 1024 | 114,648 | 151,874 |

With the restored cuDNN flash branch and batching, the same prefill reaches 259,324 tok/s
at B=16/S=256 (see the Stage 6 recon above).

### Against the targets

| | target | status |
|---|---|---|
| prefill 60,000 tok/s | met | 60,096 single-stream bf16 at S=256; 80,987 f32 at S=512; 189,712 batched short-prompt |
| decode, batch 1, 8,000 tok/s | **not met** | 465 tok/s, 17x short |
| batch throughput | (no target) | 53,105 tok/s at B=256, vs Needle 1's 21,635 anchor |

Batch 1 has moved 465/231 = 2.0x since Stage 2 and is 0.86x the shipped CPU binary's 540
tok/s. Nothing measured since Stage 3c has changed its diagnosis: it is bound by ~1,600
kernel launches per token, not by bytes, dtype, or attention. bf16 moved it 0.4%, cuDNN
moved it 2%, right-sizing `max_len` moved it 3%. The only lever with the right shape is
one kernel per layer.

Caveat on every decode figure here: **issued, not useful.** Each stream runs all 96 steps
because the driver's scan length is fixed; a real workload with EOS-aware exit serves
fewer tokens per second than the aggregate column and the gap is Stage 7.

---

## Three overdue plan items, measured

The plan names three measurements that were never taken. Two of them were conditions on
later work — so the conditions were never evaluated, and the work was sitting in the
backlog on the strength of an argument rather than a number. All three are below.

### 1. Batch invariance (correctness gate item 4) — no contamination; ties are not batch-stable

`needle2/gpu/batch_invariance.py`. Until now the gate ran one prompt at a time through
`Decoder.greedy`, while every throughput figure the port publishes is a batched figure. A
defect that made the result depend on `batch`, or that let row *j* read row 0's cache,
would have passed the gate and corrupted every served response.

Reference is **B=1 under the same decoder config**, not the committed golden: the golden
was built at `PAD_BUCKET=256`, and changing the pad bucket changes the shapes XLA reduces
over, which flips near-ties by itself. B=1 is also checked against the golden separately,
so config drift is reported apart from a batching defect.

Two arms, and the second is the one with teeth:

| B | pad | cases | homogeneous | heterogeneous | peak MB |
|---|---|---|---|---|---|
| 8 | 256 | 24 | 24/24 | **8/8 rows** | 838 |
| 64 | 256 | 24 | 23/24 | **64/64 rows** | 5,064 |
| 256 | 64 | 11 | 11/11 | **256/256 rows** | 10,602 |

*Homogeneous* puts the same prompt at every index. It catches batch-size-dependent
numerics but has a blind spot by construction — if row *j* read row 0's KV cache it would
still produce the right tokens, because row 0 holds the same prompt. *Heterogeneous* puts
distinct prompts at distinct indices and closes that blind spot. **It is exact at every
row at every batch size tested, up to 256 rows: there is no cross-row contamination.**

The homogeneous misses are single steps in single prompts, with all rows agreeing with
each other and disagreeing with B=1 — i.e. the batch shape moved the result, not the row
index. Every one lands on the smallest top-2 logit gap in its generation:

| run | prompt | step | top-2 gap | run median | ratio | rank |
|---|---|---|---|---|---|---|
| B=64 | `plain01` | 24 | **6.56e-05** | 1.58 | 24,065x | **1 / 55** |
| B=8/64 (earlier process) | `plain11` | 17 | **6.12e-04** | 2.95 | 4,820x | **1 / 72** |

An absolute threshold is the wrong instrument here — gaps in these generations have a
median of 1-3, so the scale-free statement is the ratio. The divergent step is always
rank 1: the single closest call in the whole generation.

**Which tie flips is not stable across processes.** The two rows above are two runs of
the same command: one flipped `plain11`, the other flipped `plain01` and scored 24/24 at
B=8 where the first scored 23/24. That is the autotune nondeterminism already recorded at
"The gate is nondeterministic across processes"; it moves *which* coin flip lands, never
*whether* a wide-margin token changes.

Batching changes the reduction order; where two logits agree to four or five decimal
places, that changes the argmax. Same class of flip as CPU-vs-GPU and as f32-vs-bf16, and
the same two prompts keep surfacing it.

**Conclusion: batching is exact except at near-ties, and near-ties are not batch-stable.**
Token-for-token reproducibility therefore holds *per batch size*, and a serving path that
silently varies the batch will silently vary its output on prompts like these. That is
worth knowing and is not a bug to fix — it is a property of greedy argmax over f32.

**A structural limit surfaced by writing the test.** `pos` is a *scalar* carried by the
decode scan, so every row in a batch sits at the same cache position. The heterogeneous
arm can only be built from prompts that happen to share a token length (the golden set
has four at 209 tokens). **The driver cannot serve a batch of mixed-length prompts at
all** — which is the same missing capability continuous batching needs. See below.

**Prefill memory, not the KV cache, is what caps batch.** B=256 at pad=256 OOMs on a
24 GB card, failing on an 8.50 GiB allocation. The `(B,KV,reps,S,max_len)` prefill score
tensor is 2.15 GB at that shape and softmax reads it several times over; the KV cache is
7.25 GB and fits. This is the same tensor Stage 5 is about and the same reason B=1024
OOM'd in `bench_serving`, and it is exactly what the restored flash branch removes — the
flash path never materialises it. **That is a second, independent argument for landing the
flash branch: it raises the batch ceiling, not just prefill throughput.**

### 2. Useful vs issued (the Stage 7 gate) — the gap is 1.8x, and 2.4x on tool calls

`needle2/gpu/useful_tokens.py`. The plan makes Stage 7 conditional on this gap being
large. It is large. The golden set is 24 greedy generations truncated where the model
actually emitted EOS, so the generation-length distribution is the model's own on this
workload, not an assumption.

| workload | n | mean len | median | min | max | hit EOS | useful @ fixed scan |
|---|---|---|---|---|---|---|---|
| tool-call | 12 | 39.3 | 28.5 | 20 | 84 | 12/12 | **41.0%** |
| plain chat | 12 | 67.7 | 68.5 | 28 | 96 | 9/12 | 70.5% |
| all | 24 | 53.5 | 47.5 | 20 | 96 | 21/24 | 55.7% |

Every stream runs all 96 steps, so on the tool-call workload — the one the port exists
for — **59% of every batched token is thrown away.**

The cheap fix does not work. Stopping the whole batch when its last row emits EOS gives
`E[len] / E[max of B]`, and that degrades to the fixed-scan number almost immediately,
because one long row holds the batch open (resampled from the empirical lengths, seed 0):

| workload | B=1 | B=8 | B=32 | B=64 | B=256 |
|---|---|---|---|---|---|
| tool-call | 100% | 51.5% | 47.0% | 46.8% | 46.8% |
| all | 100% | 58.9% | 55.8% | 55.7% | 55.7% |

Applied to the measured 53,105 issued tok/s at B=256 (f32 weights, bf16 KV):

| policy | tool-call | all |
|---|---|---|
| fixed scan (ships today) | **21,758** | 29,595 |
| batch-level early exit | 24,867 | 29,595 |
| continuous batching | ~53,105 | ~53,105 |

**Stage 7 is no longer optional and it is no longer "early exit".** Batch-level exit buys
14% on tool calls and nothing at all on the mixed set. Only continuous batching — retiring
a finished row and admitting a new prompt into its slot — closes the gap, and it needs the
per-row `pos` that the invariance test just showed is missing. One change unlocks both.

**The honest headline is therefore 21,758 useful tok/s on the tool-call workload, not
53,105.** Every previous decode figure in this document is issued and should be read
through this table.

### 3. The FWHT null hypothesis (plan Stage 6 item 1) — confirmed: the butterfly loses

`ablate_gpu.py --arms base,fwht,no_hadamard`. The plan asks for this A/B explicitly and
predicts it will lose, on the grounds that the FLOP saving is real (2 x 512^2 MAC/layer,
~29% of the block's matmul work) but is paid for in traffic and launches. **That is what
happens.** The `fwht` arm is numerically equivalent, not an ablation — the butterfly is
checked against the dense Walsh matrix at 1.15e-07.

Batch 1 (`--fused 16`, max_len 320, pad 256):

| arm | ms/step | tok/s | vs base |
|---|---|---|---|
| base | 2.314 | 432.1 | — |
| `fwht` | 2.312 | 432.5 | **+0.1% (noise)** |
| `no_hadamard` | 2.062 | 485.0 | −10.9% |

B=256 (donated, chunk 16, max_len 128, pad 64 — the `bench_serving` config; base at
8.021 ms reproduces that file's 7.98 ms f32 row):

| arm | ms/step | tok/s | vs base |
|---|---|---|---|
| base | 8.021 | 31,916 | — |
| `fwht` | 8.172 | 31,328 | **−1.9% (slower)** |
| `no_hadamard` | 7.728 | 33,125 | −3.7% |

**The swap is a wash at batch 1 and a 1.9% loss at batch.** The direction reproduced on
the host-bound per-step path too (15.345 vs 15.023 ms, −2.1%), so it is not a measurement
artefact. XLA fuses the nine butterfly stages better than the plan assumed — the predicted
"~637 MB/step of extra elementwise traffic and ~486 extra launches" did not materialise as
a large loss — but it still does not beat one cuBLAS GEMM, which is the point.

**What this settles about the fused Pallas Hadamard kernel.** A fused kernel cannot beat
deleting the block entirely, so `no_hadamard` is its hard ceiling: **10.9% at batch 1 and
3.7% at B=256**, and it must pay back its own launch to get there. Against a 1.53x ceiling
for fused decode attention and a 2.4x prize for continuous batching, this is the smallest
item on the Stage 6 list, not the first. **Plan Stage 6 item 1 is demoted accordingly, and
the naive-butterfly route is closed.**

**Two bugs found in `ablate_gpu.py` while running this**, both of which would have
produced wrong tables:

- `--donate` was declared but never passed to `Decoder`, so the KV cache was duplicated
  every step. That is also why B=256 at `max_len=320` OOM'd.
- There was no way to make a *batched* row GPU-bound: `--fused` routes to `probe.arm_fused`,
  which is a batch-1 path, so batched arms ran the host-bound per-step driver. Without the
  new `--chunk` the B=256 table above reads 15.0 ms for every arm and the differences
  shrink into dispatch noise — the exact failure this file's docstring warns about, still
  live in the file that warns about it. `--pad` added too.

---

## Where the roadmap stands after these three

### Closed by measurement — do not revisit

| item | verdict |
|---|---|
| Command buffers / CUDA graphs | 1.55x *regression* before Stage 2; never the lever |
| TF32 matmul precision for prefill | null (marginally worse, 3x compile) |
| Weight quantisation at batch | 70 MB streamed once/step = 0.07 ms; buys nothing |
| int8 KV without fused dequant | XLA dequantises to a full-size f32 temporary first |
| DeepSeek TileKernels `mhc/` | SM90/SM100, dead on Ada |
| `fast-hadamard-transform` | PyTorch extension; not taking the dependency |
| **JAX FWHT butterfly** | **−1.9% at B=256, null at batch 1 (this section)** |
| **Batch-level EOS early exit** | **recovers 41.0% → 46.8% on tool calls; not worth building** |

### Open, in the order the measurements now support

1. **Per-row `pos` → continuous batching.** The single largest remaining win: **2.4x
   useful throughput** on the tool-call workload (21,758 → ~53,105), and it is the same
   change that makes mixed-length prompt batches possible at all. Today `pos` is a scalar
   in the decode scan and the cache write is a `dynamic_update_slice` at that scalar; both
   need to become per-row. Nothing else on this list is worth 2.4x.
2. **Right-size `max_len` in the shipped path** (free, ~2x at B=256, no numerics change)
   and then plan Stage 5(b), chunked bucketed decode, so a long generation pays for what
   it has produced rather than what it might.
3. **Restore the flash branch for `S > 1`.** 1.5-1.8x batched prefill *and* it removes the
   `(B,KV,reps,S,max_len)` score tensor that is what actually caps batch size — B=256 at
   pad 256 OOMs on that tensor while the 7.25 GB KV cache fits. Two independent arguments
   now, not one. Costs 23/24 on the near-tie; not landed, needs a call.
4. **Reorder the KV cache to `(L,B,max_len,KV,hd)`** — 7%, and a prerequisite for anything
   cuDNN-shaped later.
5. **Pallas fused decode attention** — honest ceiling 1.53x at B=256, 1.10x at batch 1.
6. **Fused mHC block** — the only route to batch-1 gains, and see below.

### The batch-1 target should be restated

The 8,000 tok/s single-stream target is not reachable on this architecture in JAX. Measured
465 tok/s; the ablation says zeroing attention *and* Sinkhorn together still leaves ~1,300
tok/s, and this section adds that the whole Hadamard block is worth only 10.9% more. bf16
moved batch 1 by 0.4%, cuDNN by 2%, right-sizing `max_len` by 3%, the FWHT swap by 0%. It
is a kernel-count problem — ~1,600 launches/token — and only one-kernel-per-layer changes
it. **Recommend restating the target in batched terms**, where the port has already
exceeded the plan's own landing zone.

### The landing-zone loop, closed

The plan predicted **37-50k tok/s at B=256** after Stages 2-5 and asked for it to be
re-derived against real numbers. Measured: **53,105 issued** tok/s at B=256 (f32 weights,
bf16 KV), above the top of the predicted range. On *useful* terms it is 29,595 across the
mixed golden workload and 21,758 on tool calls — inside the predicted range, and the
difference between those two readings is item 1 above.

### Documentation debt still open

*(Closed in the documentation pass below — kept here so the list reads in order.)*

- Golden set is 24 cases; the plan specifies 48-64. Either extend it or amend the plan.
- `jax.log_compiles()` assertion still absent — the plan's named guard against the
  recompilation bug that produced fictitious Needle 1 speedups.
- The plan's file table is stale: `bench_gpu_batched.py` became `gpu/bench_batched.py` and
  `gpu/bench_serving.py`; `batch_invariance.py`, `useful_tokens.py` and `kernels.py` are
  not listed; work landed on `main`, not `feature/needle2-cuda`.
- Housekeeping: regenerate the CPU golden at `PAD_BUCKET=256`; fix the backend-unaware
  "JAX CPU" banner in `bench_decode_speed.py`.

---

## Single-stream: two levers left, and the plan missed the bigger one

The standing conclusion — batch 1 is bound by ~1,600 kernel launches per token, and only
one-kernel-per-layer changes that — is correct and is confirmed again by every arithmetic
lever measured against it (bf16 0.4%, cuDNN 2%, `max_len` 3%, FWHT 0%). But it answers
only "how do we make the step cheaper". It never asks **"how do we take fewer steps"**,
and that is where the remaining single-stream performance actually is.

### The idle-GPU observation

At batch 1 the model retires 136 MFLOP in 2.15 ms — about **0.08% of a 4090**. The step
is fixed with respect to *work*, so work is nearly free and only steps are expensive.
Measured directly (`spec_lookup.py --time`, batch 1, max_len 128, per-step path):

| k tokens per forward | ms | vs k=1 |
|---|---|---|
| 1 | 2.807 | 1.00x |
| 2 | 3.009 | 1.07x |
| 4 | 3.009 | 1.07x |
| 8 | 2.991 | 1.07x |
| 16 | 2.963 | **1.06x** |

**Sixteen tokens for 6% more time.** Flat, not sublinear — the marginal token is free
because the step is not doing enough work to be measured.

### 1. Prompt-lookup speculative decoding — measured 1.42-1.48x, exact output

`needle2/gpu/spec_lookup.py`. Propose k tokens by finding the most recent earlier
occurrence of the last n tokens in the sequence and copying what followed; verify all k in
one forward; keep the longest correct prefix. **No draft model, and the output is
bit-identical to greedy by construction** — a proposal is kept only where it equals the
token the model would have produced, so the golden gate is untouched.

Acceptance below is **exact, not estimated**: verification accepts only what greedy
produced, and the golden set *is* what greedy produced, so replaying lookup against those
IDs measures the real rate. Tokens per forward pass:

| workload | n | k=2 | k=4 | k=8 | k=16 |
|---|---|---|---|---|---|
| tool-call | 1 | 1.42 | 1.52 | **1.57** | 1.57 |
| tool-call | 2 | 1.28 | 1.33 | 1.36 | 1.36 |
| tool-call | 3 | 1.16 | 1.17 | 1.19 | 1.19 |
| plain chat | 1 | 1.29 | 1.38 | 1.42 | **1.46** |
| all | 1 | 1.33 | 1.43 | 1.48 | **1.50** |

Net: **1.48x on tool calls, 1.42x overall** → ~660-690 tok/s from 465.

**n=1 beats n=2 and n=3**, which inverts the usual advice. When verification is free,
recall beats precision: a unigram match fires far more often, and the wrong proposals cost
nothing. It also makes the device-side implementation trivial — match a single token.

Why this workload is unusually good for it: the model is tool-call post-trained and emits
argument keys, tool names and JSON punctuation copied verbatim out of the `<tools>` schema
that is sitting in its own prompt.

**The lookup must run on device.** The fused K-step loop exists precisely because a host
round-trip costs ~1.37 ms/step; doing the lookup on the host would reintroduce that and
turn a 1.4x win into a loss. It is straightforward: the driver already carries `hist` as a
device array (Engram needs it), `max_len` is 128, and an n=1 match is one compare-and-
argmax over that array plus a gather of the following k tokens.

**No attention changes needed.** `_attn_5d` masks on absolute positions
(`qpos = pos + arange(S)`, `kpos <= qpos`), so a multi-token block mid-sequence is already
masked correctly. The top-left-alignment trap recorded in the Stage 6 recon applies to the
cuDNN flash path only, not to this one.

Caveat on the cost ratio: 2.807 ms is the unfused per-step path. On the GPU-bound path the
same ~0.2 ms marginal cost is a larger fraction (~1.09-1.11x), so net lands nearer 1.41x
than 1.48x. The conclusion does not move.

### 2. The Pallas Sinkhorn is built, measured, and switched off

Re-measured in the *current* right-sized config (batch 1, max_len 128, chunk 16, donated):

| arm | ms/token | tok/s |
|---|---|---|
| XLA Sinkhorn (default) | 2.286 | 437 |
| `USE_PALLAS_SINKHORN` | **1.749** | **572** |

**1.31x, already written, gated by `golden check pallas`.** It is off because it flips one
token — `plain11` step 17, top-2 gap 8.8e-04, the narrowest tie in the 24-prompt set — and
the plan declares the near-tie relaxation for the bf16 stage only. That is a decision to
take, not a default to slip in, but it is 1.31x sitting behind a flag.

### What single-stream could actually reach

These compose: speculation reduces step *count*, Sinkhorn reduces step *cost*.

    465  ->  x1.31 (Pallas Sinkhorn)  ->  610  ->  x1.41 (lookup speculation)  ->  ~860

**~860 tok/s, or 1.85x today and ~1.6x the shipped CPU binary's 540** — without a
megakernel, without touching numerics beyond one near-tie, and with the speculation half
being output-identical to greedy.

Beyond that the ceiling is unchanged: 87 MB of bf16 weights at 1008 GB/s is 87 us/token
= ~11.5k tok/s, and reaching any large fraction of it needs ~80 kernels/token against
today's ~1,600, i.e. the fused mHC/megakernel direction. Speculation is multiplicative
with that work, not a substitute for it — it would apply on top of a megakernel too.

**Revised single-stream ordering:** (1) turn on the Pallas Sinkhorn if the near-tie is
acceptable — free, already built; (2) device-side prompt-lookup speculation, ~1.4x,
output-identical; (3) fused mHC block, the only route to another order of magnitude.

---

## Pallas Sinkhorn turned on — and the near-tie was never the kernel's

`USE_PALLAS_SINKHORN` now defaults to on (`NEEDLE2_SINKHORN=xla` restores the XLA form;
the default is backend-aware, so the CPU reference is untouched). Shipped numbers,
`bench_serving`, f32 weights / bf16 KV, `max_len=128`, chunk 16:

| batch | TTFT ms | step ms | per-stream | aggregate | before (XLA Sinkhorn) | gain |
|---|---|---|---|---|---|---|
| 1 | 4.5 | 1.69 | **592** | 592 | 467 | **1.27x** |
| 32 | 7.0 | 2.17 | 462 | 14,775 | 11,621 | 1.27x |
| 256 | 49.5 | 4.30 | 233 | **59,537** | 53,105 | **1.12x** |

**The batched gain grew.** Stage 3c measured Pallas at 1.03x for B=256; it is now 1.12x.
Nothing changed in the kernel — the rest of the step got cheaper (right-sized `max_len`,
bf16 KV), so a launch-bound fixed cost is now a larger share of what remains. Optimisations
that shrink everything else make this one worth more, not less.

### The output comparison, and a control that changed the conclusion

`needle2/gpu/compare_outputs.py`. 48 prompts (the golden 24 plus 24 longer, more
open-ended extras), `max_new=256` — 2.7x the gate's generation length — compared at the
level of the extracted tool call rather than token equality, because for a tool-call model
the call *is* the output.

First pass, one process per arm:

| comparison | identical | divergent |
|---|---|---|
| cpu-xla vs gpu-xla | 47/48 | `plain01` |
| gpu-xla vs gpu-pallas | 47/48 | `xplain05` |
| cpu-xla vs gpu-pallas | 46/48 | both |

Read naively that says the kernel costs one prompt in 48. **It does not.** XLA autotunes
per process, and the same-arm gate had just scored 22/24 and 24/24 on `scan` and `pallas`
in one command — so a 1/48 difference between two arms in two processes cannot be
attributed to the arm until the same-arm noise floor is known. Running each arm twice:

| comparison | identical |
|---|---|
| **gpu-xla vs gpu-xla (two processes)** | **47/48 — differs on `xplain05`** |
| **gpu-pallas vs gpu-pallas (two processes)** | **48/48** |
| gpu-xla vs gpu-pallas | 47/48 |
| gpu-xla_run2 vs gpu-pallas_run2 | **48/48** |

`xplain05` is unstable *within the XLA arm itself*. Of the four GPU runs, three agree
exactly and the odd one out is an XLA run:

    gpu-xla         causes: ["first_world_war"]      <- the outlier
    gpu-xla_run2    causes: ["First World War"]
    gpu-pallas      causes: ["First World War"]
    gpu-pallas_run2 causes: ["First World War"]
    cpu-xla         causes: ["first_world_war"]

**Conclusion: the Pallas Sinkhorn introduces no divergence that exceeds XLA's own
run-to-run variability, and it is the more reproducible of the two** (48/48 with itself
across processes, where XLA is 47/48 with itself). The "one flipped near-tie" that kept
this kernel switched off was measured across processes and was substantially autotune, not
arithmetic. Note this does *not* make Pallas "correct" on `xplain05` — CPU lands on
`first_world_war` — it makes the prompt a coin flip that XLA lands on both sides of.

### What the near-tie actually costs, in output terms

Across 48 prompts and 2,828 generated tokens, cpu-vs-gpu divergence at 256 tokens is:

- `plain01` — a **genuinely different answer**: `get_recent_messages` vs `set_number_base`,
  different tool entirely. This is the pre-existing CPU/GPU backend split documented in
  Stage 1, present with or without Pallas, and it is the largest real divergence in the set.
- `xplain05` — same tool, same argument key, value `"first_world_war"` vs
  `"First World War"`. A formatting difference in one argument, and unstable under XLA
  alone.

So the honest answer to "does the near-tie produce noticeably different output": **no.**
The divergence already accepted between CPU and GPU is strictly larger than anything the
kernel adds, and 46 of 48 prompts are token-identical across all three arms.

### The gate is too noisy to compare arms across processes

The load-bearing methodological point: `golden check scan 16` scored **22/24** and
`golden check pallas 16` scored **24/24** in the same command, on the same box, minutes
apart — the reverse of the 24/24-vs-23/24 that this kernel was held back on. Cross-process
autotune moves the gate by +/-2 cases, which is larger than any effect being measured.

Consequences, and these apply to every arm comparison in this document:

1. **Do not compare arms across processes without pinning autotune.** Pinning costs ~8% at
   large batch (recorded in Stage 3c), so it is a gate-time setting, not a bench-time one.
2. **Token-identity on 24 prompts is not a sensitive enough instrument** to decide a
   kernel. The 48-prompt / 256-token / tool-call-level comparison here is, and it is cheap
   — three generate passes and a diff.
3. Anything in this document of the form "arm A is 23/24 and arm B is 24/24" should be
   re-read as "indistinguishable" unless the runs shared a process or pinned autotune.

---

## Documentation pass — the debt list, closed

Four items were carried as documentation debt. Three closed; one turned out to be a
different problem than its label, and one produced a new measurement.

### `jax.log_compiles()` — the guard now exists and is wired in

`driver.compile_watch()` counts XLA compilations inside a block by attaching a handler to
the `jax` logger and filtering for the `Finished XLA compilation of` record. `_CompileGuard`
opens it at the warmup boundary, because all three timed loops interleave warmup and
measured iterations in one `for` and the warmup ones are *supposed* to compile. It raises
rather than returning a flag: a compile inside the timed region means the row timed the
compiler, and there is no useful number left to report.

Wired into `driver.time_batch` (both the fused and unfused paths), `driver.time_steps`, and
`bench_serving._decode_ms`. Verified both directions:

- warm, fixed shape → 0 compiles, and `bench_serving --batches 1,8` runs clean at 591 tok/s
  (matching the 592 in the standing table, so the guard costs nothing);
- shape varying across iterations → **caught, 6 compilations**.

This is the plan's named defence against the first of the two bugs `GPU_NOTES.md:119-135`
records. Worth restating why it matters more than it sounds: a silently-retracing benchmark
does not look broken, it looks *fast*, because the recompiles land in the warmup steps that
get discarded and the shape that survives is the cheap one. Both Needle 1 speedups that
turned out to be fictitious failed this way.

One sharp edge, documented in the helper: host-side array creation counts. `jnp.ones(...)`
inside a timed block compiles a `broadcast_in_dim`. That is a true positive — it *is* a
compilation in a timed region — so the fix is to hoist the allocation, not to filter it.

### The golden set's pad bucket was a metadata gap, not a stale artifact

The debt read "regenerate the CPU golden at `PAD_BUCKET=256`". The real problem was that
the committed JSON recorded `max_new`, `backend` and `dtype` but **not** `pad` or
`max_len` — so the question "was this built at 256?" could only be answered from git
history. Both are part of the gate's *definition*: they change the shapes XLA reduces over
and so flip near-ties on their own.

Both sets rebuilt with the metadata present. **Token IDs are unchanged, all 24 cases, on
both backends** — the committed goldens were already at pad 256. `check` now refuses a
golden built at a different bucket rather than reporting the resulting flips as
divergences, and says so explicitly for older files that predate the field.

### The gate's own oracle is not reproducible across processes

Rebuilding the GPU golden gave a chance to re-measure the autotune noise, and the result is
the cleanest statement of it yet:

    build   reference (process A)  ->  golden_tokens_gpu.json, 24 cases
    build   reference (process B)  ->  byte-identical to A
    check   reference (process C)  ->  23/24, plain11 flips at step 17 (145 vs 144)
    check   scan+chunk16   (D)     ->  24/24   } same
    check   pallas+chunk16 (D)     ->  24/24   } process

**The reference arm disagreed with a golden set it generated itself**, same box, same
config, minutes apart — while scan and Pallas, sharing one process, both scored 24/24. The
noise is not a property of the arms under test; it is a property of comparing across
processes at all. Two builds agreeing byte-for-byte and a third process differing on one
case is exactly the ±2-of-24 jitter recorded above, and it means the gate cannot resolve a
one-case difference no matter which arm is on either side of it.

Nothing here is new in kind — it is the same finding that reversed the Pallas conclusion —
but it is now demonstrated with the arm held constant, which removes the last reading in
which the arm might have been responsible.

### Golden set size: amend the plan, not the set

The plan specified 48–64 golden prompts; the set is 24. **Amending the plan is the right
resolution**, because the gate acquired a second tier that the plan did not anticipate:

| tier | file | prompts | length | compared at |
|---|---|---|---|---|
| token-exact gate | `golden.py` | 24 | 96 | token IDs |
| output-level | `compare_outputs.py` | 48 | 256 | extracted tool call |

The plan's 48–64 was a proxy for sensitivity, and the section above is the direct
measurement of what it actually bought: **token identity on 24 prompts cannot resolve a
one-case difference**, and neither can it at 64 — the ±2 jitter scales with the set, it
does not average out of it. Sensitivity came from generating 2.7x longer, comparing at the
level the output is consumed, and running the same-arm control. The 48-prompt comparison
delivers what the larger golden set was meant to, and the 24-case gate is retained for what
it is genuinely good at: a fast, exact, per-backend regression check.

### Also fixed

- `bench_decode_speed.py` announced "JAX CPU" regardless of backend, and printed Needle 1
  CPU reference rows underneath as "same-backend". Run through `gpu.sh` — which exports
  `JAX_PLATFORMS=cuda` unconditionally — it would have produced GPU numbers under a CPU
  heading, sitting next to CPU reference points. Now reports the live backend and warns
  that the reference rows are not comparable when it is not CPU. Same fix in
  `bench_ablate.py`.
- `needle2/gpu/README.md` is new: a map from question to module for the 16 files in that
  directory, plus the two traps (compare arms in one process; use `compile_watch`).
- This file gained a **Current state** section at the top. It is a chronological log with
  sections that later ones overturn, which is deliberate, but it meant the shipped
  configuration and numbers could only be reconstructed by reading 1,400 lines in order.

---

## Decoding-side levers: measured at n=200, and they do not compose the way the plan assumed

The single-stream section above asks "how do we take fewer steps" and answers it with
prompt-lookup speculation. Grammar-constrained decoding with jump-ahead is the other
answer, and the two had never been measured against each other or together. They now
have been, over the Needle-1 POC's 200 examples (`extract/bench_arms.py`,
`extract/run_arms_bench.sh`; full write-up and the validity results are
`REVERSE_ENGINEERING_REPORT.md` §11.5–§11.6, rows in `extract/arms_results_n200.jsonl`).

Every forward pass is attributed to the region it was spent in, because that turns out to
be the whole story:

| arm | think | call | total | think sp | call sp | total sp |
|---|---|---|---|---|---|---|
| base | 28.3 | 22.9 | 51.3 | 1.00x | 1.00x | 1.00x |
| jump-ahead | 28.3 | 9.3 | 37.7 | **1.00x** | **2.46x** | 1.36x |
| speculation | 22.5 | 13.9 | 36.4 | **1.26x** | 1.65x | 1.41x |
| both | 22.5 | 8.3 | 30.8 | 1.26x | 2.77x | **1.66x** |
| switch | 22.5 | 9.3 | 31.9 | 1.26x | 2.46x | 1.61x |

`switch` speculates through the think block, then turns speculation off and hands the
tool call to the grammar alone. The regions compose exactly — it is `spec`'s think plus
`jump`'s call to the decimal — because the think prefix is token-identical in all five
arms. It loses on passes and wins on host cost; see "What it actually costs" below.

**Three things the plan did not account for.**

1. **The grammar can only touch 45% of the passes.** Needle 2 emits a `<think>` block
   before `<tool_call>`; the grammar applies only between `<tool_call>` and
   `</tool_call>`. It does 2.46x on the region it owns and 1.00x on the rest, so 1.36x
   end-to-end. Collapsing the tool call to a single pass would still only reach 1.75x.
2. **Speculation and jump-ahead are 87% redundant where they overlap.** Speculation earns
   9.0 tokens inside the tool call alone; with the grammar on that falls to 1.5, because
   the grammar has already forced them. Complementary by region, redundant within it.
   1.36 x 1.41 = 1.92x on paper; **1.66x measured**. Do not multiply these.
3. **The host cost is real but it is charged to a quarter of the passes, not all of
   them.** `fill_next_token_bitmask` costs 16.7 us/row (measured, 8192 vocab, 10-tool
   tight grammar) and is O(B), while the step is strongly sublinear in B, and the 1.37 ms
   round-trip breaks the fused K-step loop. But the grammar is only *live* between
   `<tool_call>` and `</tool_call>` — 9.3 of 37.7 passes — so the think block stays fused
   in every arm, and forced runs skip the mask entirely (jump masks on 0.70 of its call
   passes, not on all of them).

### What it actually costs — correcting an earlier conclusion

An earlier version of this section charged the round-trip and the mask on *every* step
and concluded "host-side grammar masking is a net loss at every batch size" (0.72–0.91x).
**That was the worst case, not this workload, and the conclusion reverses.** Charging the
round-trip to call passes only, and each mask individually (`bench_arms.py report`, which
now prints this model):

| arm | B=1 | B=32 | B=256 |
|---|---|---|---|
| jump-ahead | 1.13x | 1.13x | 1.09x |
| speculation | **1.41x** | **1.41x** | **1.41x** |
| both | 1.36x | 1.34x | 1.22x |
| switch | 1.30x | 1.30x | **1.24x** |

**Host-in-the-loop grammar is a modest net win.** A device-side mask is still worth
building and still raises the ceiling, but it is no longer a prerequisite for the grammar
to pay for itself — which is the part of the build order that changes.

**`switch` overtakes `both` at large batch.** Under `both`, every speculated token inside
the call is argmax'd under the mask to verify it, so its mask count (8.6) exceeds its call
passes (8.3) — masking is the one O(B) term in the step, and it grows until it outweighs
the 1.05 passes speculation saves there. Crossover is around B~128: `both` below, `switch`
above. Both are token-identical to `jump`, so this is a cost choice and never a quality one.

**Nothing beats plain speculation on speed** (1.41x flat, no host state, any batch size).
That is the honest framing: **~0.1–0.2x of throughput is what the 40% -> 86% schema-validity
guarantee costs.** Speed is the wrong reason to run the grammar.

Two caveats the model does not carry: a multi-token block costs ~1 step at B=1
(launch-bound) but more at B=256, so every accelerated arm is flattered at large B; and the
fused K-step loop overshoots the `<tool_call>` boundary (at chunk 16 a 22.5-pass think
block bills as 32), though that hits `base` too (51.3 -> 64).

The step-count win itself *is* batch-invariant, which was worth checking and is not
obvious: resampling the measured per-row pass counts gives 1.36x at B=1 and 1.37x at
B=256. Unlike batch-level EOS early exit — measured above and rejected — the grammar
shortens every row rather than a lucky subset, so the batch maximum scales with the mean.

### Revised ordering for single-stream

1. **Prompt-lookup speculation.** 1.41x, output-identical, and it needs *no host state*,
   so it composes with the fused K-step loop as it stands. Unchanged from the earlier
   recommendation, and now measured on a real workload rather than replayed against the
   golden set.
2. **Grammar jump-ahead, region-switched** (`switch`: speculate the think block, hand the
   call to the grammar). 1.61x on passes and 1.24–1.30x after host cost, so it is **no
   longer blocked** on a device-side mask — that was the earlier conclusion and it was
   wrong. Ship `both` if serving batch < ~128, `switch` above. The validity result
   (40% -> 86% schema-valid) does not depend on the speed question at all.
3. **Device-side mask**, demoted from prerequisite to optimisation: it removes the
   round-trip and the O(B) term, taking the grammar arms to their full 1.61–1.66x.
4. **Fused mHC block**, unchanged — the only route to another order of magnitude.

### A KV-cache bug, fixed

`extract/bench_constrained.py` dropped one token from the KV cache before every
jump-forward: the emitted token was not written to `hist`, so the model conditioned on
mangled context (`"to_code":"EUR"` emitted, `"to_code":"UR"` in the cache). It survived
this long because the grammar forces most of the payload regardless, so only the cache was
wrong. Fixed; §11.5 records what moved (validity, not pass counts).

---

## ToolRAG, and whether a fixed tool prefix can be cached

Prompted by a like-for-like speed comparison against the shipped CPU binary, which turned
up something the decode-side work had been quietly assuming away: **the binary and this
port do not prefill the same prompt.** The binary retrieves a subset of the declared tools;
we stuff all ten schemas in and prefill 719 tokens. Its 413 ms TTFT at its self-reported
1,057 tok/s implies ~430 prompt tokens, which is what four or five of these schemas costs
— consistent with §14.4, though the binary never reports a token count.

### The comparison that surfaced it

Vendor: `./needle --serve`, warm, one request at a time, over the same 200 examples the
decoding arms use (§11). i5-12400, 6 cores. GPU: 4090, B=1, f32, the real 719-token tool
prompt (**not** `bench_serving`'s built-in 27-token question — that one prefills a
different request and its TTFT is not comparable).

| | vendor CPU binary | base CUDA, B=1 | `switch` arm, B=1 |
|---|---|---|---|
| TTFT | 413 ms | **7.7 ms** | 7.7 ms |
| prefill tok/s | 1,057 | 92,854 useful (95,049 padded) | — |
| decode tok/s, think | 430 | 552 | 702 |
| decode tok/s, call | 430 | 552 | 781 |
| decode tok/s, overall | 430 | 552 | 736 |
| **time to last token** | **486 ms** | **98.7 ms** | **76.5 ms** |

Vendor TTFT is measured, not derived: relaunched with `--max 1` and timed over 40
requests (412.9 ms mean, p10–p90 409–416), against 499.9 ms for the same 40 uncapped.
The `switch` column multiplies measured pass counts (n=200, CPU harness) by the measured
GPU step and host-cost model — neither the grammar nor speculation exists in the driver
yet, so it is a projection, and the model charges speculation nothing on the assumption
it lands device-side.

**TTFT is the whole story and decode is not.** The 4090 is 54x faster to first token and
1.3x faster per token; a 6-core i5 nearly keeps pace on the per-token axis because batch-1
decode here is launch-bound, not bandwidth-bound. The two deployments then sit on opposite
sides of the same request: 413 of the binary's 486 ms is prefill, while only 7.7 of our
98.7 ms is. Every decode-side lever in §11 attacks the 92% that is ours; none of them
would move the binary much.

### The retriever is already in our weights

Written up in `REVERSE_ENGINEERING_REPORT.md` §14. `contrastive_head` (`head0`) — four
probes attending over every layer's hidden state at every position, projected to 128-d
and L2-normalised — reproduces the binary's own `--tool-index` vectors to **0.970 mean
cosine**, and ranks the right tool into the top 3 for **99.5%** of the 200 benchmark
queries (97.5% top-1). The binary turns retrieval on at six declared tools and keeps
about four or five tools' worth of prompt.

### What it is worth here

Same query, same everything, only the number of tool schemas in the prompt changed
(719 → 291 tokens). `bench_serving` on both:

| | 10 tools | top-3 | |
|---|---|---|---|
| TTFT B=1 | 7.7 ms | 5.6 ms | |
| step B=1 | 1.81 ms | 1.73 ms | `max_len` 832 → 320 |
| e2e B=1 | 98.7 ms | 92.6 ms | **1.07x** |
| TTFT B=32 | 246.6 ms | 65.0 ms | 3.8x |
| aggregate B=32 | 6,281 tok/s | 10,981 tok/s | **1.75x** |

**At B=1 it roughly pays for itself and no more.** Retrieval costs one extra forward over
the query — ~4 ms at a 32-bucket — against ~6 ms saved. The 1.75x at B=32 is the result,
and note where it comes from: not prefill, but `max_len`, at ~0.027 ms per cache slot at
B=256. ToolRAG is open item 2 (right-size `max_len`) arriving by a different route.

B=256 OOMs on both prompts in the prefill graph, which is the score tensor open item 4
removes, not a ToolRAG property.

### It scales far past ten tools, if you retrieve wider rather than better

§14.7 grows the catalogue to ~930 with distractors that are never the right answer.
Top-1 decays (97.5% → 91.0% broad, → 86.5% sibling-heavy) and **top-10 does not**
(100% → 97.5% / 98.0%). The retriever keeps knowing which tools are relevant; it stops
being sure which single one is most relevant, and retrieval does not need that.

The consequence for this port is a free lunch that should be taken deliberately: top-10 of
a thousand tools is a ten-tool prompt, 719 tokens — **exactly what we prefill today with
no retrieval at all**. A 1,000-tool catalogue therefore costs the same prompt as the
current 10-tool one, at 97.5% coverage. Choose k by prompt budget, not by confidence.

What it costs on this card (`toolrag.py bench --n 1000`): 500 KB of index, a 12.2 s
one-time build, **5.01 ms per request** for the query embedding, and 0.031 ms to rank
1000. Only the 5 ms is on the critical path, and at B=1 it eats most of what ToolRAG
saves — it batches away, so this is another effect that argues for the batched regime.

Three things to build, in order:

1. **Pool on device.** `probe_pool` currently runs host-side, so `(B, T, 28, 512)` f32
   crosses PCIe per batch — ~470 MB at batch 32, `T=256`. Pooling in the graph drops that
   to `(B, 128)` and is most of the 12.2 ms/tool build cost and part of the 5 ms query.
2. **Canonical tool order**, so retrieval and prefix caching can coexist (above).
3. **Retention by token budget, not tool count** — the shipped engine's rule, and why not
   to copy it, is under §14.4.

The index is incrementally updatable, which is worth knowing before designing around it: a
tool's vector depends only on its own schema, so adding one is a single forward pass
appended to the file, with nothing else recomputed.

### Can we cache the tool prefix instead?

`run_forward.chat_prompt` builds
`<|im_start|>user\n<tools>…</tools>\n{query}<|im_end|>\n<|im_start|>assistant\n`, so for a
fixed tool set the leading ~690 tokens are byte-identical across every request. Checked
what would break exact reuse:

- **Attention** is causal with absolute RoPE, and the shipped path runs `kv_window=0`
  (`driver.py:69` → `decode_cfg`), so every `cfg.kv_window` guard is dead code. Prefix KV
  is position-correct and independent of the suffix.
- **Engram** looks back exactly `ENGRAM_CONV_TAPS(4) × max(orders)(3) = 12` tokens
  (`decode.py:152`), and it reads `hist`/`hist_valid`, which the driver already carries at
  full length. Restore those alongside the KV and the boundary is exact — a 12-token
  effect, nothing global.
- **mHC/Sinkhorn** is per-token, within-layer. No cross-token state.

So it is a slice-write into buffers the driver already owns. The limit is what it buys:
**TTFT only.** A cached prefix still occupies its cache slots, so the step does not move —
7.7 ms of 98.7 at B=1, about 7.8%, and nothing at all at batch.

### The vendor already does this, and it will not do both

`demo/README.md` establishes from the C API — independently, and while this section was
being written — that prefix reuse is not hypothetical in the shipped engine: `needle_init`
prefills the system prefix *and* the tool schemas and records `prefix_len`, and
`needle_reset` rewinds to it rather than tearing down. `needle_init` once, `needle_reset`
per request, is the whole technique.

The part that changes a recommendation is that **the engine will not run retrieval and
prefix caching together.** A per-query subset cannot be prefilled ahead of the query, so
at the six-tool threshold (§14.4) it drops caching outright:

| tools | `kv prefix` | ms/turn |
|---|---|---|
| 5 | 202 | **59.1** |
| 6 | 0 | **261.0** |

4.4x, for a schema 20% larger. The trigger is a hard count of six and **not** prompt size:
five verbose tools keep a 2,045-token cached prefix, eight tiny ones (~250 tokens) keep
none. Do not copy that policy — it fires hardest where retrieval helps least. If the port
gains a retention rule it should be a token budget.

That reframes the 486 ms/request measured above: it is the ten-tool number, which is the
*uncached* branch. The comparison at the top of this section
is therefore GPU-with-no-prefix-cache against CPU-with-no-prefix-cache — fair as far as it
goes, but neither side's best configuration.

**A port is not forced into this trade, and that is the opportunity.** The obstruction is
only that a tool's positions shift with whatever precedes it, so per-tool KV blocks do not
reuse across different retrieved sets — top-3-of-10 is 120 distinct prefixes. Impose a
canonical tool order and reuse the longest common prefix and both mechanisms compose: the
cache covers whatever the retrieved sets agree on, retrieval still shortens `max_len`. The
vendor's engine cannot express that because retrieval happens after `needle_init` has
already committed a prefix.

Until that exists, the split is **prefix caching for single-stream with a fixed tool set,
ToolRAG at batch.**

### Correction: the vendor decodes under a sliding window, we do not

The container header records `kv_window_train = 256` and this port ignores it
(`driver.py:69`, `kv_window=0`) — full attention over the whole prompt. The engine does
not: its debug line is `needle: kv prefix 185 + window 256`, which against `decode.py`'s
pairing of `kv_window` with `sink` (`:81-109`) reads as *pinned prefix as attention sink,
plus a 256-token sliding window*. That inference is from the log line and the reference's
shape, not from disassembly.

If it is right, the two systems compared at the top of this section are not doing the same
arithmetic per token, and our 552 tok/s against the binary's 430 is measured while
attending to more context than it does. It also means a 719-token tool block is mostly
outside the vendor's decode window regardless — one more reason retrieval is not optional
for it, and a reason to check whether `kv_window=0` is costing us anything before treating
the per-token gap as a kernel-quality result.

Run: `python3 extract/toolrag.py verify | rank --k 3 | probe`
