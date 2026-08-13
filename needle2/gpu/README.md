# `needle2/gpu` — the CUDA port

The port itself is three files. Everything else answers one question and prints a table.

Measurements and their reasoning live in `../GPU_PORT_NOTES.md`; start at its "Current
state" section. This file is the map from *question* to *module*.

Every GPU entry point runs through `../extract/gpu.sh`, which fixes the `LD_LIBRARY_PATH`
trap (`GPU_NOTES.md:23-44`) and exports `JAX_PLATFORMS=cuda`. **That export is
unconditional**, so anything wanting the CPU backend must bypass the wrapper:

```bash
JAX_PLATFORMS=cpu /storage/needle-e1/repo/.venv/bin/python -m needle2.gpu.golden build
```

## The port

| module | what it is |
|---|---|
| `model.py` | The forward pass: `lax.scan` over 27 layers, single-array KV carry, dtype policy, Pallas Sinkhorn switch (`NEEDLE2_SINKHORN=xla` to disable). Not a fork of upstream — upstream stays the oracle. |
| `driver.py` | `Decoder`: prefill, decode, pad buckets, the fused K-step loop (`chunk=K`), timing helpers, `compile_watch`. |
| `kernels.py` | Pallas-Triton kernels. Currently the fused Sinkhorn. Select Triton via `pallas.triton.CompilerParams` — the default lowering is Mosaic GPU and emits Hopper TMA that is dead on SM 8.9. |

## Correctness

| module | question it answers |
|---|---|
| `golden.py` | *Does this configuration reproduce the reference token-for-token?* The gate: 24 prompts, greedy, `max_new=96`, committed token IDs, per-backend. `build` once, `check` every change. |
| `batch_invariance.py` | *Does a row's output depend on what else is in the batch?* Heterogeneous batches are the load-bearing case; homogeneous ones have a blind spot (a row reading row 0's cache still looks right). Exact at 8, 64 and 256 rows. |
| `compare_outputs.py` | *Does a near-tie change what the model actually says?* 48 prompts, `max_new=256`, compared at the extracted-tool-call level. Use this, not the gate, to decide a kernel — and always run the same-arm control. |
| `diag_divergence.py` | *Why did that case fail?* First-divergence step, both token IDs, and the top-2 logit gap that separates a near-tie from a bug. |
| `test_scan.py` | Scan forward vs the reference forward, small and fast. |

## Performance

| module | question it answers |
|---|---|
| `bench_serving.py` | **The headline table.** TTFT, prefill, decode, e2e — one process, one prompt, one `max_len`, so the columns can be read across. Prefer this to the two below when quoting numbers. |
| `bench_batched.py` | Batch sweep across forward arms; where arm-vs-arm decode work happens. |
| `bench_prefill.py` | Prefill alone, including the padded-vs-useful split that a short prompt hides. |
| `probe_b1.py` | Where the batch-1 step goes, per component. |
| `ablate_gpu.py` | What each block is worth, by removing it. Answers ceilings ("if this were free, what would we gain") rather than costs. |
| `useful_tokens.py` | Issued vs useful tok/s from the golden set's empirical lengths. No GPU needed. |
| `spec_lookup.py` | Prompt-lookup speculative decoding: acceptance rate offline, verify cost on device. |

## Two things that will bite

**Compare arms in one process.** XLA autotunes per process; that alone moves the 24-case
gate by ±2. The `reference` arm has been observed scoring 23/24 against a golden set it
generated itself on the same GPU minutes earlier. Cross-process arm comparisons are not
evidence.

**`compile_watch` guards the benchmarks, and you should use it.** A timed region that
silently retraces measures the compiler and fails in the *flattering* direction — this
produced fictitious Needle 1 speedups (`GPU_NOTES.md:119-135`). `driver.time_batch`,
`driver.time_steps` and `bench_serving` all raise if a compile fires after warmup. Wrap the
timed region only, and hoist array creation out of it: `jnp.ones(...)` inside the block is
a real compile in a real timed region, and will be counted.
