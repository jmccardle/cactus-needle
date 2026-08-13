"""Shape-stable greedy decode for Needle 2.

Everything downstream -- the parity gate, the throughput benchmarks, the later
scan-based rewrite -- drives the model through this, so they cannot drift apart.

Two disciplines are baked in, both of which produced fictitious speedups on Needle 1
when they were missing (GPU_NOTES.md:119-135):

  1. **Fixed shapes.** The prompt is right-padded to `pad_to` and the cache is a fixed
     `max_len`, so the prefill graph compiles once and the decode graph (S=1) compiles
     once. Without this every distinct prompt length recompiles a 27-layer graph.
  2. **No async-dispatch lies.** JAX dispatches asynchronously; a driver that never
     reads logits will queue work the timer never waits on. `greedy` reads argmax every
     step, and `time_steps` blocks explicitly.

Why right-padding the prefill is safe
-------------------------------------
Real tokens occupy slots `0..n-1`, pads `n..pad_to-1`. Attention is causal
(`decode.py:104-116`), so no real position can see a pad, and `key_valid` masks the pad
slots besides. The pad positions do write garbage into cache slots `n..pad_to-1`, but
generation at position `p` overwrites slot `p` before anything queries it, and slots
`> p` are masked by causality. Engram is fed `hist_valid`, so pad positions hash to
`ngram_ok = 0` and fetch zeros.

The logits we want are therefore at index `n-1`, not `-1`.
"""
import contextlib
import logging

import numpy as np

import jax
import jax.numpy as jnp

from needle.model import decode as nd

EOS_ID = 1


def _next_bucket(n, buckets):
    for b in buckets:
        if n <= b:
            return b
    raise ValueError(f"prompt of {n} tokens exceeds largest bucket {buckets[-1]}")


class Decoder:
    """Greedy decoder over a Needle 2 forward function.

    Parameters
    ----------
    forward : callable or None
        Anything with `_forward_cached`'s signature. None uses the reference.
        This is the seam the scan-based rewrite plugs into.
    chunk : int
        0 (default) dispatches one forward per token. `k>0` runs decode as fused
        `k`-step blocks -- see `_fused`. Same token IDs, ~1.85x faster at batch 1.
    dtype : jnp.dtype
        Weight dtype, and through `model.compute_dtype` the model's compute dtype.
        `bfloat16` requires `forward=model.forward_scan`; the reference forward hardcodes
        an f32 embedding cast and would write f32 keys into a bf16 cache.
    kv_dtype : jnp.dtype or None
        KV cache dtype; defaults to `dtype`. Separate only so the cache can be measured
        independently of the weights -- the two are the two halves of the memory traffic
        and they do not have to move together.
    """

    def __init__(self, params, config, *, max_len=320, pad_buckets=(64, 128, 256),
                 dtype=jnp.float32, kv_window=0, forward=None, donate=False,
                 chunk=0, kv_dtype=None):
        self.config = config
        self.max_len = int(max_len)
        self.pad_buckets = tuple(sorted(pad_buckets))
        self.dcfg = nd.decode_cfg(config, kv_window)
        self.params = jax.tree.map(lambda x: jnp.asarray(x, dtype), params)
        self.dtype = dtype
        self.kv_dtype = kv_dtype or dtype
        self.head_dim = config.d_model // config.num_heads
        # rope stays f32 whatever the compute dtype: `apply_rope` computes in the cos/sin
        # dtype and casts back on the way out, so this is a free f32 island.
        self.cos, self.sin = nd.precompute_rope_freqs(
            self.head_dim, self.max_len, config.rope_theta)
        # Donating the two cache arguments (positional 3 and 4) lets XLA write the new
        # cache over the old one instead of allocating a second copy. Worth ~2x peak
        # memory at large batch, and it keeps buffer addresses stable across steps --
        # which is what CUDA-graph capture needs (see GPU_PORT_NOTES.md: capture was a
        # 1.55x *regression* while the reference reallocated the cache every step).
        # Only safe when the caller does not reuse the arrays it passed in; `greedy`
        # and `time_batch` both rebind them from the return value.
        self.donate = bool(donate)
        self._forward = forward or nd._forward_cached
        self.fwd = jax.jit(self._forward, static_argnums=(1, 9),
                           donate_argnums=(3, 4) if donate else ())
        # `chunk > 0` runs decode as fused K-step blocks (see `_fused`). 0 = one
        # dispatch per token, the reference behaviour.
        self.chunk = int(chunk)
        self._fused_cache = {}

    def _empty_cache(self, batch=1):
        k, v = nd.init_kv_cache(self.config, batch, self.max_len)
        # `init_kv_cache` does `z = zeros(...); return z, z` -- the SAME array twice.
        # Harmless while both are read-only inputs, but donation then tries to donate one
        # buffer for two arguments and XLA rejects it ("Attempt to donate the same buffer
        # twice"). Give K and V their own storage.
        if self.donate and k is v:
            v = jnp.zeros_like(k)
        if k.dtype != self.kv_dtype:
            # `init_kv_cache` hardcodes f32. The cache is the largest single read at
            # batch (4.5 GB/step at B=256/max_len=320 in f32), so this is the line the
            # dtype stage exists for.
            k, v = jnp.zeros(k.shape, self.kv_dtype), jnp.zeros(v.shape, self.kv_dtype)
        return k, v

    def _fused(self, k):
        """`k` decode steps inside one jit, compiled once per `k`.

        Measured (batch 1, RTX 4090): the per-token dispatch path -- not the model --
        was half the step. 4.93 ms/token broke down as 1.03 ms of host->device transfer
        for the three bookkeeping arrays, 1.37 ms of per-step host round-trip, and only
        2.42 ms of GPU work. Folding the bookkeeping into `dynamic_update_slice` on
        device-resident carries and running K steps per dispatch removes both: 3.85 ->
        2.08 ms/token, 1.85x, with no change to the arithmetic.

        Greedy is what makes this legal: the next token is `argmax` of the current
        logits, so the whole dependency chain is expressible on device and the host
        never needs to see a token to produce the next one. Sampling would need the RNG
        inside the scan; constrained decoding would need the grammar mask, which is host
        state -- neither is covered here.

        EOS cannot break a `lax.scan`, so `_greedy_fused` overruns to the end of the
        block and truncates on the host. The waste is bounded by `k` tokens.
        """
        fn = self._fused_cache.get(k)
        if fn is not None:
            return fn

        fwd, dcfg = self._forward, self.dcfg

        def multi(params, kc, vc, tok, pos, cos, sin, kvalid, hist, hv):
            z = jnp.asarray(0, jnp.int32)
            one = jnp.ones((tok.shape[0], 1), bool)

            def body(carry, _):
                tok, kc, vc, pos, kvalid, hist, hv = carry
                # Same bookkeeping the Python loop does, one step ahead of the forward:
                # slot `pos` holds the token about to be fed.
                hist = jax.lax.dynamic_update_slice(hist, tok, (z, pos))
                hv = jax.lax.dynamic_update_slice(hv, one, (z, pos))
                kvalid = jax.lax.dynamic_update_slice(kvalid, one, (z, pos))
                logits, kc, vc = fwd(params, dcfg, tok, kc, vc, pos, cos, sin,
                                     key_valid=kvalid, hist=hist, hist_valid=hv)
                nxt = jnp.argmax(logits[:, -1], axis=-1).astype(jnp.int32)[:, None]
                return (nxt, kc, vc, pos + 1, kvalid, hist, hv), nxt[:, 0]

            carry, out = jax.lax.scan(
                body, (tok, kc, vc, pos, kvalid, hist, hv), None, length=k)
            tok, kc, vc, pos, kvalid, hist, hv = carry
            return out, tok, kc, vc, pos, kvalid, hist, hv

        fn = jax.jit(multi, donate_argnums=(1, 2) if self.donate else ())
        self._fused_cache[k] = fn
        return fn

    def _prefill(self, ids, batch=1):
        """Right-padded prefill.

        Returns `(logits, kc, vc, hist, hv, kvalid)` with the caches on device and the
        three bookkeeping arrays as host numpy -- the per-step path mutates them in
        place, the fused path uploads them once.
        """
        n = len(ids)
        pad_to = _next_bucket(n, self.pad_buckets)
        kc, vc = self._empty_cache(batch)
        hist = np.zeros((batch, self.max_len), np.int32)
        hv = np.zeros((batch, self.max_len), bool)
        kvalid = np.zeros((batch, self.max_len), bool)
        hist[:, :n] = ids
        hv[:, :n] = True
        kvalid[:, :n] = True

        padded = np.tile(np.asarray(ids + [0] * (pad_to - n), np.int32), (batch, 1))
        logits, kc, vc = self.fwd(
            self.params, self.dcfg, jnp.asarray(padded), kc, vc,
            jnp.asarray(0, jnp.int32), self.cos, self.sin, jnp.asarray(kvalid),
            hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
        return logits, kc, vc, hist, hv, kvalid

    def greedy(self, prompt_ids, max_new=96):
        """Greedy decode. Returns the generated token ids (EOS included if emitted).

        Dispatches to the fused K-step path when the decoder was built with `chunk>0`.
        Both paths produce identical IDs -- `golden.py --chunk` gates that.
        """
        ids = list(prompt_ids)
        n = len(ids)
        if n + max_new >= self.max_len:
            raise ValueError(
                f"prompt {n} + max_new {max_new} does not fit max_len {self.max_len}")
        if self.chunk:
            return self._greedy_fused(ids, max_new)

        logits, kc, vc, hist, hv, kvalid = self._prefill(ids)
        nxt = int(jnp.argmax(logits[0, n - 1]))          # NOT [-1]: pads follow

        out, pos = [nxt], n
        for _ in range(max_new - 1):
            if nxt == EOS_ID:
                break
            hist[0, pos] = nxt
            hv[0, pos] = True
            kvalid[0, pos] = True
            logits, kc, vc = self.fwd(
                self.params, self.dcfg, jnp.asarray([[nxt]], jnp.int32), kc, vc,
                jnp.asarray(pos, jnp.int32), self.cos, self.sin, jnp.asarray(kvalid),
                hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
            pos += 1
            nxt = int(jnp.argmax(logits[0, -1]))
            out.append(nxt)
        return out

    def _greedy_fused(self, ids, max_new):
        """`greedy` with the decode loop run as fused blocks of `self.chunk` steps.

        Block sizes are `[chunk]*q + [r]`, so at most two graphs compile no matter how
        many prompts are decoded -- `r = (max_new-1) % chunk` does not depend on the
        prompt. Truncating the last block instead of overrunning it also keeps `pos`
        inside `max_len`, which the caller already checked for the untruncated length.
        """
        n = len(ids)
        logits, kc, vc, hist, hv, kvalid = self._prefill(ids)
        dh, dv, dk = jnp.asarray(hist), jnp.asarray(hv), jnp.asarray(kvalid)
        nxt = int(jnp.argmax(logits[0, n - 1]))
        out = [nxt]
        if nxt == EOS_ID:
            return out

        remaining = max_new - 1
        tok = jnp.asarray([[nxt]], jnp.int32)
        pos = jnp.asarray(n, jnp.int32)
        while remaining > 0:
            k = min(self.chunk, remaining)
            blk, tok, kc, vc, pos, dk, dh, dv = self._fused(k)(
                self.params, kc, vc, tok, pos, self.cos, self.sin, dk, dh, dv)
            toks = np.asarray(blk)[:, 0].tolist()      # blk is (k, B); this path is B=1
            if EOS_ID in toks:                     # scan cannot break; truncate here
                out.extend(toks[:toks.index(EOS_ID) + 1])
                return out
            out.extend(toks)
            remaining -= k
        return out

    def greedy_trace(self, prompt_ids, max_new=96):
        """Like `greedy`, but also returns the top-2 logit gap at each step.

        A divergence where the gap is ~0 is a near-tie that a different reduction order
        can legitimately flip (XLA's CPU and GPU backends do differ here). A divergence
        at a wide gap is a bug. The gate needs to tell those apart.
        """
        ids = list(prompt_ids)
        n = len(ids)
        pad_to = _next_bucket(n, self.pad_buckets)
        kc, vc = self._empty_cache()
        hist = np.zeros((1, self.max_len), np.int32)
        hv = np.zeros((1, self.max_len), bool)
        kvalid = np.zeros((1, self.max_len), bool)
        hist[0, :n] = ids
        hv[0, :n] = True
        kvalid[0, :n] = True

        def top2gap(row):
            a = np.sort(np.asarray(row, np.float64))[-2:]
            denom = max(abs(a[1]), 1e-9)
            return float((a[1] - a[0]) / denom)

        padded = ids + [0] * (pad_to - n)
        logits, kc, vc = self.fwd(
            self.params, self.dcfg, jnp.asarray([padded], jnp.int32), kc, vc,
            jnp.asarray(0, jnp.int32), self.cos, self.sin, jnp.asarray(kvalid),
            hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
        row = logits[0, n - 1]
        nxt = int(jnp.argmax(row))
        out, gaps, pos = [nxt], [top2gap(row)], n

        for _ in range(max_new - 1):
            if nxt == EOS_ID:
                break
            hist[0, pos] = nxt
            hv[0, pos] = True
            kvalid[0, pos] = True
            logits, kc, vc = self.fwd(
                self.params, self.dcfg, jnp.asarray([[nxt]], jnp.int32), kc, vc,
                jnp.asarray(pos, jnp.int32), self.cos, self.sin, jnp.asarray(kvalid),
                hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
            pos += 1
            row = logits[0, -1]
            nxt = int(jnp.argmax(row))
            out.append(nxt)
            gaps.append(top2gap(row))
        return out, gaps

    def time_batch(self, prompt_ids, batch, gen_steps=32, warm=3):
        """Batched decode throughput at a fixed position. Returns a metrics dict.

        Decodes `batch` copies of one prompt in lockstep with an on-device argmax, so no
        host sync per step beyond the one `block_until_ready`. Reports *issued* tok/s --
        every stream runs the full `gen_steps`, which is the honest number for a
        fixed-`scan_len` driver. Useful (post-EOS) tok/s needs real prompts; see
        `bench_gpu_batched.py`.
        """
        import time

        ids = list(prompt_ids)
        n = len(ids)
        pad_to = _next_bucket(n, self.pad_buckets)
        padded = np.tile(np.asarray(ids + [0] * (pad_to - n), np.int32), (batch, 1))

        kc, vc = self._empty_cache(batch)
        hist = np.zeros((batch, self.max_len), np.int32)
        hv = np.zeros((batch, self.max_len), bool)
        kvalid = np.zeros((batch, self.max_len), bool)
        hist[:, :n] = np.asarray(ids, np.int32)
        hv[:, :n] = True
        kvalid[:, :n] = True

        t0 = time.perf_counter()
        out = self.fwd(self.params, self.dcfg, jnp.asarray(padded), kc, vc,
                       jnp.asarray(0, jnp.int32), self.cos, self.sin,
                       jnp.asarray(kvalid), hist=jnp.asarray(hist),
                       hist_valid=jnp.asarray(hv))
        jax.block_until_ready(out)
        prefill_s = time.perf_counter() - t0
        _, kc, vc = out

        if self.chunk:
            return self._time_batch_fused(n, batch, kc, vc, hist, hv, kvalid,
                                          prefill_s, gen_steps, warm)

        tok = jnp.full((batch, 1), 24, jnp.int32)
        lat, pos = [], n
        with contextlib.ExitStack() as stack:
            guard = _CompileGuard(stack, warm)
            for i in range(warm + gen_steps):
                guard.tick(i)
                hist[:, pos] = 24
                hv[:, pos] = True
                kvalid[:, pos] = True
                t0 = time.perf_counter()
                logits, kc, vc = self.fwd(
                    self.params, self.dcfg, tok, kc, vc, jnp.asarray(pos, jnp.int32),
                    self.cos, self.sin, jnp.asarray(kvalid),
                    hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
                nxt = jnp.argmax(logits[:, -1], axis=-1)      # on-device, no host sync
                nxt.block_until_ready()
                lat.append(time.perf_counter() - t0)
                pos += 1
                if pos >= self.max_len - 1:
                    pos = n
        guard.check(f"decode B={batch}")
        step_ms = float(np.median(lat[warm:])) * 1000
        return {
            "batch": batch,
            "prefill_s": prefill_s,
            "step_ms_median": step_ms,
            "step_ms_p90": float(np.percentile(lat[warm:], 90)) * 1000,
            "agg_tok_s": batch / (step_ms / 1000),
            "per_stream_tok_s": 1.0 / (step_ms / 1000),
            "peak_gpu_mb": peak_gpu_mb(),
        }

    def _time_batch_fused(self, n, batch, kc, vc, hist, hv, kvalid,
                          prefill_s, gen_steps, warm):
        """`time_batch` with decode run as fused `self.chunk`-step blocks.

        Per-block wall clock divided by `chunk`, so the reported step ms stays
        comparable with the unfused row. Blocks are timed whole because that is the
        unit the host actually dispatches -- there is no per-token boundary to measure.
        """
        import time

        k = self.chunk
        fused = self._fused(k)
        dh, dv, dk = jnp.asarray(hist), jnp.asarray(hv), jnp.asarray(kvalid)
        tok = jnp.full((batch, 1), 24, jnp.int32)
        pos0 = jnp.asarray(n, jnp.int32)

        lat = []
        nwarm = max(2, warm // k + 1)
        with contextlib.ExitStack() as stack:
            guard = _CompileGuard(stack, nwarm)
            for i in range(nwarm + max(1, gen_steps // k)):
                guard.tick(i)
                t0 = time.perf_counter()
                out = fused(self.params, kc, vc, tok, pos0, self.cos, self.sin,
                            dk, dh, dv)
                jax.block_until_ready(out[0])
                lat.append((time.perf_counter() - t0) / k)
                if not self.donate:
                    _, _, kc, vc = out[:4]
                else:
                    kc, vc = self._empty_cache(batch)   # donated buffers are dead
        guard.check(f"fused decode B={batch} chunk={k}")
        step_ms = float(np.median(lat[nwarm:])) * 1000
        return {
            "batch": batch,
            "chunk": k,
            "prefill_s": prefill_s,
            "step_ms_median": step_ms,
            "step_ms_p90": float(np.percentile(lat[nwarm:], 90)) * 1000,
            "agg_tok_s": batch / (step_ms / 1000),
            "per_stream_tok_s": 1.0 / (step_ms / 1000),
            "peak_gpu_mb": peak_gpu_mb(),
        }

    def time_steps(self, prompt_ids, warm=3, steps=20):
        """Median ms per decode step at a fixed position, shapes held constant.

        Feeds a constant token so the measurement is of the step, not of what the model
        chooses to say. Blocks on the logits each step -- see the async-dispatch note.
        """
        import time

        ids = list(prompt_ids)
        n = len(ids)
        pad_to = _next_bucket(n, self.pad_buckets)
        kc, vc = self._empty_cache()
        hist = np.zeros((1, self.max_len), np.int32)
        hv = np.zeros((1, self.max_len), bool)
        kvalid = np.zeros((1, self.max_len), bool)
        hist[0, :n] = ids
        hv[0, :n] = True
        kvalid[0, :n] = True

        padded = ids + [0] * (pad_to - n)
        t0 = time.perf_counter()
        out = self.fwd(self.params, self.dcfg, jnp.asarray([padded], jnp.int32), kc, vc,
                       jnp.asarray(0, jnp.int32), self.cos, self.sin,
                       jnp.asarray(kvalid), hist=jnp.asarray(hist),
                       hist_valid=jnp.asarray(hv))

        jax.block_until_ready(out)
        prefill_cold_s = time.perf_counter() - t0
        _, kc, vc = out

        lat, pos = [], n
        with contextlib.ExitStack() as stack:
            guard = _CompileGuard(stack, warm)
            for i in range(warm + steps):
                guard.tick(i)
                hist[0, pos] = 24
                hv[0, pos] = True
                kvalid[0, pos] = True
                t0 = time.perf_counter()
                logits, kc, vc = self.fwd(
                    self.params, self.dcfg, jnp.asarray([[24]], jnp.int32), kc, vc,
                    jnp.asarray(pos, jnp.int32), self.cos, self.sin,
                    jnp.asarray(kvalid),
                    hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
                logits.block_until_ready()
                lat.append(time.perf_counter() - t0)
                pos += 1
                if pos >= self.max_len - 1:
                    pos = n
        guard.check("time_steps B=1")
        return {
            "prefill_cold_s": prefill_cold_s,
            "step_ms_median": float(np.median(lat[warm:])) * 1000,
            "step_ms_p90": float(np.percentile(lat[warm:], 90)) * 1000,
        }


def peak_gpu_mb():
    try:
        s = jax.devices()[0].memory_stats()
        return s.get("peak_bytes_in_use", s.get("bytes_in_use", 0)) / 1e6
    except Exception:
        return float("nan")


@contextlib.contextmanager
def compile_watch():
    """Count XLA compilations inside the block. Yields the list; check it after.

    This is the plan's named guard against the first of the two bugs
    `GPU_NOTES.md:119-135` records, both of which produced *fictitious* Needle 1
    speedups: a timed region that silently retraces is timing the compiler, not the
    model, and it fails in the flattering direction, so nothing about the number looks
    wrong. Shape-polymorphic prompts and an unpinned `max_len` are the usual causes.

    `jax.log_compiles()` emits one `Finished XLA compilation of ...` record per
    compilation on the `jax` logger. Counting them turns "we hope it was warm" into an
    assertion a benchmark row can fail on:

        with compile_watch() as compiles:
            ... timed steps ...
        if compiles:
            raise SystemExit(f"{len(compiles)} compile(s) inside the timed region")

    Two caveats worth knowing before you wire this into a new harness:

    - Wrap the *timed* region only, never warmup -- the first call must compile, and a
      watcher around it would fail every row for doing its job.
    - Host-side array creation counts. `jnp.ones(...)` inside the block compiles a
      `broadcast_in_dim`, which is a real compilation in a real timed region, so this
      is a true positive, not handler noise. Hoist those allocations out.
    """
    seen = []

    class _Counter(logging.Handler):
        def emit(self, record):
            msg = record.getMessage()
            if "Finished XLA compilation of" in msg:
                seen.append(msg)

    handler = _Counter()
    # The `jax` root logger only -- records propagate up from `jax._src.dispatch`, so
    # attaching to both would double-count every compile.
    log = logging.getLogger("jax")
    log.addHandler(handler)
    try:
        with jax.log_compiles():
            yield seen
    finally:
        log.removeHandler(handler)


class _CompileGuard:
    """`compile_watch` for a loop that interleaves warmup and measured iterations.

    All three timed loops below run `for i in range(warm + steps)` and take the median
    of `lat[warm:]`, so the watcher cannot just wrap the loop -- the warmup iterations
    are *supposed* to compile. This opens it on the iteration where measurement starts
    and lets the caller's `ExitStack` close it.

    `check` raises rather than returning a flag: a compile inside the timed region
    means the row measured the compiler, and there is no useful number to report.
    """

    def __init__(self, stack, warm):
        self.stack, self.warm, self.seen = stack, warm, None

    def tick(self, i):
        if i == self.warm:
            self.seen = self.stack.enter_context(compile_watch())

    def check(self, label):
        n = len(self.seen or ())
        if n:
            raise RuntimeError(
                f"{label}: {n} XLA compilation(s) inside the timed region -- the row "
                f"timed the compiler, not the model. Usual cause is a shape that "
                f"varies across iterations (prompt pad, max_len, batch).")
