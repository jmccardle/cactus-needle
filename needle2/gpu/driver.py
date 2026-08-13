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
    """

    def __init__(self, params, config, *, max_len=320, pad_buckets=(64, 128, 256),
                 dtype=jnp.float32, kv_window=0, forward=None, donate=False):
        self.config = config
        self.max_len = int(max_len)
        self.pad_buckets = tuple(sorted(pad_buckets))
        self.dcfg = nd.decode_cfg(config, kv_window)
        self.params = jax.tree.map(lambda x: jnp.asarray(x, dtype), params)
        self.head_dim = config.d_model // config.num_heads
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
        self.fwd = jax.jit(forward or nd._forward_cached, static_argnums=(1, 9),
                           donate_argnums=(3, 4) if donate else ())

    def _empty_cache(self, batch=1):
        k, v = nd.init_kv_cache(self.config, batch, self.max_len)
        # `init_kv_cache` does `z = zeros(...); return z, z` -- the SAME array twice.
        # Harmless while both are read-only inputs, but donation then tries to donate one
        # buffer for two arguments and XLA rejects it ("Attempt to donate the same buffer
        # twice"). Give K and V their own storage.
        if self.donate and k is v:
            v = jnp.zeros_like(k)
        return k, v

    def greedy(self, prompt_ids, max_new=96):
        """Greedy decode. Returns the generated token ids (EOS included if emitted)."""
        ids = list(prompt_ids)
        n = len(ids)
        pad_to = _next_bucket(n, self.pad_buckets)
        if n + max_new >= self.max_len:
            raise ValueError(
                f"prompt {n} + max_new {max_new} does not fit max_len {self.max_len}")

        kc, vc = self._empty_cache()
        hist = np.zeros((1, self.max_len), np.int32)
        hv = np.zeros((1, self.max_len), bool)
        kvalid = np.zeros((1, self.max_len), bool)
        hist[0, :n] = ids
        hv[0, :n] = True
        kvalid[0, :n] = True

        padded = ids + [0] * (pad_to - n)
        logits, kc, vc = self.fwd(
            self.params, self.dcfg, jnp.asarray([padded], jnp.int32), kc, vc,
            jnp.asarray(0, jnp.int32), self.cos, self.sin, jnp.asarray(kvalid),
            hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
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

        tok = jnp.full((batch, 1), 24, jnp.int32)
        lat, pos = [], n
        for i in range(warm + gen_steps):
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
        for i in range(warm + steps):
            hist[0, pos] = 24
            hv[0, pos] = True
            kvalid[0, pos] = True
            t0 = time.perf_counter()
            logits, kc, vc = self.fwd(
                self.params, self.dcfg, jnp.asarray([[24]], jnp.int32), kc, vc,
                jnp.asarray(pos, jnp.int32), self.cos, self.sin, jnp.asarray(kvalid),
                hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
            logits.block_until_ready()
            lat.append(time.perf_counter() - t0)
            pos += 1
            if pos >= self.max_len - 1:
                pos = n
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
