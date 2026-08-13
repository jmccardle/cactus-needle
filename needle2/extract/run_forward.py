"""Drive the extracted Needle-2 weights through upstream/v2's reference forward pass.

This is the end-to-end validation the report listed as the last open item: if the
weights, the tensor->role map, and the CQ codec are all correct, greedy decode
here must reproduce the shipped binary's output token-for-token.

Usage:
    python run_forward.py "What is the capital of France?" [--max 32]
"""
import argparse
import pathlib
import struct
import sys

import numpy as np

import v2ref  # noqa: F401  -- side effect: puts upstream/v2 on sys.path

import jax
import jax.numpy as jnp

import build_params
from needle.model import decode as nd
from needle.model.export import parse_tokenizer_blob, RefTokenizer

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
EOS_ID = 1


def chat_prompt(query, system=None):
    pre = f"{IM_START}system\n{system}{IM_END}\n" if system else ""
    return pre + f"{IM_START}user\n{query}{IM_END}\n{IM_START}assistant\n"


# The shipped binary carries the weight blob in .rodata. Resolve it relative to this
# file, not the cwd, so callers can run from anywhere (e.g. `-m needle2.gpu.golden`).
DEFAULT_CONTAINER = str(pathlib.Path(__file__).resolve().parent.parent / "needle")


def load_all(path=None):
    c = build_params.load_container(path or DEFAULT_CONTAINER)
    params, cfg, T = build_params.build(c)
    tok = RefTokenizer(parse_tokenizer_blob(T["tokenizer"]))
    config = build_params.make_config(cfg)
    return params, config, cfg, tok


def greedy(params, config, tok, prompt, max_new=32, kv_window=0, verbose=True):
    params = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), params)
    dcfg = nd.decode_cfg(config, kv_window)
    ids = tok.encode(prompt)
    n_prompt = len(ids)
    max_len = n_prompt + max_new + 8

    cos, sin = nd.precompute_rope_freqs(
        config.d_model // config.num_heads, max_len, config.rope_theta)
    kc, vc = nd.init_kv_cache(config, 1, max_len)

    hist = np.zeros((1, max_len), np.int32)
    hist[0, :n_prompt] = ids
    hv = np.zeros((1, max_len), bool)
    hv[0, :n_prompt] = True

    toks = jnp.asarray([ids], jnp.int32)
    logits, kc, vc = nd._forward_cached(
        params, dcfg, toks, kc, vc, jnp.asarray(0, jnp.int32), cos, sin,
        hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
    nxt = int(jnp.argmax(logits[0, -1]))
    first_logits = np.asarray(logits[0, -1])

    out = [nxt]
    pos = n_prompt
    for _ in range(max_new - 1):
        if nxt == EOS_ID:
            break
        hist[0, pos] = nxt
        hv[0, pos] = True
        logits, kc, vc = nd._forward_cached(
            params, dcfg, jnp.asarray([[nxt]], jnp.int32), kc, vc,
            jnp.asarray(pos, jnp.int32), cos, sin,
            hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))
        pos += 1
        nxt = int(jnp.argmax(logits[0, -1]))
        out.append(nxt)
    return out, first_logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?", default="What is the capital of France?")
    ap.add_argument("--max", type=int, default=32)
    ap.add_argument("--system", default=None)
    ap.add_argument("--raw", action="store_true", help="feed the query verbatim, no chat template")
    a = ap.parse_args()

    params, config, cfg, tok = load_all()
    prompt = a.query if a.raw else chat_prompt(a.query, a.system)
    ids = tok.encode(prompt)
    print(f"prompt      : {prompt!r}")
    print(f"prompt ids  : {ids}")
    print(f"n_prompt    : {len(ids)}\n")

    out, lg = greedy(params, config, tok, prompt, a.max)
    print(f"top-5 first : {np.argsort(-lg)[:5].tolist()}  "
          f"logits {np.sort(lg)[::-1][:5].round(3).tolist()}")
    print(f"out ids     : {out}")
    print(f"out text    : {tok.decode([t for t in out if t != EOS_ID])!r}")


if __name__ == "__main__":
    main()
