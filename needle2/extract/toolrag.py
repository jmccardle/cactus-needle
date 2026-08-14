"""ToolRAG: the shipped binary's tool retriever, reproduced from the extracted weights.

The binary's `--tool-index` flag ("file holding this tool set's embeddings, reused when
the schemas match") is the visible half of a retrieval step that shortens the prompt
before decoding starts. The other half is already in our weights: §9.4 identified
tensors #398-#400 as `contrastive_head.{probes,proj,bias}` and this module shows that
head *is* the tool embedder, to 0.97 cosine against the binary's own index file.

The mechanism, from `architecture.py:421` (`probe_pool`) rather than from disassembly:

  1. one forward pass over the text, collecting **every layer's** hidden state --
     `hidden_cells` stacks `x0` plus all 27 block outputs, so T tokens give T x 28
     cells of width `d_model`;
  2. four learned probes attend over all T x 28 cells at once (softmax over the
     flattened token-and-layer axis, scaled by `1/sqrt(d_model)`), giving 4 x 512;
  3. `Dense(128)` on the concatenation, then L2 normalise.

Pooling across *depth* as well as position is the unusual part, and it is why this
cannot be replaced by reading the final hidden state.

Retrieval itself is cosine over the 128-d unit vectors. Tool vectors are computed once
and cached in the index file; only the query is embedded per request.

What the index file is (`TCAC`, little-endian):

    0x00  4  magic 'TCAC'
    0x04  4  version (2)
    0x08  4  dim (128)
    0x0C  4  count
    0x10  8  schema fingerprint -- changes with the tool set, this is the "when the
             schemas match" check; not reproduced here, we only read past it
    0x18     count x dim f32, L2-normalised, in declaration order

Usage:
    python3 toolrag.py verify [--index PATH]     # our vectors vs the binary's
    python3 toolrag.py rank [--k 3] [--out P]    # retrieval accuracy, 200 examples
    python3 toolrag.py probe                     # when the binary turns retrieval on
"""
import argparse
import json
import math
import pathlib
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

MAGIC = b"TCAC"
PROBE_SCALE_DIM = "d_model"          # probe_pool divides by sqrt(cells.shape[-1])


def read_index(path):
    """Parse a `--tool-index` file. Returns `(vectors, meta)`."""
    b = pathlib.Path(path).read_bytes()
    if b[:4] != MAGIC:
        raise ValueError(f"{path}: not a TCAC index (magic={b[:4]!r})")
    ver, dim, n = struct.unpack("<3I", b[4:16])
    v = np.frombuffer(b[24:24 + n * dim * 4], np.float32).reshape(n, dim)
    return v, {"version": ver, "dim": dim, "count": n, "fingerprint": b[16:24].hex()}


class ToolEmbedder:
    """`contrastive_head` over the reference forward pass.

    Inputs are padded to one of a few fixed lengths so the traced forward is compiled
    once per bucket rather than once per string -- tool schemas and queries differ in
    length by an order of magnitude and would otherwise retrace on every call.
    """

    BUCKETS = (64, 128, 256, 512)

    def __init__(self, params=None, config=None, tok=None):
        import jax
        import jax.numpy as jnp
        import run_forward
        from needle.model import architecture as arch

        if params is None:
            params, config, _cfg, tok = run_forward.load_all()
        self._jnp = jnp
        self.tok = tok
        self.params = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), params)
        model = arch.SimpleAttentionNetwork(config=config)
        self._cells = jax.jit(lambda p, t: model.apply(
            {"params": p}, t, method=arch.SimpleAttentionNetwork.hidden_cells))
        head = self.params["contrastive_head"]
        self.probes = np.asarray(head["probes"], np.float32)          # (4, d_model)
        self.proj = np.asarray(head["proj"]["kernel"], np.float32)    # (4*d_model, 128)

    def _bucket(self, n):
        for b in self.BUCKETS:
            if n <= b:
                return b
        return self.BUCKETS[-1]                  # truncate rather than recompile

    def embed(self, text):
        """One L2-normalised 128-d vector for `text`."""
        enc = self.tok.encode(text)
        ids = list(enc.ids if hasattr(enc, "ids") else enc)
        pad = self._bucket(len(ids))
        ids = ids[:pad] + [0] * max(0, pad - len(ids))
        c = np.asarray(self._cells(self.params, self._jnp.asarray([ids], "int32")),
                       np.float32)[0]                                 # (T, L, d)
        t, L, d = c.shape
        flat = c.reshape(t * L, d)
        s = (flat @ self.probes.T) / math.sqrt(d)
        w = np.exp(s - s.max(0, keepdims=True))
        w /= w.sum(0, keepdims=True)
        p = (w.T @ flat).reshape(-1) @ self.proj
        return p / np.linalg.norm(p)

    def embed_tool(self, tool):
        """The serialisation the binary embeds: the single tool object, compact JSON.

        Determined by search, not by disassembly -- compact JSON reaches 0.97 cosine
        against the shipped index while spaced JSON, `name: description` and the
        description alone all sit near 0.70. See `verify`.
        """
        return self.embed(json.dumps(tool, separators=(",", ":")))


def retrieve(qvec, tool_vecs, k):
    """Indices of the `k` nearest tools, best first. Vectors are unit, so dot == cosine."""
    return list(np.argsort(-(tool_vecs @ qvec))[:k])


def _verify(a):
    """Do our vectors match the ones the binary wrote for the same tool set?"""
    import tools_spec2 as ts

    v, meta = read_index(a.index)
    tools = ts.tools_for_prompt() if a.tools is None else json.load(open(a.tools))
    print(f"index {a.index}: {meta}")
    if len(tools) != meta["count"]:
        sys.exit(f"tool set has {len(tools)} entries, index has {meta['count']}")

    emb = ToolEmbedder()
    # Candidate serialisations. Only the first is close; the rest are kept because a
    # near-miss is the evidence that the first one is not a coincidence.
    cands = {
        "json_compact": lambda t: json.dumps(t, separators=(",", ":")),
        "json_spaced": lambda t: json.dumps(t),
        "name_desc": lambda t: f"{t['name']}: {t['description']}",
        "desc": lambda t: t["description"],
        "name": lambda t: t["name"],
    }
    best = None
    for name, fn in cands.items():
        sims = [float(emb.embed(fn(t)) @ v[i]) for i, t in enumerate(tools)]
        print(f"  {name:<13} mean cos {np.mean(sims):+.4f}  "
              f"min {np.min(sims):+.4f}  max {np.max(sims):+.4f}")
        if best is None or np.mean(sims) > np.mean(best[1]):
            best = (name, sims)
    print(f"\nbest: {best[0]}, mean {np.mean(best[1]):.4f}")
    print("The residual is consistent with the binary running W2A8 against our f32; "
          "that was not separately confirmed.")


def _rank(a):
    """Retrieval accuracy on the same 200 examples the decoding arms use."""
    import tools_spec2 as ts

    tools = ts.tools_for_prompt()
    names = [t["name"] for t in tools]
    emb = ToolEmbedder()
    tv = np.stack([emb.embed_tool(t) for t in tools])

    ex = ts.load_examples(limit=a.limit)
    ranks, rows = [], []
    for domain, query, _ in ex:
        order = retrieve(emb.embed(query), tv, len(names))
        r = order.index(names.index(domain))
        ranks.append(r)
        rows.append({"domain": domain, "query": query, "rank": r,
                     "top": [names[i] for i in order[:a.k]]})
    ranks = np.array(ranks)

    print(f"n={len(ranks)} queries over {len(names)} tools")
    for j in sorted({1, 2, 3, a.k}):
        print(f"  top-{j}: {(ranks < j).mean():6.1%}")
    print(f"\n{'domain':<24}{'n':>4}{'top1':>8}{f'top{a.k}':>8}{'mean rank':>11}")
    per = {}
    for (d, _q, _e), r in zip(ex, ranks):
        per.setdefault(d, []).append(r)
    for d, rs in sorted(per.items()):
        rs = np.array(rs)
        print(f"{d:<24}{len(rs):>4}{(rs == 0).mean():>8.0%}"
              f"{(rs < a.k).mean():>8.0%}{rs.mean():>11.2f}")

    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(
            {"k": a.k, "n": len(rows), "tools": names,
             "top1": float((ranks == 0).mean()), f"top{a.k}": float((ranks < a.k).mean()),
             "rows": rows}, indent=1))
        print(f"\nwrote {a.out}")


def _probe(a):
    """When does the binary bother retrieving, and how much prompt does it keep?

    There is no flag for either. Both fall out of declaring k tools and watching (a)
    whether an index file appears and (b) how the time to a single token scales -- the
    binary is fast enough to load that this is essentially TTFT.
    """
    import tools_spec2 as ts

    tools = ts.tools_for_prompt()
    binary = pathlib.Path(a.binary).resolve()
    if not binary.exists():
        sys.exit(f"{binary} not found (it is gitignored; see REVERSE_ENGINEERING_REPORT §1)")
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="toolrag_probe_"))

    print(f"{'tools':>6}{'ms':>7}  {'index':<7}{'fingerprint':<18}")
    for k in range(1, len(tools) + 1):
        tf, ix = tmp / f"t{k}.json", tmp / f"i{k}.bin"
        tf.write_text(json.dumps(tools[:k]))
        best = float("inf")
        for _ in range(a.reps):
            t0 = time.perf_counter()
            subprocess.run([str(binary), "--tools", str(tf), "--tool-index", str(ix),
                            "--prompt", a.query, "--max", "1"],
                           capture_output=True, timeout=300)
            best = min(best, (time.perf_counter() - t0) * 1000)
        fp = read_index(ix)[1]["fingerprint"] if ix.exists() else "-"
        print(f"{k:>6}{best:>7.0f}  {'yes' if ix.exists() else 'no':<7}{fp:<18}")
    print("\nRetrieval is off below the threshold (cost grows with every tool declared) "
          "and on above it (cost stops growing). The plateau height, read against the "
          "sub-threshold slope, is how many tools' worth of prompt it keeps.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("verify", help="our vectors vs the binary's index file")
    v.add_argument("--index", default="/tmp/needle2_toolidx.bin")
    v.add_argument("--tools", default=None, help="JSON array; default is tools_spec2")
    v.set_defaults(fn=_verify)

    r = sub.add_parser("rank", help="retrieval accuracy over the 200 examples")
    r.add_argument("--k", type=int, default=3)
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--out", default=None)
    r.set_defaults(fn=_rank)

    p = sub.add_parser("probe", help="the binary's retrieval threshold and retained size")
    p.add_argument("--binary", default=str(pathlib.Path(__file__).resolve().parent.parent
                                           / "needle"))
    p.add_argument("--query", default="set a timer for 5 minutes")
    p.add_argument("--reps", type=int, default=3)
    p.set_defaults(fn=_probe)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
