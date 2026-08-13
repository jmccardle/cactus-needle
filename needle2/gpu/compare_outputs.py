"""Does the Pallas Sinkhorn near-tie change what the model actually says?

    # one generate pass per arm, each in its own process.
    # NB `gpu.sh` exports JAX_PLATFORMS=cuda unconditionally, so the CPU arm has to
    # bypass it and call the venv interpreter directly.
    JAX_PLATFORMS=cpu NEEDLE2_SINKHORN=xla /storage/needle-e1/repo/.venv/bin/python \
        -m needle2.gpu.compare_outputs gen --arm cpu-xla --max-new 256
    NEEDLE2_SINKHORN=xla    ./needle2/extract/gpu.sh -m needle2.gpu.compare_outputs \
        gen --arm gpu-xla    --max-new 256
    NEEDLE2_SINKHORN=pallas ./needle2/extract/gpu.sh -m needle2.gpu.compare_outputs \
        gen --arm gpu-pallas --max-new 256

    ./needle2/extract/gpu.sh -m needle2.gpu.compare_outputs cmp [--show]

Every arm must use the same `chunk` and `max_len`: both change the shapes XLA reduces
over and so flip near-ties on their own, which would be charged to the kernel.

The gate answers "are the token IDs equal", which for the Pallas Sinkhorn is 23/24. That
is the right question for a *port* and the wrong question for a *decision*: one flipped
near-tie either sends the generation somewhere else entirely or is absorbed within a few
tokens, and 23/24 does not distinguish those.

So this compares three arms at the level a user would notice, over a set roughly twice the
golden set's size and generations 2.7x longer:

  cpu-xla      the reference and parity oracle
  gpu-xla      the port as it shipped before this change
  gpu-pallas   the port with the fused Sinkhorn kernel

**The three-way is the point.** CPU and GPU already disagree on near-ties for reasons that
have nothing to do with Pallas (`golden.py` documents a backend split on `plain01` at a
5.7e-03 gap). Reporting only cpu-vs-pallas would charge that pre-existing disagreement to
the kernel. `gpu-xla vs gpu-pallas` isolates what the kernel actually costs, and
`cpu vs gpu-xla` is the control that says how much divergence was already there.

Verdicts, coarsest first, because token equality is too strict to decide anything:

  IDENTICAL   same token IDs
  COSMETIC    different IDs, but the same extracted tool call (name and arguments) --
              or, for plain prompts, text that differs only in trailing generation
  DIVERGENT   different tool call, or plain text that has gone somewhere else

For a tool-call model the tool call *is* the output; wording around it is not load-bearing.
`REVERSE_ENGINEERING_REPORT.md` §9.3 and `compare_binary.py` already treat agreement at
that level as the meaningful anchor, so this reuses the standard rather than inventing one.
"""
import argparse
import json
import pathlib
import sys

_DIR = pathlib.Path(__file__).resolve().parent.parent / "extract"
OUT = _DIR / "compare_outputs"

# Extra prompts on top of the golden set. Deliberately weighted towards longer, more
# open-ended generations: a near-tie needs room to diverge, and the golden set's
# tool-call prompts mostly emit 20-40 tokens and stop.
EXTRA_TOOL = [
    "What's the weather in Reykjavik and what's the capital of Iceland?",
    "Convert 1234.56 EUR to JPY and set a timer for 45 minutes",
    "I'm travelling to Brazil next week, what's the capital and the weather there?",
    "set a timer for one hour",
    "what is the capital of the country whose capital is Paris",
    "Convert 0 USD to EUR",
    "weather",
    "Set a timer for 90 seconds and tell me the capital of Peru",
    "How much is 5000 JPY in GBP? Also what's the weather in Osaka in celsius?",
    "capital of atlantis",
    "Convert -50 USD to EUR",
    "What's the weather like on Mars?",
]

EXTRA_PLAIN = [
    "Write a short paragraph about the sea.",
    "Explain how a bicycle stays upright.",
    "Count from one to twenty.",
    "What are the main differences between TCP and UDP?",
    "Tell me a story about a lighthouse keeper.",
    "Summarise the causes of the First World War.",
    "Give me five ideas for a birthday present.",
    "Why is the sky blue? Answer in detail.",
    "Describe the process of photosynthesis step by step.",
    "What happens if you divide by zero?",
    "List the planets in order from the sun and describe each.",
    "Explain recursion to a child, then to a programmer.",
]


def prompt_set():
    """Golden prompts plus the extras, as [(name, text)]."""
    from needle2.gpu import golden as G
    out = list(G.prompts())
    out += [(f"xtool{i:02d}", f"<tools>{json.dumps(G.TOOLS, separators=(',', ':'))}</tools>\n{q}")
            for i, q in enumerate(EXTRA_TOOL)]
    out += [(f"xplain{i:02d}", q) for i, q in enumerate(EXTRA_PLAIN)]
    return out


def extract_call(text):
    """The `<tool_call>{...}</tool_call>` payload, or None. Mirrors compare_binary.py."""
    i, j = text.find("<tool_call>"), text.find("</tool_call>")
    if i < 0 or j < 0 or j < i:
        return None
    try:
        return json.loads(text[i + len("<tool_call>"):j])
    except json.JSONDecodeError:
        return None


def generate(arm, max_new, max_len, chunk, pad, tag=""):
    sys.path.insert(0, str(_DIR))
    import jax
    import run_forward
    from needle2.gpu import model as gm
    from needle2.gpu.driver import Decoder

    print(f"arm={arm} backend={jax.default_backend()} "
          f"pallas={gm.USE_PALLAS_SINKHORN} max_new={max_new} max_len={max_len}")
    if arm.startswith("gpu") and jax.default_backend() != "gpu":
        raise SystemExit(f"arm {arm} wants the GPU backend, got {jax.default_backend()}")
    want_pallas = arm.endswith("pallas")
    if gm.USE_PALLAS_SINKHORN != want_pallas:
        raise SystemExit(
            f"arm {arm} wants pallas={want_pallas} but the module has "
            f"{gm.USE_PALLAS_SINKHORN}; set NEEDLE2_SINKHORN before launching")

    params, config, _cfg, tok = run_forward.load_all()
    dec = Decoder(params, config, max_len=max_len, pad_buckets=(pad,),
                  forward=gm.forward_scan, chunk=chunk)

    rows = {}
    for name, q in prompt_set():
        ids = tok.encode(run_forward.chat_prompt(q))
        out = dec.greedy(ids, max_new)
        text = tok.decode([t for t in out if t != 1])
        rows[name] = {"prompt": q, "prompt_ids": ids, "tokens": out, "text": text,
                      "call": extract_call(text)}
        print(f"  {name:<10s} {len(ids):>4d} -> {len(out):>4d} tok  {text[:60]!r}",
              flush=True)

    OUT.mkdir(exist_ok=True)
    path = OUT / f"{arm}{tag}.json"
    path.write_text(json.dumps(
        {"arm": arm, "backend": jax.default_backend(), "max_new": max_new,
         "max_len": max_len, "pallas": gm.USE_PALLAS_SINKHORN, "cases": rows}, indent=1))
    print(f"\nwrote {path} ({len(rows)} cases)")


def _verdict(a, b):
    """IDENTICAL / COSMETIC / DIVERGENT for one prompt across two arms."""
    if a["tokens"] == b["tokens"]:
        return "IDENTICAL", -1
    i = next((j for j in range(min(len(a["tokens"]), len(b["tokens"])))
              if a["tokens"][j] != b["tokens"][j]),
             min(len(a["tokens"]), len(b["tokens"])))
    ca, cb = a.get("call"), b.get("call")
    if ca is not None or cb is not None:
        return ("COSMETIC" if ca == cb else "DIVERGENT"), i
    # No tool call on either side: plain text. Treat a shared prefix that runs to the end
    # of the shorter generation as cosmetic -- that is one arm stopping earlier, not a
    # different answer.
    short = min(len(a["tokens"]), len(b["tokens"]))
    return ("COSMETIC" if i >= short else "DIVERGENT"), i


def compare(pairs, show):
    loaded = {}
    for arm in {x for p in pairs for x in p}:
        path = OUT / f"{arm}.json"
        if not path.exists():
            raise SystemExit(f"missing {path}; run `gen --arm {arm}` first")
        loaded[arm] = json.loads(path.read_text())

    for left, right in pairs:
        A, B = loaded[left], loaded[right]
        names = [n for n in A["cases"] if n in B["cases"]]
        counts = {"IDENTICAL": 0, "COSMETIC": 0, "DIVERGENT": 0}
        detail = []
        for n in names:
            v, i = _verdict(A["cases"][n], B["cases"][n])
            counts[v] += 1
            if v != "IDENTICAL":
                detail.append((n, v, i))
        n_tot = len(names)
        print(f"\n=== {left}  vs  {right} === ({n_tot} prompts, "
              f"max_new={A['max_new']})")
        print(f"  IDENTICAL {counts['IDENTICAL']:>3}/{n_tot}   "
              f"COSMETIC {counts['COSMETIC']:>3}   "
              f"DIVERGENT {counts['DIVERGENT']:>3}")
        for n, v, i in detail:
            print(f"    {n:<10s} {v:<10s} first differing token at step {i}")
            if show:
                print(f"       {left:<11s} {A['cases'][n]['text'][:150]!r}")
                print(f"       {right:<11s} {B['cases'][n]['text'][:150]!r}")
                if A["cases"][n].get("call") or B["cases"][n].get("call"):
                    print(f"       call {left}: {A['cases'][n].get('call')}")
                    print(f"       call {right}: {B['cases'][n].get('call')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "cmp"])
    ap.add_argument("--arm", default="gpu-pallas",
                    choices=["cpu-xla", "gpu-xla", "gpu-pallas"])
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--pad", type=int, default=256)
    ap.add_argument("--show", action="store_true", help="print the diverging texts")
    # A second run of the *same* arm in a *different process* is the control this whole
    # comparison needs. XLA autotuning picks kernels per process, and the gate has been
    # seen scoring 22/24 and 24/24 on the same arm in different processes -- so a 1/48
    # difference between two arms run in two processes cannot be attributed to the arm
    # until the same-arm noise floor is known. `--tag` writes to a separate file so the
    # control can be run and compared.
    ap.add_argument("--tag", default="", help="suffix for the output file, e.g. -run2")
    ap.add_argument("--pairs", default=None,
                    help="comma-separated left:right pairs, overriding the default three")
    a = ap.parse_args()

    if a.cmd == "gen":
        generate(a.arm, a.max_new, a.max_len, a.chunk, a.pad, a.tag)
    elif a.pairs:
        compare([tuple(p.split(":")) for p in a.pairs.split(",")], a.show)
    else:
        compare([("cpu-xla", "gpu-xla"),
                 ("gpu-xla", "gpu-pallas"),
                 ("cpu-xla", "gpu-pallas")], a.show)


if __name__ == "__main__":
    main()
