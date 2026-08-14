"""A/B: unconstrained vs grammar-constrained decode on the extracted Needle-2 weights.

Arms
  stock : greedy argmax, no grammar (what the raw unpacked model does)
  llg   : llguidance JSON-Schema mask + jump-forward over the tool-call payload

Both share the same KV-cached forward pass, so `passes` (model forward calls) is
the honest cost axis, exactly as in the Needle-1 POC.

The reference binary is run on the same queries as a third column: it constrains
natively (char-level matcher + rollout rewind), so it is the "already correct"
baseline both arms are measured against.
"""
import json
import subprocess
import sys
import time

import numpy as np

import needle2_llg
import run_forward

import v2ref  # noqa: F401  -- side effect: puts upstream/v2 on sys.path
import jax
import jax.numpy as jnp
from needle.model import decode as nd

TOOLS = [
    {"name": "get_capital", "description": "Get the capital city of a country",
     "parameters": {"type": "object", "properties": {
         "country": {"type": "string"}}, "required": ["country"]}},
    {"name": "convert_currency", "description": "Convert an amount between currencies",
     "parameters": {"type": "object", "properties": {
         "amount": {"type": "number"}, "from": {"type": "string"}, "to": {"type": "string"}},
         "required": ["amount", "from", "to"]}},
    {"name": "set_timer", "description": "Set a countdown timer",
     "parameters": {"type": "object", "properties": {
         "hours": {"type": "integer"}, "minutes": {"type": "integer"},
         "seconds": {"type": "integer"}}, "required": ["minutes"]}},
    {"name": "set_brightness", "description": "Set display brightness 0-100",
     "parameters": {"type": "object", "properties": {
         "level": {"type": "integer"}}, "required": ["level"]}},
]

QUERIES = [
    "What is the capital of France?",
    "What is the capital of Japan?",
    "What's the capital city of Brazil?",
    "Convert 250 dollars to euros",
    "How much is 1000 GBP in JPY?",
    "Convert 40 CAD into USD",
    "Set a timer for 15 minutes",
    "Set a timer for 2 hours and 30 minutes",
    "Dim the screen to 20 percent",
    "Set brightness to 75",
]

TOOLS_JSON = json.dumps(TOOLS, separators=(",", ":"))
TOOLS_PATH = "/tmp/claude-1000/-home-john-Development-cactus-needle/" \
             "466f28bd-640a-457c-9f6d-afa41eebfdae/scratchpad/tools_bench.json"
MAX_NEW = 96


class Runner:
    """Shared KV-cached decode; both arms differ only in how the next token is picked."""

    def __init__(self):
        self.params, self.config, self.cfg, self.tok = run_forward.load_all()
        self.params = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), self.params)
        self.dcfg = nd.decode_cfg(self.config, 0)
        self.V = self.cfg["vocab"]

    def _prep(self, prompt, max_new):
        ids = self.tok.encode(prompt)
        n = len(ids)
        max_len = n + max_new + 8
        cos, sin = nd.precompute_rope_freqs(
            self.config.d_model // self.config.num_heads, max_len, self.config.rope_theta)
        kc, vc = nd.init_kv_cache(self.config, 1, max_len)
        hist = np.zeros((1, max_len), np.int32)
        hist[0, :n] = ids
        hv = np.zeros((1, max_len), bool)
        hv[0, :n] = True
        return ids, n, max_len, cos, sin, kc, vc, hist, hv

    def _fwd(self, toks, kc, vc, pos, cos, sin, hist, hv):
        return nd._forward_cached(self.params, self.dcfg, jnp.asarray([toks], jnp.int32),
                                  kc, vc, jnp.asarray(pos, jnp.int32), cos, sin,
                                  hist=jnp.asarray(hist), hist_valid=jnp.asarray(hv))

    def generate(self, prompt, llg=None, max_new=MAX_NEW):
        """llg=None -> stock argmax. llg=Needle2LLG -> masked + jump-forward."""
        ids, n, max_len, cos, sin, kc, vc, hist, hv = self._prep(prompt, max_new)
        passes = 0
        out = []
        pos = n

        logits, kc, vc = self._fwd(ids, kc, vc, 0, cos, sin, hist, hv)
        passes += 1
        nxt = int(jnp.argmax(logits[0, -1]))

        m = None
        in_call = False
        t0 = time.perf_counter()
        while len(out) < max_new:
            if nxt == needle2_llg.EOS_ID:
                out.append(nxt)
                break
            out.append(nxt)
            if llg is not None and nxt == needle2_llg.TOOL_CALL_START_ID and m is None:
                m = llg.new_matcher()
                in_call = True

            pending = []
            if llg is not None and in_call and m is not None:
                if not m.is_stopped():
                    ff = llg.forced(m)
                    if ff:
                        pending = ff                       # jump-forward: no forward pass

            if pending:
                # The block must lead with `nxt`. `nxt` was emitted but not yet fed --
                # feeding only the forced run drops it from the KV cache, and the model
                # then conditions on mangled context for the rest of the generation:
                #   emitted  <tool_call>[{"name":"convert_currency",..,"to_code":"EUR"}}]
                #   fed                 [{"name":"vert_currency",..,"to_code":"UR"}}]
                # one token lost before every jump-forward. It hid for so long because
                # the grammar forces most of the output regardless, so the *result* still
                # looked right; only the cache was wrong.
                block = [nxt] + list(pending)
                for t in pending:
                    m.consume_token(t)
                    out.append(t)
                for i, t in enumerate(block):
                    hist[0, pos + i] = t
                    hv[0, pos + i] = True
                pos += len(block)
                logits, kc, vc = self._fwd(block, kc, vc, pos - len(block),
                                           cos, sin, hist, hv)
                passes += 1
            else:
                hist[0, pos] = nxt
                hv[0, pos] = True
                pos += 1
                logits, kc, vc = self._fwd([nxt], kc, vc, pos - 1, cos, sin, hist, hv)
                passes += 1

            lg = np.asarray(logits[0, -1], np.float32)
            if llg is not None and in_call and m is not None and not m.is_stopped():
                allow = llg.mask(m)
                if allow.any():
                    lg = np.where(allow, lg, -np.inf)
            nxt = int(np.argmax(lg))
            if llg is not None and in_call and m is not None and not m.is_stopped():
                if nxt == needle2_llg.TOOL_CALL_END_ID and m.is_accepting():
                    in_call = False
                else:
                    m.consume_token(nxt)
        dt = time.perf_counter() - t0
        return out, passes, dt


def run_bin(q):
    out = subprocess.run(["../needle", "--tools", TOOLS_PATH, "--prompt", q, "--max", "96"],
                         capture_output=True, text=True, timeout=300)
    line = [l for l in out.stdout.splitlines() if l.startswith("{")][-1]
    return json.loads(line)


def parse_call(text):
    i, j = text.find("<tool_call>"), text.find("</tool_call>")
    if i < 0:
        return None
    body = text[i + len("<tool_call>"):] if j < 0 else text[i + len("<tool_call>"):j]
    try:
        v = json.loads(body)
        return v[0] if isinstance(v, list) and v else (v if isinstance(v, dict) else None)
    except Exception:
        return None


def schema_ok(call, tools):
    if not call or "name" not in call or "arguments" not in call:
        return False
    t = next((x for x in tools if x["name"] == call["name"]), None)
    if t is None:
        return False
    p = t["parameters"]
    props, req = p.get("properties", {}), p.get("required", [])
    args = call["arguments"]
    if not isinstance(args, dict):
        return False
    if any(k not in props for k in args):
        return False
    if any(k not in args for k in req):
        return False
    for k, v in args.items():
        ty = props[k].get("type")
        if ty == "integer" and not isinstance(v, int):
            return False
        if ty == "number" and not isinstance(v, (int, float)):
            return False
        if ty == "string" and not isinstance(v, str):
            return False
    return True


def main():
    open(TOOLS_PATH, "w").write(TOOLS_JSON)
    r = Runner()
    llg = needle2_llg.Needle2LLG(r.tok, r.V, TOOLS)

    rows = []
    for q in QUERIES:
        prompt = run_forward.chat_prompt(f"<tools>{TOOLS_JSON}</tools>\n{q}")
        s_ids, s_p, s_t = r.generate(prompt, None)
        l_ids, l_p, l_t = r.generate(prompt, llg)
        s_txt = r.tok.decode([t for t in s_ids if t != 1])
        l_txt = r.tok.decode([t for t in l_ids if t != 1])
        b = run_bin(q)
        bc = (b.get("function_calls") or [None])[0]
        sc, lc = parse_call(s_txt), parse_call(l_txt)
        rows.append(dict(q=q, stock=sc, llg=lc, binary=bc,
                         s_ok=schema_ok(sc, TOOLS), l_ok=schema_ok(lc, TOOLS),
                         b_ok=schema_ok(bc, TOOLS),
                         s_p=s_p, l_p=l_p, s_t=s_t, l_t=l_t,
                         s_agree=json.dumps(sc, sort_keys=True) == json.dumps(bc, sort_keys=True),
                         l_agree=json.dumps(lc, sort_keys=True) == json.dumps(bc, sort_keys=True)))
        print(f"  {q[:36]:<38s} stock={'ok ' if rows[-1]['s_ok'] else 'BAD'} "
              f"llg={'ok ' if rows[-1]['l_ok'] else 'BAD'} "
              f"passes {s_p:>3d}->{l_p:<3d} "
              f"agree(bin) stock={rows[-1]['s_agree']!s:<5s} llg={rows[-1]['l_agree']}")

    n = len(rows)
    print("\n" + "=" * 96)
    print(f"{'metric':<34s} {'stock':>14s} {'llg':>14s} {'binary':>14s}")
    print("-" * 96)
    print(f"{'schema-valid tool call':<34s} {sum(r['s_ok'] for r in rows):>10d}/{n:<3d} "
          f"{sum(r['l_ok'] for r in rows):>10d}/{n:<3d} {sum(r['b_ok'] for r in rows):>10d}/{n:<3d}")
    print(f"{'exact agreement with binary':<34s} {sum(r['s_agree'] for r in rows):>10d}/{n:<3d} "
          f"{sum(r['l_agree'] for r in rows):>10d}/{n:<3d} {'-':>14s}")
    sp, lp = np.mean([r["s_p"] for r in rows]), np.mean([r["l_p"] for r in rows])
    print(f"{'mean forward passes':<34s} {sp:>14.1f} {lp:>14.1f} {'-':>14s}")
    print(f"{'jump-forward speedup':<34s} {'':>14s} {sp/lp:>13.2f}x {'-':>14s}")
    print("=" * 96)

    json.dump(rows, open("constrained_results.json", "w"), indent=1, default=str)
    print("\nwrote constrained_results.json")

    print("\n=== disagreements ===")
    for r in rows:
        if not r["l_agree"]:
            print(f"  {r['q']}")
            print(f"    binary: {json.dumps(r['binary'])}")
            print(f"    llg   : {json.dumps(r['llg'])}")
            print(f"    stock : {json.dumps(r['stock'])}")


if __name__ == "__main__":
    main()
