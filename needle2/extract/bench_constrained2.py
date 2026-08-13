"""Round 2: the same llg arm, with a schema that actually constrains.

Round 1 showed the mechanism works (stock 4/10 -> llg 9/10 schema-valid) but that
a loose schema leaves the grammar nothing to bite on: `{"type":"string"}` for a
currency admits `","`, and optional properties let the model bolt on a duplicate
`seconds` it was never asked for. That is the Needle-1 POC's lesson restated --
its 92% came from per-value regexes and enums, not from "having a grammar".

Changes vs round 1, all schema-side:
  - currency codes become ISO-4217 enums
  - `amount` becomes a bounded number pattern
  - required-only: no optional properties for the grammar to wander into
"""
import json
import subprocess
import sys

import numpy as np

import bench_constrained as b1
import needle2_llg
import run_forward

CURRENCIES = ["USD", "EUR", "GBP", "JPY", "CAD", "AUD", "CHF", "CNY", "INR", "MXN"]

TOOLS_TIGHT = [
    {"name": "get_capital", "description": "Get the capital city of a country",
     "parameters": {"type": "object", "properties": {
         "country": {"type": "string", "pattern": "[A-Z][a-zA-Z ]{2,20}"}},
         "required": ["country"]}},
    {"name": "convert_currency", "description": "Convert an amount between currencies",
     "parameters": {"type": "object", "properties": {
         "amount": {"type": "integer", "minimum": 0, "maximum": 1000000},
         "from": {"enum": CURRENCIES}, "to": {"enum": CURRENCIES}},
         "required": ["amount", "from", "to"]}},
    {"name": "set_timer", "description": "Set a countdown timer",
     "parameters": {"type": "object", "properties": {
         "minutes": {"type": "integer", "minimum": 0, "maximum": 1440}},
         "required": ["minutes"]}},
    {"name": "set_brightness", "description": "Set display brightness 0-100",
     "parameters": {"type": "object", "properties": {
         "level": {"type": "integer", "minimum": 0, "maximum": 100}},
         "required": ["level"]}},
]

TOOLS_JSON = json.dumps(TOOLS_TIGHT, separators=(",", ":"))
TOOLS_PATH = "/tmp/claude-1000/-home-john-Development-cactus-needle/" \
             "466f28bd-640a-457c-9f6d-afa41eebfdae/scratchpad/tools_tight.json"


def run_bin(q):
    out = subprocess.run(["../needle", "--tools", TOOLS_PATH, "--prompt", q, "--max", "96"],
                         capture_output=True, text=True, timeout=300)
    line = [l for l in out.stdout.splitlines() if l.startswith("{")][-1]
    return json.loads(line)


def main():
    open(TOOLS_PATH, "w").write(TOOLS_JSON)
    r = b1.Runner()
    llg = needle2_llg.Needle2LLG(r.tok, r.V, TOOLS_TIGHT)

    rows = []
    for q in b1.QUERIES:
        prompt = run_forward.chat_prompt(f"<tools>{TOOLS_JSON}</tools>\n{q}")
        s_ids, s_p, _ = r.generate(prompt, None)
        l_ids, l_p, _ = r.generate(prompt, llg)
        sc = b1.parse_call(r.tok.decode([t for t in s_ids if t != 1]))
        lc = b1.parse_call(r.tok.decode([t for t in l_ids if t != 1]))
        b = run_bin(q)
        bc = (b.get("function_calls") or [None])[0]
        row = dict(q=q, stock=sc, llg=lc, binary=bc,
                   s_ok=b1.schema_ok(sc, TOOLS_TIGHT), l_ok=b1.schema_ok(lc, TOOLS_TIGHT),
                   b_ok=b1.schema_ok(bc, TOOLS_TIGHT), s_p=s_p, l_p=l_p,
                   s_agree=json.dumps(sc, sort_keys=True) == json.dumps(bc, sort_keys=True),
                   l_agree=json.dumps(lc, sort_keys=True) == json.dumps(bc, sort_keys=True))
        rows.append(row)
        print(f"  {q[:36]:<38s} stock={'ok ' if row['s_ok'] else 'BAD'} "
              f"llg={'ok ' if row['l_ok'] else 'BAD'} passes {s_p:>3d}->{l_p:<3d} "
              f"agree(bin) llg={row['l_agree']}")

    n = len(rows)
    sp, lp = np.mean([x["s_p"] for x in rows]), np.mean([x["l_p"] for x in rows])
    print("\n" + "=" * 92)
    print(f"{'metric':<34s} {'stock':>14s} {'llg (tight)':>14s} {'binary':>14s}")
    print("-" * 92)
    print(f"{'schema-valid tool call':<34s} {sum(x['s_ok'] for x in rows):>10d}/{n:<3d} "
          f"{sum(x['l_ok'] for x in rows):>10d}/{n:<3d} {sum(x['b_ok'] for x in rows):>10d}/{n:<3d}")
    print(f"{'exact agreement with binary':<34s} {sum(x['s_agree'] for x in rows):>10d}/{n:<3d} "
          f"{sum(x['l_agree'] for x in rows):>10d}/{n:<3d} {'-':>14s}")
    print(f"{'mean forward passes':<34s} {sp:>14.1f} {lp:>14.1f} {'-':>14s}")
    print(f"{'jump-forward speedup':<34s} {'':>14s} {sp/lp:>13.2f}x {'-':>14s}")
    print("=" * 92)
    json.dump(rows, open("constrained_results_tight.json", "w"), indent=1, default=str)

    print("\n=== remaining disagreements ===")
    for x in rows:
        if not x["l_agree"]:
            print(f"  {x['q']}\n    binary: {json.dumps(x['binary'])}\n    llg   : {json.dumps(x['llg'])}")


if __name__ == "__main__":
    main()
