"""Token-level parity: extracted weights + reference forward pass vs the shipped binary.

The binary only exposes parsed tool calls, so the comparison is on the decoded
function call (name + arguments), which is a deterministic function of the greedy
token stream. Greedy on both sides, same tools, same chat template.
"""
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

import run_forward

TOOLS = [
    {"name": "get_capital", "description": "Get the capital city of a country",
     "parameters": {"type": "object", "properties": {
         "country": {"type": "string", "description": "The country name"}},
         "required": ["country"]}},
    {"name": "convert_currency", "description": "Convert an amount between currencies",
     "parameters": {"type": "object", "properties": {
         "amount": {"type": "number"}, "from": {"type": "string"}, "to": {"type": "string"}},
         "required": ["amount", "from", "to"]}},
    {"name": "set_timer", "description": "Set a countdown timer",
     "parameters": {"type": "object", "properties": {
         "hours": {"type": "integer"}, "minutes": {"type": "integer"},
         "seconds": {"type": "integer"}}, "required": ["minutes"]}},
]

QUERIES = [
    "What is the capital of France?",
    "What is the capital of Japan?",
    "Convert 250 dollars to euros",
    "Set a timer for 15 minutes",
    "How much is 1000 GBP in JPY?",
    "What's the capital city of Brazil?",
]

TOOLS_JSON = json.dumps(TOOLS, separators=(",", ":"))
# The binary takes --tools as a path, so this has to hit the filesystem somewhere.
# Keep it out of any session scratchpad -- see v2ref.py for why.
TOOLS_PATH = os.path.join(tempfile.gettempdir(), "needle2_tools_cmp.json")


def run_bin(q):
    out = subprocess.run(["../needle", "--tools", TOOLS_PATH, "--prompt", q, "--max", "96"],
                         capture_output=True, text=True, timeout=300)
    line = [l for l in out.stdout.splitlines() if l.startswith("{")][-1]
    d = json.loads(line)
    return d.get("function_calls", []), d


def extract_calls(text):
    i, j = text.find("<tool_call>"), text.find("</tool_call>")
    if i < 0 or j < 0:
        return []
    try:
        return json.loads(text[i + len("<tool_call>"):j])
    except Exception:
        return []


def main():
    open(TOOLS_PATH, "w").write(TOOLS_JSON)
    params, config, cfg, tok = run_forward.load_all()

    print(f"{'query':<38s} {'binary':<44s} {'reimpl':<44s} match")
    print("-" * 140)
    agree = 0
    bin_ms, py_ms = [], []
    for q in QUERIES:
        bc, meta = run_bin(q)
        prompt = run_forward.chat_prompt(f"<tools>{TOOLS_JSON}</tools>\n{q}")
        t0 = time.perf_counter()
        ids, _ = run_forward.greedy(params, config, tok, prompt, 96)
        py_ms.append((time.perf_counter() - t0) * 1000)
        txt = tok.decode([t for t in ids if t not in (1,)])
        pc = extract_calls(txt)
        ok = json.dumps(bc, sort_keys=True) == json.dumps(pc, sort_keys=True)
        agree += ok
        bin_ms.append(meta.get("decode_tps", 0))
        b = json.dumps(bc[0], separators=(",", ":")) if bc else "(none)"
        p = json.dumps(pc[0], separators=(",", ":")) if pc else "(none)"
        print(f"{q[:37]:<38s} {b[:43]:<44s} {p[:43]:<44s} {'YES' if ok else 'NO'}")

    print("-" * 140)
    print(f"agreement: {agree}/{len(QUERIES)}")
    print(f"binary decode tok/s (reported): {np.mean([x for x in bin_ms if x]):.1f}")
    print(f"reimpl wall per query (jax cpu, unjitted): {np.mean(py_ms):.0f} ms")
    return 0 if agree == len(QUERIES) else 1


if __name__ == "__main__":
    sys.exit(main())
