"""Full-width dump of the binary-vs-reference tool calls, for the cases compare_binary
truncates to 43 columns. Diagnostic only -- compare_binary.py remains the gate.
"""
import json
import sys

import compare_binary as cb
import run_forward

QUERIES = sys.argv[1:] or cb.QUERIES


def main():
    open(cb.TOOLS_PATH, "w").write(cb.TOOLS_JSON)
    params, config, cfg, tok = run_forward.load_all()
    for q in QUERIES:
        bc, _ = cb.run_bin(q)
        prompt = run_forward.chat_prompt(f"<tools>{cb.TOOLS_JSON}</tools>\n{q}")
        ids, _ = run_forward.greedy(params, config, tok, prompt, 96)
        txt = tok.decode([t for t in ids if t != 1])
        pc = cb.extract_calls(txt)
        same = json.dumps(bc, sort_keys=True) == json.dumps(pc, sort_keys=True)
        print(f"\n=== {q}   [{'MATCH' if same else 'DIFF'}]")
        print(f"  binary: {json.dumps(bc)}")
        print(f"  reimpl: {json.dumps(pc)}")
        if not same:
            print(f"  raw   : {txt!r}")


if __name__ == "__main__":
    main()
