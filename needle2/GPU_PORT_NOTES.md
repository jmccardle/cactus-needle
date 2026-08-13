# Needle 2 CUDA port — running measurement log

Mirrors `GPU_NOTES.md` (which covers Needle 1). Target: **batched throughput** on an RTX 4090
(SM 8.9, 24 GB). Plan staged JAX/XLA-first, reference kept as the parity oracle.

Every GPU run goes through `needle2/extract/gpu.sh`, which fixes the `LD_LIBRARY_PATH` trap
documented at `GPU_NOTES.md:23-44`.

---

## Stage 0 — durable foundation (done)

The reference implementation (`upstream/v2` @ `741ee89`) previously existed **only** in a session
scratchpad, hardcoded into `run_forward.py` and `bench_constrained.py`. It now has a worktree:

```bash
git worktree add --detach /home/john/Development/needle-v2ref upstream/v2
```

`needle2/extract/v2ref.py` resolves it (`$NEEDLE_V2_SRC` → sibling worktree → `git worktree list`)
and raises with fix instructions rather than failing at import. The worktree was verified
**byte-identical** to the old scratchpad tree (`diff -rq`, only `__pycache__` differs).

`compare_binary.py` also wrote its tools JSON into the scratchpad; now `tempfile.gettempdir()`.

`.gitignore` additionally excludes `needle2/trace/` (364 MB), `needle2/needle` and
`needle2/libneedle.a` (34 MB of shipped binaries — the RE subject, provenance in
`REVERSE_ENGINEERING_REPORT.md` §1). Committed tree is 432 KB.

---

## Correction: the binary is not a token-level oracle (`compare_binary.py` is 3/6, not 6/6)

The port plan asserted `compare_binary.py` was 6/6 against the shipped binary. **It is 3/6**, and
it was 3/6 before any change here — the worktree and scratchpad source trees are provably identical,
so the Stage 0 path change cannot have altered behaviour.

Measured (JAX CPU f32, unjitted, 20.4 s/query; binary self-reports 507.7 decode tok/s):

| query | agree |
|---|---|
| What is the capital of France? | YES |
| What is the capital of Japan? | YES |
| Convert 250 dollars to euros | NO |
| Set a timer for 15 minutes | NO |
| How much is 1000 GBP in JPY? | NO |
| What's the capital city of Brazil? | YES |

All three mismatches are **argument-key substitutions**, and nothing else:

| | binary | reference |
|---|---|---|
| convert_currency | `from`, `to` | `from_currency`, `to_currency` |
| set_timer | `minutes: 15` | `time_human: "15 minutes"` |

Tool names, argument *values*, and structure agree everywhere. The binary's emitted keys are
exactly the schema's declared property names.

**Attribution:** the binary constrains argument keys during decoding — §11.1 records the
`Matcher::match_key` / `admits` / `feed` symbols and the rollout-plus-rewind design — while the JAX
reference runs unconstrained greedy. The two are running *different decoding algorithms*, so the
binary cannot serve as a token-level oracle for unconstrained greedy. Consistent with §11.2/§11.4,
where unconstrained ("stock") schema-validity is 4–5/10 and rises to 9–10/10 under llguidance.

This is attribution from three converging pieces of evidence, not a proof; the decisive test would
be re-running `compare_binary` with `needle2_llg.py` constraints active and checking that agreement
rises. Not yet run.

**Consequence for the port's correctness gate** — this makes the gate *stricter*, not weaker:

- The golden oracle is the **CPU f32 reference's own token IDs**, which is self-consistent and
  exactly what a port must reproduce.
- The shipped binary is a **partial, documented anchor at 3/6 under unconstrained greedy** — useful
  context, not a gate. Do not report a port as "matching the binary" on this basis.

---

## Stage 1 — GPU baseline

(in progress)
