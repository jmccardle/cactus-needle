# Cross-pollination: Needle (SAN) × ModernBERT-NLI-Advanced

**Date:** 2026-07-24
**Repos:** `~/Development/cactus-needle` (this one) · `/storage/ModernBERT-NLI-advanced` · `~/Development/jmfts`
**Status:** design proposal. Nothing here is implemented.

Two small-model projects converged on the same consumer (JMFTS) from opposite directions. This
document argues they should stop being two projects and start being one **kit**: a shared
architecture family, training recipe, correctness mechanism, and serving substrate, from which
task-specific small models get spawned cheaply.

The trigger for writing it now is that JMFTS acquired two downstream users with very different
shapes — a humanoid robot's realtime language stack (Jetson Orin Nano, 8 GB unified, ~67 INT8 TOPS)
and a desktop agent harness (persistent multi-threaded LLM agent loops). What Needle offers both is
**rapid response**: doing more inside the timespan of one query, and reacting locally without
spending upstream LLM latency or dollars. Those two profiles pull the architecture in different
directions, and mapping that out turns out to re-value work already sitting in both repos.

---

## 1. The two models are mirror images

| | **Needle** (SAN, this repo) | **ModernBERT-NLI-Advanced** |
|---|---|---|
| Paradigm | autoregressive **generative** | single-pass **discriminative** |
| Params | 26M, all trainable | 395M **frozen** + 29.2M heads |
| Output | structured text (a JSON tool call) | class logits + BIO spans + confidence |
| Correctness mechanism | **grammar** — hard, external, provable | **abstention** — soft, learned, calibrated |
| Signature failure | over-**calls**; invents argument values | over-**neutral**; ~98% false-positive entailment |
| Cost profile | cheap pass × ~20 passes | one expensive pass, N cheap heads |
| Stack | JAX/Flax (CUDA + batched KV as of `f1e9f13`) | PyTorch |
| Best-measured strength | 21,635 tok/s batched decode, 20/20 parity | abstention: 0.430 err-correlation, 95.2% acc @ 37% coverage |
| Worst-measured weakness | no abstention at all; over-calls by construction | span head: 0.114 test differentiation (vs 0.675 val) |

They fail in opposite directions and their guarantees are exactly complementary:

> Needle can **guarantee validity but not correctness**. ModernBERT can **estimate correctness but
> guarantee no structure.**

That is the whole thesis. `DECODING_RIGOR.md` §2 already states half of it — "grammar = validity
floor (hard), fine-tune = accuracy (soft)". ModernBERT-NLI built the missing half and validated it:
a learned, difficulty-aware confidence that abstains 12% on SNLI and 54–60% on ANLI.

They also independently arrived at the same design principle. V3's "one base, routing differs"
(`embed` / `late_interaction` / `nli` / `all_heads`) is structurally identical to Needle's KV split
(encoder once → cross-K/V once → cheap decode steps). Both are *compute the expensive shared thing
once, make the task-specific part cheap*. That shared instinct is what makes the kit idea work.

---

## 2. Three deployment profiles, and what each actually needs

This is the organizing principle. The same model behaves like a different model in each profile,
and — importantly — **the benchmark regimes already measured in `GPU_NOTES.md` map onto them.**

| | **Robot** | **Agent harness** | **JMFTS server** |
|---|---|---|---|
| Hardware | Jetson Orin Nano 8 GB unified, ~67 TOPS | desktop GPU / CPU | RTX 4090 24 GB |
| Binding constraint | **latency + memory** | **throughput + cost** | mixed |
| Batch | 1, always | 16–256 (many agent threads) | 1–256 |
| Budget | conversational turn (~200–300 ms end-to-end, shared with ASR/TTS/control) | seconds, but ×1000s of calls | flexible |
| Needle's job | react *without* upstream LLM | do more *inside* one query | corpus sweeps, routing |
| Regime | **compute-bound** | **throughput-bound** | host/dispatch-bound at B=1 |

### 2.1 The re-valuation: the robot lives in the CPU regime, not the 4090 regime

`GPU_NOTES.md` §4 records what looked like a disappointing result: on the 4090 at batch 1, the
decode tricks stop compounding.

| gen tok/s (batch 1) | stock | KV | JF | KV+JF | KV win | JF win | combined |
|---|---|---|---|---|---|---|---|
| **CPU** (compute-bound) | 19 | 123 | 33 | 196 | 6.6× | 1.8× | **10.5×** |
| **4090** (host-bound) | 1,026 | 1,117 | 1,663 | 1,223 | 1.1× | 1.6× | **1.2×** |

The 1.2× happened because a full-buffer pass on a 4090 is ~0.6 ms — so small that wall time is
Python dispatch, not model compute. **The Orin Nano does not have that problem.**

Order-of-magnitude (these are *estimates pending measurement*, see §7): the Orin Nano is roughly
**10–20× slower than a 4090** on both compute (~17 vs ~165 dense FP16 TFLOPS) and memory bandwidth
(~102 vs ~1008 GB/s). That puts a full-buffer pass at ~6–12 ms while the host-dispatch floor stays
roughly where it is (sub-millisecond, arguably worse given weaker CPU cores).

Compute rises decisively above the dispatch floor. **The Orin is back in the compute-bound regime —
the CPU column, not the 4090 column, is the right predictor for the robot.** Naive full-buffer
generation of a ~20-token call lands around ~150–250 ms, which eats the entire conversational turn
before ASR and TTS get a look in. With KV-cache and jump-forward behaving anything like they do on
CPU, that drops well under 50 ms.

**Consequence:** the batch-1 KV-cache + jump-forward work is not a dead end that the 4090 disproved.
It is **the robot's enabling technology**, and it was measured in the wrong regime to see it. The
two halves of what was built have distinct homes:

- **batch-1 KV + jump-forward** (`kv_model.py`, `llguidance_poc/`) → **robot profile**
- **batched KV** (`kv_batch.py`, 21,635 tok/s @ B=256) → **agent-harness profile**, where many
  concurrent agent threads *are* the batch, for free

### 2.2 The robot promotes ONNX/TensorRT export from speculative to load-bearing

`ROADMAP.md` currently files ONNX/GGUF export under "Later / speculative". The Orin changes that.
JAX on Jetson is not a smooth path (no first-party CUDA wheels; you are into NVIDIA's Jetson
containers or a source build). The ONNX → TensorRT route that `EXPORT_PATHS.md` already analyses is
the natural one, and TensorRT is where INT8 on those 67 TOPS actually becomes reachable.

Caveat worth landing early: **jump-forward requires a host-side driver loop** that can inject a
grammar-forced token run and take logits only at the last position. That constrains the export —
a fully-fused single-shot engine can't do it. The export needs to expose the same chunked
`extend(tokens, start, ...)` seam the JAX implementation has. Design for that seam now rather than
discovering it after the export exists.

### 2.3 Memory: the robot inverts V3's base-vs-large decision

8 GB **unified** (not 8 GB of dedicated VRAM) shared with ASR, TTS, vision, control, and ROS.

| Component | fp16 weights |
|---|---|
| Needle 26M | ~0.05 GB |
| ModernBERT-**base** 149M | ~0.30 GB |
| ModernBERT-**large** 395M | ~0.79 GB |

`V3_DESIGN_REPORT.md` §2 considered ModernBERT-base and rejected it — but the reasoning was
*server* reasoning: "large already trains on a single 4090… no VRAM pressure." On the robot, 0.79 GB
of a contended 8 GB pool, plus the bandwidth to stream it every turn, is a real tax.

**The robot profile wants ModernBERT-base, or a distilled student, or neither.** That is a genuinely
different answer from the server, and it is the first concrete argument for the model *family*
framing rather than the single-model framing.

---

## 3. The shared kit

Not "merge two models" — factor out four reusable pieces and recombine them per task.

1. **Architecture family — SAN.** No FFN, gated residuals (`x + σ(gate)·attn`), GQA, ZCRMSNorm,
   per-head q/k norm, half-split RoPE on self-attention only. Proven to work at 26M. Usable as a
   from-scratch tiny model *or* as a decoder head bolted onto a frozen encoder.
2. **Training recipe — frozen base + small trainable head.** ModernBERT-NLI's hardest-won result:
   85.1% SNLI with 29.2M trainable on a frozen 395M base. Staged, never joint (their lesson #4:
   "joint Phase 1 training corrupts the extension block").
3. **Correctness mechanism — grammar + abstention, composed.** Grammar makes invalid output
   structurally impossible; abstention estimates whether the valid output is *right*. Hard floor,
   soft ceiling.
4. **Serving substrate — batched KV decode.** `kv_batch.py`. Any SAN decoder head in the family
   inherits 21,635 tok/s batched serving for free, because the substrate is architecture-generic.

A task then becomes four choices: *base* (frozen large / frozen base / none) × *head*
(discriminative / SAN decoder) × *constraint* (grammar / none) × *gate* (abstention / none).

---

## 4. Proposals, ranked

### A. Replace the BIO span head with a SAN decoder head — **strongest**

The span head has been redesigned once and failed twice:

- **v1**: "Broken for NLI use. 74% token coverage, 1.5 avg span length. Trained on heterogeneous
  NER/QA data."
- **v2** (FiLM-conditioned on `relation_id`, 6 relations): "Differentiation **0.114** on test vs
  **0.675** val. Modifier dominates (33% B+I), **novel_content dead (0%)**."

Both failures share one root cause, and it is not the conditioning. **BIO is per-token independent
classification, so it has no representation of a span as an object.** It cannot enforce
well-formedness (nothing forbids `I` without `B`), cannot count spans, cannot condition span 2 on
span 1, and — decisively — it optimises a per-token cross-entropy in which ~95% of tokens are `O`.
A rare relation like `novel_content` is a rounding error in that loss. FiLM changed *which*
phenomenon the head looks for; it touched none of that. Which is why the second redesign reproduced
the first one's shape of failure.

A decoder attacks all four. Generate the span set instead of tagging it:

```
negation p[12:15] h[4:6] ; novel_content h[9:14]
```

- spans become objects → span 2 conditions on span 1
- a sequence-level objective does not drown rare relations in `O`
- all 6 relations emit in **one** pass instead of N conditioned passes
- and a grammar makes every BIO failure mode **structurally impossible**: monotonic indices,
  in-range offsets, valid relation names from
  `{rationale, negation, quantifier_scope, novel_content, modifier, contradiction_trigger}`,
  at-most-N spans. Not learned — enforced. This is `DECODING_RIGOR.md`'s argument applied to a task
  that has been failing for precisely the reasons a grammar fixes.

**The architectural fit is unusually good.** Needle's decoder is 8 layers, d=512, no FFN, gated
residuals, cross-attending to an encoder. It is *already* the shape of "lightweight decoder head
over a frozen encoder." At d=512 with a 1024→512 cross-projection it is roughly ~17M trainable —
inside the 29.2M head budget already validated on a 4090.

Two calls to make firmly:

1. **Take the architecture, not the weights.** SAN's *shape* is what transfers. Needle's pretrained
   weights are function-call-shaped and will not transfer to span extraction. Train from scratch.
2. **Use a tiny output vocab.** Relation names + digits + punctuation is ~100 tokens, not 8192.
   The tied output projection becomes nearly free and decode gets very fast. (The alternative —
   align to ModernBERT's tokenizer so span indices are directly meaningful — is mutually exclusive
   with this. Pick one deliberately.)

And obey their own lesson #4: stage the SAN head in *after*, with reduced LR on the extension block.
A fresh generative head has large early gradients and will drag the extension around.

### B. Two-level abstention, and tasks-as-tools

ModernBERT's task surface is ~6–8 interfaces — small enough to fit entirely in Needle's context,
which makes it the one routing problem where ToolRAG isn't even needed. Exposing
`classify_nli(premise, hypothesis)`, `extract_spans(text, relation)`, `score_complexity(text)`,
`embed(text)` as Needle tools makes the heads addressable in natural language. That is the JMFTS
agent-memory product, and on the robot it is "answer without waking the upstream LLM."

But there are **two different confidences**, and conflating them is a trap:

- **Routing confidence** — did we pick the right task? Answered by Needle's decode uncertainty.
- **Task confidence** — given we ran `classify_nli`, is the answer right? Answered by ModernBERT's
  abstention head.

These are not interchangeable. The abstention head's input is 46 dims of NLI/complexity/span/
alignment logits; it has never seen a tool-selection feature. Feeding Needle's output to it works
for **proposal A** (where the SAN head generated the span answer — genuinely the object the head was
built to score) but not for routing.

The correct shape is **two-level abstention that composes**: level 1 abstains on the route ("I don't
know which tool"), level 2 abstains on the execution ("I ran it, the answer is unreliable"), and
they multiply into a calibrated end-to-end confidence. This is just ModernBERT's own cross-view
consistency lifted one level, where the views become *the router's choice* and *the executed head's
output*.

**The socket already exists.** `MultiViewAbstentionHead` takes `num_tasks=8` with a
`task_embedding`, and `task_id` is already threaded through `ModernBERTMultiTask.forward()`. Its own
CLAUDE.md says "Task ID embedding enables task-specific abstention." **The router's choice can
literally be the `task_id`.** The plug was built before the socket had anything to accept.

### C. Give Needle abstention — transfer the *method*, not the weights

`ROADMAP.md` §4 records that Needle over-calls: "given any input it emits some call," no trained
abstention, recommendation leaning downstream. ModernBERT already built and validated the machine —
0.430 error-correlation, 95.2% accuracy at 37% coverage, and, critically, *difficulty-aware*
(12% abstain on SNLI, 54–60% on ANLI).

The transferable asset is **Phase 2**, which is model-agnostic: run the model, derive abstention
labels from whether it was actually right, train a tiny head on those labels. Do **not** transfer
weights — 46 dims of NLI/complexity/span features are meaningless for Needle, and that checkpoint
has a live shape bug anyway (§6).

The twist that makes this *better* on Needle than on ModernBERT: **under llguidance you know how
many tokens were legal at every decode step.** A grammar-forced step carries zero model uncertainty
by construction. So Needle's uncertainty can be computed over free-choice steps only — tool-name
logprob margin, argument-value logprob at the branch points — rather than muddy whole-sequence
perplexity. That is a cleaner confidence feature than anything ModernBERT has access to, and neither
project has built it.

`DECODING_RIGOR.md` already notes the grammar must admit a `no_applicable_operation` branch. The
composition: the **grammar makes the no-op legal**, the **abstention head decides whether to take
it**, and ModernBERT's coverage/accuracy curve is **how the threshold gets calibrated**. Three
existing pieces, one mechanism.

Also closes an open question: `ROADMAP.md` §3 asks whether decoder logprobs are accessible. They
are — `kv_batch.py` returns full `(B, m, V)` logits.

### D. Vector side-channel into Needle's encoder

Mechanically almost free, and recent work made it freer: `cross_kv()` takes `enc_out` as a plain
`(B, enc_max, d)` tensor, so "add a vector input" is *project 1024→512, concatenate k rows onto
`enc_out`, extend the mask by k*. **Zero decoder changes.** Matryoshka makes truncation-dim →
slot-count a tuning knob rather than a rebuild.

The sharpening that decides whether this is worth building: **do not feed it an embedding of the
query the encoder is already reading.** A cross-attention encoder holding the full text gains little
from a pooled vector of that same text. Feed what the text does *not* contain:

- retrieved JMFTS neighbours (context the query alludes to but does not state)
- top-k tool-description embeddings from ToolRAG — already computed for retrieval, free at inference
- corpus-level priors the 8192-token BPE vocab physically cannot represent

That last is the underrated one. Needle's vocab is 8192, trained on synthetic function-call data.
JMFTS identifiers, code symbols, and domain jargon get shredded into subword confetti. A ModernBERT
embedding survives that tokenizer mismatch entirely. **The vector is not extra capacity — it is a
side channel around a vocabulary bottleneck.**

Profile-dependence is severe and must be decided, not discovered: on the **JMFTS server** the
encoder is already resident, so marginal cost is zero. On the **robot** it means +0.30–0.79 GB of a
contended 8 GB pool and an extra forward pass inside a 200 ms turn. This forks the deployment
profile — likely: side-channel on server/harness, text-only or distilled-student on robot.

### E. ToolRAG — V3's matryoshka `embed` mode answers a Needle roadmap question

`ROADMAP.md` §3 asks whether Needle should expose a tool-ranking head or JMFTS should embed tool
descriptions in pgvector. V3's `embed` mode is that embedder — already scoped, already needed for
JMFTS retrieval, and tool descriptions are short enough that 256-dim truncation is ample.
**Don't build a ranking head in Needle.**

It pays back immediately. All-10-tools is ~584 encoder tokens (`enc_max`/`ENC_PAD` = 640), and
`experiments/kv_bench/README.md` flags cross-attention over ~600 positions as the dominant per-step
cost. Top-k=4 cuts that to ~200: roughly a 3× reduction in the cross-K/V cache — the exact thing
dominating the 8.7 GB peak at B=256 — and on the robot it is 3× off both prefill and per-step
memory traffic, which is the binding constraint there.

### F. Data flywheel — same wall, opposite sides

Both projects document *the identical failure*: training distribution ≠ JMFTS corpus. ModernBERT's
report is blunt ("SNLI/MNLI is news/fiction/speech; JMFTS is code, tool calls, conversations");
Needle needs `{query, tools, answers}` in a register it has never seen. They can bootstrap:

- ModernBERT's **contradiction channel** is the one output its own report calls production-ready and
  zero-shot (>0.95 confidence on irrelevance, while entailment is ~98% false positives). Use it as a
  **hard-negative miner**: tools whose descriptions a query contradicts become exactly the hard
  negatives `ROADMAP.md` §4 says are needed to train `no_applicable_operation`.
- Inversely, Needle at 21,635 tok/s sweeps the whole corpus and emits structured extractions cheaply
  — the "affordance sweeper" already in Needle's speculative section — producing labelled pairs in
  JMFTS register for ModernBERT.

The agent harness is the natural collection point: it already stores searchable conversation
history, which is *labelled interaction data in exactly the target register*.

---

## 5. Profile × proposal matrix

| Proposal | Robot | Agent harness | JMFTS server |
|---|---|---|---|
| A. SAN span decoder | ✔ if distilled small | ✔✔ batched | ✔✔ |
| B. Tasks-as-tools + 2-level abstention | ✔✔ (avoid upstream LLM) | ✔✔ | ✔ |
| C. Needle abstention | ✔✔ (**safety-critical**) | ✔ (cost gate) | ✔ |
| D. Vector side-channel | ✘ memory-contended | ✔ | ✔✔ free |
| E. ToolRAG | ✔✔ (3× prefill + memory) | ✔ | ✔✔ |
| F. Data flywheel | consumer | **producer** | producer |

Note where C lands. On the robot, abstention is not a quality nicety — `DECODING_RIGOR.md` §1 is an
argument that unconstrained argument values must never reach an actuator. Grammar handles *illegal*;
abstention handles *legal but wrong*. The robot is the profile that needs both, and it is the one
currently running with neither.

---

## 6. The unlock: Phase M may be moot, which revives the project

ModernBERT-NLI was shelved when JMFTS moved to matryoshka embeddings, because the implied rework was
daunting. Look at what that rework actually was — V3 Phase M: unfreeze the 395M base, contrastively
train it for matryoshka, then **re-run every downstream phase**, because V3's own compatibility
table says v2 heads do not survive a changed base. ~11–13 hours and a full revalidation.

**But Phase M existed to collapse two models into one, killing the second GPU process. If JMFTS
already has matryoshka retrieval from elsewhere, that premise is gone — and with it the only reason
to touch the base at all.** Which means:

- the base stays **frozen and stock**
- the 23 GB of v2 checkpoints in `outputs/v2/` (phase0 → phase0b → phase0c → phase0c_newtax →
  phase1 → phase2 → phase3) remain **valid**
- what is left of the project — NLI, argument mining, abstention, spans — needs **no retraining**
- and the one genuinely broken component, the span head, is exactly what proposal A replaces

The path forward is plausibly **one new head on a frozen base**, not a pipeline rebuild. That
reframing is worth more than any single proposal here, and it is what makes A cheap enough to
justify.

Two loose ends before committing:

1. **Abstention checkpoint shape bug.** `logits_proj` expects 46 dims, checkpoint has 44 (v2
   architecture drift). The argument-mining experiment hit this and worked around it by substituting
   DeBERTa entirely. Needs fixing or a retrain of that head alone (Phase 3 only, ~1 hour).
2. **A stale blocker worth deleting.** Both April 2026 experiments ran CPU-only, citing a CUDA driver
   mismatch (~300 ms/doc; 472 s for 8,640 pairs). **That is fixed.** Verified 2026-07-24 in
   `/storage/ModernBERT-NLI-advanced/venv`: `torch 2.9.1+cu128`, `torch.cuda.is_available() → True`,
   RTX 4090, driver 570.86.10. Those experiments are free to re-run ~100× faster.

Two methodology transfers come with that re-run, both learned the hard way in `GPU_NOTES.md` §5:
**pad to fixed shapes** (variable-length input caused per-prompt XLA recompilation — a ~1.8 s/prompt
tax that silently corrupted a headline number), and **synchronise before stopping the timer**
(`torch.cuda.synchronize()` is the `block_until_ready` analogue). The second bug will bite any GPU
re-run of the argument-mining sweep immediately.

---

## 7. Open questions and measurement plan

Numbers marked *estimate* above are exactly that. In priority order:

1. **Measure Needle on an Orin Nano.** Everything in §2.1 rests on the claim that the robot is
   compute-bound rather than dispatch-bound. Run the existing 4-config benchmark (`bench.py`) on the
   device. If KV+JF lands near the CPU column (10.5×), the robot story is confirmed and batch-1
   decode work is revalidated. If it lands near the 4090 column (1.2×), the robot is *also*
   dispatch-bound and the lever is export/fusion instead. **This single measurement decides the
   robot roadmap** and it reuses a benchmark that already exists.
2. **Establish the actual conversational-turn budget.** How many ms does the language stack get
   after ASR and before TTS? Everything downstream is sized by that number, and it is currently
   assumed (~200–300 ms), not known.
3. **Confirm what JMFTS's matryoshka retrieval actually runs.** §6's unlock is conditional on
   retrieval being solved elsewhere. If it isn't, Phase M is back on the table and the calculus
   reverts.
4. **Does the SAN decoder head actually beat BIO on spans?** The argument in §4A is structural, not
   empirical. The v2 eval harness and per-relation span eval already exist; the comparison is
   apples-to-apples on the same frozen base.
5. **Is the vector side-channel non-redundant in practice?** Ablate: query-only embedding (expected:
   marginal) vs retrieved-neighbour embeddings (expected: real). If query-only is marginal and
   neighbours help, §4D is confirmed as a side channel rather than added capacity.
6. **Does the export seam survive jump-forward?** Prototype chunked `extend()` under ONNX/TensorRT
   before committing to the robot export path.

---

## 8. Anti-patterns — what not to merge

- **Don't put NLI heads on Needle's encoder expecting NLI numbers.** d=512, no FFN, 8192-token vocab,
  pretrained on synthetic function-call text. The extension-block trick works *because* the base is
  395M pretrained on 2T tokens. Needle heads should predict what Needle's pretraining supports —
  tool identity, argument spans, call/no-call — not entailment.
- **Don't use ModernBERT to generate.** It is an encoder; constrained decode is Needle's reason to
  exist.
- **Don't transfer abstention *weights*.** Transfer Phase 2, the labelling procedure.
- **Don't transfer Needle's *weights* to the span head.** Transfer the SAN architecture.
- **Don't cross-train the two models.** Build **one model with two output modalities**
  (discriminative heads + SAN decoder head) over one shared frozen base. Less romantic; it is the
  version that survives ModernBERT-NLI's own lesson #4.
- **Don't let the robot profile drive server architecture, or vice versa.** They want different
  bases (base vs large), different batch regimes (1 vs 256), and different answers on the vector
  side-channel. That is the *point* of the family framing — resist collapsing them back into one
  model to feel tidy.

---

## 9. Repo boundaries

Per `ROADMAP.md`'s existing boundary section, and extending it:

| Belongs in | What |
|---|---|
| **cactus-needle** (here) | SAN architecture work, KV-cache/batching, grammar+jump-forward decode, export paths, base-model abstention hooks (logprob/legal-token-count exposure) |
| **ModernBERT-NLI-advanced** | the SAN decoder span head, two-level abstention head, Phase-2 label generation, frozen-base head training |
| **jmfts** | op catalog and tool schemas, Needle fine-tuning data + weights (`jmfts-needle/`), the ToolRAG op-embedding index, per-profile deployment configs |

JMFTS already runs a separate Needle fine-tuning track. Nothing here replaces it — this document is
about what the *base models and shared architecture* should become so that track has more to work
with.

---

## 10. Suggested order

Sequenced by (unblocks-the-most) ÷ (cost), not by appeal:

1. **Measure Needle on the Orin** (§7.1). Cheapest, decides the most, reuses an existing benchmark.
2. **Confirm the Phase M question** (§7.3). One conversation with the JMFTS side; either revives a
   shelved project or doesn't.
3. **Fix the abstention head shape bug** (§6.1). ~1 hour retrain, unblocks every abstention idea.
4. **SAN decoder span head** (§4A). The highest-value build, and cheap *only if* 2 comes back
   favourably.
5. **Needle abstention via free-choice-step uncertainty** (§4C). Depends on 3 for calibration
   methodology.
6. **ToolRAG** (§4E). Independent of everything above; helps every profile; mostly a JMFTS-side build.
7. Everything else.
