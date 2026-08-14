# Needle — Agent Guide

> **TL;DR:** Needle is a **26M-parameter encoder-decoder transformer** for **single-shot function/tool calling**, built on JAX/Flax. It strips FFNs entirely from the architecture ("Simple Attention Network"), uses gated residuals, ZCRMSNorm, Muon+AdamW dual optimizers, INT4 fake quantization, and a CLIP-style contrastive head. Pretrained on PleIAs/SYNTH (200B tokens), post-trained on ~2B tokens of Gemini-synthesized tool-call data. Runs on TPU (multi-host pmap) and GPU.

---

## Project Identity

| Aspect | Detail |
|---|---|
| **What** | Tiny function-calling model (~26M params) for on-device / edge AI |
| **Language** | Python 3.11+, JAX/Flax, NumPy, SentencePiece |
| **Repo** | `cactus-compute/needle` (this is a downstream fork: JMFTS) |
| **Weights** | [HuggingFace: Cactus-Compute/needle](https://huggingface.co/Cactus-Compute/needle) |
| **Dataset** | [Cactus-Compute/tool-calls](https://huggingface.co/datasets/Cactus-Compute/tool-calls) + PleIAs/SYNTH (pretrain) |
| **License** | MIT |

---

## Read this first: there are **two** models in this repo

Everything below this section describes **Needle 1** — the 26M encoder-decoder in `needle/`,
the repo's upstream subject. Most recent work in this repo is on a *different* model, and
confusing the two will send you to the wrong files.

| | Needle 1 | Needle 2 |
|---|---|---|
| where | `needle/` | `needle2/` |
| what | 26M encoder-decoder (12 enc / 8 dec), no FFN | 43.63M **decoder-only**, 27 layers, d=512, 8Q/4KV |
| extras | contrastive head, gated residuals | mHC 4-lane residual + Sinkhorn, Engram n-gram memory, Hadamard MLP, CQ 2/3/4-bit weights |
| provenance | upstream source + released weights | **reverse-engineered from a shipped Cactus binary**; reference is `upstream/v2` @ `741ee89` |
| status | as documented below | CUDA port, 592 tok/s single-stream, 59.5k tok/s at B=256; grammar-constrained decoding 40% → 86% schema-valid |

Needle 2 has its own documentation and does not follow the conventions below:

- `needle2/REVERSE_ENGINEERING_REPORT.md` — how the architecture and weights were recovered
  from the binary. §6.1 is required reading before you trust any float-distance check.
- `needle2/GPU_PORT_NOTES.md` — the CUDA port's measurement log. **Start at its "Current
  state" section**; the rest is chronological and contains results that later sections
  overturn.
- `needle2/gpu/README.md` — question → module map for the port.
- Grammar-constrained decoding and speculation live in `needle2/extract/`
  (`bench_grammar.py`, `bench_arms.py` — five toggleable arms, `bench_arms.py report`
  also prints the host-cost model) and are written up in
  `REVERSE_ENGINEERING_REPORT.md` §11. Note §11.5's warning about unanchored JSON-Schema
  `pattern`, which makes the grammar *slower* than no grammar, and §11.7's correction of
  the earlier "host masking is a net loss at every batch size" claim — it is not.
- Tool retrieval (ToolRAG) is `needle2/extract/toolrag.py`, written up in
  `REVERSE_ENGINEERING_REPORT.md` §14. The shipped binary's tool retriever is the
  `contrastive_head` we already extract, verified to 0.97 cosine against the binary's own
  `--tool-index` file; 99.5% top-3 on the same 200 examples the decoding arms use. It is a
  prompt-side lever, so it composes with everything in §11 rather than competing with it —
  but *not*, in the shipped engine, with KV prefix caching, which it disables outright at
  six tools. `demo/README.md` has that half, measured through the C API.

The two share this repo and a name, and nothing else. Weights, tokenizer vocabulary
(8192 for Needle 2), architecture, and training pipeline are all different. `needle/`'s CLI,
checkpoints, and training code have no bearing on Needle 2.

---

## High-Level Architecture

```
Text query ──► Encoder (12 layers, self-attention only, no FFN)
                           │
Tools JSON ──►<tools>───►  │
                           ▼
                      Decoder (8 layers, self-attn + cross-attn)
                           │
                           ▼
                    Tied output linear ──► softmax ──► tool call JSON
```

**Key architectural notes:**

- **Encoder blocks** have **self-attention + gated residual only** (no FFN). Bidirectional encoding sees full tool definitions at once.
- **Decoder blocks** have **self-attention + cross-attention + gated residual** (no FFN). Cross-attention attends to encoder output (fixed-size KV, not full input re-attention at each step).
- **No FFNs anywhere** — the model argues that softmax is itself nonlinear and that tool calling is "retrieval-and-assembly" (align/copy between input and output), which cross-attention handles directly.
- **Tied embeddings**: input embedding and output projection share weights.
- **Gated residuals**: `x = x + sigmoid(gate) * sublayer(...)`, gate initialized to 0 → starts as damped identity.
- **ZCRMSNorm**: zero-centered, initialized to identity (γ=0 → factor of 1).
- **Contrastive head**: encoder output → mean-pool → Dense(128) → L2-normalize. Used for tool retrieval (cosine similarity).

---

## Directory Structure

```
needle/                          # Main package
├── __init__.py                  # Public API: SimpleAttentionNetwork, generate, load_checkpoint, etc.
├── cli.py                       # CLI entry point (argparse → subcommands)
│
├── model/                       # Model definition and inference
│   ├── architecture.py          # Core model: SimpleAttentionNetwork, Encoder, Decoder, blocks, masks
│   ├── run.py                   # Inference: generate(), generate_batch(), load_checkpoint(), retrieval
│   ├── constrained.py           # Grammar-constrained decoding (JSON trie + state machine)
│   ├── export.py                # Matryoshka sub-model export (FFN width slicing)
│   ├── quantize.py              # INT4/INT8 fake quantization with straight-through estimator
│   └── __init__.py
│
├── dataset/                     # Data loading, tokenization, generation
│   ├── dataset.py               # VarLenArray, packing, batch loading, contrastive pair building
│   ├── tokenizer.py             # SentencePiece wrapper, train_tokenizer(), get_tokenizer()
│   ├── tokenize.py              # Standalone tokenization pipeline (train + push to HF)
│   ├── generate.py              # Gemini-based data synthesis for custom tools
│   └── __init__.py
│
├── training/                    # Training loops
│   ├── train.py                 # Full training with packing, contrastive loss, eval
│   ├── pretrain.py              # Pretraining on PleIAs/SYNTH (streaming, simple CE loss)
│   ├── finetune.py              # Finetuning on user-provided JSONL (auto data split, eval)
│   ├── eval.py                  # Benchmark: PPL, tool-call metrics, throughput, retrieval
│   ├── optim.py                 # Muon optimizer + AdamW + WSD schedule
│   └── __init__.py
│
├── ui/                          # Web UI (Flask-like HTTP server)
│   ├── server.py                # ThreadingHTTPServer: generate, finetune, load-model endpoints
│   └── static/                  # Frontend: index.html, app.js, style.css
│
└── utils/                       # Utilities
    ├── distributed.py           # Checkpoint download/upload, pmap helpers, partial_load_params
    ├── tpu.py                   # TPU lifecycle management (create, connect, sync, train, delete)
    └── gcs.py                   # GCS utilities
```

---

## Core Modules (What to Know)

### 1. Architecture (`needle/model/architecture.py`)

The single most important file. Contains:

- **`ZCRMSNorm`** — zero-centered RMSNorm, gamma init=0.
- **`TransformerConfig`** — dataclass with all hyperparameters (d_model=512, 8H/4KV, 12enc/8dec, etc.).
- **`MultiHeadAttention`** — GQA, QK-norm, RoPE on both Q and K.
- **`EncoderBlock`** — self-attn only (no FFN), gated residual.
- **`DecoderBlock`** — self-attn + cross-attn (no FFN), gated residuals.
- **`SimpleAttentionNetwork`** — the full model. Methods:
  - `encode_text()` / `encode()` — encoder forward
  - `decode()` — decoder forward, returns logits
  - `forward_contrastive()` — contrastive embedding head
  - `forward_masked()` — per-token loss computation
  - `forward_with_aux()` — eval-only, per-width PPL
  - `init_all()` — dummy forward to init all params
- **Mask utilities**: `make_causal_mask`, `make_padding_mask`, `make_packing_mask`, `make_causal_packing_mask`, `make_cross_packing_mask`

### 2. Inference (`needle/model/run.py`)

- **`generate()`** — single example generation with optional grammar-constrained decoding
- **`generate_batch()`** — batch generation across multiple queries
- **`load_checkpoint()`** — loads .pkl checkpoint, casts params to bf16
- **`encode_for_retrieval()`** / **`retrieve_tools()`** — contrastive tool retrieval
- **`normalize_tools()`** — converts tool names to snake_case for consistency
- **`restore_tool_names()`** — maps snake_case back to original names

### 3. Constrained Decoding (`needle/model/constrained.py`)

- **`Trie`** — character-level prefix tree for valid tool names and argument keys
- **`ToolConstraints`** — builds name trie + param tries from tool JSON
- **`JsonStateMachine`** — tracks position in compact JSON output to know when to constrain
- **`ConstrainedDecoder`** — batch-aware, integrates with generate() by masking logits to -inf for invalid tokens
- Correctly handles nested JSON values (doesn't constrain values, only names and keys)

### 4. Training (`needle/training/train.py`)

- Uses **pmap** for multi-host/multi-device training
- **Sequence packing**: variable-length sequences packed into dense bins with segment IDs
- **Loss computation**: token-level weighted CE (name=2.0x, value=4.0x, key=1.5x, base=1.0x) + z-loss (1e-4) + contrastive loss (0.1x weight)
- **Fake quantization**: INT4 every 100 steps as regularization
- **Epoch-end eval**: generation + tool-call F1 metrics, checkpoint selection by call_f1
- **W&B logging** (opt-in with `--wandb`)
- Distributed checkpoint saving and upload to HuggingFace

### 5. Optimizers (`needle/training/optim.py`)

- **Muon**: orthogonalize 2D+ grads via Newton-Schulz iteration + Nesterov momentum. Applied to Dense kernels only. LR=0.02, WD=0.01.
- **AdamW**: applied to everything else. LR=3e-4 (scales with device count).
- **WSD schedule**: Warmup-Stable-Decay (linear warmup → constant peak → cosine decay)
- Global gradient clipping at 1.0

### 6. Data (`needle/dataset/dataset.py`)

- **`VarLenArray`** — variable-length storage with offsets (flat array + offset array), on-demand padding
- **`pack_sequences()`** — first-fit-decreasing bin packing with vectorized search
- **`prepare_tool_call_pairs()`** — tokenizes query/tools/answers, builds encoder-decoder pairs with loss classes
- **`get_batches()`** — sorted-by-tool-count batching, then shuffled within each count group
- **`PrefetchIterator`** — background thread prefetch wrapper for batch generators
- **Token classes**: 0=base (JSON structure), 1=name, 2=value, 3=key (stored per-token in loss array)

### 7. Finetuning (`needle/training/finetune.py`)

- **`finetune_local()`** — main entry point for user finetuning
  - Loads user JSONL → per-tool split (train/val/test)
  - Tokenizes with temp cache
  - Runs full training via `train()` with checkpoint selection
  - Evaluates base vs. finetuned on held-out test set
- Requires **≥120 examples per tool** (warning if fewer)
- Auto-downloads base checkpoint from HuggingFace if not local

### 8. Web UI (`needle/ui/server.py`)

- `needle playground` launches a ThreadingHTTPServer on port 7860
- Endpoints: `/generate`, `/finetune`, `/load-model`, `/finetune/status`, `/download/*`
- Finetune flow: generate data via Gemini → validate → train → evaluate → bundle as ZIP
- CSRF protection (same-origin check), per-request body size limits
- Upload .pkl checkpoint files for custom models

---

## CLI Reference

```
needle <command> [args]

train                        Full training on tokenized data
  --name STR                 Experiment name (default: baseline)
  --checkpoint PATH          Resume from checkpoint
  --init-from PATH           Partial param init from base model
  --epochs INT               Default: 1
  --batch-size INT           Per-device batch size
  --lr FLOAT                 Adam LR (default: 3e-5, scaled by device count)
  --muon-lr FLOAT            Muon LR (default: 0.02, sqrt-scaled)
  --d-model INT              Default: 512
  --num-heads INT            Default: 8
  --num-kv-heads INT         Default: 4
  --num-layers INT           Encoder layers (default: 12)
  --num-dec-layers INT       Decoder layers (default: 8)
  --max-enc-len INT          Default: 1024
  --max-dec-len INT          Default: 512
  --wandb                    Log to Weights & Biases
  --dtype FLOAT32|BF16       Default: bfloat16
  --contrastive-weight FLOAT CLIP contrastive loss weight (default: 0.1)
  --w-name FLOAT             Tool name loss weight (default: 2.0)
  --w-value FLOAT            Arg value loss weight (default: 4.0)
  --w-key FLOAT              Arg key loss weight (default: 1.5)
  --checkpoint-dir DIR       Default: checkpoints/
  --eval-every INT           Eval every N steps (default: 1000)

pretrain                     Pretrain on PleIAs/SYNTH (streaming CE loss)
  --epochs INT, --batch-size INT, --lr FLOAT, --wandb, etc.

finetune <data.jsonl>        Finetune on custom JSONL data
  --epochs INT, --batch-size INT, --checkpoint DIR
  --cache-dir DIR            Temp cache (auto-removed if not specified)

run --checkpoint PATH \
     --query "..." --tools '[...]'
                              Single inference

eval --checkpoint PATH       Evaluate: PPL, tool-call metrics, throughput
  --batch-size INT           Default: 32
  --tool-call-samples INT    Default: 200
  --throughput-runs INT      Default: 10

tokenize                     Tokenize dataset (train tokenizer + pack)
  --max-samples INT          Limit per split (dev/test)
  --shuffle-tools            Default: True

generate-data --num-samples N
                              Generate data via Gemini API

playground [--port 7860]     Launch web UI

tpu <action> NAME [args]     TPU management: create, connect, setup, sync,
                              train, pretrain, claude, stop, start, delete, list
```

---

## Tokenizer & Data Format

### Tokenizer

- **SentencePiece BPE**, vocab=8192
- Custom tokens: `<pad>=0, <eos>=1, <bos>=2, <unk>=3, <tool_call>=4, <tools>=5`
- Auto-downloaded from HF: `Cactus-Compute/needle`

### JSONL Training Format

Each line has three fields:

```json
{"query": "What's the weather in Paris?",
 "tools": "[{\"name\":\"get_weather\",\"description\":\"Get current weather for a city.\",...}]",
 "answers": "[{\"name\":\"get_weather\",\"arguments\":{\"location\":\"Paris\"}}]"}
```

- `tools` and `answers` are **JSON-encoded strings** (not nested objects)
- Provide **≥120 examples per tool** for stable finetuning

### Encoder/Decoder Input Construction

- **Encoder**: `[query_tokens..., <tools>, tools_tokens...]` truncated to `max_enc_len`
- **Decoder input**: `[<eos>, <tool_call>, answer_tokens...]`
- **Decoder target**: `[<tool_call>, answer_tokens..., <eos>]`
- Per-token loss classes: base (JSON structure)=0, name=1, value=2, key=3

---

## Model Serialization

- **Format**: Python pickle (`.pkl`) containing `{"params": pytree, "config": dict}`
- **Params**: JAX pytree of numpy arrays, stored in float16
- **Config**: `TransformerConfig.__dict__`
- **Known issue**: Planned migration to safetensors (see `ROADMAP.md`, item #1)

### Matryoshka Export

```python
from needle.model.export import export_submodel

export_submodel("checkpoints/needle_base.pkl", factor=4, output="checkpoints/needle_4x.pkl")
```

Slices only FFN interior dimensions (gate/up/down proj). Attention, embeddings, norms unchanged.

---

## Constrained Decoding

Grammar-constrained decoding ensures valid JSON output by:

1. Building a **character-level trie** of all tool names and argument keys
2. Tracking a **state machine** that parses the output JSON character-by-character
3. **Masking logits** to -inf for invalid tokens at each step

The state machine transitions through:
- `FREE` → unconstrained generation
- `IN_NAME` → after `"name":"` — constrain to valid tool names
- `IN_ARG_KEY` → inside `"arguments":{` — constrain to valid parameter keys

Argument values remain unconstrained (can be any JSON value).

---

## Training Details

### Loss Components

1. **Cross-entropy** (per-token, class-weighted):
   - Base tokens: 1.0×
   - Tool names: 2.0×
   - Argument values: 4.0×
   - Argument keys: 1.5×

2. **Z-loss**: 1e-4 × mean(logsumexp(logits)²) — logit stability

3. **Contrastive loss** (CLIP-style, 0.1× weight):
   - Pair query embeddings with positive tool embeddings per batch
   - In-batch negatives provide the contrastive signal
   - Learnable temperature via `log_temp` param

### Packed Batching

- Variable-length sequences packed into dense bins via **first-fit-decreasing** bin packing
- Segment IDs track which original sequence each position belongs to
- Block-diagonal self-attention mask + cross-packing mask ensure correct attention masking

### Dual Optimizer Strategy

| Param type | Optimizer | LR | Weight decay |
|---|---|---|---|
| Dense kernel weights | Muon | 0.02 (√N-scaled) | 0.01 |
| Everything else | AdamW | 3e-5 (×N-scaled) | 0.0 |

Muon's Newton-Schulz orthogonalization prevents representation collapse in the FFN-less architecture.

### Fake Quantization

- **INT4** symmetric group-wise (group_size=32) fake quantization every 100 steps
- Straight-through estimator for gradient flow
- Acts as weight noise regularization + deployment-ready quantization

---

## Evaluation Metrics

| Metric | What it measures |
|---|---|
| **JSON parse rate** | % of predictions that are valid JSON |
| **Name F1** | F1 on tool name prediction (per-query) |
| **Call F1** | F1 on full tool call (name+args) prediction |
| **Exact match** | % of queries where predicted calls exactly equal reference |
| **Args accuracy** | % of argument keys where predicted value matches reference |
| **Value accuracy** | % of matched keys where values match exactly |
| **Param hallucination** | Fraction of predicted params not in tool schema |
| **Perplexity** | Standard token-level perplexity on validation set |
| **Recall@k** (retrieval) | Contrastive tool retrieval quality |
| **MRR** (retrieval) | Mean reciprocal rank of positive tools |
| **Throughput** | Tokens/sec on single generation |

---

## Key Dependencies

| Package | Purpose |
|---|---|
| `jax` / `jaxlib` | Core tensor computation (CPU/GPU/TPU) |
| `flax` | Neural network framework (linen API) |
| `optax` | Optimization (Muon, AdamW, schedules) |
| `sentencepiece` | Tokenizer |
| `datasets` | HuggingFace dataset loading |
| `huggingface_hub` | Model/dataset download, checkpoint upload |
| `wandb` | Experiment tracking |
| `google-genai` | Gemini API for data generation |
| `gcsfs` | GCS access |

---

## Environment Setup

```bash
# One-time setup
git clone https://github.com/cactus-compute/needle.git
cd needle && source ./setup    # Creates venv, installs deps, detects accelerator

# Activate (if not using setup)
source .venv/bin/activate
pip install -e .

# Optional: W&B for logging
export WANDB_API_KEY=your_key

# Optional: Gemini API key for data generation
export GEMINI_API_KEY=your_key
```

The `setup` script auto-detects CPU/GPU/TPU and installs the correct JAX build.

---

## Important Implementation Details

### Tool Name Normalization

Tool names are normalized to **snake_case** before encoding and restored to original names after generation. This ensures consistent tokenization across naming conventions (camelCase, PascalCase, etc.).

### Contrastive Tool Retrieval

The model's contrastive head can be used standalone for tool selection:

```python
from needle import encode_for_retrieval, retrieve_tools

q_emb = encode_for_retrieval(model, params, tokenizer, [query])
tool_embs = encode_for_retrieval(model, params, tokenizer, tool_descriptions)
# Cosine similarity gives retrieval scores
```

### Multi-Host TPU Training

```bash
# From your Mac, drive multi-host TPUs:
export HF_TOKEN=hf_...
export WANDB_API_KEY=...
needle tpu create my-tpu --type v6e-16
needle tpu train my-tpu -- --wandb --epochs 1
```

### Checkpoint Download/Upload

Checkpoints auto-download from HuggingFace if not local:
- Base model: `Cactus-Compute/needle` repo
- Training checkpoints: `Cactus-Compute/checkpoints` repo (private, uploaded from training hosts)

---

## What This Fork (JMFTS) Is Doing Differently

Per `ROADMAP.md`, this fork is preparing Needle as a **~0-cost NL→tool-call router** for the JMFTS agent-memory substrate. Key near-term work:

1. **Migrate pickle → safetensors** (security, brittleness, performance)
2. **Verify real context window** — empirically pin usable encoder budget
3. **Investigate tool-ranking signal** — can the contrastive head rank tools?
4. **Investigate abstention** — should the model learn "no tool matches"?

The load-bearing downstream idea: **ToolRAG** — use JMFTS's pgvector to retrieve top-k relevant tools so the 26M model only sees 3–6 candidates.

---

## Testing & Benchmarks

Run evaluation on a checkpoint:
```bash
needle eval --checkpoint checkpoints/needle_finetuned_*.pkl
```

This runs:
1. Perplexity on pre-packed val data (if available — run `needle tokenize` first)
2. Tool-call accuracy on stratified validation samples (single-call + multi-call pools)
3. Throughput benchmark

---

## Quick Reference: Key Paths

| File | Purpose |
|---|---|
| `needle/model/architecture.py` | Model definition (most important file) |
| `needle/model/run.py` | Inference, checkpoint loading, retrieval |
| `needle/model/constrained.py` | Grammar-constrained decoding |
| `needle/training/train.py` | Full training loop |
| `needle/training/finetune.py` | User finetuning pipeline |
| `needle/training/optim.py` | Muon + AdamW optimizers |
| `needle/dataset/dataset.py` | Data loading, packing, batching |
| `needle/dataset/tokenize.py` | Tokenization pipeline |
| `needle/dataset/generate.py` | Gemini data synthesis |
| `needle/ui/server.py` | Web UI server |
| `needle/cli.py` | CLI entry point |
| `needle/utils/distributed.py` | Checkpoint I/O, pmap helpers |
