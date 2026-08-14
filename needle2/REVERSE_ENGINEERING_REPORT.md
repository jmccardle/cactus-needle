# Needle 2 Reverse Engineering Report

**Date:** 2026-08-13
**Target:** `needle2/needle` (14.2 MB executable) + `needle2/libneedle.a` (18.7 MB static library)
**Goal:** Extract model weights + tokenizer for repackaging (GGUF / ONNX / npz)
**Status:** **CLOSED.** All 405 tensors, all roles, the tokenizer, and the codec
are confirmed against the producer-side source. Greedy decode from the extracted
weights reproduces the shipped binary's tool calls exactly (§6).

> ### Amendment 2026-08-13 — read this first
>
> Two things landed after the body of this report was written, and both change it
> materially.
>
> **1. The upstream repo has the source.** `upstream/v2` (`741ee89`) contains
> `needle/model/{architecture,quantize,export,decode}.py` — the Flax model, the
> CQ quantizer, and **the `.cact` writer itself**. The container did not need to
> be reverse-engineered; it needed to be *found*. Everything in §1–§4 below was
> independently correct, but it is now checkable against the producer, and the
> producer is the citable authority. See §9.
>
> **2. The extracted weights were wrong, and the validation in §6.1 could not
> have caught it.** CQ quantizes in a **Walsh-Hadamard-rotated basis**. The
> correct reconstruction is
>
> ```
> w_group = (codebook[idx] * norm) @ H        # H = Walsh(group)/sqrt(group)
> ```
>
> and the decoder in §2 stopped one step early, at `codebook[idx] * norm`. That
> leaves every CQ tensor in the Hadamard domain — a different matrix, not a
> scaled one. Fixed in `extract/cq.py`; verified bit-exact in §9.2.
>
> The §6.1 least-squares test returned 0.04 % on the *wrong* weights because
> right-multiplication by an invertible matrix **preserves column space**, and a
> least-squares residual only sees column space. `W` and `W @ H` are
> indistinguishable to that oracle by construction. I flagged the test's
> invariances at the time but did not check whether the specific error I was
> making lived inside them. It did.
>
> The `1/sqrt(group_size)` question left open in §6.3 is also resolved, and the
> answer is "already applied": the codebook stored in the header *is*
> `lloyd_max / sqrt(group)`, matching the writer to 0.0e+00 (§9.1).

---

## 0. The thing that unblocked it

The previous investigation treated the model as an opaque blob and tried to find a
`'CQ'` magic by scanning `.rodata`. That was a dead end for two reasons:

1. **The `'CQ'` bytes were coincidental.** There is no per-tensor magic. The
   container has a single file-level magic, `0x05E12A83`, at offset 0.
2. **`libneedle.a` was never stripped.** `needle.cpp.o` still carries
   `.debug_info`, `.debug_str`, `.debug_abbrev` and `.debug_line` — full DWARF for
   a single `needle.cpp` compilation unit, built with Zig 0.16 / libc++.

Consequence: the struct layouts did not need to be inferred at all. They can be
read directly:

```console
$ gdb -batch -q needle.cpp.o -ex "ptype /o needle::Tensor"
/* offset      |    size */  type = struct needle::Tensor {
/* 0x0000      |  0x0001 */    uint8_t dtype;
/* 0x0001      |  0x0001 */    uint8_t ndim;
/* 0x0004      |  0x0010 */    uint32_t shape[4];
/* 0x0014      |  0x0004 */    uint32_t group;
/* 0x0018      |  0x0004 */    uint32_t bits;
/* 0x0020      |  0x0008 */    const uint8_t *data;
/* 0x0028      |  0x0008 */    uint64_t nbytes;
                               /* total size (bytes):   48 */
```

`needle::Config`, `needle::LayerWeights`, `needle::Cact`, `needle::Tokenizer` and
`needle::Engine` all come out the same way. Everything below follows from those
plus the disassembly of `Cact::load` and `Engine::load`.

---

## 1. Container format (`.cact`)

The weights are a standalone blob, exported from `needle_embed.S.o`:

```console
objcopy -O binary --only-section=.rodata needle_embed.S.o w.bin
head -c 13737807 w.bin > needle2.cact     # needle_weights_end = 0xd19f4f
```

Layout, from `needle::Cact::load(uint8_t const*, size_t)`:

| Offset | Size | Contents |
|---|---|---|
| `0x000` | 120 | header (below) |
| `0x078` | 112 | codebook, 28 × f32 |
| `0x0E8` | 44 × 405 | tensor descriptors |
| … | rest | tensor payloads, addressed by explicit offset |

### 1.1 Header (120 bytes, all `uint32` LE except the last)

On-disk order differs from the in-memory `Config` field order; this is the disk order.

| Off | Field | Value | | Off | Field | Value |
|---|---|---|---|---|---|---|
| `0x00` | magic | `0x05E12A83` | | `0x3C` | engram_sub_dim | 128 |
| `0x04` | num_tensors | 405 | | `0x40` | num_engram_tables | 4 |
| `0x08` | codebook_len | 28 *(hard-checked)* | | `0x44` | engram_conv_taps | 4 |
| `0x0C` | kv_window_train | 256 | | `0x48` | engram_conv_dilation | 3 |
| `0x10` | kv_bits_train | 8 | | `0x4C` | num_engram_orders | 2 |
| `0x14` | vocab | 8192 | | `0x50` | engram_orders[0..3] | 2, 3, 0, 0 |
| `0x18` | d_model | 512 | | `0x60` | num_engram_sites | 2 |
| `0x1C` | num_heads | 8 | | `0x64` | engram_sites[0..3] | 2, 15, 0, 0 |
| `0x20` | num_kv_heads | 4 | | `0x74` | rope_theta (f32) | 100000.0 |
| `0x24` | num_layers | 27 | | | | |
| `0x28` | head_dim | 64 *(must be 64 or 128)* | | | | |
| `0x2C` | max_seq_len | 2048 | | | | |
| `0x30` | hada_n | 512 | | | | |
| `0x34` | mhc_lanes | 4 | | | | |
| `0x38` | engram_slots | 8192 | | | | |

`group_size` is **not** read from the file — `Cact::load` hardcodes it to 128
(`movl $0x80,0x2c(%rdi)`). `mla_latent` / `mla_rope_dim` are zeroed, i.e. the
MLA path exists in the code but is disabled in this checkpoint.

### 1.2 Tensor descriptor (44 bytes)

| Off | Type | Field |
|---|---|---|
| `0x00` | u8 | dtype |
| `0x01` | u8 | ndim |
| `0x04` | u32×4 | shape |
| `0x14` | u64 | payload offset (from blob start) |
| `0x1C` | u64 | payload nbytes |
| `0x24` | u32 | group |
| `0x28` | u32 | bits |

dtypes: `1` = f16, `2` = f32 (4-byte aligned), `3` = CQ quantized, `4` = raw u8.
The loader validates `offset + nbytes <= n`, enforces per-dtype offset alignment,
and requires `group == 128` for dtype 3 — these are the
"tensor nbytes past end of file rejected" / "CQ group != engine group rejected"
strings.

Inventory: 259 × f16, 141 × CQ2, 4 × CQ4, 1 × u8 (the tokenizer). Payloads total
13.72 MB of the 13.74 MB blob.

---

## 2. CQ quantization

Payload layout is a **split** one, not interleaved:

```
[ packed codes: numel*bits/8 bytes ][ per-group f16 scales: numel/group*2 bytes ]
```

Confirmed empirically — read as a trailing block the scales are 100 % finite and
100 % positive across every CQ tensor; the interleaved and leading
interpretations give ~50 % positive, i.e. noise.

**Packing** is LSB-first. `cq4_unpack_group_avx2` is unambiguous — it is a
`vpshufb` codebook lookup where the low nibble is element *2i* and the high
nibble element *2i+1*:

```asm
vpand   %xmm1,%xmm2,%xmm3     ; b & 0x0F      -> element 2i
vpshufb %xmm3,%xmm0,%xmm3     ; codebook lookup
vpsrlw  $0x4,%xmm2,%xmm2      ; b >> 4        -> element 2i+1
vpunpcklbw %xmm2,%xmm3,%xmm4  ; interleave, low nibble first
```

**Codebook.** The single 28-float table is three concatenated sub-codebooks:

| bits | slice | levels |
|---|---|---|
| 2 | `[0:4]` | ±0.0400, ±0.1333 |
| 3 | `[4:12]` | ±0.0221 … ±0.1895 |
| 4 | `[12:28]` | ±0.0127 … ±0.2409 |

Each is the Lloyd-Max optimal quantiser for a unit Gaussian, pre-divided by
`sqrt(group_size)`. The ratio check confirms it: the 2-bit levels have
0.1333/0.0400 = 3.335, against 1.510/0.4528 = 3.335 for the textbook 4-level
Lloyd-Max quantiser.

**This is a norm-based quantiser.** The stored f16 is the group's L2 norm, and
the codebook is normalised so a correctly decoded group satisfies
`sum(cb[code]^2) ≈ 1`. That invariant is a useful self-check:

| tensor | bits | mean `sum(cb²)` per group |
|---|---|---|
| #0 embedding | 4 | 0.9931 |
| #385 | 4 | 0.9915 |
| #2 q_proj | 2 | 0.8835 |
| #388 engram table | 2 | 0.8854 |

4-bit lands on 1.00; 2-bit sits lower because four levels cannot track the norm
as tightly. Searching all rotations of the code→index map, offset 0 (direct
indexing) is the only one that preserves the invariant — every other rotation
pushes the mean to 1.1–3.2.

> The scalar loop in `cq_decode_row` reads `idx = (code + 1) % 4`. That indexes a
> **rotated copy** of the codebook that the Engine precomputes at load time, not
> the raw file table. Decoding straight from the file, use the code as-is.

Dequantisation is therefore `w[i] = codebook[bits][code[i]] * scale[group(i)]`,
modulo the open factor in §6.

---

## 3. Tensor roles

`needle::LayerWeights` gives the field set, and the binding loop in
`Engine::load` gives the exact tensor index per field (`imul $0xd0` = 208-byte
stride over the layer array, `add $0xe,%r15` = 14 tensors per layer):

Layer *L* occupies tensors **`14L+1` … `14L+14`**; tensor `#0` is the embedding.

| Slot | Field | dtype | Shape |
|---|---|---|---|
| `14L+1` | norm_in | f16 | [512] |
| `14L+2` | q_proj | CQ2 | [512, 512] |
| `14L+3` | k_proj | CQ2 | [256, 512] |
| `14L+4` | v_proj | CQ2 | [256, 512] |
| `14L+5` | q_norm | f16 | [64] |
| `14L+6` | k_norm | f16 | [64] |
| `14L+7` | gate | CQ2 | [512, 512] |
| `14L+8` | out | CQ2 | [512, 512] |
| `14L+9` | post_norm | f16 | [512] |
| `14L+10` | attn_gate | f16 | [1] — converted to f32 at load |
| `14L+11` | pre_hada_norm | f16 | [512] |
| `14L+12` | diag1 | f16 | [512] |
| `14L+13` | diag2 | f16 | [512] |
| `14L+14` | diag3 | f16 | [512] |

All 27 blocks verify against these shapes with zero mismatches. `#0` is
`[8192, 512]` CQ4 (the only CQ4 weights are the embedding and three engram
projections), `#379`–`#404` are the tail.

Note this corrects the old report's claim that the Hadamard MLP has **no**
learnable parameters: the transform itself is parameter-free, but each layer
carries three learnable diagonals (`diag1/2/3`) plus `pre_hada_norm`.

### 3.1 Tail (`#379`–`#404`)

`#379`–`#384` are per-layer global arrays (`[27]`, `[27,4]`, `[27,4,4]` —
`mhc_lanes` = 4). `#388` and `#392` are the two engram tables, `[32768, 128]`
= 4 tables × 8192 slots × 128 sub-dim, at the layer-2 and layer-15 sites, each
followed by two `[512,512]` projections and a `[4,512]` gate. `#404` is the
tokenizer.

The nine remaining tail tensors are exported under **provisional** names
(`confidence.*`, `tool_embed.*`) — their shapes fit those roles but they were
not traced through `Engine::load` the way the layer block was.

---

## 4. Tokenizer

Tensor `#404`, a self-contained 115,215-byte `u8` blob — *not* the `.rodata`
region at `0xD222E5` the old report pointed at, and not float-embedding-prefixed.

```
u32 vocab_size                       = 8192
u32 pad_id, eos_id, bos_id, unk_id   = 0, 1, 2, 3
u32 flags                            = 0x101
8192 x { f32 score; u8 type; u16 len; char surface[len] }
```

The blob is consumed exactly, with no trailing bytes. Types: 7922 NORMAL,
256 BYTE (`<0xNN>`), 10 USER_DEFINED, 3 CONTROL, 1 UNKNOWN. Scores are exactly
`-rank`, i.e. BPE merge order expressed as descending scores — the same
convention llama.cpp's SPM path uses, so no separate merges table is needed.

**Validated end to end.** Running the binary with `NEEDLE_DEBUG=1` prints its own
token ids, and decoding them with the extracted vocab reproduces the prompt and
the chat template exactly:

```
[debug] prefix ids: 2 8042 4 573
[debug] turn ids: 24 3836 444 306 3065 331 4767 8100 5 24 4 612 24

decoded -> '<s> <|im_start|>user'
        -> '\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n'
```

Template is ChatML with `<think>`, `<tools>`, `<tool_call>`, `<tool_result>` pairs.

---

## 5. Toolkit

`needle2/extract/` — pure Python + numpy, no linking against `libneedle.a` needed.

| File | Purpose |
|---|---|
| `cact.py` | container parser; replicates the loader's own bounds/alignment checks |
| `cq.py` | CQ2/3/4 dequantiser + the `sum(cb²)` self-check |
| `tokenizer.py` | tokenizer blob → pieces/scores/types |
| `layout.py` | tensor → role mapping, verified against `LayerWeights` |
| `export.py` | driver → `.npz` + tokenizer/config JSON |
| `validate_head.py` | least-squares check of `token_embd` vs the binary's logits |
| `probe_decode.py` | GDB hook on `cq_decode_row` in the stripped binary |
| `bench_unpack.py` | footprint + one-time unpack cost |
| `bench_decode.py` | per-token decode cost, packed vs unpacked |
| `toolrag.py` | `--tool-index` format, the contrastive-head tool retriever, its accuracy (§14) |

```console
objcopy -O binary --only-section=.rodata needle_embed.S.o w.bin
head -c 13737807 w.bin > needle2.cact
python3 export.py needle2.cact -o needle2_export
# 404 tensors -> needle2_export.npz  (174 MB f32)
# 8192 tokenizer pieces, config with codebook
```

`needle2_export_tokenizer.json` and `needle2_export_config.json` are committed;
the `.npz` is regenerated (too large to track).

---

## 6. Validation against the binary

### 6.1 `token_embd` confirmed to 0.04 % — CONFIRMED

The LM head is tied to the embedding (no other `[vocab, d_model]` tensor exists),
so the binary's logit vector must lie in the column space of `E = token_embd`:

    logits = E @ h          8192 equations, 512 unknowns

`NEEDLE_DEBUG=1` makes the binary write one full logit vector to
`/tmp/needle_logits.f32` (8192 × f32; verified to match its printed `top5`).
Least-squares fitting `h` and measuring the residual:

| variant | rel. residual | top-1 preserved |
|---|---|---|
| **recovered decode** | **0.000436** | yes |
| control: codebook rotated +1 | 0.030524 | yes |
| control: codebook rotated +8 | 0.068569 | no |
| control: scales shuffled | 0.523742 | no |
| control: random gaussian | 0.968257 | no |

0.04 % is consistent with the int8 activation quantisation the binary applies
(`quantize_activation_batch`), i.e. the fit is as good as the oracle allows.
Controls fail by 70–2000×, so the test genuinely discriminates.

Two blind spots, stated honestly: the test is invariant to **column
permutation** (permuting columns of `E` is absorbed by `h`, so it cannot see
within-row element order — that is settled separately by the `vpunpcklbw` in
`cq4_unpack_group_avx2`) and to a **global scale** (absorbed by `h`).

Run: `python3 validate_head.py`

### 6.2 `cq_decode_row` is NOT a dequantiser — correction

I instrumented the stripped binary to diff the decoder directly: the function
was located by byte-pattern matching its relocation-free inner loop against
`needle.cpp.o` (unique hit → `0x1d83730`, non-PIE), then hooked with a GDB
Python script (`probe_decode.py`) that captures the `Tensor` header, row index
and output buffer.

The captured output does **not** match a plain dequantisation, and the reason is
conclusive: **a captured 128-element group contains 128 distinct values**. A CQ4
group can only produce ≤ 16 (16 codebook entries × one scale). So `cq_decode_row`
applies further transformation on top of the dequant — consistent with the
`sqrt(group_size)` / Hadamard machinery inside it.

**This invalidates the previous version of this section.** The
`1.0f/sqrt(group_size)` seen in that function was cited as evidence for a global
scale convention on the weights; it much more likely belongs to the transform.
That argument is withdrawn.

### 6.3 Still open

- **Global CQ scale.** Whether a `1/sqrt(group_size)` factor applies per tensor
  is unresolved, and both oracles available so far are blind to it (§6.1 absorbs
  it into `h`; §6.2 is not a dequantiser). It is a single constant that does not
  affect relative structure. It *does* matter — it sets the softmax temperature
  through the tied head — so it must be pinned before the export is trusted
  numerically. `export.py --no-sqrt-correction` emits the other convention.
- **The other 144 CQ tensors** are validated structurally (shape/role/`sum(cb²)`
  invariant) but not against binary output. Only `token_embd` has an end-to-end
  check.

Both close the same way: reimplement the forward pass against the `.npz` and
diff the logits. That is the remaining validation work.

---

## 7. Unpacking cost

Measured on this box (i5-12400, 6C/12T, **18 MiB L3**, DDR4).

Reference numbers come from the binary's own instrumentation (`needle test`,
which also runs a 368-check conformance suite — all passing — and a 456-case
tool-calling eval at 77 %):

```
model      : 13.7 MB weights, d_model=512 layers=27 heads=8 vocab=8192
prefill    : 1024 tokens in 919.5 ms  ->  1113.6 tok/s
decode     : 100 tokens in 185.0 ms  ->   540.5 tok/s  (1.850 ms/token)
decode BW  : 7.4 GB/s effective (weights read per token)
peak RAM   : 49.5 MB (process peak RSS)
```

Its `decode BW` line is worth noting: 7.4 GB/s ÷ 540.5 tok/s = **13.69 MB/token**,
i.e. the binary confirms it reads the *entire* weight set once per token. That
independently corroborates the per-token accounting used below.

(My own runs measured 515 tok/s / 990 tok/s on a short tool-calling prompt;
the suite's 540.5 / 1113.6 are the cleaner figures and are used from here on.
Peak RSS differs — 24 MB on a short prompt vs 49.5 MB with a 1024-token prefill
— because of KV cache, not weights.)

### 7.1 Footprint — the packed model is L3-resident, the unpacked one is not

| form | whole model | vs 18 MiB L3 | per-token layer projections | vs L3 |
|---|---|---|---|---|
| packed CQ | 13.72 MB | **fits** | 7.52 MB | **fits** |
| int8 + f16 norms | 44.00 MB | 2.33× over | 28.31 MB | 1.50× over |
| f16 | 87.27 MB | 4.62× over | 56.62 MB | 3.00× over |
| f32 (this export) | 174.54 MB | 9.25× over | 113.25 MB | 6.00× over |

This is the real story, and it is not the byte ratio: quantisation is what keeps
the working set inside L3. Unpacking pushes it to DRAM — a cliff, not a slope.
Note that **int8 does not buy L3 residency back** (44 MB vs 18 MiB), even though
it cuts the overhead ~4×.

#### Where the 12.72× actually comes from

The blended figure understates what the 2-bit weights cost, and it is worth
decomposing:

| class | count | packed | f32 | ratio | bits/value |
|---|---|---|---|---|---|
| CQ2 | 141 | 10.03 MB | 150.99 MB | **15.06×** | 2.125 |
| CQ4 | 4 | 2.85 MB | 22.09 MB | 7.76× | 4.125 |
| f16 norms | 259 | 0.73 MB | 1.46 MB | 2.00× | 16 |
| blended | 405 | 13.72 MB | 174.54 MB | 12.72× | |

CQ2 is 15.06× rather than a nominal 32/2 = 16× because each 128-value group
carries an f16 scale (2 + 16/128 = 2.125 bits/value). The blend falls to 12.72×
because the CQ4 embedding is 2.85 MB of the packed total and the 259 f16 norm
vectors do not shrink at all. Against the CQ2 weights specifically,
int8 is 3.76× rather than 15.06×.

### 7.2 One-time unpack

145 CQ tensors → f32 in **197 ms** single-threaded numpy (879 MB/s of output).
For the largest tensor (`token_embd`, 4.19M values) the split is bit-unpack
13.8 ms / codebook gather 7.3 ms / scale multiply 1.8 ms — the bit-unpack
dominates, and it is the part that vectorises well if it ever matters.

Amortised over a session this is negligible.

### 7.3 Per-token cost at batch 1

One decode step = matvec over all 135 layer projections (28.3M MAC = 56.6 MFLOP):

| variant | ms/token | tok/s | vs binary |
|---|---|---|---|
| binary (packed CQ, AVX2, 12 threads) | 1.94 | **515** | 1.0× |
| f32 dense, pre-unpacked | 4.99 | 200 | 2.6× slower |
| f16 dense | 25.67 | 39 | *see caveat* |
| dequantise on the fly, every token | 151.05 | 6.6 | 78× slower |

- The **f16 row is not a fair measure of f16** — numpy has no native f16 GEMM, so
  it upcasts to f32 on every call. Treat it as "don't do this in numpy", not as
  an f16 verdict.
- **Never dequantise to f32 arrays per token.** 78× is the cost of materialising
  full f32 matrices inside the inner loop. This is *not* an argument against
  on-the-fly unpacking as such — see §7.5, which is exactly what the binary does,
  but to int8 in registers rather than to f32 in memory.
- f32 dense achieves 22.7 GB/s and is DRAM-bound. The binary, by its own
  counter, moves **7.4 GB/s** — but out of an L3-resident 13.7 MB working set,
  not DRAM. It is not bandwidth-limited: at 29.2 GFLOP/s it is compute-bound on
  AVX2.

  (An earlier draft of this section quoted 3.9 GB/s for the binary. That was the
  layer-projection subset only — 7.52 MB × 515 tok/s — not the whole weight set.
  The binary's own instrumentation gives 7.4 GB/s over all 13.7 MB; use that.)

### 7.4 The penalty is batch-1-specific

Weights stream once per step regardless of batch, so it amortises away:

| batch | ms/step | tok/s | GB/s |
|---|---|---|---|
| 1 | 4.95 | 202 | 22.9 |
| 4 | 5.70 | 702 | 19.9 |
| 16 | 4.03 | 3972 | 28.1 |
| 64 | 8.79 | 7280 | 12.9 |
| 256 | 61.27 | 4178 | 1.8 |

(256 regresses on activation pressure, not weights.)

### 7.5 What the binary actually does — 2-bit resident, int8 in registers

The f32-vs-packed framing above is a false dichotomy, and the symbol signatures
settle it. **There is no f32 weight array anywhere in the engine, and no int8
weight array either:**

```
cq4_unpack_group_avx2(uint8_t const* packed, int, int8_t const* codebook, int8_t* out)
cq2_dot_avx2(int8_t const*, int8_t const*, int)
quantize_activation_batch(float const*, int, int)
cq_kv_decode_i8(uint8_t const*, int8_t*, int)
```

The hot path is entirely integer:

1. weights stay **2-bit packed** in `.rodata` — 13.7 MB, L3-resident, zero-copy;
2. groups are unpacked to **int8** into small just-in-time buffers, against an
   **int8** codebook (`vpshufb` lookup, §2);
3. activations are quantised to int8 (`quantize_activation_batch`);
4. the dot products are int8 × int8 (`cq2_dot_avx2`);
5. even the KV cache is int8 — which is what `kv_bits_train = 8` in the header
   meant.

So it gets L3 residency *and* integer throughput at once. Unpacking is in the
inner loop, but to register-width int8, never to an f32 array. That is why the
naive numpy version in §7.3 is 78× slower while the binary is fastest of all.

### 7.6 What this means for the CUDA port

**Unpacked f32 is the right choice for the GPU work, and the penalty above
largely does not apply there.**

- The CPU penalty is a cache-residency artifact. A 4090 has ~1008 GB/s and no
  comparable cache tier, so 113 MB/token gives a ~8900 tok/s streaming ceiling
  at batch 1 — far above what this model needs. f32 is therefore *adequate*.
- But adequate is not optimal: the design worth copying is §7.5's — keep weights
  2-bit in global memory, unpack to int8 in shared memory / registers, and use
  DP4A or IMMA for the dots. That preserves both the 15× bandwidth saving and the
  integer throughput, and it mirrors a path already proven correct by the
  reference implementation.
- Plain int8 weight arrays are the worst of both: 3.76x larger than packed,
  still 2.33x over L3 on CPU, and no bandwidth win worth the accuracy risk.
- The existing batched KV-cache work (21,635 tok/s, commit `f1e9f13`) is exactly
  the regime where weight bytes amortise to nothing.
- Grammar-constrained decoding is decode-side and touches only logits and the
  tokenizer, both of which are now extracted and (for the tokenizer) verified.

Keeping CQ packed would only be worth it for CPU/edge batch-1 inference — which
is what Cactus built it for, and it earns its keep there: 2.6× over an
already-optimistic dense f32 baseline.

Run: `python3 bench_unpack.py`, `python3 bench_decode.py`

---

## 8. Repackaging assessment

**The extraction is complete; the packaging target needs a decision.**

Needle 2 is not a LLaMA-family transformer, and neither GGUF-via-llama.cpp nor
ONNX will run it without new operators:

- **Hadamard MLP** — parameter-free Walsh-Hadamard transform with three learnable
  diagonals, in place of an FFN. No GGUF/ONNX op.
- **Engram KV memory** — two hashed n-gram lookup sites (orders 2 and 3) into
  `[32768,128]` tables at layers 2 and 15.
- **MHC lanes**, sinkhorn routing, sandwich-normed gated residuals.
- GQA 8Q/4KV and RoPE (θ=100000) are the only conventional parts.

So:

- **GGUF as a container** is easy and I can write it — but llama.cpp has no
  `needle`/SAN architecture, so it would not load until one is implemented.
  Worth doing only as the input format for your own kernel.
- **ONNX** would need custom ops for the Hadamard and engram paths; the graph is
  otherwise expressible.
- **For the stated goal** — reapplying the CUDA and grammar-constrained decoding
  experiments — the `.npz` is the more direct route, since those experiments are
  JAX/Flax (`AGENTS.md`) and `.npz` loads straight into them. The grammar work is
  decode-side and cares only about logits and the tokenizer, both of which are now
  in hand.

**Recommended next step:** ~~reimplement the forward pass against the `.npz`~~ —
**done, see §9.3.** It closed the scale constant, the tensor roles, and parity in
one pass.

---

*Report rewritten 2026-08-13 after the DWARF discovery. Supersedes the previous
version, whose CQ header hypothesis, tokenizer location, `kv_dim`, `codebook_len`
and several demangled signatures were incorrect.*

---

## 9. The producer side: `upstream/v2`

### 9.1 What it contains

`git show upstream/v2:needle/model/export.py` is the `.cact` **writer**, with a
70-line format docstring at the top. Alongside it:

| file | what it settles |
|---|---|
| `export.py` | container layout, canonical tensor order, tokenizer blob, probe-head tail |
| `quantize.py` | `cq_quantize`, `_cq_codebook_np`, `_cq_hadamard_np` — the codec |
| `architecture.py` | the Flax model + `PRESETS` |
| `decode.py` | KV-cached reference forward pass |

`PRESETS["base"]` is the shipped model exactly:

```python
PRESETS["base"] = dict(d_model=512, num_heads=8, num_kv_heads=4, num_layers=27,
                       vocab_size=8192, engram_layers=(2, 15), ...)
```

which matches every field recovered from the header in §1.1 independently.

**Two deltas between the source format and the shipped one**, both benign:

- `TAG = 0x05E12A82` in source vs `0x05E12A83` shipped — a format version bump.
- The source docstring says *"The architecture geometry is NOT stored — the
  runtime bakes it in"*, and its header is 20 bytes. The shipped header is 120
  bytes and **does** carry the geometry (§1.1). The release inlined the config
  and bumped the tag accordingly.

So §1's header work was not redundant: it describes a revision the source does
not. Everything else — descriptors, packing, codebook, tokenizer blob — matches.

### 9.2 Codec verification (`extract/verify_codec.py`)

The decisive test needs no runtime and no forward pass. Quantisation is
idempotent on already-quantised values, so reference-decoding the shipped bytes
and then reference-**re**-encoding them must reproduce the file:

```
=== 1. codebook identity (shipped header vs reference writer) ===
  2-bit  max|shipped - lloyd_max/sqrt(128)| = 0.000e+00   MATCH
  3-bit  max|shipped - lloyd_max/sqrt(128)| = 0.000e+00   MATCH
  4-bit  max|shipped - lloyd_max/sqrt(128)| = 0.000e+00   MATCH

=== 2. bit-exact round-trip over all 145 CQ tensors ===
  packed indices : 145/145 bit-exact
  f16 norms      : differ by exactly ||codebook[idx]|| (0.939 mean at 2-bit)

=== 3. delta between the RE'd decoder and the reference ===
  #0    (8192, 512)  as-extracted rel-err 1.213e+00   after @H 0.000e+00
  #2     (512, 512)  as-extracted rel-err 1.242e+00   after @H 0.000e+00
  #3     (256, 512)  as-extracted rel-err 1.308e+00   after @H 0.000e+00
  #385  (108, 2048)  as-extracted rel-err 2.783e+00   after @H 0.000e+00
```

Read those three blocks in order: the codebook is the writer's, the packing is
the writer's, and the *only* discrepancy in the old decoder was the missing
rotation — `mine @ H == reference` to 0.0e+00.

The norm mismatch in check 2 is not an error. Re-encoding measures the norm of
the *dequantised* group, which is `norm * ||codebook[idx]||`; the predicted and
actual re-encoded norms agree exactly. A group of 128 unit-Gaussian samples
quantised at 2 bits retains 93.9 % of its norm, so that is the number that
appears.

### 9.3 End-to-end parity (`extract/run_forward.py`)

`extract/build_params.py` inverts `export.py::_tensors` — including the `.T` on
every Dense kernel and the `transpose(0,2,1)` on the mHC phi blocks — to
rebuild the Flax pytree, which then runs through `decode.py`'s reference forward
pass. Greedy, same tools, same ChatML template:

```
binary : {"name":"get_capital","arguments":{"country":"France"}}
reimpl : <tool_call>[{"name":"get_capital","arguments":{"country":"France"}}]</tool_call><|im_end|>
```

Identical. Extraction is confirmed end-to-end, not just structurally.

### 9.4 Canonical tensor names (`extract/canon_layout.py`)

Generated from `_tensors()`, so these are the producer's names, not inferred
ones. **405/405 agree with the shipped directory on both dtype and shape.**

The §3.1 tail guesses are superseded:

| index | was called | actually is |
|---|---|---|
| `#385`–`#387` | *unnamed CQ* | `mhc_phi_pre`, `mhc_phi_post`, `mhc_phi_res` |
| `#397` | *unknown f16(2)* | `heads.manifest` (codes: 1 = contrastive, 2 = confidence) |
| `#398`–`#400` | `tool_embed.*` | `contrastive_head.{probes,proj,bias}` |
| `#401`–`#403` | `confidence.*` | `confidence_head.{probes,proj,bias}` ✓ (right idea) |

The head-tail arithmetic in the format docstring —
`extra = num_tensors - through_final_norm - tokenizer`, `H = (extra-1)/3` — gives
`extra = 405 - 397 - 1 = 7`, `H = 2`. Both probe heads are present.

### 9.5 Why the binary never materialises `@ H`

`H` is symmetric, so `(rot @ H) · x == rot · (H x)`. The runtime applies the fast
Walsh-Hadamard transform to the **activation** — 128 elements, `O(n log n)` —
instead of to the weights, and dots int8 codes directly. That is why §7.5's
`cq2_dot_avx2` can consume packed weights with no dequantisation step at all, and
it is a second, independent reason the missing `@ H` never showed up in any
disassembly-side check: there is no instruction that performs it.

**Anything targeting a conventional dense matmul — GGUF, ONNX, numpy, torch —
must fold `H` into the weights.** Anything writing its own kernel should not, and
should copy the activation-side transform instead.

---

## 10. Needle 1 vs Needle 2

Needle 1 numbers are the deployed checkpoint at `/storage/needle-e1/weights/needle.pkl`
(not `architecture.py`'s dataclass defaults, which are a much smaller preset).

### 10.1 Headline

| | Needle 1 | Needle 2 |
|---|---|---|
| **topology** | **encoder–decoder**, 12 enc + 8 dec, cross-attention | **decoder-only**, 27 layers |
| parameters | 26.32 M | 43.63 M (1.66×) |
| shipped size | 52.6 MB (bf16 `.pkl`) | **13.72 MB** (CQ2/CQ4) — 0.26× |
| `d_model` / heads / KV heads | 512 / 8 / 4 | 512 / 8 / 4 *(unchanged)* |
| head_dim | 64 | 64 *(unchanged)* |
| vocab | 8192 SentencePiece | 8192 SentencePiece |
| max_seq_len | 1024 | 2048 |
| RoPE θ | 10 000 | 100 000 |
| MLP | **none** (`no_feedforward=True`) | **HadamardMLP** |
| memory | `num_memory_slots=64` | **Engram** n-gram KV, 9.44 M params |
| residual stream | single | **4 mHC lanes**, Sinkhorn-routed |
| aux heads | contrastive (mean-pooled) | contrastive + **confidence** (probe-pooled) |
| deployment | bf16 JAX | W2A8, int8 KV cache, AVX2/NEON C++ |

The transformer core is *deliberately unchanged* — same width, same head geometry,
same tokenizer, same tied-embedding-times-`sqrt(d_model)` convention. Everything
that changed is structural.

### 10.2 The four real changes

**1. Encoder–decoder → decoder-only.** The single largest change. Needle 1 ran a
12-layer encoder over the prompt, then an 8-layer decoder with cross-attention
into it. Needle 2 is one 27-layer causal stack. This is why the `experiments/`
KV-cache work does not port: Needle 1's dominant per-token cost was *re-projecting
cross-K/V over every encoder position*, which is what `experiments/kv_bench`
caches (6.6× gen tok/s). Needle 2 has no cross-attention and no encoder, so that
entire optimisation is inapplicable — and unnecessary, since `decode.py` is
KV-cached natively.

**2. Attention-only → an MLP that costs 3 vectors.** Needle 1 set
`no_feedforward=True`: it is a pure attention stack, the "Simple Attention
Network" thesis in its strongest form. Needle 2 reintroduces channel mixing, but
not as a `d_ff` FFN:

```python
z = (d1 * z) @ H            # H = fixed Walsh-Hadamard, not learned
z = silu(d2 * z) @ H
z = d3 * z
```

Only the three diagonals are learned. **1 536 parameters per layer**, against
~2.1 M for the SwiGLU FFN the config nominally sizes (`d_ff=2048`). That is a
1360× parameter reduction for the same role, and it is why 27 layers of Needle 2
cost 28.4 M rather than ~85 M.

**3. Engram — 21.6 % of the model is an n-gram lookup table.** At layers 2 and 15
only, hashed 2-gram and 3-gram indices fetch from 4 tables × 8192 slots × 128
dims, project to K/V, and get mixed into the residual through a 4-tap dilated
causal conv, gated by a sigmoid similarity to the current state. 9.44 M
parameters — more than a third of the transformer layers combined — spent on
memorised surface patterns rather than computation. This is the component with no
Needle 1 analogue at all (`num_memory_slots=64` was a different, much smaller
idea).

**4. mHC: four residual lanes with learned routing.** Instead of one residual
stream, the hidden state is `(B, S, 4, 512)`. Per layer, a Sinkhorn-normalised
4×4 doubly-stochastic matrix mixes the lanes, and sigmoid gates decide how much
each lane reads from and writes to the block. `mhc_phi_{pre,post,res}` are the
1.33 M parameters that produce those gates. The final hidden state is the mean
over lanes.

### 10.3 What this means for the existing experiments

| experiment | ports to Needle 2? |
|---|---|
| `kv_bench` KV-cache | **No** — obsolete. The win was cross-attention K/V reuse; there is no cross-attention. `decode.py` is already KV-cached. |
| `kv_bench` jump-forward | **Yes** — decode-side, architecture-independent. See §11. |
| `llguidance_poc` grammar | **Yes**, ported and running (§11). |
| CUDA port | **Partly.** GQA + RoPE are conventional. The Hadamard MLP, Sinkhorn routing, and engram gather all need custom kernels. §7.6 stands. |


---

## 11. Grammar-constrained decoding on Needle 2

### 11.1 Needle 2 already constrains — but not the way we did

The binary ships a JSON-Schema-driven constrained decoder. `libneedle.a` exports a
`Grammar` (schema parser: `build`, `parse_node`, `read_enum`, `resolve_ref`,
`format_pattern`, `classify_scalar`) and a `Matcher` (`feed`, `admits`,
`begin_lexeme`, `match_key`, `step_branch`, `feed_schema_all`).

The mechanism is **not** logit masking. `Matcher::feed` takes a `char`, and the
generation loop pairs it with rewind:

```
generate_turn(needle_ctx*, vector<int>, int, bool, char*, int)
    -> Engine::forward_range   /  Engine::stream_rewind_to
    -> Matcher::feed(char)     /  Matcher(Matcher&) / Matcher::operator=
    ...  local type `generate_turn::Rollout`, held in a vector
```

So: generate a rollout, feed the emitted characters to the schema matcher, and on
rejection `stream_rewind_to` backs the KV stream up and another rollout runs. The
matcher is copied/assigned around it because its state has to be checkpointed and
restored alongside the stream. `snapshot_confidence_stream` /
`restore_confidence_stream` do the same for the confidence head.

**That costs a re-forward per rejection.** Token-level masking never emits an
invalid token in the first place, so it pays nothing for rejections — and gets
jump-forward on top, which the rollout design cannot do at all.

### 11.2 Ported (`extract/needle2_llg.py`, `extract/bench_constrained.py`)

llguidance over the tokenizer recovered from the blob (byte-per-token vocab built
from the piece types; BYTE pieces → their byte, CONTROL/UNKNOWN → empty), grammar
from `LLMatcher.grammar_from_json_schema` over the tool schemas, masking the
payload between `<tool_call>` and `</tool_call>`. Both arms share the same
KV-cached forward pass, so `passes` is the honest cost axis.

10 queries, 4 tools, greedy, JAX CPU:

| metric | stock | llg | binary |
|---|---|---|---|
| schema-valid tool call | 4/10 | **9/10** | 10/10 |
| exact agreement with binary | 4/10 | 6/10 | — |
| mean forward passes | 32.5 | **25.8** | — |
| jump-forward speedup | — | **1.26×** | — |

**It works, and the validity lift is the same phenomenon Needle 1 showed**
(38 % → 92 % there). The unconstrained model invents keys that are not in the
schema:

```
query : "Convert 250 dollars to euros"
stock : {"amount":250,"from_currency":"USD","to_currency":"EUR"}    <- invented keys
llg   : (key names forced to `from`/`to` by the grammar)
binary: {"amount":250,"from":"USD","to":"EUR"}

query : "Set a timer for 15 minutes"
stock : {"time_human":"15 minutes"}                                 <- invented key
binary: {"minutes":15}
```

### 11.3 The honest caveats

**The 1.26× jump-forward speedup is much smaller than Needle 1's 1.9×**, and the
reason is structural, not a regression: Needle 1's output was heavily scaffolded
(`[{"name":"…","arguments":{…}}]` emitted token by token), so most of the stream
was grammar-forced and skippable. Needle 2 emits `<tool_call>` as a *single*
token and was post-trained on this exact envelope, so there is far less forced
structure left for jump-forward to collapse. The technique is working; there is
simply less slack to recover.

**The residual 1/10 invalid and 4/10 disagreements are my schema's fault, not the
mechanism's.** With `{"type":"string"}` for a currency the grammar admits `","`,
and with optional `hours`/`seconds` properties it lets the model bolt on a
duplicate it was never asked for:

```
llg : {"amount":1000,"from":"GBP","to":","}          <- bare string type
llg : {"minutes":15,"seconds":15}                    <- optional property drift
```

Both are cases where the grammar permitted exactly what it was told to permit.
The Needle-1 POC got 92 % because it used per-value regexes and enums. §11.4 is
the same schema with ISO-4217 enums, bounded integers, and required-only
properties.

**The comparison is not a speed comparison.** These runs are unjitted JAX CPU so
that per-step logit masking can interpose; absolute wall-clock is ~50× off the
jitted path and meaningless. `passes` is the number that transfers.

### 11.4 Round 2 — the same arm with a schema that constrains

Round 1's weaknesses were all schema-side, so the schema was tightened the way
the Needle-1 POC's was: ISO-4217 enums for currency, bounded integers, and
required-only properties (no optional slack). Nothing about the mechanism
changed. Same 10 queries (`extract/bench_constrained2.py`):

| metric | stock | llg (tight) | binary |
|---|---|---|---|
| schema-valid tool call | 5/10 | **10/10** | 10/10 |
| exact agreement with binary | 5/10 | **9/10** | — |
| mean forward passes | 31.2 | **15.7** | — |
| jump-forward speedup | — | **1.99×** | — |

Both weaknesses closed at once:

- **Validity reaches 10/10** — parity with the natively-constrained binary,
  from a model that scores 5/10 unconstrained.
- **Jump-forward recovers to 1.99×**, against Needle 1's 1.9×. Round 1's 1.26×
  was the loose schema leaving the grammar nothing to force; with enums and
  bounded ranges, most of the value region is forced again. The mean pass count
  halves (31.2 → 15.7).

**The single remaining "disagreement" is the binary being wrong:**

```
query : "Convert 250 dollars to euros"
binary: {"amount":250,"from":"EUR","to":"EUR"}    <- dollars -> EUR
llg   : {"amount":250,"from":"USD","to":"EUR"}    <- correct
```

Both are schema-valid, so the binary's char-level matcher had no reason to reject
it. Worth noting, but it is one query — a claim that token-masking is *more
accurate* than the shipped rollout design would need a real eval set, not this.

### 11.5 The real eval set: n=200, and the 1.99× does not survive it

§11.4 asked for a real eval set. This is it — the Needle-1 POC's 200 examples over
10 domains (`extract/tools_spec2.py`, `extract/bench_grammar.py`,
`extract/run_grammar_bench.sh`; rows in `extract/grammar_results_n200.jsonl`). The
model sees all 10 tools on every query — a 719-token prompt — and the prompt is
**identical in all three arms**, so the only variable is the grammar. Greedy, JAX CPU,
`passes` as the cost axis, as before.

| metric | stock | loose | **tight** |
|---|---|---|---|
| schema-valid | 40 % | 50 % | **86 %** |
| exact match | 37 % | 41 % | **58 %** |
| mean forward passes | 51.3 | 41.9 | **37.7** |
| speedup | — | 1.22× | **1.36×** |

**The validity result holds and is the headline**: 40 % → 86 %, against Needle 1's
38 % → 92 %. **The 1.99× speedup does not.** At n=10 it was 1.99×; at n=200 it is
**1.36×**. The loose arm reproduces almost exactly (1.22× here, 1.26× recorded), so
the 10-query tight number was the outlier, not the method.

#### Why: half the tokens are not the grammar's to touch

Needle 2 emits a `<think>` block before `<tool_call>`, and the grammar only applies to
the payload between `<tool_call>` and `</tool_call>`. Mean **28.3 of 51.3 passes — 55 %
— precede the start token** and are identical in every arm (a useful internal control:
the grammar provably touches nothing before `<tool_call>`).

Splitting the two regions (pass counts from `bench_arms.py`, which attributes every
forward to the region it was spent in):

| region | stock | tight | speedup |
|---|---|---|---|
| before `<tool_call>` (think) | 28.3 | 28.3 | 1.00× |
| the tool call itself | 22.9 | 9.3 | **2.46×** |
| whole generation | 51.3 | 37.7 | 1.36× |

**The mechanism does deliver >2× on the region it can reach** — 3.60× on
`rate_product`, 3.54× on `convert_currency`, and above 2× in eight of ten domains.
Amdahl's law on the think block is what turns 2.46× into 1.36×, and it caps the whole
approach: even a grammar that collapsed the entire tool call into a single pass would
only reach **1.75×** end-to-end. §11.3
attributed the small round-1 speedup to Needle 2's single-token `<tool_call>` envelope;
that was right as far as it went, but the think block is the larger term and was missed
because the round-1 queries ("What is the capital of France?") barely think — think
length runs from 0 tokens at p10 to 47 at p90.

**Consequence for the port:** a 1.5–2× *end-to-end* single-stream win cannot come from
the grammar alone. It needs the think block shortened or skipped, and that is a
behavioural change, not a decoding one.

#### `pattern` must be anchored, or the grammar makes decoding slower

JSON Schema `pattern` is a *search*, not a full match. Unanchored, the first run of
this bench came in at **0.76× — the grammar was slower than no grammar** — with 41 of
200 generations running to the token budget:

```
"number":"8005551234's phone number: 8005551234' -> number '8005551234' (phone...
```

The regex matched the first ten characters and the grammar permitted everything after.
`dial_phone` went to 163 passes against stock's 49 and stayed at 10 % valid. Anchoring
every pattern (`^…$`) moved the tight arm 0.76× → 1.36×, validity 66 % → 84 %, and
truncations 41 → 0. The unanchored rows are kept at
`extract/grammar_results_n200_unanchored.jsonl`.

The split is clean and worth remembering when writing schemas: **enums and bounded
integers are where the win is** (`set_thermostat` 1.71×, `rate_product` 1.46×,
`convert_currency` 1.44×, all reaching 100 % valid), while free-form value domains give
back little (`set_waypoint` 1.17× — the same domain the Needle-1 POC measured at 1.0×).

#### A KV-cache bug in the jump-forward path, found and fixed

`bench_constrained.py:generate` fed only the forced run when a jump-forward fired, and
not the token that preceded it. `nxt` was emitted into the output but never written to
`hist` — so **one token was dropped from the KV cache before every jump-forward**, and
the model conditioned on mangled context for the rest of the generation:

```
emitted : <tool_call>[{"name":"convert_currency",…,"from_code":"USD","to_code":"EUR"}}]
fed/KV  :            [{"name":"vert_currency",   …,"from_code":"D",  "to_code":"UR"}}]
```

It hid because the grammar forces most of the payload regardless, so the *result* still
looked right — validity and exact-match were being scored on output the model had
produced from corrupted context. The fix is to lead the block with `nxt`
(`block = [nxt] + pending`).

Re-measured with the fix, this section's table moves: validity 84 % → **86 %** tight and
42 % → **50 %** loose, exact 54 % → **58 %** and 33 % → **41 %**. **Pass counts barely
move** (tight 37.8 → 37.7), so every speedup conclusion above is unaffected. The
numbers recorded in §11.2 and §11.4 came from the buggy loop and should be read as
lower bounds on validity; their pass counts stand.

#### Harness notes

Two changes were needed and neither touches the decode algorithm:

- **`max_new` 96 → 192.** 96 truncated mid-tool-call once the think block is ~57 tokens
  on a real query; the recorded rounds never hit this because their queries barely think.
- **The forward is jitted and uses `gpu/model.py:forward_scan`.** The reference
  `_forward_cached` unrolls 27 layers in Python; jitting *that* at `max_len=960` builds
  a module LLVM cannot compile ("Cannot allocate memory", then the process dies). The
  scan forward is the same arithmetic, is the port's shipped forward, and was checked
  **token-identical to the eager reference on 12/12 generations across both arms** before
  being used. It is 10–25× faster, which is what makes n=200 × 3 arms a 10-minute run.

### 11.6 Jump-ahead × prompt-lookup speculation: 1.66×, not 1.92×

§11.5 leaves the grammar unable to touch 55 % of the passes. `gpu/spec_lookup.py`
measured prompt-lookup speculation at ~1.4–1.5× over the *whole* stream, think block
included — so the obvious question is whether the two compose. They overlap in the tool
call (both exploit tokens copied out of the `<tools>` schema in the prompt), so their
speedups must not be multiplied.

`extract/bench_arms.py` runs the 2×2 with both mechanisms toggleable and attributes every
forward pass to the region it was spent in. Same 200 examples, tight schema, greedy,
`n=1`/`k=8` lookup. Rows in `extract/arms_results_n200.jsonl`.

| arm | think | call | total | think sp | call sp | **total sp** |
|---|---|---|---|---|---|---|
| base | 28.3 | 22.9 | 51.3 | 1.00× | 1.00× | 1.00× |
| jump | 28.3 | 9.3 | 37.7 | **1.00×** | **2.46×** | 1.36× |
| spec | 22.5 | 13.9 | 36.4 | **1.26×** | 1.65× | 1.41× |
| both | 22.5 | 8.3 | 30.8 | 1.26× | 2.77× | **1.66×** |

**1.66×, against 1.92× if they were multiplicative — 87 % of the product.**

#### Where the overlap is, measured directly

Counting the tokens each mechanism earns per generation says it better than the ratios:

| arm | forced (call) | accepted (think) | accepted (call) |
|---|---|---|---|
| jump | 13.9 | 0.0 | 0.0 |
| spec | 0.0 | 5.8 | 9.0 |
| both | 13.5 | 5.8 | **1.5** |

Speculation earns 9.0 tokens in the tool call on its own; with the grammar on that
collapses to **1.5**, because the grammar has already forced those tokens. The two are
near-perfectly **complementary by region and near-perfectly redundant within the tool
call**. Speculation's entire surviving contribution is the 5.8 tokens it recovers from
the think block — which is the only reason `both` beats `jump` at all.

`both` is also slightly *better* than `jump` inside the call (2.77× vs 2.46×): lookup
picks up value tokens the grammar leaves free, e.g. `schedule_event` 2.30× → 3.20×.

#### Both are lossless, and the harness checks it

A forced token has one legal value; a proposed token is kept only where it equals what
the model would have produced anyway. So speculation cannot change the output, while the
grammar is *supposed* to. The invariants are therefore `spec == base` and `both == jump`,
not "all four agree" — `report` checks both, and they hold token-for-token across all 200
prompts.

#### What this means for single-stream

1.66× is the decoding-side ceiling on this workload, and only the speculation half
touches the think block. Composed with the landed Pallas Sinkhorn, 592 tok/s → ~985 —
**conditional on keeping the host off the critical path**, which is the binding
constraint, not the pass count. Speculation has no such problem — it needs no host state
at all. The grammar does, and §11.7 prices it properly.

### 11.7 Region-switched: speculate through the think block, hand the call to the grammar

`both` runs speculation everywhere and lets the grammar take precedence where it forces.
The alternative is to switch cleanly at the `<tool_call>` boundary: speculate through the
think block, then turn speculation *off* and let the grammar own the tool call alone.
That gives up the 1.5 tokens speculation still earns inside the call, and buys back every
host mask it was spending to verify them. `bench_arms.py --arms switch` measures it (the
`switch` rows of `arms_results_n200.jsonl`, same 200 examples).

| arm | think | call | total | **total sp** | masks/gen | masks per call pass |
|---|---|---|---|---|---|---|
| base | 28.3 | 22.9 | 51.3 | 1.00× | 0.0 | — |
| jump | 28.3 | 9.3 | 37.7 | 1.36× | 6.5 | 0.70 |
| spec | 22.5 | 13.9 | 36.4 | 1.41× | 0.0 | — |
| both | 22.5 | 8.3 | 30.8 | **1.66×** | 8.6 | 1.04 |
| switch | 22.5 | 9.3 | 31.9 | 1.61× | **6.5** | **0.70** |

The regions compose exactly: `switch` = `spec`'s think + `jump`'s call, to the decimal,
and this was predictable from the existing rows before the arm was written — the think
prefix is token-identical in all five arms, because the grammar does not engage until
`<tool_call>` is emitted. `switch`'s `accepted_call` is 0.0 and its `forced_call` is back
to jump's 13.9, so the separation is clean rather than approximate. `switch == jump`
token-for-token on all 200 prompts, so it inherits the grammar's 86 % schema validity in
full; the choice between `both` and `switch` is purely a cost choice, never a quality one.

**In passes `switch` loses (1.61× vs 1.66×) and it never wins a single row — 0/200.** It
cannot: it is `both` with a mechanism removed. What it buys is a **24 % cut in host mask
calls**, and specifically it drops the per-*token* masking `both` needs — under `both`
every speculated token inside the call must be argmax'd under the mask to be verified,
which is why its mask count (8.6) exceeds its call passes (8.3). `switch` masks 0.70× per
call pass; `both` masks 1.04×.

#### Pricing it: the earlier "net loss at every batch size" was wrong

§11.6 and the first version of the `GPU_PORT_NOTES` table charged the host round-trip and
the mask on *every* step. That is the worst case, not this workload — **the grammar is
live for only ~25 % of the passes**, and the think block can stay in the fused K-step loop
in every arm. Charging the round-trip to call passes only, and each mask individually:

| arm | B=1 | B=32 | B=256 |
|---|---|---|---|
| jump | 1.13× | 1.13× | 1.09× |
| spec | **1.41×** | **1.41×** | **1.41×** |
| both | 1.36× | 1.34× | 1.22× |
| switch | 1.30× | 1.30× | **1.24×** |

Two things change. **Host-in-the-loop grammar is a modest net win, not a loss** (jump
1.09–1.13×, not 0.72–0.91×) — a device-side mask is still worth building, but it is no
longer a prerequisite for the grammar to pay for itself. And **`switch` overtakes `both`
at B=256** (1.24× vs 1.22×), because `both`'s extra masks are the one O(B) term in the
step and they grow until they outweigh the 1.05 passes they save. The crossover is a
batch-size question, not a design question: `both` below ~128, `switch` above.

Neither beats plain `spec` (1.41× flat, no host state) on speed at any batch size. That
is the honest framing of the grammar's cost: **~0.1–0.2× of throughput is what the
40 % → 86 % schema-validity guarantee costs**, and `switch` is the cheapest way to buy it
at scale. Speed is the wrong reason to run the grammar; it was never the reason.

Two caveats the model does not carry. A multi-token block costs ~1 step at B=1
(launch-bound) but more at B=256, so every accelerated arm is flattered at large B. And
the fused K-step loop overshoots the `<tool_call>` boundary — at chunk 16, a 22.5-pass
think block bills as 32 — though that hits `base` too (51.3 → 64) so it is not a
grammar-specific tax.

---

## 12. Performance: Needle 1 vs Needle 2

Three axes, and they must not be mixed. Needle 1 numbers are from
`experiments/kv_bench/results{,_gpu}.md`; Needle 2's binary numbers from
`./needle test` and per-call `decode_tps`.

### 12.1 As shipped

| | Needle 1 | Needle 2 |
|---|---|---|
| deployment | JAX, bf16 | single C++ binary, W2A8, AVX2 |
| decode | (no C++ runtime) | **540 tok/s** (1.85 ms/token) |
| prefill | — | **1 114 tok/s** |
| effective weight BW | — | 7.4 GB/s (L3-resident) |
| peak RSS | — | **24.5 MB** for a tool call |
| model on disk | 52.6 MB | **13.7 MB** |

Needle 2 is the first version with a deployable native runtime, so this row has
no honest Needle 1 comparator — that is itself the headline. A 43.6 M-parameter
model answering tool calls in 24 MB of RSS at 540 tok/s on CPU is a different
product from a 26.3 M-parameter JAX checkpoint.

### 12.2 Same backend (JAX CPU, greedy, batch 1)

This is the apples-to-apples axis: same framework, same machine, both KV-cached.

| model | decode tok/s | note |
|---|---|---|
| Needle 1, stock full-buffer | 19 | re-runs the decoder over the whole buffer each token |
| Needle 1, KV-cache | **123** | caches cross-attention K/V — the encoder-decoder win |
| Needle 1, KV + jump-forward | 196 | |
| **Needle 2, KV-cached** (`decode.py`) | **29.6** | 33.76 ms/token; prefill 734 tok/s |

Measured with `extract/bench_decode_speed.py` — fixed prefill and cache shapes so
the graph compiles once (that 31 s compile is excluded), 40 timed steps after
warmup.

**Needle 2's reference implementation is 4.2× *slower* per token than Needle 1's
on the same backend.** The measurement stands; the explanation below does not.

> **Superseded by §13.3–13.4.** Three of the four causes listed here were
> ablated and are each under 1% of the step. Read §13.4 before using any of
> this. The four bullets are kept because they were the working hypothesis the
> measurements were designed against.

Where it goes:

- **27 layers per token vs 8.** Needle 1's encoder (12 layers, 9.45 M params)
  runs *once, at prefill*; only the 8-layer decoder is in the per-token path.
  Needle 2 has no such split — all 27 layers run per token.
- **The residual stream is 4× wider.** mHC carries `(B, S, 4, 512)`, and the
  `phi_{pre,post,res}` projections run over the flattened 2048-dim lane state.
- **Sinkhorn runs 20 iterations per layer** (`_sinkhorn(logits, iters=20)`) —
  540 normalisation passes per token, none of which XLA fuses away.
- Engram gathers hit two 4×8192×128 tables, at layers 2 and 15.

Needle 2's deployment advantage is carried entirely by the hand-written kernels:
the shipped binary is **18× faster than its own reference implementation**
(540 vs 29.6 tok/s). That ratio, not the model, is the engineering result. §13.4
establishes what the ratio actually measures — fusion, not kernel quality on the
novel ops.

### 12.3 On GPU

Needle 1 on an RTX 4090 (`results_gpu.md`): 1 026 tok/s stock, 1 117 KV,
**1 663 jump-forward**, 1 223 KV+JF. Note that on GPU the KV-cache win largely
evaporates (1 026 → 1 117) — batch-1 decode is bandwidth-bound, not
compute-bound, so caching per-pass work buys little. **Jump-forward is the win
that survives the move to GPU**, because it removes whole forward passes rather
than work inside them.

That is the single most transferable result for the Needle 2 CUDA port: §11.4's
1.99× pass reduction is the same lever, and it is the one that does not
disappear when the hardware gets faster.

Needle 2 has no GPU number yet — that is what the CUDA port (§7.6) would
produce. The §7.1 bandwidth arithmetic puts a 4090's batch-1 ceiling at roughly
8 900 tok/s for the packed weights, so the headroom is large and entirely
unrealised.

---

## 13. Grounding the CUDA port: prior art, and a correction to §12.2

The plan coming out of §12 was "port the four novel pieces — HadamardMLP,
Sinkhorn, engram gather, 2-bit-global/int8-register — and re-earn the binary's
18×." Two passes were done to ground that: a literature/library survey to find
reference implementations, and a measurement pass to confirm those four pieces
are where the time is.

**The survey succeeded and the measurement pass failed.** Nothing in Needle 2
needs inventing — every novel piece is published work with a reference
implementation. But the four pieces together account for **under 2%** of the
reference implementation's decode step, so §12.2's causal story for the 4.2×
was wrong. Both results are below; the second one reorders the port.

### 13.1 Needle 2 is DeepSeek's late-2025 architecture research, at 43 M params

Neither of the two structural novelties is Cactus's. Both are DeepSeek papers
from the four months before Needle 2 shipped, reproduced closely enough that the
reference code lines up term for term with the papers:

| Needle 2 piece | Paper | Match |
|---|---|---|
| mHC (4 Sinkhorn-routed residual lanes) | [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880), DeepSeek, Dec 2025 | exact: 20 SK iterations, sigmoid-bounded pre/post maps, `b_res` initialised to `4·I`, input-dependent mixing |
| Engram (hashed n-gram KV memory) | [Conditional Memory via Scalable Lookup](https://arxiv.org/abs/2601.07372), DeepSeek, Jan 2026 | exact: multi-head hashed n-gram lookup, K/V projections off the fetched vector, context-aware gate comparing K against the hidden state |
| CQ (Hadamard-rotated 2-bit codebook) | [QuaRot](https://arxiv.org/abs/2404.00456) / [QuIP#](https://arxiv.org/abs/2402.04396) incoherence processing + Lloyd-Max scalar codebook | family match, not a copy — CQ is *scalar* non-uniform quant at group 128, not QuIP#'s lattice VQ |
| HadamardMLP (`d1·H → silu → d2·H → d3`) | ACDC / Fastfood structured linear layers | family match — a diagonal-transform-diagonal sandwich with a nonlinearity in the middle |

Two facts fall out of the mHC paper that matter for the port and that the code
confirms:

- **The mixing matrix is per-token dynamic, not a learned constant.**
  `res = nx @ phi_res[i]` in `decode.py:236` reads the current hidden state, so
  the doubly-stochastic projection **cannot be precomputed and cached at load
  time**. That was the first optimisation I looked for and it is not available.
- DeepSeek report mHC costing **6.7% training overhead after** their kernel
  fusion work. That is the number a fused implementation should aim at, and it
  is a useful sanity bound: mHC is not supposed to be expensive.

### 13.2 Library survey — what is actually usable on an RTX 4090 (SM 8.9)

| Need | Candidate | Verdict on this box |
|---|---|---|
| FWHT — CQ activation rotation (n=128) and HadamardMLP (n=512) | [Dao-AILab/fast-hadamard-transform](https://github.com/Dao-AILab/fast-hadamard-transform) | **Use it.** fp32/fp16/bf16, any dim ≤ 32768, and `hadamard_transform(x, scale)` folds the `1/sqrt(n)` in for free — which is exactly the constant already baked into CQ's stored codebook (§9.1). |
| same | [HadaCore](https://arxiv.org/abs/2412.08832) (Meta/IBM), 1.1–1.4× over the above | Tensor-core FWHT, but the released kernel targets SM80/SM90. Ada port is plausible (`mma.m16n8k16` exists) but it is work, for ≤1.4×. Defer. |
| 2-bit non-uniform codebook GEMM | [FLUTE](https://github.com/HanGuo97/flute) ([paper](https://aclanthology.org/2024.findings-emnlp.724.pdf)) | **Closest fit by far.** 2/3/4-bit, group sizes 32/64/128/256, **arbitrary learned lookup tables**, fp16 activations, and **RTX 4090 is officially supported**. CQ is 2-bit at group 128 with a 4-entry learned LUT and one fp16 scale per group — structurally the same object. Caveat: FLUTE is shape-specialised and AOT-tuned; Needle's 512×512 / 256×512 matrices are far smaller than anything it ships tuning for. |
| same | [CodeGEMM](https://arxiv.org/abs/2512.17970) (NeurIPS 2025), 1.83× over SOTA 2-bit codebook kernels | Precomputes centroid×activation inner products into a "Psumbook" so decode becomes gather-and-add — a good fit for a 4-entry codebook. Code availability unclear; treat as a design to copy, not a dependency. |
| same | BitBLAS / Marlin | Assume uniform affine `scale·(q − zero)`. CQ is non-uniform, so these are the wrong shape unless the codebook is force-fit to an affine grid, which loses the Lloyd-Max fit. |
| Sinkhorn + mHC lane mixing | [deepseek-ai/TileKernels](https://github.com/deepseek-ai/TileKernels) `mhc/` — the *authors'* fused kernels | **Blocked.** Requires SM90/SM100 and CUDA 13.1. A 4090 is SM 8.9. Reference only; the tilelang source is still worth reading for the fusion structure. |
| fewer Sinkhorn iterations | [mHC-lite](https://arxiv.org/abs/2601.05732) (0 SK iterations via Birkhoff–von Neumann), [KromHC](https://arxiv.org/abs/2601.21579) (Kronecker factors, exact) | **Not applicable.** Both are *reparameterisations* — they change what the weights mean. Needle 2's weights were trained with 20-iteration SK; neither can be swapped in without retraining. Reducing the iteration count at inference and measuring drift is a legitimate experiment; adopting mHC-lite is not. |
| Engram gather | [deepseek-ai/Engram](https://github.com/deepseek-ai/Engram) | Demo-only PyTorch, explicitly mocks the surrounding model, no kernels. Nothing to reuse — but nothing needed either: at decode this is 4 gathers of 128 floats from a 4×8192×128 table. |

The two blockers are worth stating plainly: **the authors' own mHC kernels will
not run on this GPU**, and **the two papers that delete the Sinkhorn loop both
require retraining**. Everything else on the list is available.

### 13.3 The measurement pass: none of it is where the time goes

Before writing any kernels, each of the four targets was ablated out of the
JAX CPU decode step (`extract/bench_ablate.py`, `extract/bench_attrib2.py`,
median of 25 steps, fixed shapes so nothing recompiles):

| Ablation | ms/token | share of step |
|---|---|---|
| full | 34.62 | — |
| HadamardMLP: dense 512×512 Walsh → butterfly FWHT | 34.58 | **0.1%** |
| HadamardMLP removed entirely | 34.42 | 0.6% |
| Sinkhorn 20 iterations → 1 | 34.48 | 0.4% |
| Sinkhorn removed entirely | 34.45 | 0.5% |
| engram branch removed | 35.14 | ~0 (noise) |
| attention block removed (5 projections + attention) | 34.37 | 0.3% |
| **entire transformer block removed** | 34.36 | **0.3%** |

The FWHT variant is checked against the dense Walsh matrix first
(max rel err 3.9e-07), so that row is a real optimised-variant measurement, not
a deletion. It buys 0.1%.

Two more floors, to rule out the obvious explanations
(`extract/bench_roofline.py`, `extract/count_hlo.py`):

- **DRAM bandwidth is not the constraint.** 141 MB of f32 weights are streamed
  per token; this box sustains 51 GB/s multi-threaded and 27 GB/s on one core.
  The bandwidth floor is **2.77 ms/token** — the step takes 12.5× that.
- **jit dispatch is not the constraint.** A null jit call with the identical
  argument pytree and KV cache costs **0.22 ms**.
- **Cost scales with depth, and only weakly with cache length**
  (`extract/bench_scaling.py`):

  | layers (max_len 192) | ms/token | | max_len (27 layers) | ms/token |
  |---|---|---|---|---|
  | 1 | 1.14 | | 96 | 31.99 |
  | 3 | 2.85 | | 192 | 34.51 |
  | 9 | 14.19 | | 384 | 42.45 |
  | 27 | 34.64 | | 768 | *(XLA segfaulted compiling it)* |

  ≈1.2 ms/layer throughout, and quartering the KV cache saves only 7% — so the
  cache plumbing (a `(L, 1, 4, max_len, 64)` array crossing the jit boundary and
  rebuilt with `jnp.stack` every step) is a real but minor contributor, not the
  driver. The L=9 point is out of line with its neighbours; it sits where the
  working set crosses this box's 18 MB L3, and it is the reason the per-layer
  figure is quoted as a range rather than a constant.

What XLA's own cost analysis says about that per-layer 1.2 ms:

```
total instructions   459 560     (17 021 per layer)
fusion nodes           3 715     (138 per layer)
dot / matmul             383
flops                  137.1 MFLOP
bytes accessed         609.5 MB      -> 0.22 FLOP/byte
```

137 MFLOP is nothing — a 4090 does that in 2 µs. 609 MB of traffic to move
141 MB of weights is a **4.3× amplification**, and it is spread across 3 715
fusion nodes with no single hot one. That is the whole story: the decode step is
not doing expensive work, it is doing cheap work 3 715 times with a materialised
intermediate between each.

I could not attribute the 34.6 ms to any single construct, and I am recording
that as an open item rather than picking a plausible culprit. What *is*
established is negative and sufficient for the decision: it is not the
architecture's arithmetic, not its bandwidth, not the jit boundary, and not any
of the four pieces the port was going to target.

### 13.4 Correction to §12.2

§12.2 attributed Needle 2's 29.6 tok/s (vs Needle 1's 123) to four architectural
causes: 27 layers per token, the 4× wider mHC residual stream, 540 Sinkhorn
passes, and engram gathers. **Three of those four are measurably wrong.**
Sinkhorn is 0.5% of the step; engram is unmeasurable; the wider residual stream
carries so little arithmetic that deleting the entire transformer block around it
changes the step by 0.3%. Only "27 layers per token" survives, and it survives as
depth × per-layer *lowering* overhead, not depth × per-layer work.

The corrected statement: **Needle 2's reference implementation is slower than
Needle 1's because it lowers to ~4.6× more XLA graph for the same arithmetic,
not because the architecture is more expensive to evaluate.** The 4.2× gap and
the 18× binary-vs-reference gap are the same measurement of the same thing — one
hand-written fused pass versus several thousand unfused ones — and neither is
evidence about the model.

This also retires the §12.2 claim that the 18× "is the gap a CUDA port would
have to re-earn from scratch." Most of it is not kernel quality on the novel ops.
It is fusion.

### 13.5 Revised priority order for the port

The old order was: custom kernels for the four pieces (the 18×), then
jump-forward, then KV-cache (already native). The measurements inverts most of it.

1. **Fusion and graph capture, before any kernel work.** `count_hlo.py`'s 3 715
   fusion nodes are 3 715 kernel launches on a GPU. At a realistic 4 µs each
   that is **14.9 ms/token — 67 tok/s, worse than the CPU binary**, while the
   bandwidth floor for the same step on a 4090 is **0.6 ms**. A port that mirrors
   the reference's op-by-op structure inherits this exactly and will look like a
   failure for reasons that have nothing to do with the model. CUDA graphs or
   `torch.compile(mode="reduce-overhead")` is the first thing to land, not the
   last; a persistent-block megakernel is the ceiling version.
2. **Jump-forward (§11.4).** Unchanged, and now clearly the best-value item:
   1.99× measured on Needle 2, it removes whole forward passes rather than work
   inside them, and it is the one Needle 1 lever that survived the move to GPU
   (1 026 → 1 663 tok/s while KV-cache went 1 026 → 1 117).
3. **FLUTE (or a CodeGEMM-style psumbook) for the CQ GEMMs, plus
   fast-hadamard-transform for the group-128 activation rotation.** This is where
   the §7.5 design lands, and both halves exist and run on Ada. But note what it
   buys at batch 1 on a 4090: 141 MB → 13.7 MB takes the bandwidth floor from
   0.6 ms to 0.06 ms, against a launch-bound cost 25× larger. **The 2-bit path is
   a memory-footprint and batching win, not a batch-1 latency win** — it matters
   for the batched regime (21 635 tok/s, `f1e9f13`), which is the opposite of
   what §7.6 implied.
4. **Hand-written Sinkhorn / HadamardMLP / engram kernels: don't.** Sub-1% each
   on the only implementation we can measure, the authors' own fused versions
   won't run on SM 8.9, and DeepSeek's own figure for mHC is 6.7% overhead in a
   *training* loop. Revisit only if a fused implementation shows them dominating,
   which would be a different measurement than any taken here.

Run: `python3 bench_ablate.py`, `python3 bench_attrib2.py`,
`python3 bench_roofline.py`, `python3 count_hlo.py`, `python3 bench_scaling.py`

---

## 14. ToolRAG: `contrastive_head` is the tool retriever

§9.4 renamed tensors `#398`–`#400` from the guessed `tool_embed.*` to their
producer-side names, `contrastive_head.{probes,proj,bias}`, and left it there.
The guess was right about the role. This section closes it: that head **is** the
tool retriever behind the binary's `--tool-index` flag, and it reproduces from
the weights we already extract.

### 14.1 The index file

`--tool-index path` is documented only as "file holding this tool set's
embeddings, reused when the schemas match". It is a small container,
little-endian:

| offset | bytes | field |
|---|---|---|
| `0x00` | 4 | magic `TCAC` |
| `0x04` | 4 | version — `2` |
| `0x08` | 4 | dim — `128` (`contrastive_dim`) |
| `0x0C` | 4 | count |
| `0x10` | 8 | schema fingerprint — the "when the schemas match" check |
| `0x18` | `count × 128 × 4` | f32 vectors, **L2-normalised**, declaration order |

Ten tools give exactly 5,144 bytes. The fingerprint changes with the tool set
(`toolrag.py probe` prints one per k); nothing here depends on reproducing it.

### 14.2 The embedder is one forward pass and a probe pool

Read off `architecture.py:421` (`probe_pool`) and `:435` (`ContrastiveHead`),
not off disassembly:

1. `hidden_cells` runs the stack and stacks `x0` **plus all 27 block outputs**,
   so `T` tokens produce `T × 28` cells of width 512.
2. Four learned probes attend over all `T × 28` cells at once — softmax over the
   flattened token-and-layer axis, scores scaled by `1/sqrt(d_model)` — giving
   `4 × 512 = 2048`.
3. `Dense(128)` on the concatenation, then L2 normalise.

Pooling across **depth** as well as position is the part that would not be
guessed, and it is why the retriever cannot be replaced by reading the final
hidden state. Retrieval is then cosine over unit vectors. Tool vectors are
computed once and cached in the index; only the query is embedded per request.

The confidence head (`#401`–`#403`) is the same shape with 8 probes and
`Dense(1)`, and it is the `confidence` field in the binary's JSON output.

### 14.3 Verified against the binary's own index

`toolrag.py verify`, our f32 vectors against the vectors the binary wrote for the
same ten tools:

| serialisation embedded | mean cos | min | max |
|---|---|---|---|
| **single tool object, compact JSON** | **0.9700** | 0.9552 | 0.9825 |
| same, `json.dumps` default spacing | 0.7170 | 0.6417 | 0.7771 |
| `"{name}: {description}"` | 0.7019 | 0.5685 | 0.8075 |
| description alone | 0.7177 | 0.5770 | 0.8113 |
| name alone | 0.6181 | 0.5100 | 0.7329 |

The near-misses are the evidence that 0.97 is not a coincidence — every other
serialisation sits near 0.70, which is roughly the similarity of two *unrelated*
tools in this set (the off-diagonal of the index's own Gram matrix runs
0.42–0.73). The residual 0.03 is consistent with the binary running W2A8 against
our f32; that was not separately confirmed.

The exported `bias` makes no difference at four decimals — the reference
`ContrastiveHead` declares `use_bias=False`, so the slot is written and unused.

### 14.4 When the binary turns it on, and how much it keeps

Neither is a flag. Both fall out of declaring `k` tools and timing a
single-token response (`toolrag.py probe`; the binary loads fast enough from
`.rodata` that this is essentially TTFT):

| tools | ms | index written |
|---|---|---|
| 1 | 100 | no |
| 2 | 199 | no |
| 3 | 295 | no |
| 4 | 364 | no |
| 5 | 440 | no |
| 6 | 409 | **yes** |
| 7 | 345 | yes |
| 8 | 360 | yes |
| 9 | 371 | yes |
| 10 | 402 | yes |

**Retrieval activates at six declared tools.** Below that the cost grows by
~85 ms per tool declared — every schema is in the prompt. At and above it the
cost stops growing, and the plateau sits at the height of the k=4–5 rows, i.e.
it keeps about four or five tools' worth of prompt regardless of how many were
offered.

The plateau is not monotone (409, 345, 360, 371, 402), which is what a
*similarity threshold* looks like rather than a fixed top-k — different pools
put different numbers of tools over the line. Suggestive, not established; a
fixed k with variable schema lengths would also wobble.

**The same threshold falls out of the engine's own debug output**, from the
opposite direction and by someone not looking for it: `demo/README.md` drives
`libneedle` through its C API with `NEEDLE_DEBUG=1` and watches `kv prefix` go
163 → 202 → **0** across 4 → 5 → 6 tools. Two independent instruments — an index
file appearing, a prefix length collapsing — put the switch in the same place.

Neither instrument, note, *explains* the six. That reproduction is of the
embedder, and the embedder is indifferent to how many tools it is handed; the
threshold turns out to be a hard count, independent of prompt size — 5 verbose
tools keep a 2,045-token cached prefix while 8 tiny ones (~250 tokens) keep
none. It is a policy constant in the engine. `demo/README.md`, "It is the tool
count, not the prompt size", has the separation experiment.

The `kv prefix` half is the more important finding and it is not visible from
here at all: **ToolRAG and prefix caching are mutually exclusive in the shipped
engine.** A per-query tool subset cannot be prefilled ahead of the query, so the
engine drops prefix reuse outright rather than partially — 59.1 ms/turn at five
tools becomes 261.0 ms/turn at six, 4.4x for a schema 20% larger. Consequences
for the port are under `GPU_PORT_NOTES.md`, "Can we cache the tool prefix
instead?".

### 14.5 Is it good enough to use

`toolrag.py rank`, the same 200 examples the decoding arms use (§11), ranking
all ten tool schemas per query:

| | |
|---|---|
| top-1 | **97.5%** |
| top-2 | 99.5% |
| top-3 | **99.5%** |

Per domain, only two are not perfect: `set_shipping_address` is 80% top-1 but
100% top-3, and one `rate_product` query never reaches top-3 at all.

That last case is the one to hold on to. A tool that retrieval drops is not a
decoding error and the grammar cannot rescue it — §11's 40% → 86% validity
result assumes the right schema is in the prompt. **Retention is a correctness
knob that sits upstream of everything in §11**, and top-3 costs 0.5% of requests
on this set.

### 14.6 What it is worth

Prompt length for this tool set, `<tools>…</tools>` plus the query:

| tools kept | prompt tokens |
|---|---|
| 1 | 111 |
| 3 | **291** |
| 5 | 393 |
| 10 | 719 |

Serving consequences are in `GPU_PORT_NOTES.md` ("ToolRAG, and whether a fixed
tool prefix can be cached"): 1.07x at B=1, **1.75x at B=32**, because the win is
mostly `max_len` and not prefill.

On the binary's own CPU deployment the accounting is not "worth more" but
"forced", and §14.4 is why. The 486 ms/request measured over these 200 examples
is the ten-tool configuration, i.e. ToolRAG on *and prefix caching off*; the same
engine at five tools serves a turn in 59.1 ms. So for the binary, retrieval is
what costs it the prefix cache, and it is worth paying only because a large tool
inventory cannot be prefilled in the first place. **A port is not forced into
that trade** — see the composition note in `GPU_PORT_NOTES.md`.

Run: `python3 toolrag.py verify`, `python3 toolrag.py rank --k 3`,
`python3 toolrag.py probe`

### 14.7 How many tools can it hold?

Ten is the size the shipped engine is built for, and §14.5's 97.5% is measured
there. A CUDA deployment has no reason to stop at ten, so the question is where
it stops being useful. Not throughput — the index is `(N, 128)` f32 and cosine
over it is nothing — but accuracy.

`bench_toolrag_scale.py` keeps the ground truth fixed (the same 200 real queries
over the same 10 real domains) and grows the pool with distractors that are
**never** the right answer, in two flavours chosen to bracket a real catalogue:

- **broad** — plausible tools from unrelated categories (`create_invoice`,
  `search_dns_record`, `approve_lab_sample`). What a genuinely diverse
  catalogue looks like.
- **sibling** — other *operations* on the same ten domains (`cancel_set_timer`,
  `rollback_set_color`, `quota_for_dial_phone`). Deliberately different
  operations, never synonyms, so the ground truth stays well defined. This is
  the pessimistic bracket: real catalogues at scale are dense with
  near-neighbours.

| N | mix | top-1 | top-3 | top-5 | top-10 |
|---|---|---|---|---|---|
| 10 | — | 97.5% | 99.5% | 100.0% | 100.0% |
| 100 | broad | 95.0% | 98.0% | 98.5% | 99.0% |
| 500 | broad | 91.0% | 96.0% | 97.0% | 98.5% |
| 772 | broad | 91.0% | 95.5% | 96.5% | **97.5%** |
| 100 | sibling | 93.5% | 96.5% | 98.5% | 99.0% |
| 170 | sibling | 86.5% | 91.5% | 94.5% | **98.0%** |

**Top-1 decays and top-10 does not.** Over 77x the catalogue, top-1 loses 6.5
points and top-10 loses 2.5; in the sibling-heavy arm top-1 falls 11 points
while top-10 falls 2. The retriever does not stop knowing which tools are
relevant, it stops being sure which one is *most* relevant — and retrieval does
not need it to be.

That has a convenient economics. Top-10 of a thousand tools is a **ten-tool
prompt**, which is 719 tokens, which is exactly what this port prefills today
with no retrieval at all. **A 1,000-tool catalogue costs the same prompt as our
current 10-tool one**, at 97.5% coverage. The lever is retrieve-wider, not
retrieve-better.

Cost, measured on the 4090 (`toolrag.py bench --n 1000`):

| | |
|---|---|
| index, 1000 tools | 500 KB (`128`-d f32) |
| build | 12.2 s — 12.2 ms/tool at batch 32, **once**, then cached to the index file |
| query embedding | **5.01 ms per request**, on the critical path ahead of the prefill |
| rank top-10 of 1000 | 0.031 ms |

Ranking is not the problem and never becomes the problem. The two numbers that
matter are the 5 ms per request — which at B=1 eats most of what ToolRAG saves
(§14.6) and amortises away at batch — and the build, which is one-time.

Two properties worth stating because they are not automatic and they shape what
can be built on this:

1. **Scoring is independent per tool.** A tool's vector is a function of its own
   schema and nothing else, so a catalogue is *incrementally* updatable: adding
   a tool is one forward pass appended to the index, with no retraining and no
   recomputation of the others. A classifier head over a fixed tool vocabulary
   would not have this property.
2. **The build cost is an artefact, not a floor.** 12.2 ms/tool is dominated by
   moving `(B, T, 28, 512)` f32 cells to the host for pooling — at batch 32 and
   `T=256` that is ~470 MB per batch. Doing `probe_pool` on device drops the
   transfer to `(B, 128)`. The same fix applies to the 5 ms query path.

**Caveat, and it is the one to hold on to:** the distractors are synthetic. They
are varied and the sibling arm is deliberately adversarial, but a real 1,000-tool
catalogue has correlation structure this does not reproduce. The measured
degradation is far gentler than an iid extremal model predicts (which is why the
harness prints that model and labels it a cross-check, not a result) — real
catalogues sit somewhere between the two, and the sibling column is the closer
guide.

Run: `python3 bench_toolrag_scale.py`, `python3 toolrag.py bench --n 1000`
