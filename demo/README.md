# `needle_repl` — a clean-build demo against the shipped Needle 2 SDK

A ~230-line C program that keeps Needle 2 resident and serves requests over a
line protocol on stdin/stdout.

**Nothing here depends on the reverse-engineering work in `../needle2`.** That
effort existed to get weights *out* for the CUDA port. Building an application
needs none of it: `needle.h` declares four functions, `libneedle` provides them,
and `gcc` links the two. The disassembly in this directory's history was used
only to *explain* the runtime's behaviour, not to obtain it.

## Build

```sh
make            # -> ./needle_repl
```

`libneedle.so` here is Cactus's prebuilt engine, extracted from
`python/cactus_needle-2.0.1-py3-none-manylinux2014_x86_64.whl` in
[Cactus-Compute/needle2](https://huggingface.co/Cactus-Compute/needle2). It is
self-contained — `ldd` shows only libc, libm, libpthread, libdl, with libc++
statically inside — and it carries the base weights in `.rodata`, so the demo
runs with no model file.

> **Why the `.so` and not `libneedle.a`?** The archive works too, but it leaves
> 38 `std::__1::` symbols undefined — libc++, not libstdc++. This box has only
> gcc, so the static route would need `libc++-dev` or `zig cc`. The `.so` has
> libc++ already linked in and needs no extra toolchain.

## Protocol

```
<tools-json>\n      one line of JSON schema array; EMPTY line = reuse loaded tools
<prompt>\n          one or more lines
EOF\n               terminator
```

The reply is the completion (itself JSON) followed by a lone `EOF` line on
stdout. Diagnostics and timings go to stderr, so stdout stays parseable.

A turn the engine could not serve — `needle_complete` returning negative, or a
reply that filled the 64 KiB buffer and was therefore clipped — writes the
`EOF` line *without* a completion line before it, says why on stderr, and makes
the process exit non-zero. The session continues to the next request. Half a
JSON reply is worse than none, and a served turn always emits a line first,
even an empty one, so the two are distinguishable without parsing.

```sh
{ tr -d '\n' < tools_example.json; echo
  echo "dim the kitchen lights to 10"; echo EOF
  echo ""; echo "what is the weather in Lisbon"; echo EOF
} | ./needle_repl --max 128
```

Options: `--weights model.cact`, `--system file.txt`, `--tool-index path`,
`--max N`, `--quiet`.

## What the four functions actually do

The API looked far too sparse to control KV reuse. It isn't — the caching is
automatic, and `needle_reset` is the lever.

| call | effect |
|---|---|
| `needle_load` | tears down any context, rebuilds from the blob. Full model swap. |
| `needle_init` | builds the grammar, **tokenizes and prefills the system prefix + tool schemas**, records `prefix_len`, then builds the ToolRAG embedding store |
| `needle_reset` | rewinds the KV stream to `prefix_len` and clears turn history. **Not** a teardown. |
| `needle_complete` | appends one user turn and generates; returns the token count, or negative on failure |

So "store the KV cache and resume after the tool definitions" is what the engine
already does. `needle_init` once, then `needle_reset` per request, is the whole
technique. With `NEEDLE_DEBUG=1` and the 4 tools in `tools_example.json`:

```
[debug] tool inventory: 4 tools
[debug] prefix ids: 2 8042 4 573 24 8 1075 598 ...     <- 185 tokens, token 4 = <tools>
needle: kv prefix 185 + window 256
[debug] turn ids: 24 4882 306 510 292 2119 318 2804 330 1872 5 24 4 612 24
[debug] turn ids: 24 1643 286 4842 375 2454 2599 5 24 4 612 24
```

185 tokens of prefix are prefilled once; each turn re-prefills only ~15.

## ToolRAG turns it all off at 6 tools

This is the finding worth knowing. ToolRAG selects a per-query subset, which
cannot be prefilled ahead of the query — so the engine **disables prefix caching
entirely** rather than partially. The switch is the tool count:

| tools | `kv prefix` | ms/turn (same query, 48 max tokens) |
|---|---|---|
| 4 | 163 | — |
| **5** | **202** | **59.1** |
| **6** | **0** | **261.0** |
| 8–40 | 0 | — |

**≤5 tools: schemas live in the cached prefix. ≥6: ToolRAG on, prefix caching
gone, 4.4× the per-turn cost** — for a schema 20% larger.

Both paths emit the same `<tools>`…`</tools>` block (tokens 4 and 5); the
retrieval path just filters the list first and has to do it per turn. So if you
want tools presented verbatim with prefix reuse, the supported way to get it is
to stay at five tools or fewer. There is no flag.

### It is the tool count, not the prompt size

The table above varies count and size together, so it cannot separate them. They
separate cleanly — same instrument, tool sets built to pull the two apart:

| tools | bytes of schema | `kv prefix` |
|---|---|---|
| 4 tiny | 509 | 128 |
| 5 tiny | 636 | 158 |
| **5 verbose** | **6,911** | **2,045** |
| **8 tiny** | **1,017** | **0** |
| 12 tiny | 1,529 | 0 |
| 3 verbose | 4,147 | 1,229 |

**A 2,045-token schema stays cached at five tools; a 250-token one is dropped at
eight.** The threshold is a hard count of six — reproduced in two unrelated tool
families — and it ignores size entirely.

That is worth knowing before copying the policy. It is backwards for exactly the
case it fires on: eight tiny tools cost almost nothing to prefill and retrieval
saves almost nothing, yet that is the configuration that loses the cache, while
five verbose tools keep a 2,045-token prefix. A retention policy on token budget
rather than tool count would not have this shape.

### The retriever does not explain the threshold

Worth stating because it is the obvious hypothesis and it is wrong. The
retrieval half is reproduced from the weights in `../needle2/extract/toolrag.py`
(see `REVERSE_ENGINEERING_REPORT.md` §14): it is `contrastive_head`, four probes
pooling over every layer's hidden state, projected to 128-d and matched to the
binary's own `--tool-index` vectors at 0.970 cosine. That reproduction says
nothing about where the cutoff sits, and the count-vs-size result above is why —
the embedder is indifferent to how many tools it is handed. Six is a policy
constant in the engine, not a property of the model.

The two halves do meet on one number. Retrieval keeps the right tool in its top
3 for 99.5% of a 200-query benchmark, so the cost of the switch is not only the
4.4× above but 0.5% of requests losing their tool outright — which is upstream
of grammar enforcement and cannot be recovered by it.

`needle_init` cost also scales with tool count, because the embedding store runs
a forward pass per tool. `--tool-index path` caches that across runs.

## Three undocumented contracts

1. **`needle_load` does not copy the blob.** `Cact::base_` retains the pointer
   and tensors are read straight out of your buffer — the same zero-copy design
   that keeps the built-in weights in `.rodata`. Free it while the engine is
   live and you segfault on the first forward pass. It must outlive every
   `needle_complete`, which in practice means it is owned for the whole session.

2. **`needle_load` must precede `needle_init`.** `needle_init` only consults the
   embedded weights when no context exists yet, so calling it first silently
   pins the built-in model and your `.cact` is ignored.

3. **`needle_complete` does not report truncation.** It returns the number of
   tokens generated — 55 for the 389-byte reply above, exactly `max_new_tokens`
   when generation runs to the cap, 0 when nothing was decoded — and negative
   on failure, writing `{"type":"error",...}` into your buffer. But the reply is
   decoded in full and *then* clipped to `out_capacity - 1` and terminated, so
   the count is identical whether it fitted or not. A buffer filled to its last
   byte is the only evidence available, which is why this demo treats one as
   truncated. Passing `out_capacity` of 0 leaves the buffer untouched, not
   terminated.

## Exit behaviour

`^D` (stdin EOF) and `^C`/`SIGTERM` both unwind through the same cleanup path
and exit 0. The handler only sets a `volatile sig_atomic_t`; the loop checks it
and `sigaction` is installed *without* `SA_RESTART`, so an idle `getline()`
returns `EINTR` instead of resuming and swallowing the signal. A signal arriving
mid-generation is not acted on until the turn completes — `needle_complete` is
not interruptible from the caller's side.

The weights buffer is released there rather than leaked. That is safe for a
non-obvious reason worth recording: **the engine is never torn down at exit.**
`needle_ctx::~needle_ctx` is reachable only from `needle_load`, and `g_ctx` is a
plain `.bss` pointer with no `__cxa_atexit` registration, so nothing reads those
bytes after the final `needle_complete` returns.

Both paths are clean under AddressSanitizer — no use-after-free, no invalid
free, and no leaks attributable to this program:

```sh
gcc -O1 -g -fsanitize=address -std=c11 -o needle_repl_asan needle_repl.c \
    ./libneedle.so -Wl,-rpath,"$PWD" -lm -lpthread
```

(LeakSanitizer does not flag the engine context itself, correctly: it stays
reachable through `g_ctx` for the life of the process.)

## Verifying a swapped model

`--weights` exercises `needle_load`. To produce a blob identical to the built-in
one:

```sh
ar x ../needle2/libneedle.a needle_embed.S.o
objcopy -O binary --only-section=.rodata needle_embed.S.o w.bin
head -c 13737807 w.bin > needle2.cact       # needle_weights_end
./needle_repl --weights needle2.cact --max 64
```

(`../needle2/needle_weights_raw.bin` is *not* this blob — it is a wider dump
with the container magic 108,352 bytes in.)
