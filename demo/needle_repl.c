/* needle_repl.c -- a minimal line protocol over the Needle 2 C API.
 *
 * This is a clean build against the shipped SDK: needle.h declares four
 * functions, libneedle provides them, and nothing here depends on any of the
 * reverse-engineering work in ../needle2. The model stays resident across
 * requests so the weights are paid for once.
 *
 * Protocol, on stdin:
 *
 *     <tools-json>\n     one line; empty line means "reuse the loaded tools"
 *     <prompt>\n         one or more lines
 *     EOF\n              terminator
 *
 * and on stdout the completion (itself JSON, as needle_complete emits it)
 * followed by a lone "EOF" line. Diagnostics and timings go to stderr, so
 * stdout stays parseable.
 */

#define _POSIX_C_SOURCE 200809L

#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* The entire public surface, verbatim from needle.h. */
int  needle_init(const char *system_prompt, const char *tools_json,
                 const char *tool_index_path);
int  needle_complete(const char *input, int max_new_tokens,
                     char *out, int out_capacity);
void needle_reset(void);
int  needle_load(const unsigned char *cact, unsigned long long n);

#define OUT_CAP (1 << 16)

/* Set from a signal handler, so nothing here may do more than assign. The
 * handlers are installed without SA_RESTART: an idle getline() must return
 * -1/EINTR rather than resume, or ^C would be swallowed until the next line
 * of input arrived. */
static volatile sig_atomic_t g_interrupted = 0;

static void on_signal(int sig)
{
    (void)sig;
    g_interrupted = 1;
}

static int    opt_max_tokens = 256;
static char  *opt_system     = NULL;
static char  *opt_tool_index = NULL;
static int    opt_quiet      = 0;

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static void note(const char *fmt, ...)
{
    va_list ap;
    if (opt_quiet) return;
    va_start(ap, fmt);
    fputs("[needle] ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
}

/* Read a whole file into a NUL-terminated buffer. Returns NULL on failure;
 * *len (if given) receives the byte count, excluding the added NUL. */
static char *slurp(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    long  n;
    char *buf;

    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    n = ftell(f);
    if (n < 0) { fclose(f); return NULL; }
    rewind(f);

    buf = malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf); fclose(f); return NULL;
    }
    fclose(f);
    buf[n] = '\0';
    if (len) *len = (size_t)n;
    return buf;
}

static void strip_eol(char *s)
{
    size_t n = strlen(s);
    while (n && (s[n - 1] == '\n' || s[n - 1] == '\r')) s[--n] = '\0';
}

/* Read prompt lines until a line reading exactly "EOF". Returns a malloc'd
 * string (caller frees), or NULL for either of two failures the caller must
 * not conflate: stdin ended before the terminator, which is a protocol error
 * in the input, and an allocation failure, which is not. *nomem tells them
 * apart. */
static char *read_prompt(int *nomem)
{
    char   *body = NULL, *line = NULL;
    size_t  body_len = 0, cap = 0;
    ssize_t got;
    int     saw_eof_marker = 0;

    *nomem = 0;
    while ((got = getline(&line, &cap, stdin)) >= 0) {
        char *tmp;
        size_t add;

        strip_eol(line);
        if (strcmp(line, "EOF") == 0) { saw_eof_marker = 1; break; }

        add = strlen(line);
        /* realloc leaves body valid on failure, so freeing it here is the
         * correct release and not a double free. */
        tmp = realloc(body, body_len + add + 2);
        if (!tmp) { free(body); free(line); *nomem = 1; return NULL; }
        body = tmp;
        if (body_len) body[body_len++] = '\n';
        memcpy(body + body_len, line, add);
        body_len += add;
        body[body_len] = '\0';
    }
    free(line);

    if (!saw_eof_marker) { free(body); return NULL; }
    if (!body) {
        body = malloc(1);
        if (!body) { *nomem = 1; return NULL; }
        body[0] = '\0';
    }
    return body;
}

static void usage(const char *argv0)
{
    fprintf(stderr,
        "usage: %s [--weights model.cact] [--system system.txt]\n"
        "          [--tool-index path] [--max N] [--quiet]\n"
        "\n"
        "Reads requests from stdin:  <tools-json>\\n <prompt>\\n EOF\\n\n"
        "An empty tools line reuses the currently loaded tool set.\n",
        argv0);
}

int main(int argc, char **argv)
{
    char            *out = NULL, *tools_line = NULL;
    unsigned char   *weights = NULL;
    size_t           tools_cap = 0;
    struct sigaction sa;
    int              have_tools = 0, request = 0, rc = 0;

    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--weights") && i + 1 < argc) {
            size_t         n = 0;
            unsigned char *blob = (unsigned char *)slurp(argv[++i], &n);
            double         t0;

            if (!blob) {
                fprintf(stderr, "cannot read %s\n", argv[i]);
                return 1;
            }
            /* Must precede needle_init: with a context already built,
             * needle_init reuses it and never consults these weights. */
            t0 = now_ms();
            if (needle_load(blob, (unsigned long long)n) != 0) {
                fprintf(stderr, "needle_load rejected %s (%zu bytes)\n", argv[i], n);
                free(blob);
                return 1;
            }
            note("needle_load  %s  %zu bytes  %.1f ms", argv[i], n, now_ms() - t0);
            /* Held, not copied: the engine reads tensors straight out of this
             * buffer -- Cact::base_ retains the pointer, the same zero-copy
             * arrangement that lets the built-in weights live in .rodata.
             * Freeing it here segfaults on the first forward pass. needle.h
             * does not say so; this was established by doing it.
             *
             * It is released once the request loop is done. That is safe
             * because the engine is never torn down at exit: needle_ctx's
             * destructor is reachable only from needle_load, and g_ctx is a
             * plain .bss pointer with no __cxa_atexit registration, so nothing
             * reads these bytes after the final needle_complete returns. */
            weights = blob;
        } else if (!strcmp(argv[i], "--system") && i + 1 < argc) {
            opt_system = slurp(argv[++i], NULL);
            if (!opt_system) {
                fprintf(stderr, "cannot read %s\n", argv[i]);
                return 1;
            }
        } else if (!strcmp(argv[i], "--tool-index") && i + 1 < argc) {
            opt_tool_index = argv[++i];
        } else if (!strcmp(argv[i], "--max") && i + 1 < argc) {
            opt_max_tokens = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--quiet")) {
            opt_quiet = 1;
        } else {
            usage(argv[0]);
            return 1;
        }
    }

    out = malloc(OUT_CAP);
    if (!out) return 1;

    while (!g_interrupted) {
        char  *prompt;
        double t0, t_setup, t_gen;
        int    reused, nomem, ntok, served;

        /* ^D (EOF) or ^C both land here and fall through to the cleanup
         * below. A signal arriving mid-generation is not acted on until the
         * turn finishes -- needle_complete is not interruptible from here. */
        if (getline(&tools_line, &tools_cap, stdin) < 0) break;
        strip_eol(tools_line);
        reused = (tools_line[0] == '\0');
        request++;

        if (!reused) {
            /* New tool set: rebuilds the grammar, re-tokenizes and re-prefills
             * the system prefix, and rebuilds the ToolRAG embedding store. */
            t0 = now_ms();
            if (needle_init(opt_system ? opt_system : "", tools_line,
                            opt_tool_index) < 0) {
                fprintf(stderr, "needle_init failed on request %d\n", request);
                rc = 1;
                break;
            }
            t_setup = now_ms() - t0;
            have_tools = 1;
            note("req %d  init   %.1f ms  (%zu bytes of schema)",
                 request, t_setup, strlen(tools_line));
        } else {
            if (!have_tools) {
                fprintf(stderr, "request %d reuses tools, but none loaded yet\n",
                        request);
                rc = 1;
                break;
            }
            /* Rewinds the KV stream to the cached system prefix and drops the
             * turn history. The tool schemas stay loaded. */
            t0 = now_ms();
            needle_reset();
            t_setup = now_ms() - t0;
            note("req %d  reset  %.3f ms", request, t_setup);
        }

        prompt = read_prompt(&nomem);
        if (!prompt) {
            if (g_interrupted) break;   /* ^C while reading: not an error */
            if (nomem)
                fprintf(stderr, "request %d: out of memory reading prompt\n", request);
            else
                fprintf(stderr, "request %d: stdin ended before EOF marker\n", request);
            rc = 1;
            break;
        }

        out[0] = '\0';
        t0 = now_ms();
        ntok = needle_complete(prompt, opt_max_tokens, out, OUT_CAP);
        t_gen = now_ms() - t0;

        /* The return is a token count -- 55 for a 389-byte reply here, and
         * exactly opt_max_tokens when generation runs to the cap. Zero is not
         * an error: it is what a non-positive max_new_tokens produces, and out
         * still holds a well-formed envelope. Negative is the failure, and the
         * engine writes its own diagnosis into out (`{"type":"error",...}`),
         * which is the only account of what went wrong.
         *
         * Truncation is in neither: the whole reply is decoded and then the
         * copy is clipped to out_capacity-1 and terminated, so the token count
         * is the same whether it fitted or not. A full buffer is the only
         * evidence there is. That test is conservative -- a reply of exactly
         * OUT_CAP-1 bytes fits losslessly and is reported anyway -- which at
         * 64 KiB against a few hundred bytes of real reply costs nothing. */
        served = 1;
        if (ntok < 0) {
            fprintf(stderr, "request %d: needle_complete failed (%d): %s\n",
                    request, ntok, out);
            served = 0;
        } else if (strlen(out) == (size_t)(OUT_CAP - 1)) {
            fprintf(stderr, "request %d: reply truncated at %d bytes; "
                            "raise OUT_CAP or lower --max\n", request, OUT_CAP - 1);
            served = 0;
        }

        /* A bad turn is not obviously fatal to a REPL, and here it is provably
         * recoverable: the failure the engine actually raises is per-call, it
         * leaves the context intact, and the next request rewinds the KV
         * stream anyway -- a following request that supplies a tools line
         * re-inits and succeeds. So report and take the next request rather
         * than abandon a session that still works. rc carries it to the exit
         * status, which is the durable signal.
         *
         * Nothing but the terminator goes to stdout: half a JSON reply is
         * worse than none. The framing still closes, so a reader waiting on
         * EOF does not hang, and the absent line is itself unambiguous -- a
         * served turn always writes a line first, even an empty one. */
        if (served) {
            fputs(out, stdout);
            fputc('\n', stdout);
        } else {
            rc = 1;
        }
        fputs("EOF\n", stdout);
        fflush(stdout);

        note("req %d  complete %.1f ms  (setup %.1f ms, %s)",
             request, t_gen, t_setup, reused ? "reused tools" : "fresh tools");
        free(prompt);
    }

    if (g_interrupted) note("interrupted, shutting down");

    free(out);
    free(tools_line);
    free(opt_system);
    free(weights);      /* see the note at needle_load: safe only here */
    return rc;
}
