CC      ?= gcc
CFLAGS  ?= -O2 -Wall -Wextra -std=c11
NEEDLE  ?= ./libneedle.so

needle_repl: needle_repl.c $(NEEDLE)
	$(CC) $(CFLAGS) -o $@ needle_repl.c $(NEEDLE) \
	    -Wl,-rpath,'$$ORIGIN' -lm -lpthread

clean:
	rm -f needle_repl

.PHONY: clean
