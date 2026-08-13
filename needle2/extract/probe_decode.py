# gdb -x probe_decode.py
# Captures ground-truth output of needle::Engine::cq_decode_row from the
# running (stripped) binary, so the numpy decoder can be diffed against it.
import gdb, struct, json

ENTRY = 0x1d83730
OUT = "/tmp/decode_probe.json"
MAX = 12

records = []


def read(addr, n):
    return bytes(gdb.selected_inferior().read_memory(addr, n))


class Finish(gdb.FinishBreakpoint):
    def __init__(self, rec, outp, count):
        super().__init__(internal=True)
        self.rec, self.outp, self.count = rec, outp, count

    def stop(self):
        vals = struct.unpack(f"<{self.count}f", read(self.outp, self.count * 4))
        self.rec["out"] = list(vals)
        records.append(self.rec)
        if len(records) >= MAX:
            with open(OUT, "w") as f:
                json.dump(records, f)
            print(f"[probe] captured {len(records)} rows -> {OUT}")
            gdb.execute("detach")
            gdb.execute("quit")
        return False

    def out_of_scope(self):
        pass


class Entry(gdb.Breakpoint):
    def __init__(self):
        super().__init__(f"*{ENTRY}", internal=False)
        self.silent = True

    def stop(self):
        if len(records) >= MAX:
            return False
        tp = int(gdb.parse_and_eval("$rsi"))
        row = int(gdb.parse_and_eval("$rdx")) & 0xFFFFFFFF
        outp = int(gdb.parse_and_eval("$rcx"))
        h = read(tp, 48)
        dtype, ndim = h[0], h[1]
        shape = struct.unpack_from("<4I", h, 4)
        group, bits = struct.unpack_from("<2I", h, 0x14)
        dataptr, nbytes = struct.unpack_from("<QQ", h, 0x20)
        cols = shape[1] if ndim >= 2 else shape[0]
        rec = dict(tensor_ptr=tp, row=row, dtype=dtype, ndim=ndim,
                   shape=list(shape), group=group, bits=bits,
                   dataptr=dataptr, nbytes=nbytes, cols=cols)
        Finish(rec, outp, min(cols, 512))
        return False


Entry()
gdb.execute("run --prompt \"What is the capital of France?\" --max 2")
if records:
    with open(OUT, "w") as f:
        json.dump(records, f)
    print(f"[probe] captured {len(records)} rows -> {OUT}")
else:
    print("[probe] cq_decode_row was never called")
