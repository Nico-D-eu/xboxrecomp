"""
Keep the guest's registers in C locals inside each generated function.

The lifter writes every instruction against the thread's register file: eax is
a macro for g_eax, a thread-local. The compiler has to keep that memory right
after every instruction -- any store through MEM32 may alias it -- so a guest
`push` becomes two loads, two stores and an address, and most of the host's
registers go to the addresses of the guest's.

Nothing outside a function looks at the register file while the function runs.
It has to be right where control leaves: at a call, at a return, and where a
helper reads it. So this pass gives a function locals of the same names, reads
the register file on the way in, writes back what the function changes before
each way out, and reads it again after each call:

    void sub_X(void) {
        uint32_t eax = g_eax, esp = g_esp;
        ...
        do { g_eax = eax, g_esp = esp; RECOMP_ABI_CALL(va, sub_Y); REGS_IN(); } while (0);
        ...
        { g_esp = esp; return; }

Only what may have changed since the last call is written (_write_back).
A register the function never writes is not written back. Its uses are wrapped
in RECOMP_RO(), an rvalue, so a write this pass failed to see does not compile.

The x87 top, compare result and control word get the same treatment, and so do
the XMM and MMX registers. The guest memory base (g_xbox_mem_offset), which is
fixed before guest code runs, is read once a function.

It works on the text of finished functions, so it can run at the end of a
translation or on files that are already there:

    py -m tools.recomp.local_regs <gen dir> [-o <out dir>]
"""

import argparse
import concurrent.futures
import os
import re
import sys

GPR = ("eax", "ecx", "edx", "ebx", "esi", "edi", "esp")
XMM = tuple("xmm%d" % i for i in range(8))
MMX = tuple("mm%d" % i for i in range(8))
CTYPE = {**{r: "uint32_t" for r in GPR}, **{r: "RecompXmm" for r in XMM},
         **{r: "RecompMmx" for r in MMX}}

# Functions left as they are: these helpers save or restore the whole register
# file, or come back a second time.
WHOLE = re.compile(r"\b(setjmp|recomp_setjmp_slot|recomp_debug_service)\b")
FP_WHOLE = re.compile(r"\b(recomp_fnsave|recomp_frstor|recomp_fxsave|recomp_fxrstor)\b")

# These set g_fp_cc themselves, so it has to stay where they write it.
FP_CC_HELPER = re.compile(r"\b(recomp_fp_trig_in_range|recomp_fprem)\b")

FUNC = re.compile(r"^void (\w+)\(void\)\n\{\n", re.M)
COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
CALL = re.compile(r"\b(RECOMP_ABI_CALL|RECOMP_BACK_EDGE|RECOMP_ICALL\w*|RECOMP_ITAIL|(?:sub|lifted)_[0-9A-Fa-f]{8}\w*)\s*\(")
RETURN = re.compile(r"\s*;\s*return\s*;")


def _written(reg, code):
    r = re.escape(reg)
    return re.search(
        r"(?<![\w.])%s(?:\.\w+\s*\[[^\]]*\]|\.\w+)?\s*(?:=(?!=)|(?:[-+*/%%&|^]|<<|>>)=|\+\+|--)"
        r"|(?:\+\+|--)%s\b"
        r"|\b(?:SET_\w+|PUSH32|POP32|PUSH16|POP16|XMM_LOAD_\w+)\s*\(\s*%s\b"
        r"|\bPOP(?:32|16)\s*\(\s*\w+\s*,\s*%s\s*\)"
        r"|[(,=]\s*&\s*%s\b" % (r, r, r, r, r), code) is not None


def _close(code, i):
    """The index after the bracket that closes the one at i."""
    depth = 0
    while True:
        c = code[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if not depth:
                return i + 1
        elif c == '"':
            i += 1
            while code[i] != '"':
                i += 2 if code[i] == "\\" else 1
        i += 1


FP_USE = re.compile(r"\bfp_(?:push|pop|top|st1|st)\s*\(|\b_ftop\b|\bg_fp_stack\b")
FP_TOKEN = re.compile(r"\bfp_push\(|\bfp_pop\(\)|\bfp_top\(\)|\bfp_st1\(\)|\bfp_st\((\d+)\)"
                      r"|\bg_fp_stack\[\(_ftop \+ (\d+)\) & 7u?\]")
CONTROL = re.compile(r"\s*(?:\}\s*)?(?:if|for|while|do|else|switch)\b")


# Write popped slots back as well, for tools/conformance/gen_diff.py --exact.
KEEP_POPPED = os.environ.get("RECOMP_KEEP_POPPED") == "1"


class _Stack:
    """The x87 stack along one straight run of statements.

    g_fp_stack is an array with an index only known at run time, so the
    compiler can neither keep a value from it in a register nor see that a
    push and the pop after it are the same slot. Along a straight run the
    depth is known from the text: `at` is how far the top has moved since the
    last write of _ftop, and slot n of the run lives in the local _s<n & 7>.
    `have` are the slots whose local is right, `dirty` those the array lacks.
    """

    def __init__(self):
        self.at, self.have, self.dirty, self.names = 0, set(), set(), set()

    def name(self, slot):
        self.names.add(slot & 7)
        return "_s%d" % (slot & 7)

    def load(self, slot, base):
        self.have.add(slot)
        return "%s = g_fp_stack[(_ftop + %d) & 7];" % (self.name(slot), (slot - base) & 7)

    def flush(self, base):
        """Statements that bring the array and _ftop up to date."""
        # A slot below the top was popped: the register is empty.
        out = ["g_fp_stack[(_ftop + %d) & 7] = %s;" % ((n - base) & 7, self.name(n))
               for n in sorted(self.dirty) if n >= self.at or KEEP_POPPED]
        if self.at != base:
            out.append("_ftop = (_ftop + %d) & 7;" % ((self.at - base) & 7))
        self.dirty.clear()
        return out

    def forget(self):
        self.at = 0
        self.have.clear()
        self.dirty.clear()


def _fp_statement(st, line, base):
    """One line with its stack uses named; the loads it needs first."""
    loads, out, i = [], [], 0

    def use(slot, written):
        if slot not in st.have:
            if written:
                st.have.add(slot)
            else:
                loads.append(st.load(slot, base))
        if written:
            st.dirty.add(slot)
        return st.name(slot)

    while True:
        m = FP_TOKEN.search(line, i)
        if not m:
            break
        out.append(line[i:m.start()])
        t = m.group(0)
        if t == "fp_push(":
            end = _close(line, m.end() - 1)
            more, value = _fp_statement(st, line[m.end():end - 1], base)
            loads += more
            st.at -= 1
            st.have.add(st.at)
            st.dirty.add(st.at)
            out.append("%s = (%s)" % (st.name(st.at), value))
            i = end
            continue
        i = m.end()
        if t == "fp_pop()":
            if not KEEP_POPPED:
                st.have.discard(st.at)
                st.dirty.discard(st.at)
            st.at += 1
            out.append("(void)0")
            continue
        slot = st.at + (0 if t == "fp_top()" else 1 if t == "fp_st1()" else int(m.group(1) or m.group(2)))
        rest = line[i:].lstrip()
        assigned = rest.startswith("=") and not rest.startswith("==")
        if assigned:
            # The right-hand side is read before the slot is written, and it
            # may read the same slot.
            stop = line.index(";", i)
            more, value = _fp_statement(st, line[i:stop], base)
            loads += more
            out.append(use(slot, True) + value)
            i = stop
        else:
            out.append(use(slot, False))
    out.append(line[i:])
    return loads, "".join(out)


def _name_stack(code):
    """The x87 stack in locals along each straight run (see _Stack)."""
    st, base, depth, made = _Stack(), 0, 0, []

    def sync(indent):
        nonlocal base
        w = st.flush(base)
        base = st.at
        if w:
            made.append(indent + " ".join(w))

    def forget():
        nonlocal base
        st.forget()
        base = 0

    for line in code.split("\n"):
        if line.lstrip().startswith("#") or line.rstrip().endswith("\\") or "_fp_value" in line:
            made.append(line)
            continue
        indent = line[:len(line) - len(line.lstrip())]
        moves = line.count("{") - line.count("}")
        control = CONTROL.match(line)
        if depth or (control and moves):
            # Inside a branch or a loop of several lines: as it was.
            sync(indent)
            forget()
            made.append(line)
            depth += moves
            continue
        if re.match(r"\s*loc_\w+: *;", line):
            sync(indent)
            forget()
            made.append(line)
            continue
        uses = FP_USE.search(line)
        leaves = re.search(r"\b(?:goto|return|REGS_OUT|REGS_IN)\b", line)
        if leaves or (control and uses and "fp_push(" in line):
            sync(indent)
            made.append(line)
            if uses or "REGS_IN" in line:
                forget()
            continue
        if not uses:
            made.append(line)
            continue
        left = FP_USE.search(FP_TOKEN.sub("", line))
        if left:                               # the top itself is read (fnstsw)
            if FP_TOKEN.search(line):
                sync(indent)
                made.append(line)
                forget()
            else:
                # The values can stay where they are; the top has to be right.
                if st.at != base:
                    made.append("%s_ftop = (_ftop + %d) & 7;" % (indent, (st.at - base) & 7))
                    base = st.at
                made.append(line)
            continue
        if control:                            # one conditional assignment
            m = re.search(r"\)\s*(fp_top\(\)|fp_st1\(\))\s*=(?!=)", line)
            if not m:
                raise ValueError("x87 use not understood: " + line.strip())
            slot = st.at + (0 if m.group(1) == "fp_top()" else 1)
            if slot not in st.have:
                made.append(indent + st.load(slot, base))
        loads, text = _fp_statement(st, line, base)
        if loads:
            made.append(indent + " ".join(loads))
        made.append(text)
    return "\n".join(made), st.names


FLOW = re.compile(r"[{};]|^[ \t]*(loc_\w+)[ \t]*:|\bgoto\s+(\w+)|\bREGS_OUT\(\)|\bREGS_IN\(\)|\breturn\b"
                  r"|^[ \t]*#(?:[^\n]*\\\n)*[^\n]*", re.M)
BRANCH = re.compile(r"\b(?:if|else|switch|case|default)\b|\?")
LOOP = re.compile(r"\b(?:for|while)\b")


def _changes(names, text):
    """The locals a piece of code may write. SSE and MMX ones count when they
    are named at all, as in localize()."""
    found = set()
    for word in set(re.findall(r"\b(?:e[a-ds][xpi]|x?mm\d|_ftop|_fcmp|_fcc|fp_push|fp_pop)\b", text)):
        if word in ("fp_push", "fp_pop"):
            found.add("_ftop")
        elif word in names and (word[0] in "xm" or _written(word, text)):
            found.add(word)
    return found


def _write_back(code, out):
    """Each REGS_OUT() as the writes it needs: the registers changed since the
    register file was last right, on some way there.

    `out` maps a local to the statement that writes it back. The code is
    labels, gotos and straight statements, so one set for each label is
    enough. Where a branch or a loop is written with braces, a call inside
    clears nothing, and in a loop everything is written.
    """
    names = set(out)
    steps, at, stmt, blocks = [], 0, "", []
    for m in FLOW.finditer(code):
        text = code[at:m.start()]
        at = m.end()
        stmt += text
        wrote = _changes(names, text)
        if wrote:
            steps.append(("write", wrote))
        t = m.group(0)
        sure = not any(blocks) and not BRANCH.search(stmt) and not LOOP.search(stmt)
        if t == "{":
            loop = LOOP.search(stmt) or stmt.count(")") > stmt.count("(")
            blocks.append("loop" if loop else "branch" if BRANCH.search(stmt) else "")
            stmt = ""
        elif t == "}":
            blocks.pop()
            stmt = ""
        elif t == ";":
            stmt = ""
        elif m.group(1):
            steps.append(("label", m.group(1)))
            stmt = ""
        elif m.group(2):
            steps.append(("goto", m.group(2), sure))
        elif t == "REGS_OUT()":
            steps.append(("out", m.start(), "loop" in blocks or bool(LOOP.search(stmt))))
        elif t == "REGS_IN()":
            if sure:
                steps.append(("clean",))
        elif t == "return" and sure:
            steps.append(("end",))
    wrote = _changes(names, code[at:])
    if wrote:
        steps.append(("write", wrote))

    into, need = {}, {}
    while True:
        dirty, before = set(), sum(map(len, into.values()))
        for step in steps:
            kind = step[0]
            if kind == "write":
                dirty = dirty | step[1]
            elif kind == "label":
                dirty = dirty | into.get(step[1], set())
            elif kind == "goto":
                into.setdefault(step[1], set()).update(dirty)
                if step[2]:
                    dirty = set()
            elif kind == "out":
                need[step[1]] = names if step[2] else dirty
            else:
                dirty = set()
        if sum(map(len, into.values())) == before:
            break

    made, at = [], 0
    for start, regs in sorted(need.items()):
        made.append(code[at:start])
        made.append(", ".join(out[n] for n in out if n in regs) or "(void)0")
        at = start + len("REGS_OUT()")
    made.append(code[at:])
    return "".join(made)


def localize(body):
    """One function's text between its braces, with its registers in locals."""
    comments = []

    def hide(m):
        comments.append(m.group(0))
        return "\x01%d\x01" % (len(comments) - 1)

    code = COMMENT.sub(hide, body)
    if WHOLE.search(code):
        return None

    code = re.sub(r"\bg_(%s)\b" % "|".join(GPR + XMM + MMX), r"\1", code)
    words = set(re.findall(r"\b[A-Za-z_]\w*\b", code))
    used = [r for r in GPR + XMM + MMX if r in words]
    written = [r for r in used if r not in GPR or _written(r, code)]
    for r in used:
        if r not in written:
            code = re.sub(r"(?<![\w.])%s\b" % r, "RECOMP_RO(%s)" % r, code)

    decl = ["    %s %s = g_%s;" % (CTYPE[r], r, r) for r in used]
    out = {r: "g_%s = %s" % (r, r) for r in written}
    back = ["%s = g_%s" % (r, r) for r in used]

    if not FP_WHOLE.search(code):
        fp = []
        if "g_fp_top" in words:
            fp.append(("int", "_ftop", "g_fp_top"))
        if "g_fp_cmp" in words:
            fp.append(("int", "_fcmp", "g_fp_cmp"))
        if "g_fp_cc" in words and not FP_CC_HELPER.search(code):
            fp.append(("uint16_t", "_fcc", "g_fp_cc"))
        for kind, name, reg in fp:
            code = re.sub(r"\b%s\b" % reg, name, code)
            decl.append("    %s %s = %s;" % (kind, name, reg))
            out[name] = "%s = %s" % (reg, name)
            back.append("%s = %s" % (name, reg))
        if "RECOMP_FP_PC" in words and not _written("g_fp_control_word", code):
            code = re.sub(r"\bRECOMP_FP_PC\(", "RECOMP_FP_PCW(_fcw, ", code)
            code = re.sub(r"\bg_fp_control_word\b", "_fcw", code)
            decl.append("    uint16_t _fcw = g_fp_control_word;")
            back.append("_fcw = g_fp_control_word")
    if words & {"MEM8", "MEM16", "MEM32", "MEM64", "MEMF", "MEMD", "SMEM8", "SMEM16", "SMEM32", "SMEM64",
                "XBOX_PTR", "PUSH32", "POP32"} or any(w.startswith(("XMM_", "MMX_")) for w in words):
        decl.append("    const uintptr_t _mem = g_xbox_mem_offset; (void)_mem;")

    made, at, calls = [], 0, 0
    for m in CALL.finditer(code):
        if m.start() < at:
            continue
        end = _close(code, m.end() - 1)
        text = code[m.start():end]
        gone = RETURN.match(code, end)
        made.append(code[at:m.start()])
        if gone and not m.group(1).startswith(("RECOMP_ABI", "RECOMP_ICALL")):
            made.append("{ REGS_OUT(); %s; \x02 }" % text)     # a tail call: nothing to read back
            at = gone.end()
        else:
            made.append("do { REGS_OUT(); %s; REGS_IN(); } while (0)" % text)
            calls += 1
            at = end
    made.append(code[at:])
    code = "".join(made)

    code = re.sub(r"\breturn\s*;", "{ REGS_OUT(); return; }", code)
    code = code.replace("\x02", "return;")
    # Falling off the end is a return too.
    tail = re.search(r"(?:\n[ \t]*#undef[^\n]*|\s)*$", code).start()
    if not re.search(r"return; \}(?:\s*\x01\d+\x01)*\s*$", code[:tail]):
        code = code[:tail] + "\n    REGS_OUT();" + code[tail:]

    if "_ftop" in code and not FP_WHOLE.search(code):
        code, slots = _name_stack(code)
        if slots:
            decl.append("    double %s;" % ", ".join("_s%d = 0" % n for n in sorted(slots)))

    code = _write_back(code, out)
    head = ["    #define REGS_IN() ((void)0%s)" % "".join(", " + b for b in back)] if calls else []
    foot = "\n    #undef REGS_IN" if calls else ""
    code = "\n".join(head + decl) + "\n" + code.rstrip("\n") + foot
    return re.sub("\x01(\\d+)\x01", lambda m: comments[int(m.group(1))], code)


def localize_file(text):
    """Every function in a generated file; the count that were changed."""
    made, at, n, skipped = [], 0, 0, []
    plain = [(m.start(), text.find("#pragma optimize(\"\", on)", m.start()))
             for m in re.finditer(r'#pragma optimize\("", off\)', text)]
    for m in FUNC.finditer(text):
        end = text.index("\n}\n", m.end())
        if any(a < m.start() < b for a, b in plain):
            skipped.append(m.group(1))
            continue
        body = localize(text[m.end():end])
        if body is None:
            skipped.append(m.group(1))
            continue
        made += [text[at:m.end()], body]
        at = end
        n += 1
    made.append(text[at:])
    # Functions left alone use the register file by its own names.
    done = "".join(made)
    for name in skipped:
        i = done.index("void %s(void)\n{\n" % name)
        j = done.index("\n}\n", i)
        done = done[:i] + re.sub(r"(?<![\w.])(%s)\b" % "|".join(GPR + XMM + MMX), r"g_\1",
                                 done[i:j].replace("\n{\n", "\n{\n    const uintptr_t _mem = g_xbox_mem_offset; (void)_mem;\n", 1)) + done[j:]
    return done.replace("#define RECOMP_GENERATED_CODE\n", "#define RECOMP_GENERATED_CODE\n#define RECOMP_LOCAL_REGS\n", 1), n, skipped


# The sound chip's registers at addresses known here. Through MEM32 each access
# faults, and the fault handler decodes the host instruction: thousands of
# times the cost of the call these macros make.
#
# The lifter writes an address in hex or as the negative number it is in 32
# bits, 0xFE820010 or -25034736.
MMIO_FIRST, MMIO_LAST = 0xFE800000, 0xFE87FFFF
MMIO_CONST = re.compile(r"\bMEM32\((0x[0-9A-Fa-f]{8}|-\d{8})u?\)")
MMIO_VALUE = re.compile(r"(?<![\w.])(?:0x[Ff][Ee]8[0-7][0-9A-Fa-f]{4}u?\b|-2[45]\d{6}\b)")
WRITE = re.compile(r"\s*=(?!=)\s*([^;\n]+);")
THROUGH = re.compile(r"^(\s*)MEM32\((e[a-ds][xi])\) = (\w+);", re.M)


def _sound_chip(number):
    value = int(number, 0) & 0xFFFFFFFF
    return value if MMIO_FIRST <= value <= MMIO_LAST else None


def direct_mmio(text):
    made, at = [], 0
    for m in MMIO_CONST.finditer(text):
        va = _sound_chip(m.group(1))
        if va is None or m.start() < at:
            continue
        made.append(text[at:m.start()])
        at = m.end()
        write = WRITE.match(text, at)
        if write:
            # Its right-hand side may read another of them.
            made.append("RECOMP_MMIO_WRITE32(0x%08Xu, %s);" % (va, direct_mmio(write.group(1))))
            at = write.end()
        elif re.match(r"\s*(?:[-+*/%&|^]|<<|>>)=", text[at:at + 8]):
            made.append(m.group(0))                 # both at once: still trapped
        else:
            made.append("RECOMP_MMIO_READ32(0x%08Xu)" % va)
    made.append(text[at:])
    text = "".join(made)

    # Loops over a list of its registers: in a function that names one of
    # them, a plain store through a register asks where it goes.
    made, at = [], 0
    for m in FUNC.finditer(text):
        end = text.index("\n}\n", m.end())
        body = text[m.end():end]
        if any(_sound_chip(v.rstrip("u")) for v in MMIO_VALUE.findall(COMMENT.sub("", body))):
            made += [text[at:m.end()], THROUGH.sub(r"\1RECOMP_MMIO_WRITE32(\2, \3);", body)]
            at = end
    made.append(text[at:])
    return "".join(made)


def transform(text):
    """A generated file's text with both passes; count, functions left alone."""
    return localize_file(direct_mmio(text))


def _forked_map(fn, items, jobs):
    """map() on forked children, for a Python without multiprocessing's
    semaphores (Android's): each child takes every jobs-th item and leaves its
    results in a temporary file. A child that fails has its share done here."""
    import pickle
    import tempfile

    done = [None] * len(items)
    children = []
    sys.stdout.flush()
    sys.stderr.flush()
    for k in range(1, jobs):
        fd, path = tempfile.mkstemp(prefix="local_regs")
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                with os.fdopen(fd, "wb") as f:
                    pickle.dump([fn(x) for x in items[k::jobs]], f)
                code = 0
            finally:
                os._exit(code)
        os.close(fd)
        children.append((k, pid, path))
    done[0::jobs] = [fn(x) for x in items[0::jobs]]
    for k, pid, path in children:
        _, status = os.waitpid(pid, 0)
        if status == 0:
            with open(path, "rb") as f:
                done[k::jobs] = pickle.load(f)
        else:
            done[k::jobs] = [fn(x) for x in items[k::jobs]]
        os.unlink(path)
    return done


def _map(fn, items, jobs=None):
    """map() over many files at once, on several processes."""
    jobs = min(jobs or os.cpu_count() or 1, len(items), 8)
    if jobs <= 1:
        return [fn(x) for x in items]
    if sys.platform == "android":
        return _forked_map(fn, items, jobs)
    with concurrent.futures.ProcessPoolExecutor(jobs) as pool:
        return list(pool.map(fn, items))


def transform_all(texts, jobs=None):
    """transform() over many files at once, on several processes."""
    return _map(transform, texts, jobs)


def _one(job):
    path, out = job
    with open(path, encoding="utf-8", newline="") as f:
        text = f.read()
    if "RECOMP_LOCAL_REGS" in text:
        return 0, []
    new, n, skipped = transform(text.replace("\r\n", "\n"))
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write(new)
    return n, skipped


def localize_dir(gen_dir, out_dir=None, jobs=None):
    """Every recomp_NNNN.c in a directory. Returns the number of functions."""
    out_dir = out_dir or gen_dir
    names = [n for n in sorted(os.listdir(gen_dir)) if re.fullmatch(r"recomp_\d+\.c", n)]
    work = [(os.path.join(gen_dir, n), os.path.join(out_dir, n)) for n in names]
    done = _map(_one, work, jobs)
    for name, (_, skipped) in zip(names, done):
        for s in skipped:
            print("  registers left in memory: %s (%s)" % (s, name))
    return sum(n for n, _ in done)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("gen_dir")
    ap.add_argument("-o", "--output-dir")
    a = ap.parse_args(argv)
    n = localize_dir(a.gen_dir, a.output_dir)
    print("%d functions with their registers in locals" % n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
