"""Run every function of two generated trees against each other.

For a change to how the code is written, not to what it does: the registers in
locals (tools/recomp/local_regs.py), say. Each function of the old tree and its
namesake in the new one start from the same made-up registers, x87 stack and
memory, and must end with the same ones, having made the same calls with the
same state on the way:

    py -m tools.recomp.local_regs gen -o gen2
    python3 -m tools.conformance.gen_diff gen gen2 [--jobs 6] [--runs 12]

Nothing here is the title running. Guest memory is a small arena that every
address wraps into, so no address faults. A call goes to a stand-in that notes
the state it was given and hands back a new one made from it. A function that
reads and writes more than a budget is stopped, at the same access in both.

On a POSIX host it uses CC (default cc) without optimisation, so what differs
is the code. On Windows it uses the cl on PATH (a vcvars64 prompt), the old tree
without optimisation and the new one as a title is built, /O2 (CFLAGS), so what
differs may be the compiler; NaN signs and payloads do.
"""

import argparse
import concurrent.futures
import os
import re
import subprocess
import sys
import tempfile

FUNC = re.compile(r"^void (\w+)\(void\)\n\{\n", re.M)

COMMON = r"""
#include "recomp_types.h"
void t_call(uint32_t va);
void t_memcpy(void *d, const void *s, size_t n);
void t_memset(void *d, int v, size_t n);
#undef RECOMP_ABI_CALL
#define RECOMP_ABI_CALL(va, fn) t_call(va)
#undef RECOMP_ICALL
#define RECOMP_ICALL(va) t_call(va)
#undef RECOMP_ICALL_SAFE
#define RECOMP_ICALL_SAFE(va, sp) do { (void)(sp); t_call(va); } while (0)
#undef RECOMP_ICALL_SAFE_AT
#define RECOMP_ICALL_SAFE_AT(va, sp, at) do { (void)(sp); t_call(va); } while (0)
#undef RECOMP_ICALL_SAFE_CC
#define RECOMP_ICALL_SAFE_CC(va, sp) do { (void)(sp); t_call(va); } while (0)
#undef RECOMP_ICALL_SAFE_AT_CC
#define RECOMP_ICALL_SAFE_AT_CC(va, sp, at) do { (void)(sp); t_call(va); } while (0)
#undef RECOMP_ITAIL
#define RECOMP_ITAIL(va) t_call(va)
#undef RECOMP_ITAIL_CC
#define RECOMP_ITAIL_CC(va) t_call(va)
#undef RECOMP_BACK_EDGE
#define RECOMP_BACK_EDGE(va) ((void)0)
#undef RECOMP_UNIMPL
#define RECOMP_UNIMPL(...) ((void)0)
#undef RECOMP_REACHED
#define RECOMP_REACHED(a, b) ((void)0)
#undef RECOMP_MMIO_READ32
#define RECOMP_MMIO_READ32(va) MEM32(va)
#undef RECOMP_MMIO_WRITE32
#define RECOMP_MMIO_WRITE32(va, v) (MEM32(va) = (v))
#undef RECOMP_ATOMIC_ADD32
#define RECOMP_ATOMIC_ADD32(p, v) t_add((volatile uint32_t *)(p), (v))
#undef RECOMP_ATOMIC_CAS32
#define RECOMP_ATOMIC_CAS32(p, c, v) t_cas((volatile uint32_t *)(p), (c), (v))
static inline uint32_t t_add(volatile uint32_t *p, uint32_t v) { uint32_t o = *p; *p = o + v; return o; }
static inline uint32_t t_cas(volatile uint32_t *p, uint32_t c, uint32_t v) { uint32_t o = *p; if (o == c) *p = v; return o; }
#undef memcpy
#undef memset
#define memcpy(d, s, n) t_memcpy((void *)(d), (const void *)(s), (size_t)(n))
#define memset(d, v, n) t_memset((void *)(d), (v), (size_t)(n))
"""

MAIN = r"""
#define RECOMP_GENERATED_CODE
#define RECOMP_LOCAL_REGS
#include "recomp_types.h"
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#include <windows.h>
#define ALIGNED __declspec(align(64))
#define CUT_INEXACT 1
#else
#include <signal.h>
#include <unistd.h>
#define ALIGNED __attribute__((aligned(64)))
#define CUT_INEXACT 0
#endif
#define ARENA 0x40000u
RECOMP_TLS uint32_t g_eax, g_ecx, g_edx, g_esp, g_ebx, g_esi, g_edi, g_seh_ebp, g_ebp, g_eflags, g_mxcsr, g_fs_base;
RECOMP_TLS int g_df, g_fp_top, g_fp_cmp; RECOMP_TLS double g_fp_stack[8];
RECOMP_TLS uint16_t g_fp_control_word, g_fp_cc;
RECOMP_TLS RecompXmm g_xmm0,g_xmm1,g_xmm2,g_xmm3,g_xmm4,g_xmm5,g_xmm6,g_xmm7;
RECOMP_TLS RecompMmx g_mm0,g_mm1,g_mm2,g_mm3,g_mm4,g_mm5,g_mm6,g_mm7;
volatile uint32_t g_icall_trace[16]; volatile uint32_t g_icall_trace_idx; volatile uint64_t g_icall_count;
ptrdiff_t g_xbox_mem_offset; int g_force_return;
ALIGNED unsigned char t_mem[ARENA + 256];
static unsigned char t_start[ARENA + 256], t_first[ARENA + 256];
jmp_buf t_out; long t_left;
void t_memcpy(void *d, const void *s, size_t n) {
    uintptr_t b = (uintptr_t)t_mem, x = (uintptr_t)d - b, y = (uintptr_t)s - b;
    if (x < ARENA && n > ARENA - x) n = ARENA - x;
    if (y < ARENA && n > ARENA - y) n = ARENA - y;
    memmove(d, s, n); }
void t_memset(void *d, int v, size_t n) {
    uintptr_t x = (uintptr_t)d - (uintptr_t)t_mem;
    if (x < ARENA && n > ARENA - x) n = ARENA - x;
    memset(d, v, n); }
uint64_t xbox_ReadTimeStampCounter(void) { return 0x123456789ull; }
void xbox_Cpuid(uint32_t l, uint32_t s, uint32_t o[4]) { (void)s; o[0] = l; o[1] = 1; o[2] = 2; o[3] = 3; }
uint32_t xbox_PortIn(uint16_t p, int n) { return p * 7u + (uint32_t)n; }
void xbox_PortOut(uint16_t p, uint32_t v, int n) { (void)p; (void)v; (void)n; }
void recomp_icall_fail_log(uint32_t va) { (void)va; }

/* What a call or a return can see. A slot below the x87 top was popped, and
 * reads as an empty register: only what is still on the stack counts. */
#define LIVE 4
struct state { uint32_t r[10]; int df, top, cmp, cc, cw; double st[8]; RecompXmm x[8]; RecompMmx m[8]; };
static int t_base, t_exact;
static void take(struct state *s) {
    int i, n;
    memset(s, 0, sizeof *s);
    s->r[0] = g_eax; s->r[1] = g_ecx; s->r[2] = g_edx; s->r[3] = g_ebx; s->r[4] = g_esi; s->r[5] = g_edi; s->r[6] = g_esp;
    s->r[7] = g_ebp; s->r[8] = g_seh_ebp; s->r[9] = g_eflags;
    s->df = g_df; s->top = g_fp_top; s->cmp = g_fp_cmp; s->cc = g_fp_cc; s->cw = g_fp_control_word;
    n = t_exact ? 8 : ((t_base + LIVE - g_fp_top) & 7);
    for (i = 0; i < n; i++) s->st[i] = g_fp_stack[(g_fp_top + i) & 7];
    s->x[0] = g_xmm0; s->x[1] = g_xmm1; s->x[2] = g_xmm2; s->x[3] = g_xmm3; s->x[4] = g_xmm4; s->x[5] = g_xmm5; s->x[6] = g_xmm6; s->x[7] = g_xmm7;
    s->m[0] = g_mm0; s->m[1] = g_mm1; s->m[2] = g_mm2; s->m[3] = g_mm3; s->m[4] = g_mm4; s->m[5] = g_mm5; s->m[6] = g_mm6; s->m[7] = g_mm7;
}
static uint32_t rnd(uint64_t *s) { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; return (uint32_t)(*s >> 16); }
static const float plain[] = { 0.0f, 1.0f, -1.0f, 0.5f, 2.0f, -0.0f, 100.0f, 3.14159f, 1e-3f, -7.25f, 1e6f, 0.70710678f };
static float rndf(uint64_t *s) { uint32_t k = rnd(s); return k & 1 ? plain[(k >> 1) % 12] : (float)((int)(k >> 8) - 8388608) / 65536.0f; }
static uint32_t rndw(uint64_t *s) {
    uint32_t k = rnd(s), v = rnd(s); float f;
    switch (k % 5) { case 0: return v & 7; case 1: return v & 0x3FFFC; case 2: return v; case 3: return 0;
    default: f = rndf(s); memcpy(&v, &f, 4); return v; } }
static void fill(uint64_t seed) {
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1; int i;
    RecompXmm *x[] = { &g_xmm0,&g_xmm1,&g_xmm2,&g_xmm3,&g_xmm4,&g_xmm5,&g_xmm6,&g_xmm7 };
    RecompMmx *m[] = { &g_mm0,&g_mm1,&g_mm2,&g_mm3,&g_mm4,&g_mm5,&g_mm6,&g_mm7 };
    g_eax = rndw(&s); g_ecx = rnd(&s) & 0x3FFFC; g_edx = rndw(&s); g_ebx = rndw(&s); g_esi = rnd(&s) & 0x3FFFC; g_edi = rndw(&s);
    g_esp = 0x20000 + (rnd(&s) & 0xFFF0); g_ebp = g_seh_ebp = g_esp + 0x40; g_eflags = 0x202; g_df = 0; g_mxcsr = 0x1F80; g_fs_base = 0x1000;
    g_fp_control_word = seed & 1 ? 0x027F : 0x007F; g_fp_cc = 0; g_fp_cmp = 0; g_fp_top = (int)(rnd(&s) & 7); t_base = g_fp_top;
    for (i = 0; i < 8; i++) { int k; g_fp_stack[i] = rndf(&s); for (k = 0; k < 4; k++) x[i]->f[k] = rndf(&s); m[i]->q = ((uint64_t)rnd(&s) << 32) | rnd(&s); }
}

#define CALLS 4000
struct note { uint32_t va; struct state s; };
static struct note t_notes[CALLS]; static int t_n, t_bad, t_checking, t_first_n, t_cut; static struct state t_diff[2];
static int same(const struct state *a, const struct state *b) {
    int i, k;
    if (memcmp(a->r, b->r, sizeof a->r) || a->df != b->df || a->top != b->top || a->cmp != b->cmp || a->cc != b->cc || a->cw != b->cw) return 0;
    for (i = 0; i < 8; i++) if (memcmp(&a->st[i], &b->st[i], 8) && !(a->st[i] != a->st[i] && b->st[i] != b->st[i])) return 0;
    for (i = 0; i < 8; i++) for (k = 0; k < 4; k++) if (memcmp(&a->x[i].f[k], &b->x[i].f[k], 4) && !(a->x[i].f[k] != a->x[i].f[k] && b->x[i].f[k] != b->x[i].f[k])) return 0;
    return !memcmp(a->m, b->m, sizeof a->m);
}
/* A call: note the state, then change it as a callee might. */
void t_call(uint32_t va) {
    struct state s; uint64_t r = va * 0x9E3779B97F4A7C15ull + (uint64_t)t_n * 977 + 5;
    if (t_n >= CALLS) longjmp(t_out, 1);
    take(&s);
    if (!t_checking) { t_notes[t_n].va = va; t_notes[t_n].s = s; }
    else if (CUT_INEXACT && t_cut && t_n >= t_first_n) longjmp(t_out, 1);   /* the old one was cut off before this call */
    else if (t_n >= t_first_n || t_notes[t_n].va != va || !same(&t_notes[t_n].s, &s)) {
        if (!t_bad) { t_bad = 1 + t_n; t_diff[0] = t_notes[t_n].s; t_diff[1] = s; }
        longjmp(t_out, 1); }
    t_n++;
    g_eax = rndw(&r); g_ecx = rndw(&r); g_edx = rndw(&r); g_esp += 4 + 4 * (rnd(&r) & 3);
    if ((rnd(&r) & 7) == 0) { g_ebx = rndw(&r); g_esi = rnd(&r) & 0x3FFFC; g_ebp = g_seh_ebp = rnd(&r) & 0x3FFFC; }
    if ((rnd(&r) & 1) && ((t_base + LIVE - g_fp_top) & 7) < 7) { g_fp_top = (g_fp_top + 7) & 7; g_fp_stack[g_fp_top] = rndf(&r); }
    g_fp_cmp = 1; g_fp_cc = 0; g_xmm0.f[0] = rndf(&r); *(uint32_t *)(t_mem + (rnd(&r) & 0x3FFFC)) = rndw(&r);
}
struct pair { const char *name; void (*a)(void); void (*b)(void); };
extern const struct pair t_pairs[]; extern const int t_count;
#ifdef _WIN32
/* No alarm here. A second thread watches, names the function that takes too
 * long and ends the program; the caller starts it again after that one. */
#include <windows.h>
static volatile LONG t_run;
static volatile int t_index;
static DWORD WINAPI watch(LPVOID unused) {
    (void)unused;
    for (;;) {
        LONG was = t_run; int n;
        for (n = 0; n < 50 && t_run == was; n++) Sleep(100);
        if (t_run == was) { printf("too slow, left out: %d %s\n", t_index, t_pairs[t_index].name); fflush(stdout); TerminateProcess(GetCurrentProcess(), 99); }
    }
}
static void run(void (*f)(void), int *e) {
    *e = setjmp(t_out);
    if (*e) return;
    __try { f(); } __except (EXCEPTION_EXECUTE_HANDLER) { *e = 2; } }
#else
static sigjmp_buf t_alarm;
static void run(void (*f)(void), int *e) { *e = setjmp(t_out); if (!*e) f(); }
static void on_alarm(int s) { (void)s; siglongjmp(t_alarm, 1); }
static void on_fault(int s) { (void)s; longjmp(t_out, 2); }          /* a division by zero, the same in both */
#endif
static void show(const char *w, const struct state *s) {
    printf("    %s eax %08X ecx %08X edx %08X ebx %08X esi %08X edi %08X esp %08X ebp %08X /%08X top %d cmp %d cc %X st %g %g %g %g xmm0 %g %g %g %g\n", w,
        s->r[0], s->r[1], s->r[2], s->r[3], s->r[4], s->r[5], s->r[6], s->r[7], s->r[8], s->top, s->cmp, s->cc, s->st[0], s->st[1], s->st[2], s->st[3], s->x[0].f[0], s->x[0].f[1], s->x[0].f[2], s->x[0].f[3]); }
int main(int argc, char **argv) {
    int runs = argc > 1 ? atoi(argv[1]) : 12, i, v, bad = 0, slow = 0; long done = 0, whole = 0;
#ifndef _WIN32
    struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_flags = SA_NODEFER; sa.sa_handler = on_fault;
    sigaction(SIGFPE, &sa, 0); sigaction(SIGSEGV, &sa, 0); sa.sa_handler = on_alarm; sigaction(SIGALRM, &sa, 0);
#endif
#ifdef _WIN32
    CreateThread(0, 0, watch, 0, 0, 0);
#endif
    t_exact = argc > 3;
    for (i = argc > 2 ? atoi(argv[2]) : 0; i < t_count; i++) for (v = 0; v < runs; v++) {
        struct state a, b; int ea, eb; uint32_t k; uint64_t s = (uint64_t)(i * 131 + v) + 7;
#ifdef _WIN32
        t_index = i; t_run++;
#endif
        for (k = 0; k < ARENA + 256; k += 4) *(uint32_t *)(t_start + k) = rndw(&s);
#ifndef _WIN32
        if (sigsetjmp(t_alarm, 1)) { slow++; printf("too slow, left out: %s\n", t_pairs[i].name); break; }
        alarm(5);
#endif
        memcpy(t_mem, t_start, sizeof t_mem); fill((uint64_t)(i * 31 + v)); t_n = 0; t_checking = 0; t_left = 20000; t_bad = 0;
        run(t_pairs[i].a, &ea);
        take(&a); t_first_n = t_n; t_cut = ea; memcpy(t_first, t_mem, sizeof t_mem);
        memcpy(t_mem, t_start, sizeof t_mem); fill((uint64_t)(i * 31 + v)); t_n = 0; t_checking = 1; t_left = 20000;
        run(t_pairs[i].b, &eb);
        take(&b);
#ifndef _WIN32
        alarm(0);
#endif
        done++; whole += !ea;
        if (!t_bad && ((ea != eb && !CUT_INEXACT) || !ea != !eb || (t_n != t_first_n && !(CUT_INEXACT && ea)) || (!ea && !same(&a, &b)))) { t_bad = -1; t_diff[0] = a; t_diff[1] = b; }
        /* An optimiser may stop a cut-off loop one store sooner or later. */
        if (!t_bad && (!ea || !CUT_INEXACT)) for (k = 0; k < ARENA + 256; k += 4) if (*(uint32_t *)(t_mem + k) != *(uint32_t *)(t_first + k)) {
            float x, y; memcpy(&x, t_mem + k, 4); memcpy(&y, t_first + k, 4);
            if (x != x && y != y) continue;
            printf("    at %X: old %08X %08X %08X, new %08X %08X %08X\n", k, ((uint32_t *)(t_first + k))[-1], ((uint32_t *)(t_first + k))[0], ((uint32_t *)(t_first + k))[1],
                ((uint32_t *)(t_mem + k))[-1], ((uint32_t *)(t_mem + k))[0], ((uint32_t *)(t_mem + k))[1]);
            t_bad = -2 - (int)k; break; }
        if (t_bad) { bad++; printf("DIFFERS %s run %d: %s %d\n", t_pairs[i].name, v, t_bad > 0 ? "at call" : t_bad == -1 ? "at the end" : "memory", t_bad);
            if (t_bad >= -1) { show("old", &t_diff[0]); show("new", &t_diff[1]); } break; }
    }
    printf("%d functions, %ld runs (%ld to the end), %d differ, %d too slow\n", t_count, done, whole, bad, slow);
    return bad != 0;
}
"""


def bodies(path, skip=()):
    with open(path, encoding="utf-8-sig") as f:
        text = f.read()
    out = {}
    for m in FUNC.finditer(text):
        if m.group(1) in skip:
            continue
        body = text[m.end():text.index("\n}\n", m.end())]
        if re.search(r"\b(setjmp|recomp_debug_service|recomp_guest_longjmp)\b", body):
            continue
        out[m.group(1)] = re.sub(r"\b(sub_([0-9A-Fa-f]{8})\w*)\s*\(\s*\)", r"t_call(0x\2u)", body)
    return out, "#define RECOMP_LOCAL_REGS" in text


# The header's own helpers go through XBOX_PTR too, so it is changed there.
POINTER = """#include <setjmp.h>
#define ARENA 0x40000u
extern unsigned char t_mem[];
extern jmp_buf t_out;
extern long t_left;
static inline uintptr_t t_ptr(uint32_t a) { if (--t_left < 0) longjmp(t_out, 1); return (uintptr_t)t_mem + (a & (ARENA - 1)); }
#define XBOX_PTR(a) t_ptr((uint32_t)(a))
"""


def write_types(new, work):
    with open(os.path.join(new, "recomp_types.h"), encoding="utf-8-sig") as f:
        text = f.read()
    text, n = re.subn(r"^#define XBOX_PTR\(addr\).*$", "", text, flags=re.M)
    text = re.sub(r"^#undef XBOX_PTR$", "", text, flags=re.M)
    at = text.index("/** Read/write N bytes at a flat Xbox memory address. */")
    if not n:
        raise SystemExit("recomp_types.h: XBOX_PTR not found")
    with open(os.path.join(work, "recomp_types.h"), "w", encoding="utf-8") as f:
        f.write(text[:at] + POINTER + text[at:])


def one(job):
    old, new, work, runs, name, exact, skip = job
    base = os.path.join(work, name[:-2])
    sides = []
    for tag, path in (("a", os.path.join(old, name)), ("b", os.path.join(new, name))):
        got, local = bodies(path, skip)
        with open(f"{base}_{tag}.c", "w", encoding="utf-8") as f:
            f.write("#define RECOMP_GENERATED_CODE\n" + ("#define RECOMP_LOCAL_REGS\n" if local else "") + COMMON)
            for fn, body in got.items():
                f.write("void %s_%s(void)\n{\n%s\n}\n" % (tag, fn, body))
        sides.append(got)
    both = [fn for fn in sides[0] if fn in sides[1]]
    with open(base + "_main.c", "w", encoding="utf-8") as f:
        f.write(MAIN)
        for fn in both:
            f.write(f"void a_{fn}(void); void b_{fn}(void);\n")
        f.write("const struct pair t_pairs[] = {\n" + "".join(f'  {{ "{fn}", a_{fn}, b_{fn} }},\n' for fn in both) + "};\n")
        f.write(f"const int t_count = {len(both)};\n")
    cc = os.environ.get("CC", "cc")
    if os.name == "nt":
        flags = os.environ.get("CFLAGS", "/O2 /Ob2").split()
        cl = ["cl", "/nologo", "/W0", "/MD", "/bigobj", "/utf-8", "/I", work, "/Fo" + work + os.sep]
        r = subprocess.run([*cl, "/c", "/Od", base + "_a.c", base + "_main.c"], capture_output=True, text=True, errors="replace")
        if not r.returncode:
            r = subprocess.run([*cl, *flags, "/Fe" + base + ".exe", base + "_b.c", base + "_a.obj", base + "_main.obj"],
                               capture_output=True, text=True, errors="replace")
    else:
        r = subprocess.run([cc, "-O0", "-fsignaling-nans", "-w", "-ffp-contract=off", "-fno-strict-aliasing", "-I", work, "-o", base,
                            base + "_a.c", base + "_b.c", base + "_main.c", "-lm"], capture_output=True, text=True)
    if r.returncode:
        return name, 1, (r.stdout + r.stderr)[:3000]
    start, text = 0, ""
    while True:
        r = subprocess.run([base, str(runs), str(start)] + ["exact"] * exact, capture_output=True, text=True, errors="replace")
        text += r.stdout + r.stderr
        slow = re.search(r"too slow, left out: (\d+) .*\n\Z", r.stdout) if r.returncode == 99 else None
        if not slow:
            return name, max(r.returncode, int("DIFFERS" in text)), text
        start = int(slow[1]) + 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--work", default=os.path.join(tempfile.gettempdir(), "gen_diff"))
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--runs", type=int, default=12)
    ap.add_argument("--only", help="files, such as recomp_0020.c,recomp_0021.c")
    ap.add_argument("--skip", default="", help="functions to leave out, with commas")
    ap.add_argument("--exact", action="store_true",
                    help="compare popped x87 slots too (new tree written with RECOMP_KEEP_POPPED=1)")
    a = ap.parse_args(argv)
    os.makedirs(a.work, exist_ok=True)
    write_types(a.new, a.work)
    skip = set(re.split(r"[,\s]+", a.skip))
    names = [n for n in sorted(os.listdir(a.old)) if re.fullmatch(r"recomp_\d+\.c", n) and (not a.only or n in a.only.split(","))]
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
        jobs = [pool.submit(one, (a.old, a.new, a.work, a.runs, n, a.exact, skip)) for n in names]
        for job in concurrent.futures.as_completed(jobs):
            name, rc, text = job.result()
            failed += rc != 0
            print(f"{name}: rc {rc}  {text.strip()}", flush=True)
    print(f"{len(names)} files, {failed} with differences")
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
