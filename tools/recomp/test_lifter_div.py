"""div and idiv: the quotient, the remainder, and an operand made of eax.

The lifted code used to read its divisor twice, the second time after eax had
the quotient in it, so `div dword ptr [eax+4]` took its remainder from another
address. And it spelled the remainder with `%` beside the `/`, which MSVC 19.52
turned into the quotient in one function of Amped 2.
"""

import subprocess
import tempfile
import unittest
from pathlib import Path

from .c_fixture import command, compiler
from .disasm import Instruction, Operand
from .lifter import Lifter


def _lift(mnemonic, src):
    insn = Instruction(0, 2, mnemonic, "", "00")
    insn.operands = [src]
    return "\n".join(Lifter().lift_instruction(insn))


ECX = Operand(type="reg", reg="ecx")
AT_EAX = Operand(type="mem", mem_base="eax", mem_disp=4, mem_size=4)

SOURCE = r"""
#define RECOMP_GENERATED_CODE
#include "recomp_types.h"
#include <stdio.h>
#undef MEM32
#define MEM32(a) (*(uint32_t *)((char *)ram + ((a) & 63u)))
#undef eax
#undef ecx
#undef edx
static uint32_t ram[17];
typedef struct { uint32_t q, r; } pair;
static pair udiv(uint32_t eax, uint32_t edx, uint32_t ecx) { @UDIV@ { pair p = { eax, edx }; return p; } }
static pair idiv(uint32_t eax, uint32_t edx, uint32_t ecx) { @IDIV@ { pair p = { eax, edx }; return p; } }
static pair at_eax(uint32_t eax, uint32_t edx) { @AT_EAX@ { pair p = { eax, edx }; return p; } }
static const uint32_t V[] = { 0, 1, 2, 3, 7, 10, 31, 32, 100, 0x7FFF, 0x10000, 0x12345678,
    0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFF9, 0xFFFFFFFE, 0xFFFFFFFF };
#define N (sizeof V / sizeof V[0])
int main(void) {
    unsigned i, j, k, seen = 0;
    for (i = 0; i < N; i++) for (j = 0; j < N; j++) for (k = 0; k < N; k++) {
        uint32_t lo = V[i], hi = V[j], d = V[k];
        volatile uint64_t un = ((uint64_t)hi << 32) | lo, ud = d;
        volatile int64_t sn = (int64_t)un, sd = (int32_t)d;
        if (!d) continue;
        if (hi < d) {   /* else the processor faults */
            uint64_t q = un / ud, r = un - q * ud; pair p = udiv(lo, hi, d);
            seen++;
            if (p.q != (uint32_t)q || p.r != (uint32_t)r) {
                printf("div %08X:%08X / %08X = %08X r %08X\n", hi, lo, d, p.q, p.r); return 1; }
        }
        if (!(hi == 0x80000000u && !lo && d == 0xFFFFFFFFu)) {
            int64_t q = sn / sd, r = sn - q * sd; pair p;
            if (q != (int32_t)q) continue;
            p = idiv(lo, hi, d); seen++;
            if (p.q != (uint32_t)q || p.r != (uint32_t)r) {
                printf("idiv %08X:%08X / %08X = %08X r %08X\n", hi, lo, d, p.q, p.r); return 1; }
        }
    }
    for (i = 0; i < 16; i++) ram[i] = i + 3;
    { pair p = at_eax(40, 0);      /* [44] = 14 */
      if (p.q != 2 || p.r != 12) { printf("[eax+4]: %u r %u\n", p.q, p.r); return 1; } }
    printf("OK %u\n", seen); return seen < 1000;
}
"""


@unittest.skipUnless(compiler(), "no C compiler")
class DivTest(unittest.TestCase):
    def test_quotient_and_remainder(self):
        source = SOURCE
        for tag, code in (("@UDIV@", _lift("div", ECX)),
                          ("@IDIV@", _lift("idiv", ECX)),
                          ("@AT_EAX@", _lift("div", AT_EAX))):
            source = source.replace(tag, code)
        runtime = Path(__file__).parents[2] / "templates" / "runtime"
        with tempfile.TemporaryDirectory() as d:
            c, exe = Path(d) / "div.c", Path(d) / "div.exe"
            c.write_text(source, encoding="utf-8")
            built = subprocess.run(
                command(compiler(), [c], exe, include_dirs=[runtime]),
                capture_output=True, text=True, cwd=d)
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            ran = subprocess.run([str(exe)], capture_output=True, text=True)
        self.assertEqual(ran.returncode, 0, ran.stdout)
        self.assertIn("OK", ran.stdout)


if __name__ == "__main__":
    unittest.main()
