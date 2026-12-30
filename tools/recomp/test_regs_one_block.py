"""The guest registers as one block (Android, RECOMP_REGS_ONE_BLOCK).

Generated code reaches them through RecompRegs in recomp_types.h, the runtime
through the RecompRegs in xbox_memory_layout.c. Different layouts would give
every register someone else's place without a word from the compiler.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TYPES = (ROOT / "templates/runtime/recomp_types.h").read_text(encoding="utf-8")
LAYOUT = (ROOT / "src/kernel/xbox_memory_layout.c").read_text(encoding="utf-8")
STRUCT = re.compile(r"typedef struct RecompRegs \{.*?\} RecompRegs;", re.S)


class RegsOneBlock(unittest.TestCase):
    def test_same_layout(self):
        a, b = STRUCT.findall(TYPES), STRUCT.findall(LAYOUT)
        self.assertEqual((len(a), len(b)), (1, 1))
        self.assertEqual(a[0].split(), b[0].split())

    def test_every_register_has_both_names(self):
        fields = set(re.findall(r"\br_(\w+)", STRUCT.search(TYPES)[0]))
        macros = dict(re.findall(r"^#define g_(\w+) g_regs\.r_(\w+)$", TYPES, re.M))
        self.assertEqual(macros, {f: f for f in fields})
        self.assertEqual(set(re.findall(r"^REG_ALIAS\((\w+), \d+, \d+\)", LAYOUT, re.M)), fields)

    def test_every_register_declared_is_in_the_block(self):
        fields = set(re.findall(r"\br_(\w+)", STRUCT.search(TYPES)[0]))
        declared = set()
        for line in re.findall(r"^extern RECOMP_TLS \w+ (.*?);", TYPES, re.M):
            declared |= set(re.findall(r"\bg_(\w+)", line))
        self.assertEqual(declared - {"regs"}, fields)


if __name__ == "__main__":
    unittest.main()
