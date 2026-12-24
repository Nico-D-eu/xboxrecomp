"""--local-registers: the guest's registers and x87 stack in C locals inside each
function, right in the register file wherever control leaves it.

tools/conformance/gen_diff.py runs whole generated trees against each other;
these are the rules, one by one."""

import inspect
import re

import pytest

from tools.recomp import local_regs
from tools.recomp.translator import FP_STACK_MACROS, FP_STACK_UNDEFS, BatchTranslator


def _function(*lines, name="sub_00010000"):
    text = "void %s(void)\n{\n%s\n}\n" % (name, "\n".join("    " + l for l in lines))
    out, n, skipped = local_regs.localize_file("#define RECOMP_GENERATED_CODE\n" + text)
    return out, n, skipped


def _fp(*lines):
    return _function(*(l.strip() for l in FP_STACK_MACROS), *lines,
                     *(l.strip() for l in FP_STACK_UNDEFS))[0]


def test_a_register_is_read_once_and_written_back_before_the_return():
    out, n, _ = _function("eax = MEM32(ecx);", "esp += 4; return;")
    assert n == 1
    assert "uint32_t eax = g_eax;" in out
    assert "{ g_eax = eax, g_esp = esp; return; }" in out
    assert "#define RECOMP_LOCAL_REGS" in out


def test_a_register_that_is_only_read_cannot_be_written():
    out, _, _ = _function("eax = MEM32(ecx);", "return;")
    assert "MEM32(RECOMP_RO(ecx))" in out
    assert "g_ecx = ecx" not in out


@pytest.mark.parametrize("line", [
    "eax = 1;", "eax++;", "--eax;", "eax += 2;", "eax <<= 1;", "SET_LO8(eax, 1);",
    "PUSH32(eax, 1);", "POP32(esp, eax);", "POP32(esp,eax);", "f(&eax);",
])
def test_every_way_to_write_a_register_counts(line):
    out, _, _ = _function(line, "return;")
    assert "g_eax = eax" in out, out


def test_a_call_gets_the_registers_and_they_are_read_again_after_it():
    out, _, _ = _function("eax = 1;", "PUSH32(esp, 0x5u); RECOMP_ABI_CALL(0x00020000u, sub_00020000);",
                          "edx = eax;", "return;")
    assert ("do { g_eax = eax, g_esp = esp; RECOMP_ABI_CALL(0x00020000u, sub_00020000); REGS_IN(); } while (0);") in out
    assert "eax = g_eax, edx = g_edx, esp = g_esp" in out


CALL = "RECOMP_ABI_CALL(0x00020000u, sub_00020000);"


def _writes(out):
    """What is written back at each call and return, in order."""
    return [set(re.findall(r"g_(\w+) = \1", m)) for m in
            re.findall(r"\{ ([^{};]*); (?:RECOMP_ABI_CALL|return)", out)]


def test_a_call_writes_only_what_changed_since_the_last_one():
    out, _, _ = _function("eax = 1;", CALL, "ecx = 2;", CALL, "return;")
    assert _writes(out) == [{"eax"}, {"ecx"}, set()]


def test_changes_from_both_ways_to_a_label_are_written():
    out, _, _ = _function("eax = 1;", "if (_fa) goto loc_00010010;", CALL, "ecx = 2;", "loc_00010010: ;", "return;")
    assert _writes(out) == [{"eax"}, {"eax", "ecx"}]


def test_a_change_comes_round_a_loop():
    out, _, _ = _function("loc_00010000: ;", CALL, "ecx = 2;", "if (_fa) goto loc_00010000;", "return;")
    assert _writes(out) == [{"ecx"}, {"ecx"}]


def test_a_jump_does_not_reach_the_code_after_it():
    out, _, _ = _function("if (_fa) goto loc_00010010;", "eax = 1;", "goto loc_00010020;", "loc_00010010: ;", CALL,
                          "loc_00010020: ;", "return;")
    assert _writes(out) == [set(), {"eax"}]


@pytest.mark.parametrize("call", ["if (_fa) { %s }" % CALL, "if (_fa) %s" % CALL,
                                  "if (_fa)\n    {\n        %s\n    }" % CALL])
def test_a_call_that_may_not_happen_clears_nothing(call):
    out, _, _ = _function("eax = 1;", call, "return;")
    assert _writes(out) == [{"eax"}, {"eax"}]


def test_a_call_in_a_written_out_loop_writes_everything():
    out, _, _ = _function("for (i = 0; i < 4; i++) { %s ecx++; }" % CALL, "return;")
    assert _writes(out)[0] == {"ecx"}


def test_a_vector_register_counts_as_changed_where_it_is_named():
    out, _, _ = _function("eax = 1;", CALL, "XMM_STORE_F32(MEM32(edx), xmm3);", CALL, "return;")
    assert _writes(out) == [{"eax"}, {"xmm3"}, set()]


def test_a_call_under_an_if_stays_one_statement():
    out, _, _ = _function("if (CMP_EQ(_fa, _fb)) { sub_00020000(); return; }", "eax = 0;", "return;")
    assert "if (CMP_EQ(_fa, _fb)) { { (void)0; sub_00020000(); return; } }" in out


def test_falling_off_the_end_is_a_return():
    out, _, _ = _function("eax = 0;")
    assert out.index("eax = 0;") < out.index("    g_eax = eax;")


def test_the_quantum_check_is_a_call():
    """It may run an interrupt on the guest's stack, so esp has to be right."""
    out, _, _ = _function("esp = esp - 4;", "RECOMP_BACK_EDGE(0x00010000u); goto loc_00010000;")
    assert "g_esp = esp; RECOMP_BACK_EDGE(0x00010000u); REGS_IN();" in out


def test_setjmp_keeps_the_register_file():
    out, n, skipped = _function("eax = setjmp(*recomp_setjmp_slot(MEM32(esp)));", "return;")
    assert n == 0 and skipped == ["sub_00010000"]
    assert "g_eax = setjmp(*recomp_setjmp_slot(MEM32(g_esp)));" in out
    assert "_mem = g_xbox_mem_offset" in out


def test_comments_are_left_alone():
    out, _, _ = _function("eax = 1; /* return; eax */", "return; /* sub_00020000() */")
    assert "/* return; eax */" in out and "/* sub_00020000() */" in out


def test_a_push_and_its_pop_never_reach_the_stack_array():
    out = _fp("fp_push(MEMF(eax));", "fp_top() = RECOMP_FP_PC(fp_top() * MEMF(ecx));",
              "MEMF(edx) = (float)fp_top(); fp_pop();", "return;")
    assert "_s7 = (MEMF(RECOMP_RO(eax)));" in out
    assert "_s7 = RECOMP_FP_PCW(_fcw, _s7 * MEMF(RECOMP_RO(ecx)));" in out
    assert "g_fp_stack[(_ftop + " not in out.split("loc_")[-1].split("#undef")[0].split("_s7 =", 2)[-1]


def test_a_value_left_on_the_stack_is_stored_before_a_return():
    out = _fp("fp_push(MEMF(eax));", "return;")
    assert out.index("g_fp_stack[(_ftop + 7) & 7] = _s7; _ftop = (_ftop + 7) & 7;") < out.index("g_fp_top = _ftop; return;")


def test_a_label_forgets_what_the_locals_held():
    out = _fp("fp_push(MEMF(eax));", "loc_00010004: ;", "MEMF(edx) = (float)fp_top(); fp_pop();", "return;")
    after = out[out.index("loc_00010004"):]
    assert "_s0 = g_fp_stack[(_ftop + 0) & 7];" in after


def test_a_conditional_push_leaves_the_depth_to_run_time():
    out = _fp("fp_push(MEMF(eax));", "if (_fa) { double _c = fp_top(); fp_push(_c); }",
              "MEMF(edx) = (float)fp_top(); fp_pop();", "return;")
    assert "if (_fa) { double _c = fp_top(); fp_push(_c); }" in out
    assert "_s0 = g_fp_stack[(_ftop + 0) & 7];" in out


def test_fnstsw_sees_the_top():
    out = _fp("fp_push(MEMF(eax));", "eax = ((g_fp_top & 7u) << 11) | g_fp_cc;", "return;")
    assert out.index("_ftop = (_ftop + 7) & 7;") < out.index("((_ftop & 7u) << 11) | _fcc")


@pytest.mark.parametrize("helper", ["recomp_fp_trig_in_range(fp_top())", "recomp_fprem(fp_top(), fp_st1(), 0)"])
def test_a_helper_that_sets_the_condition_bits_finds_them_in_place(helper):
    out = _fp("if (%s) fp_top() = 0.0;" % helper, "eax = g_fp_cc;", "return;")
    assert "eax = g_fp_cc;" in out and "_fcc" not in out


def test_a_sound_chip_register_is_a_call_and_other_addresses_are_not():
    text = "    MEM32(0xFE820010u) = eax;\n    eax = MEM32(0xFE8202F8u);\n    MEM32(0xFEC0012Cu) = eax;\n"
    out = local_regs.direct_mmio(text)
    assert "RECOMP_MMIO_WRITE32(0xFE820010u, eax);" in out
    assert "eax = RECOMP_MMIO_READ32(0xFE8202F8u);" in out
    assert "MEM32(0xFEC0012Cu) = eax;" in out


def test_a_sound_chip_register_written_as_a_negative_number():
    out = local_regs.direct_mmio("    edx = MEM32(-25034736);\n    MEM32(-25033988) = MEM32(-25033988) | 1;\n"
                                 "    MEM32(-17825468) = edx;\n")
    assert "edx = RECOMP_MMIO_READ32(0xFE820010u);" in out
    assert "RECOMP_MMIO_WRITE32(0xFE8202FCu, RECOMP_MMIO_READ32(0xFE8202FCu) | 1);" in out
    assert "MEM32(-17825468) = edx;" in out


def test_a_store_through_a_register_asks_only_where_the_chip_is_named():
    chip = "void sub_00010000(void)\n{\n    ebx = 0xFE820400u;\n    MEM32(ebx) = edx;\n}\n"
    other = "void sub_00020000(void)\n{\n    ebx = 0x00400000u;\n    MEM32(ebx) = edx;\n}\n"
    out = local_regs.direct_mmio(chip + other)
    assert out == chip.replace("MEM32(ebx) = edx;", "RECOMP_MMIO_WRITE32(ebx, edx);") + other


def test_it_is_off_unless_asked_for():
    assert inspect.signature(BatchTranslator.__init__).parameters["local_registers"].default is False
