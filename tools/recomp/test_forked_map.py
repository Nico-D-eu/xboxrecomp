"""local_regs' map for a Python without process pools (Android)."""
import os

import pytest

from tools.recomp import local_regs

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")


def test_results_keep_their_order():
    items = list(range(23))
    assert local_regs._forked_map(lambda x: x * x, items, 5) == [x * x for x in items]


def test_more_jobs_than_items():
    assert local_regs._forked_map(str, [1, 2], 4) == ["1", "2"]


def test_a_failed_child_is_made_up_for():
    parent = os.getpid()

    def fn(x):
        if os.getpid() != parent:
            os._exit(9)                 # as when Android ends a process
        return -x

    assert local_regs._forked_map(fn, [1, 2, 3, 4], 2) == [-1, -2, -3, -4]


def test_android_takes_it(monkeypatch):
    monkeypatch.setattr(local_regs.sys, "platform", "android")
    called = []
    monkeypatch.setattr(local_regs, "_forked_map", lambda f, i, j: called.append(j) or [f(x) for x in i])
    assert local_regs._map(abs, [-1, -2, -3], 2) == [1, 2, 3]
    assert called == [2]
