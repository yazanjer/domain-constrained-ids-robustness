"""A crashing MILP solver process must not abort the batch (HiGHS segfault on CIC-IoT2023 RF, 2026-11-28)."""
import os, signal, sys
import numpy as np
sys.path.insert(0, "src")
import cidsrobust.attacks.milp as M


def _flaky(k, *rest):
    if k % 3 == 0:
        os.kill(os.getpid(), signal.SIGSEGV)
    return (np.array([k]), float(k), 0)


def test_crashed_solver_is_isolated(monkeypatch):
    monkeypatch.setattr(M, "milp_attack", _flaky)
    out = M._run_isolated([(k,) for k in range(7)], 3, time_limit=1)
    assert [o is None for o in out] == [k % 3 == 0 for k in range(7)]
    assert [int(o[1]) for o in out if o is not None] == [1, 2, 4, 5]
