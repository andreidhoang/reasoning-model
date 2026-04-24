"""
Symbolic + numeric equality for math verifiers.

Order of attempts:
  1. Exact string match after `normalize_number`.
  2. Float match within relative + absolute tolerance.
  3. sympy simplify(a - b) == 0 (symbolic).

Sympy is the slowest path but catches things like "1/2" vs "0.5" and
"sqrt(4)" vs "2" that a pure numeric check would miss. We guard sympy
with a wall-time budget because on adversarial inputs its simplifier
can spin for seconds; that's eval-poison.
"""

from __future__ import annotations

import signal
from contextlib import contextmanager

from reasoning_model.eval_platform.verifiers.boxed import normalize_number


_NUMERIC_REL_TOL = 1e-6
_NUMERIC_ABS_TOL = 1e-9


class _TimeoutError(Exception):
    pass


@contextmanager
def _time_budget(seconds: float):
    """UNIX-only alarm-based timeout. Good enough for single-process eval runner."""
    def _h(signum, frame):
        raise _TimeoutError()
    old = signal.signal(signal.SIGALRM, _h)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old)


def _try_float(s: str) -> float | None:
    try:
        return float(s.replace(",", "").strip())
    except (ValueError, AttributeError):
        return None


def _numeric_close(a: float, b: float) -> bool:
    return abs(a - b) <= max(_NUMERIC_ABS_TOL, _NUMERIC_REL_TOL * max(abs(a), abs(b)))


def equivalent(pred: str, gold: str, *, sympy_budget_s: float = 0.5) -> bool:
    """Return True if `pred` and `gold` denote the same value."""
    if pred is None or gold is None:
        return False

    p = normalize_number(pred)
    g = normalize_number(gold)
    if not p or not g:
        return False

    # Fast path: string match after normalization.
    if p == g:
        return True

    # Numeric path.
    pf, gf = _try_float(p), _try_float(g)
    if pf is not None and gf is not None and _numeric_close(pf, gf):
        return True

    # Symbolic path.
    try:
        import sympy
    except ImportError:  # pragma: no cover — sympy is a hard dep
        return False

    try:
        with _time_budget(sympy_budget_s):
            pe = sympy.sympify(p)
            ge = sympy.sympify(g)
            diff = sympy.simplify(pe - ge)
            if diff == 0:
                return True
            # Numerical fallback after sympify (catches things like pi vs 3.14159…
            # when gold is decimal and pred is symbolic).
            try:
                df = float(diff.evalf())
                return abs(df) <= _NUMERIC_ABS_TOL
            except (TypeError, ValueError):
                return False
    except (_TimeoutError, Exception):
        return False
