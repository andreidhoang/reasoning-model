"""
Extract and normalize the final answer from a model completion.

Strategy, in precedence order:
  1. Last `\\boxed{…}` in the text — LaTeX convention, what math-tuned models emit.
  2. Last `####` line (GSM8K convention: `... #### 42`).
  3. Last number (with optional sign / decimals / commas / unicode minus) in the text.
  4. Last non-empty line.

`normalize_number` produces a canonical string form: pure numbers collapse to
their smallest integer/float rep; expressions (fractions, radicals, algebra)
are cleaned but preserved so `sympy_eq.equivalent` can simplify them later.
The common bug to avoid is stripping "1/2" to "1" because a regex matched
the first digit — we detect expressions explicitly and pass them through.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


# --- \boxed{…} with matched braces ------------------------------------------

def _find_boxed(text: str) -> str | None:
    """Return the contents of the LAST \\boxed{…} in `text`, with balanced braces."""
    last: str | None = None
    i = 0
    while True:
        k = text.find(r"\boxed{", i)
        if k < 0:
            return last
        j = k + len(r"\boxed{")
        depth = 1
        while j < len(text) and depth > 0:
            c = text[j]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            j += 1
        if depth == 0:
            last = text[k + len(r"\boxed{"): j - 1]
            i = j
        else:
            return last


_GSM_SEP = re.compile(r"####\s*([^\n]+)")

# Matches a single number literal (no expressions).
_NUMBER = re.compile(
    r"[\-−\+]?\s*\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][\-\+]?\d+)?"
    r"|[\-−\+]?\s*\d+\.\d+(?:[eE][\-\+]?\d+)?"
    r"|[\-−\+]?\s*\.\d+(?:[eE][\-\+]?\d+)?"
    r"|[\-−\+]?\s*\d+(?:[eE][\-\+]?\d+)?"
)

# A string is a "pure number" iff it matches one of the above *fully* (after strip).
_PURE_NUMBER = re.compile(
    r"^\s*(?:"
    r"[\-−\+]?\s*\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][\-\+]?\d+)?"
    r"|[\-−\+]?\s*\d+\.\d+(?:[eE][\-\+]?\d+)?"
    r"|[\-−\+]?\s*\.\d+(?:[eE][\-\+]?\d+)?"
    r"|[\-−\+]?\s*\d+(?:[eE][\-\+]?\d+)?"
    r")\s*$"
)

# Characters that *only* appear in math expressions, not in "18 dollars".
# Parens, slash (fraction), caret (power), backslash (latex command) — plus
# known function/constant names.
_EXPR_CHARS = re.compile(r"[/()\^\\]")
_EXPR_NAMES = re.compile(r"\b(?:sqrt|pi|log|ln|sin|cos|tan|exp)\b", re.IGNORECASE)


@dataclass
class Extracted:
    raw: str
    normalized: str
    source: str      # "boxed" | "gsm_hash" | "last_number" | "last_line" | "empty"


def extract_answer(text: str) -> Extracted:
    text = text.strip()
    if not text:
        return Extracted("", "", "empty")

    boxed = _find_boxed(text)
    if boxed is not None:
        return Extracted(boxed.strip(), normalize_number(boxed), "boxed")

    gsm = list(_GSM_SEP.finditer(text))
    if gsm:
        raw = gsm[-1].group(1).strip()
        return Extracted(raw, normalize_number(raw), "gsm_hash")

    nums = list(_NUMBER.finditer(text))
    if nums:
        raw = nums[-1].group(0).strip()
        return Extracted(raw, normalize_number(raw), "last_number")

    last_line = text.splitlines()[-1].strip()
    return Extracted(last_line, normalize_number(last_line), "last_line")


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

_LATEX_STRIPS = [
    (re.compile(r"\\text\{([^}]*)\}"), r"\1"),
    (re.compile(r"\\mathrm\{([^}]*)\}"), r"\1"),
    (re.compile(r"\\,|\\;|\\:|\\!|~"), ""),
    (re.compile(r"\\\$|\$"), ""),
    (re.compile(r"\\%|%"), ""),
    (re.compile(r"°|\\circ"), ""),
]

_FRAC = re.compile(r"\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")


def _clean(raw: str) -> str:
    """LaTeX + unicode + whitespace cleanup. No structural changes."""
    if raw is None:
        return ""
    s = unicodedata.normalize("NFKC", raw).strip()
    # \frac{a}{b} → a/b (not (a)/(b) so "1/2" remains a clean canonical form).
    s = _FRAC.sub(r"\1/\2", s)
    for pat, repl in _LATEX_STRIPS:
        s = pat.sub(repl, s)
    s = s.replace("−", "-")
    s = s.strip().strip("{}").strip()
    return s


def _canonical_pure_number(s: str) -> str:
    """Assumes `s` matches _PURE_NUMBER. Returns the canonical numeric string."""
    num_str = s.strip().replace(" ", "").replace(",", "")
    if num_str.startswith("+"):
        num_str = num_str[1:]
    try:
        if any(c in num_str for c in ".eE"):
            val = float(num_str)
            if val == int(val) and abs(val) < 1e15:
                return str(int(val))
            # `%g` drops trailing zeros and picks scientific for extremes.
            if abs(val) < 1e-4 or abs(val) >= 1e12:
                return f"{val:.12g}"
            return f"{val:g}"
        return str(int(num_str))
    except ValueError:
        return num_str


def _simplify_parens_fraction(s: str) -> str:
    """Simplify `(a)/(b)` → `a/b` when a, b are pure numbers. Cheap sympy alternative."""
    m = re.fullmatch(r"\(\s*(-?\d+(?:\.\d+)?)\s*\)\s*/\s*\(\s*(-?\d+(?:\.\d+)?)\s*\)", s)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    return s


def normalize_number(raw: str) -> str:
    """Canonicalize `raw` for later equivalence checks.

    Contract:
      * Pure numbers → smallest canonical repr (`"18"`, `"0.5"`, `"-3"`).
      * Expressions (contains `/`, letters, parens) → cleaned-up expression form,
        preserved so sympy can simplify them.
      * Empty / unparseable → "" or the cleaned string (best effort).
    """
    s = _clean(raw)
    if not s:
        return ""

    # Pure number fast path.
    if _PURE_NUMBER.fullmatch(s):
        return _canonical_pure_number(s)

    # Expression path: keep the structure, but normalize cosmetic variants.
    s = _simplify_parens_fraction(s)

    # If the string carries math-expression markers, preserve structure.
    if _EXPR_CHARS.search(s) or _EXPR_NAMES.search(s):
        return s

    # Otherwise it's likely "18 dollars" / "42 cookies" — extract the last number.
    nums = list(_NUMBER.finditer(s))
    if nums:
        return _canonical_pure_number(nums[-1].group(0))
    return s
