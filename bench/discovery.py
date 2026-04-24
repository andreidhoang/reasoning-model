"""
Benchmark discovery and baseline/optimized pairing.

Usage::

    from reasoning_model.bench.discovery import discover_pairs, load_registry_modules

    load_registry_modules()                       # import registry/*.py to populate _REGISTRY
    groups = discover_pairs()                     # list of (baseline, [opt1, opt2, ...])
"""

from __future__ import annotations

import glob
import importlib.util
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from reasoning_model.bench.protocol import InferenceBenchmark, get_registry


# =====================================================================================
# Data model
# =====================================================================================

@dataclass
class BenchmarkPair:
    """A baseline benchmark and one or more optimized variants."""

    baseline: InferenceBenchmark
    optimized: list[InferenceBenchmark] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.baseline.name


# =====================================================================================
# Registry loading
# =====================================================================================

_REGISTRY_DIR = Path(__file__).parent / "registry"


def load_registry_modules(registry_dir: Optional[Path] = None) -> None:
    """Import all ``*.py`` files under ``registry_dir`` to trigger ``@register_benchmark`` decorators.

    Safe to call multiple times; modules are only loaded once.
    """
    reg_dir = registry_dir or _REGISTRY_DIR
    if not reg_dir.exists():
        return

    for py_file in sorted(reg_dir.glob("*.py")):
        if py_file.name.startswith("_"):
            continue
        module_name = f"reasoning_model.bench.registry.{py_file.stem}"
        spec = importlib.util.spec_from_file_location(module_name, py_file)
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        # Avoid re-importing if already present
        if module_name not in importlib.import_module("sys").modules:
            spec.loader.exec_module(mod)


def _built_in_benchmarks() -> list[type[InferenceBenchmark]]:
    """Ensure built-in benchmark modules are imported so their decorators run."""
    try:
        from reasoning_model.bench.registry import builtins  # noqa: F401
    except Exception:
        pass
    return []


# =====================================================================================
# Discovery
# =====================================================================================

def discover_pairs(registry_dir: Optional[Path] = None,
                   include_built_ins: bool = True) -> list[BenchmarkPair]:
    """Return all baseline/optimized pairs from the registry.

    A ``BenchmarkPair`` contains one baseline and all variants that declare
    ``baseline=<baseline_name>``.
    """
    load_registry_modules(registry_dir)
    if include_built_ins:
        _built_in_benchmarks()

    registry = get_registry()
    # Group by baseline name
    by_baseline: dict[str, list[str]] = {}
    baselines: set[str] = set()

    for name, cls in registry.items():
        if cls.baseline is None:
            baselines.add(name)
        else:
            by_baseline.setdefault(cls.baseline, []).append(name)

    pairs: list[BenchmarkPair] = []
    for bl_name in sorted(baselines):
        baseline_cls = registry[bl_name]
        opts = [registry[n] for n in by_baseline.get(bl_name, [])]
        pairs.append(BenchmarkPair(
            baseline=baseline_cls(),
            optimized=[cls() for cls in opts],
        ))

    # Orphaned optimized variants (baseline not present): warn and run them as
    # standalone baselines so the suite still executes them.
    import sys
    for name, cls in sorted(registry.items()):
        if cls.baseline is not None and cls.baseline not in baselines:
            print(
                f"[discovery] WARNING: variant {name!r} declares baseline "
                f"{cls.baseline!r} which is not registered; running as standalone.",
                file=sys.stderr,
            )
            pairs.append(BenchmarkPair(baseline=cls(), optimized=[]))

    return pairs


def list_variants(registry_dir: Optional[Path] = None) -> list[str]:
    """Return a flat list of all registered variant names."""
    load_registry_modules(registry_dir)
    _built_in_benchmarks()
    return sorted(get_registry().keys())
