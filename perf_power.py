"""
GPU power sampler — background nvidia-smi polling.

Usage:
    with PowerSampler(interval_ms=100) as ps:
        ... run workload ...
    ps.result()  # -> {"power_mean_w": ..., "power_p95_w": ..., "power_peak_w": ..., "util_mean_pct": ..., "n_samples": ...}

Pure stdlib. No pynvml. Graceful no-op if nvidia-smi is missing.
"""

from __future__ import annotations

import shutil
import statistics
import subprocess
import threading
import time
from typing import Optional


def _nvidia_smi_available() -> bool:
    return shutil.which("nvidia-smi") is not None


def _query_once(gpu_index: int) -> Optional[tuple[float, float]]:
    """Return (power_w, util_pct) or None on failure."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=power.draw,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).decode().strip()
        power_s, util_s = [x.strip() for x in out.split(",")]
        return float(power_s), float(util_s)
    except Exception:
        return None


class PowerSampler:
    """Background-thread poller of nvidia-smi. Context manager.

    Samples are collected only between ``start()`` and ``stop()`` (which the
    context manager calls). Call ``mark_measured_begin()`` / ``mark_measured_end()``
    to scope the statistics to the "measured" portion of a run (i.e. excluding
    warmup) — result() aggregates only samples inside that window if set,
    otherwise over the full start/stop window.
    """

    def __init__(self, gpu_index: int = 0, interval_ms: int = 100):
        self.gpu_index = gpu_index
        self.interval_s = max(interval_ms, 20) / 1000.0
        self._samples: list[tuple[float, float, float]] = []  # (t, power_w, util_pct)
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._enabled = _nvidia_smi_available()
        self._measured_begin: Optional[float] = None
        self._measured_end: Optional[float] = None

    # -- context manager -----------------------------------------------------

    def __enter__(self) -> "PowerSampler":
        if self._enabled:
            self._stop_evt.clear()
            self._samples.clear()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._enabled:
            self._stop_evt.set()
            if self._thread is not None:
                self._thread.join(timeout=2.0)

    # -- sampling loop -------------------------------------------------------

    def _run(self) -> None:
        while not self._stop_evt.is_set():
            r = _query_once(self.gpu_index)
            if r is not None:
                self._samples.append((time.time(), r[0], r[1]))
            self._stop_evt.wait(self.interval_s)

    # -- windowing -----------------------------------------------------------

    def mark_measured_begin(self) -> None:
        self._measured_begin = time.time()

    def mark_measured_end(self) -> None:
        self._measured_end = time.time()

    # -- result --------------------------------------------------------------

    def result(self) -> dict:
        if not self._enabled:
            return {
                "enabled": False,
                "power_mean_w": None,
                "power_p95_w": None,
                "power_peak_w": None,
                "util_mean_pct": None,
                "n_samples": 0,
            }

        if self._measured_begin is not None and self._measured_end is not None:
            window = [
                (p, u) for (t, p, u) in self._samples
                if self._measured_begin <= t <= self._measured_end
            ]
        else:
            window = [(p, u) for (_, p, u) in self._samples]

        if not window:
            return {
                "enabled": True,
                "power_mean_w": None,
                "power_p95_w": None,
                "power_peak_w": None,
                "util_mean_pct": None,
                "n_samples": 0,
            }

        powers = [p for (p, _) in window]
        utils = [u for (_, u) in window]
        powers_sorted = sorted(powers)
        p95_idx = min(len(powers_sorted) - 1, int(round(0.95 * (len(powers_sorted) - 1))))
        return {
            "enabled": True,
            "power_mean_w": float(statistics.mean(powers)),
            "power_p95_w": float(powers_sorted[p95_idx]),
            "power_peak_w": float(max(powers)),
            "util_mean_pct": float(statistics.mean(utils)),
            "n_samples": len(window),
        }
