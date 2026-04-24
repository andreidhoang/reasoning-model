"""
Distributed Benchmark Harness — launches multi-GPU benchmarks via torchrun.

Unlike the single-GPU harness which spawns one isolated subprocess,
the distributed harness launches ``torchrun --nproc_per_node=N`` which
spawns N worker processes that collaborate over NCCL.

Usage::

    from reasoning_model.bench.dist_harness import DistributedHarness, DistBenchmarkConfig
    harness = DistributedHarness(nproc_per_node=4)
    result = harness.run_module("reasoning_model.bench.dist_comm")
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# =====================================================================================
# Config
# =====================================================================================

@dataclass
class DistBenchmarkConfig:
    nproc_per_node: int = 1
    nnodes: int = 1
    node_rank: int = 0
    master_addr: str = "localhost"
    master_port: str = "29500"
    timeout_s: int = 300
    profiling: bool = False
    output_dir: str = "bench/profiles"


# =====================================================================================
# Timeout helpers (reused from harness.py)
# =====================================================================================

def _killpg(pid: int, sig: int) -> None:
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass


def _terminate_process_group(proc: subprocess.Popen, grace_period_s: float = 5.0) -> None:
    try:
        _killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=grace_period_s)
    except subprocess.TimeoutExpired:
        _killpg(proc.pid, signal.SIGKILL)
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass


def _extract_json(stdout_data: str) -> Optional[dict]:
    text = stdout_data.strip()
    if not text:
        return None
    # Try whole thing first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Try each line (for single-line JSON)
    for line in reversed(text.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    # Extract largest { ... } block (handles multi-line JSON with trailing logs)
    best = None
    max_len = 0
    text_len = len(text)
    i = text_len - 1
    while i >= 0:
        if text[i] == "}":
            # Search backwards for matching {
            depth = 1
            j = i - 1
            while j >= 0 and depth > 0:
                if text[j] == "}":
                    depth += 1
                elif text[j] == "{":
                    depth -= 1
                j -= 1
            if depth == 0:
                candidate = text[j + 1:i + 1]
                if len(candidate) > max_len:
                    try:
                        best = json.loads(candidate)
                        max_len = len(candidate)
                    except json.JSONDecodeError:
                        pass
            i = j
        else:
            i -= 1
    return best


# =====================================================================================
# Harness
# =====================================================================================

class DistributedHarness:
    """Launch distributed benchmarks via torchrun and collect rank-0 results."""

    def __init__(self, config: DistBenchmarkConfig):
        self.config = config
        self._torchrun = shutil.which("torchrun") or shutil.which("python3")
        if self._torchrun.endswith("python3"):
            self._torchrun = [self._torchrun, "-m", "torch.distributed.run"]
        else:
            self._torchrun = [self._torchrun]

    def run_module(self, module: str, extra_args: Optional[list[str]] = None) -> dict:
        """Run a Python module under torchrun and return the JSON emitted by rank 0.

        Args:
            module: Dotted module path (e.g. ``reasoning_model.bench.dist_comm``).
            extra_args: Additional CLI args passed to the module.
        """
        cmd = (
            self._torchrun
            + [
                f"--nproc_per_node={self.config.nproc_per_node}",
                f"--nnodes={self.config.nnodes}",
                f"--node_rank={self.config.node_rank}",
                f"--master_addr={self.config.master_addr}",
                f"--master_port={self.config.master_port}",
            ]
            + (["--standalone"] if self.config.nnodes == 1 else [])
            + ["-m", module]
            + (extra_args or [])
        )

        if self.config.profiling:
            out_dir = Path(self.config.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            # nsys wraps the whole torchrun; output merged from all ranks
            nsys_out = out_dir / f"{module.replace('.', '_')}_{int(time.time())}"
            cmd = [
                "nsys", "profile",
                "-t", "cuda,nvtx,osrt,cublas,cudnn,nccl",
                "--python-sampling=true",
                "-o", str(nsys_out),
            ] + cmd

        print(f"[dist_harness] {' '.join(cmd)}", flush=True)
        start = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            preexec_fn=os.setsid,
        )
        try:
            stdout, stderr = proc.communicate(timeout=self.config.timeout_s)
        except subprocess.TimeoutExpired:
            _terminate_process_group(proc)
            stdout, stderr = proc.communicate(timeout=5.0)
            elapsed = time.perf_counter() - start
            return {
                "success": False,
                "error": f"Timeout after {self.config.timeout_s}s",
                "stderr_tail": stderr[-2000:] if stderr else None,
                "elapsed_wall_s": round(elapsed, 2),
            }

        elapsed = time.perf_counter() - start
        result = _extract_json(stdout)
        if result is None:
            return {
                "success": False,
                "error": "Could not parse JSON from rank 0",
                "stdout_tail": stdout[-2000:] if stdout else None,
                "stderr_tail": stderr[-2000:] if stderr else None,
                "elapsed_wall_s": round(elapsed, 2),
            }

        result["elapsed_wall_s"] = round(elapsed, 2)
        result["success"] = True
        return result
