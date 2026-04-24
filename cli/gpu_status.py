"""
GPU status monitor — quick health check for NVIDIA GPUs.

Usage:
    cd /workspace && python3 reasoning_model/cli/gpu_status.py

Shows: GPU name, temp, power, utilization, VRAM, clocks, P-state,
       and all processes currently using the GPU.
"""

import subprocess
import sys
import shutil


def run_nvsmi(*args):
    if not shutil.which("nvidia-smi"):
        print("ERROR: nvidia-smi not found. Are you on a machine with NVIDIA GPU?")
        sys.exit(1)
    cmd = ["nvidia-smi", "--format=csv,noheader,nounits"] + list(args)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"nvidia-smi failed: {result.stderr.strip()}")
        sys.exit(1)
    return result.stdout.strip()


def get_gpu_info():
    out = run_nvsmi(
        "--query-gpu="
        "index,name,temperature.gpu,utilization.gpu,"
        "memory.used,memory.total,power.draw,power.limit,"
        "clocks.current.sm,clocks.current.memory,pstate,"
        "fan.speed,pcie.link.gen.max,pcie.link.width.max"
    )
    gpus = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        gpus.append({
            "index": parts[0],
            "name": parts[1],
            "temp": float(parts[2]) if parts[2] else 0.0,
            "util": float(parts[3]) if parts[3] else 0.0,
            "mem_used": float(parts[4]) if parts[4] else 0.0,
            "mem_total": float(parts[5]) if parts[5] else 1.0,
            "power_draw": float(parts[6]) if parts[6] else 0.0,
            "power_limit": float(parts[7]) if parts[7] else 1.0,
            "sm_clock": int(float(parts[8])) if parts[8] else 0,
            "mem_clock": int(float(parts[9])) if parts[9] else 0,
            "pstate": parts[10],
            "fan": float(parts[11]) if parts[11] else 0.0,
            "pcie_gen": int(float(parts[12])) if parts[12] else 0,
            "pcie_width": int(float(parts[13])) if parts[13] else 0,
        })
    return gpus


def get_processes():
    out = run_nvsmi(
        "--query-compute-apps="
        "pid,gpu_name,used_memory,process_name"
    )
    procs = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        procs.append({
            "pid": parts[0],
            "gpu_name": parts[1],
            "mem": float(parts[2]) if parts[2] else 0.0,
            "name": parts[3] if len(parts) > 3 else "?",
        })
    return procs


def bar(percent, width=30):
    filled = int(round(percent * width / 100.0))
    filled = max(0, min(width, filled))
    return "█" * filled + "░" * (width - filled)


def main():
    gpus = get_gpu_info()
    procs = get_processes()

    print("=" * 72)
    print("GPU STATUS REPORT")
    print("=" * 72)

    for g in gpus:
        mem_pct = g["mem_used"] / g["mem_total"] * 100.0
        power_pct = g["power_draw"] / g["power_limit"] * 100.0

        print(f"\n  GPU {g['index']}: {g['name']}")
        print(f"  {'─' * 68}")
        print(f"  Temperature      : {g['temp']:>6.1f} °C")
        print(f"  Fan Speed        : {g['fan']:>6.1f} %")
        print(f"  Power Draw       : {g['power_draw']:>6.1f} W / {g['power_limit']:.0f} W  ({power_pct:.1f}%) {bar(power_pct, 20)}")
        print(f"  GPU Utilization  : {g['util']:>6.1f} %  {bar(g['util'], 30)}")
        print(f"  VRAM Used        : {g['mem_used']:>6.0f} MiB / {g['mem_total']:.0f} MiB  ({mem_pct:.1f}%) {bar(mem_pct, 20)}")
        print(f"  SM Clock         : {g['sm_clock']:>6} MHz")
        print(f"  Memory Clock     : {g['mem_clock']:>6} MHz")
        print(f"  P-State          : {g['pstate']:>6}")
        print(f"  PCIe             : Gen {g['pcie_gen']} x{g['pcie_width']}")

    print(f"\n  {'─' * 68}")
    print(f"  PROCESSES ON GPU")
    print(f"  {'─' * 68}")

    if not procs:
        print("  (no compute processes running)")
    else:
        print(f"  {'PID':>8}  {'GPU':<12}  {'VRAM (MiB)':>12}  NAME")
        for p in procs:
            print(f"  {p['pid']:>8}  {p['gpu_name']:<12}  {p['mem']:>12.0f}  {p['name']}")
        total_proc_mem = sum(p["mem"] for p in procs)
        print(f"  {'─' * 68}")
        print(f"  Total process VRAM: {total_proc_mem:.0f} MiB")

    print("\n" + "=" * 72)

    # Quick interpretation
    for g in gpus:
        status = []
        if g["util"] > 80:
            status.append("HIGH LOAD")
        elif g["util"] > 10:
            status.append("ACTIVE")
        else:
            status.append("IDLE")

        mem_pct = g["mem_used"] / g["mem_total"] * 100.0
        if mem_pct > 90:
            status.append("VRAM CRITICAL")
        elif mem_pct > 70:
            status.append("VRAM HIGH")
        elif mem_pct > 10:
            status.append("VRAM IN USE")

        if g["temp"] > 80:
            status.append("HOT")

        print(f"GPU {g['index']} status: {', '.join(status)}")


if __name__ == "__main__":
    main()
