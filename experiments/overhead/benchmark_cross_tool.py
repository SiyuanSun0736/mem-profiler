#!/usr/bin/env python3
"""
benchmark_cross_tool.py — Cross-tool performance overhead and data volume benchmark.

Evaluates 5 operational modes on a fixed-workload memory benchmark:
  1. Baseline (Uninstrumented native execution)
  2. perf stat (Hardware PMU counter aggregation)
  3. perf record (Standard callstack-based PMU event sampling: -e cache-misses -g)
  4. eBPF WindowSnapshot (Routine monitoring mode: window_metrics.jsonl)
  5. eBPF Event Attribution (Diagnostic mode: window_metrics.jsonl + events.jsonl)

Outputs summary tables in CSV and Markdown formats.
"""

import os
import sys
import time
import re
import json
import statistics
import subprocess
import pathlib

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent.parent
BENCH_BIN = ROOT_DIR / "experiments/micro_benchmark/bench_mem"
OUTPUT_DIR = ROOT_DIR / "results/cross_tool_benchmark"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ROUNDS = 80
REPEAT = 5

def parse_bench_time(stdout_text: str) -> float:
    m = re.search(r"in ([\d\.]+) ms", stdout_text)
    if m:
        return float(m.group(1))
    return 0.0

def _read_proc_cpu_ticks(pid: int) -> int | None:
    try:
        st = open(f"/proc/{pid}/stat").read().split()
        return int(st[13]) + int(st[14])
    except Exception:
        return None


def _read_proc_vmhwm_kb(pid: int) -> int:
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except Exception:
        pass
    return 0


def run_baseline() -> tuple[float, float, int, float, float]:
    t0 = time.perf_counter()
    res = subprocess.run([str(BENCH_BIN), "-r", str(ROUNDS)],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    t1 = time.perf_counter()
    wall_ms = (t1 - t0) * 1000.0
    internal_ms = parse_bench_time(res.stdout)
    return internal_ms, wall_ms, 0, 0.0, 0.0


def _run_perf_cmd(cmd: list[str], out_file: pathlib.Path) -> tuple[float, float, int, float, float]:
    clk_tck = os.sysconf("SC_CLK_TCK")
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    last_ticks = 0
    max_hwm_kb = 0
    while p.poll() is None:
        ticks = _read_proc_cpu_ticks(p.pid)
        if ticks is not None:
            last_ticks = ticks
        max_hwm_kb = max(max_hwm_kb, _read_proc_vmhwm_kb(p.pid))
        time.sleep(0.01)
    stdout, _ = p.communicate()
    t1 = time.perf_counter()
    wall_ms = (t1 - t0) * 1000.0
    internal_ms = parse_bench_time(stdout)
    sz = out_file.stat().st_size if out_file.exists() else 0
    if out_file.exists():
        out_file.unlink()
    cpu_ms = last_ticks * 1000.0 / clk_tck
    rss_mb = max_hwm_kb / 1024.0
    return internal_ms, wall_ms, sz, cpu_ms, rss_mb


def run_perf_stat() -> tuple[float, float, int, float, float]:
    stat_file = OUTPUT_DIR / "_perf_stat_tmp.csv"
    cmd = ["perf", "stat", "-x,", "-o", str(stat_file),
           "-e", "cycles,instructions,cache-misses,dTLB-load-misses,page-faults",
           str(BENCH_BIN), "-r", str(ROUNDS)]
    return _run_perf_cmd(cmd, stat_file)


def run_perf_record() -> tuple[float, float, int, float, float]:
    data_file = OUTPUT_DIR / "_perf_tmp.data"
    cmd = ["perf", "record", "-e", "cache-misses", "-g", "-o", str(data_file),
           str(BENCH_BIN), "-r", str(ROUNDS)]
    return _run_perf_cmd(cmd, data_file)


def run_ebpf(emit_events: bool = False, use_core: bool = True) -> tuple[float, float, int, float, float]:
    out_run = OUTPUT_DIR / f"_ebpf_tmp_{'core_' if use_core else ''}{'diag' if emit_events else 'routine'}"
    if out_run.exists():
        import shutil
        shutil.rmtree(out_run)
    out_run.mkdir(parents=True, exist_ok=True)

    p_bench = subprocess.Popen([str(BENCH_BIN), "-r", str(ROUNDS), "-w"],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for _ in range(50):
        try:
            stat = open(f"/proc/{p_bench.pid}/stat").read().split()[2]
            if stat == "T":
                break
        except Exception:
            pass
        time.sleep(0.01)

    if use_core:
        loader_cmd = [
            str(ROOT_DIR / "bin/mem_profiler_core"),
            "--pid", str(p_bench.pid),
            "--window", "1.0",
            "--duration", "0",
            "--output", str(out_run),
            "--sync-target",
        ]
        if emit_events:
            loader_cmd.append("--emit-events")
    else:
        loader_cmd = [
            sys.executable, str(ROOT_DIR / "src/loader.py"),
            "--pid", str(p_bench.pid),
            "--window", "1.0",
            "--duration", "0",
            "--output", str(out_run),
            "--sync-target",
        ]
        if emit_events:
            loader_cmd.extend(["--emit-events", "--pmu-backend", "bcc"])
        else:
            loader_cmd.extend(["--pmu-backend", "auto"])

    clk_tck = os.sysconf("SC_CLK_TCK")
    t0 = time.perf_counter()
    p_loader = subprocess.Popen(loader_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    cpu_at_start: int | None = None
    last_ticks = 0
    max_hwm_kb = 0
    while p_bench.poll() is None:
        if p_loader.poll() is not None:
            p_bench.kill()
            break
        ticks = _read_proc_cpu_ticks(p_loader.pid)
        if ticks is not None:
            last_ticks = ticks
        max_hwm_kb = max(max_hwm_kb, _read_proc_vmhwm_kb(p_loader.pid))
        try:
            b_state = open(f"/proc/{p_bench.pid}/stat").read().split()[2]
            if b_state != "T" and cpu_at_start is None and ticks is not None:
                cpu_at_start = ticks
        except Exception:
            pass
        time.sleep(0.01)

    stdout, _ = p_bench.communicate(timeout=60)
    t1 = time.perf_counter()
    wall_ms = (t1 - t0) * 1000.0
    internal_ms = parse_bench_time(stdout)

    ticks_end = _read_proc_cpu_ticks(p_loader.pid)
    if ticks_end is not None:
        last_ticks = ticks_end
    max_hwm_kb = max(max_hwm_kb, _read_proc_vmhwm_kb(p_loader.pid))

    if p_loader.poll() is None:
        p_loader.terminate()
        try:
            p_loader.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            p_loader.kill()

    runtime_ticks = max(0, last_ticks - (cpu_at_start or 0))
    runtime_cpu_ms = runtime_ticks * 1000.0 / clk_tck
    rss_mb = max_hwm_kb / 1024.0
    total_bytes = sum(f.stat().st_size for f in out_run.glob("*.jsonl"))
    return internal_ms, wall_ms, total_bytes, runtime_cpu_ms, rss_mb

def main():
    print(f"=== Cross-Tool Performance & Storage Overhead Benchmark ===")
    print(f"Target Workload: bench_mem (-r {ROUNDS})")
    print(f"Repetitions: {REPEAT} per configuration\n")

    configs = [
        ("Baseline (Native)", run_baseline),
        ("perf stat", run_perf_stat),
        ("perf record (-g)", run_perf_record),
        ("eBPF CO-RE (WindowSnapshot)", lambda: run_ebpf(emit_events=False, use_core=True)),
        ("eBPF CO-RE (Event Attribution)", lambda: run_ebpf(emit_events=True, use_core=True)),
    ]

    results = []
    base_mean = None

    for name, runner in configs:
        print(f"[*] Running {name} ({REPEAT} iterations)...")
        internals, walls, sizes, cpus, rsss = [], [], [], [], []
        # 1 warm-up
        runner()
        for i in range(1, REPEAT + 1):
            int_ms, wall_ms, sz, cpu_ms, rss_mb = runner()
            internals.append(int_ms)
            walls.append(wall_ms)
            sizes.append(sz)
            cpus.append(cpu_ms)
            rsss.append(rss_mb)
            print(f"    Run {i}: internal={int_ms:.2f}ms, wall={wall_ms:.2f}ms, cpu={cpu_ms:.1f}ms, rss={rss_mb:.2f}MB, data={sz/1024:.1f}KB")

        mean_int = statistics.mean(internals)
        std_int = statistics.stdev(internals) if len(internals) > 1 else 0.0
        mean_size = statistics.mean(sizes)
        mean_cpu = statistics.mean(cpus)
        cpu_pct = (mean_cpu / mean_int) * 100.0 if mean_int > 0 else 0.0
        mean_rss = statistics.mean(rsss)

        if base_mean is None:
            base_mean = mean_int
            overhead_pct = 0.0
        else:
            overhead_pct = ((mean_int - base_mean) / base_mean) * 100.0

        results.append({
            "config": name,
            "mean_ms": mean_int,
            "std_ms": std_int,
            "overhead_pct": overhead_pct,
            "mean_cpu_ms": mean_cpu,
            "cpu_pct": cpu_pct,
            "mean_rss_mb": mean_rss,
            "mean_data_bytes": mean_size,
            "mean_data_kb": mean_size / 1024.0,
        })
        print(f"  -> Mean: {mean_int:.2f} ± {std_int:.2f} ms (Overhead: {overhead_pct:+.2f}%), CPU: {mean_cpu:.1f} ms ({cpu_pct:.2f}%), Peak RSS: {mean_rss:.2f} MB, Storage: {mean_size/1024.0:.1f} KB\n")

    # Output CSV and Markdown
    csv_path = OUTPUT_DIR / "cross_tool_overhead.csv"
    md_path = OUTPUT_DIR / "cross_tool_overhead.md"

    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("config,mean_ms,std_ms,overhead_pct,mean_cpu_ms,cpu_pct,mean_rss_mb,mean_data_bytes,mean_data_kb\n")
        for r in results:
            f.write(
                f'"{r["config"]}",{r["mean_ms"]:.2f},{r["std_ms"]:.2f},{r["overhead_pct"]:.2f},'
                f'{r["mean_cpu_ms"]:.2f},{r["cpu_pct"]:.2f},{r["mean_rss_mb"]:.2f},'
                f'{r["mean_data_bytes"]:.0f},{r["mean_data_kb"]:.2f}\n'
            )

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# 主流性能剖析工具端到端开销横向对比表\n\n")
        f.write("| 剖析方案 / 工具配置 | 运行时耗时 (ms) | 标准差 (ms) | 相对延时开销 (%) | 剖析器运行 CPU (ms / %) | 剖析器峰值内存 (MB) | 数据落盘体积 (KB) | 存储膨胀倍数 (相对 eBPF 常态) |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        ebpf_routine_kb = next((r["mean_data_kb"] for r in results if "WindowSnapshot" in r["config"]), 1.0)
        for r in results:
            expansion = r["mean_data_kb"] / ebpf_routine_kb if ebpf_routine_kb > 0 else 1.0
            exp_str = f"{expansion:.1f}x" if r["mean_data_bytes"] > 0 else "-"
            cpu_str = f'{r["mean_cpu_ms"]:.1f} ms ({r["cpu_pct"]:.2f}%)' if r["mean_cpu_ms"] > 0 or r["config"] != "Baseline (Native)" else "-"
            rss_str = f'{r["mean_rss_mb"]:.2f} MB' if r["mean_rss_mb"] > 0 else "-"
            f.write(f'| **{r["config"]}** | {r["mean_ms"]:.2f} | ±{r["std_ms"]:.2f} | **{r["overhead_pct"]:+.2f}%** | {cpu_str} | {rss_str} | {r["mean_data_kb"]:.2f} KB | {exp_str} |\n')

    print(f"[+] Benchmark completed successfully!")
    print(f"    Saved: {csv_path}")
    print(f"    Saved: {md_path}")

if __name__ == "__main__":
    main()
