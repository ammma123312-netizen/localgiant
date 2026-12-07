"""Placement planner: from the real model file and this machine, decide where every
byte lives (VRAM / pinned RAM / page cache / SSD), predict the speed, and write the
llama.cpp command line that does it.

The model is the one that bounds single-user decoding everywhere: each token reads
its active weights once, and time = sum(bytes in tier / bandwidth of tier).
What is new compared with rule-of-thumb guides:

  * bytes come from the GGUF header (``localgiant.gguf``), not from parameter counts;
  * the expert hit rate comes from measured routing frequencies (``localgiant.hotness``),
    not from an assumed uniform or "share**0.25" curve;
  * the pinned set is the one ``localgiant.residency`` will actually lock.

    python -m localgiant.plan model.gguf                         # this machine
    python -m localgiant.plan model.gguf --imatrix my.imatrix.gguf --ram-gb 8 --vram-gb 0
    python -m localgiant.plan model.gguf --json
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from dataclasses import asdict, dataclass, field

from localgiant.gguf import GGUF, read_gguf
from localgiant.hotness import Hotness, load_imatrix, uniform
from localgiant.hw import Machine, probe
from localgiant.residency import select

GB = 1e9
OS_RESERVE_GB = 1.0          # kernel, desktop, the app itself
ENGINE_BUFFERS_GB = 0.8      # llama.cpp compute buffers at batch 512 (measured ~0.5-1 GB)
GPU_RESERVE_GB = 0.8         # CUDA/ROCm context + compute buffers
LRU_SLACK_SHARE = 0.15       # RAM left unpinned so the page cache can absorb bursts
LRU_EXPONENT = 0.25          # expert hit rate of the kernel's page cache ~= (cached share) ** 0.25.
                             # Measured: Qwen3.6-35B-A3B in 8 GB, 22% of experts cacheable -> 67% hit
                             # (0.188 GB/token from disk); Colibri's GLM-5.2 numbers fit the same curve.
CPU_BW_EFFICIENCY = 0.6      # llama.cpp decode reaches ~60% of a streaming-copy benchmark
KV_TYPES = {"f16": 2.0, "bf16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}


@dataclass
class Placement:
    model: str
    arch: str
    model_gb: float
    ctx: int
    kv_gb: float
    # tiers
    gpu_dense: bool
    gpu_expert_layers: int
    cpu_expert_layers: int
    ram_needed_gb: float        # CPU-side weights the model would like resident
    ram_cache_gb: float         # RAM available for weights after KV/buffers/OS
    pin_gb: float
    expert_hit_pinned: float
    expert_hit_total: float
    mode: str                   # gpu | in-ram | streaming
    # per-token traffic and speed
    gb_per_token: dict
    est_tok_s: float
    bottleneck: str
    flags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def lru_hit(cache_gb: float, expert_gb: float) -> float:
    """Expert hit rate of an LRU page cache holding ``cache_gb`` of ``expert_gb`` experts.

    Routing is bursty (an expert used now is likely used again soon), so an adaptive LRU
    beats a static "most frequent" set of the same size; see docs/localgiant/REPORT.md."""
    if expert_gb <= 0:
        return 1.0
    share = max(0.0, min(1.0, cache_gb / expert_gb))
    return min(1.0, share ** LRU_EXPONENT) if share < 1 else 1.0


def experts_flags(g: GGUF, n: int) -> list[str]:
    """llama.cpp flags that route each token to ``n`` experts (LOSSY: not the trained count)."""
    arch = g.metadata.get("general.architecture", "llama")
    return ["--override-kv", f"{arch}.expert_used_count=int:{int(n)}"]


def plan(g: GGUF, m: Machine, hot: Hotness | None = None, ctx: int = 8192, kv_type: str = "f16",
         ram_gb: float | None = None, vram_gb: float | None = None, gpu_bw_gbs: float = 300.0,
         threads: int | None = None, pin: str = "none", experts: int | None = None,
         disk_gbs: float | None = None) -> Placement:
    """pin: "none" (kernel page cache decides), "dense" (lock the tensors every token reads),
    "hot" (dense + most frequently routed experts, needs ``hot``).
    experts: LOSSY opt-in, route each token to this many experts instead of the model's own count.
    disk_gbs: storage read speed to assume (GB/s) when it was not measured, e.g. to size a new SSD."""
    notes: list[str] = []
    ram = m.usable_ram_gb if ram_gb is None else ram_gb
    vram = m.vram_gb if vram_gb is None else vram_gb
    mem_bw = (m.mem_bw_gbs or 20.0) * CPU_BW_EFFICIENCY
    disk_bw = disk_gbs or m.disk_fault_gbs or 1.0
    if disk_gbs is None and m.disk_fault_gbs is None:
        notes.append("storage speed not measured (pass --measure-disk); assuming 1 GB/s for expert misses")

    bpt = g.bytes_per_token()
    dense_gb = bpt["dense"] / GB
    layers = g.moe_layers()
    k = max(1, g.n_expert_used)
    if experts and experts != k:
        notes.append(f"LOSSY: {experts} experts per token instead of the model's {k} "
                     "(changes the output; see docs/localgiant/REPORT.md)")
        k = max(1, experts)
    layer_expert_gb = {l: g.expert_bytes(l) * g.n_expert / GB for l in layers}
    kv_gb = g.kv_bytes_per_token(KV_TYPES[kv_type]) * ctx / GB
    weights_gb = g.total_bytes / GB

    # ---- GPU tier: dense + KV first, then whole expert layers (llama.cpp --n-cpu-moe) --------
    gpu_dense = False
    gpu_layers: list[int] = []
    vram_left = vram - GPU_RESERVE_GB
    if vram > 0 and vram_left >= dense_gb + kv_gb:
        gpu_dense = True
        vram_left -= dense_gb + kv_gb
        # llama.cpp --n-cpu-moe N keeps the experts of the FIRST N layers on the CPU,
        # so the GPU gets the last layers.
        for l in reversed(layers):
            if layer_expert_gb[l] <= vram_left:
                vram_left -= layer_expert_gb[l]
                gpu_layers.append(l)
            else:
                break
    elif vram > 0:
        notes.append(f"VRAM {vram:.1f} GB < dense {dense_gb:.1f} GB + KV {kv_gb:.1f} GB: running on CPU; "
                     "lower --ctx or use a quantized KV cache")
    cpu_layers = [l for l in layers if l not in gpu_layers]

    # ---- RAM tier --------------------------------------------------------------------------
    cpu_kv = 0.0 if gpu_dense else kv_gb
    ram_cache = max(0.0, ram - OS_RESERVE_GB - ENGINE_BUFFERS_GB - cpu_kv)
    cpu_expert_gb = sum(layer_expert_gb[l] for l in cpu_layers)
    emb = sum(t.nbytes for t in g.tensors if t.kind == "embedding") / GB
    ram_needed = (0.0 if gpu_dense else dense_gb) + cpu_expert_gb + emb

    dense_miss = 0.0
    if ram_needed <= ram_cache:
        mode = "gpu" if gpu_dense else "in-ram"
        hit_pinned = hit_total = 1.0
        pin_gb = 0.0
    else:
        mode = "streaming"
        dense_ram = 0.0 if gpu_dense else dense_gb
        # lookup tables only keep their hot rows resident; reserve at most 0.5 GB for them
        cache_for_experts = max(0.0, ram_cache - dense_ram - min(emb, 0.5))
        hit_lru = lru_hit(cache_for_experts, cpu_expert_gb)
        pin_gb, hit_pinned, hit_total = 0.0, 0.0, hit_lru
        if pin in ("dense", "hot"):
            budget = dense_ram if pin == "dense" else ram_cache * (1 - LRU_SLACK_SHARE)
            sub = _subset(g, cpu_layers, keep_dense=not gpu_dense)
            sel = select(sub, hot if pin == "hot" else None, int(budget * GB) + 1)
            if pin == "dense":
                sel = select(sub, None, int(sel.dense_bytes) + 1)
            pin_gb = sel.chosen_bytes / GB
            hit_pinned = sel.expected_expert_hit if pin == "hot" else 0.0
            rest_cache = max(0.0, ram_cache - pin_gb - (0.0 if gpu_dense else min(emb, 0.5)))
            rest_experts = max(1e-9, cpu_expert_gb - sel.expert_bytes / GB)
            hit_total = hit_pinned + (1 - hit_pinned) * lru_hit(rest_cache, rest_experts)
            if pin == "hot":
                notes.append("pin=hot: measured no faster than the plain page cache in steady state "
                             "(docs/localgiant/REPORT.md); use it for a known, narrow workload")
        if not gpu_dense and dense_gb > ram_cache:
            dense_miss = dense_gb - ram_cache
            notes.append(f"dense weights ({dense_gb:.1f} GB) do not fit in RAM: every token reads at least "
                         f"{dense_miss:.1f} GB of them from disk; a GPU or more RAM helps most here")

    # ---- per-token time ----------------------------------------------------------------------
    exp_gpu = sum(g.expert_bytes(l) * k for l in gpu_layers) / GB
    exp_cpu = sum(g.expert_bytes(l) * k for l in cpu_layers) / GB
    t_dense = dense_gb / (gpu_bw_gbs if gpu_dense else mem_bw)
    t_exp_gpu = exp_gpu / gpu_bw_gbs
    t_exp_ram = exp_cpu * hit_total / mem_bw
    t_exp_disk = (exp_cpu * (1 - hit_total) + dense_miss) / disk_bw
    parts = {"dense": t_dense, "experts_gpu": t_exp_gpu, "experts_ram": t_exp_ram, "experts_disk": t_exp_disk}
    total = sum(parts.values()) or 1e-9
    bottleneck = max(parts, key=parts.get)

    # ---- llama.cpp flags ----------------------------------------------------------------------
    flags = ["-m", g.path, "--ctx-size", str(ctx), "-t", str(threads or m.cores), "-fa", "on", "--jinja"]
    if kv_type != "f16":
        flags += ["--cache-type-k", kv_type, "--cache-type-v", kv_type]
        notes.append(f"KV cache in {kv_type}: smaller and faster at long context, a small precision change")
    if k != max(1, g.n_expert_used):
        flags += experts_flags(g, k)
    if gpu_dense:
        flags += ["-ngl", "999"]
        if cpu_layers:
            flags += ["--n-cpu-moe", str(len(cpu_layers))]
    if mode == "streaming":
        flags += ["--no-repack"]
        notes.append("--no-repack: repacking copies weights into anonymous memory and defeats mmap "
                     "(the process is OOM-killed when the model is larger than RAM)")
    elif mode == "in-ram" and weights_gb < ram_cache:
        flags += ["--load-mode", "mmap+mlock"]

    return Placement(
        model=g.path, arch=g.arch, model_gb=round(weights_gb, 2), ctx=ctx, kv_gb=round(kv_gb, 2),
        gpu_dense=gpu_dense, gpu_expert_layers=len(gpu_layers), cpu_expert_layers=len(cpu_layers),
        ram_needed_gb=round(ram_needed, 2), ram_cache_gb=round(ram_cache, 2), pin_gb=round(pin_gb, 4),
        expert_hit_pinned=round(hit_pinned, 3), expert_hit_total=round(hit_total, 3), mode=mode,
        gb_per_token={"dense": round(dense_gb, 6), "experts_gpu": round(exp_gpu, 6),
                      "experts_cpu": round(exp_cpu, 6),
                      "from_disk": round(exp_cpu * (1 - hit_total) + dense_miss, 6)},
        est_tok_s=round(1 / total, 2), bottleneck=bottleneck, flags=flags, notes=notes,
    )


def _subset(g: GGUF, layers: list[int], keep_dense: bool = False) -> GGUF:
    """A view of ``g`` with only the experts of ``layers`` (and dense tensors if asked)."""
    keep = set(layers)
    ts = [t for t in g.tensors
          if (t.is_routed_expert and t.layer in keep) or (keep_dense and not t.is_routed_expert)]
    return GGUF(g.path, g.version, g.metadata, ts, g.files)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="localgiant.plan", description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("--imatrix", help="per-expert routing counts (llama-imatrix GGUF output)")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--kv", choices=sorted(KV_TYPES), default="f16")
    ap.add_argument("--ram-gb", type=float, help="override usable RAM")
    ap.add_argument("--vram-gb", type=float, help="override total VRAM")
    ap.add_argument("--gpu-bw", type=float, default=300.0, help="GPU memory bandwidth, GB/s")
    ap.add_argument("--measure-disk", action="store_true", help="measure the drive holding the model")
    ap.add_argument("--pin", choices=("none", "dense", "hot"), default="none",
                    help="what the residency manager locks in RAM (default: none)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    g = read_gguf(a.model)
    m = probe(a.model if a.measure_disk else None)
    hot = load_imatrix(a.imatrix) if a.imatrix else None
    p = plan(g, m, hot, a.ctx, a.kv, a.ram_gb, a.vram_gb, a.gpu_bw, pin=a.pin)
    if a.json:
        print(json.dumps(p.to_dict(), indent=2))
        return 0
    print(f"{os.path.basename(p.model)}  [{p.arch}]  {p.model_gb} GB, ctx {p.ctx} (KV {p.kv_gb} GB)")
    print(f"  mode: {p.mode}   GPU dense: {p.gpu_dense}   expert layers GPU/CPU: "
          f"{p.gpu_expert_layers}/{p.cpu_expert_layers}")
    print(f"  RAM for weights {p.ram_cache_gb} GB (wants {p.ram_needed_gb} GB); pin {p.pin_gb} GB; "
          f"expert hit pinned {p.expert_hit_pinned:.0%}, total {p.expert_hit_total:.0%}")
    print(f"  per token: {p.gb_per_token}")
    print(f"  estimate: ~{p.est_tok_s} tok/s (bottleneck: {p.bottleneck})")
    for n in p.notes:
        print(f"  - {n}")
    print("  llama-server " + " ".join(shlex.quote(x) for x in p.flags))
    return 0


if __name__ == "__main__":
    sys.exit(main())
