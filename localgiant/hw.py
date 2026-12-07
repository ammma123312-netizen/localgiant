"""Hardware probe: the few numbers that decide how fast a big model can run here.

  * RAM: total, available now, and the cgroup limit (containers lie in /proc/meminfo);
  * GPUs: VRAM per device (nvidia-smi / rocm-smi when present);
  * CPU: cores and the SIMD/matrix extensions llama.cpp kernels use;
  * memory bandwidth: a short streaming copy (numpy if installed);
  * storage: how fast *missing weights* arrive. Measured the way an engine
    actually reads them: random ~1 MB chunks faulted in through mmap (that is
    what happens on an expert miss), plus large O_DIRECT reads for the ceiling.

    python -m localgiant.hw                       # quick probe, no disk test
    python -m localgiant.hw --disk model.gguf     # + measure the drive holding the model
"""
from __future__ import annotations

import argparse
import ctypes
import json
import mmap
import os
import random
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field

GB = 1e9


@dataclass
class GPU:
    name: str
    vram_gb: float
    vendor: str


@dataclass
class Machine:
    cpu: str = ""
    cores: int = 1
    threads: int = 1
    flags: list[str] = field(default_factory=list)
    ram_total_gb: float = 0.0
    ram_available_gb: float = 0.0
    cgroup_limit_gb: float | None = None
    gpus: list[GPU] = field(default_factory=list)
    mem_bw_gbs: float | None = None
    disk_fault_gbs: float | None = None     # mmap page-fault streaming, random 1 MB chunks
    disk_direct_gbs: float | None = None    # O_DIRECT 8 MB reads (drive ceiling)
    read_ahead_kb: int | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def vram_gb(self) -> float:
        return sum(g.vram_gb for g in self.gpus)

    @property
    def usable_ram_gb(self) -> float:
        avail = self.ram_available_gb
        if self.cgroup_limit_gb:
            avail = min(avail, self.cgroup_limit_gb)
        return avail

    def to_dict(self) -> dict:
        d = asdict(self)
        d["vram_gb"] = self.vram_gb
        d["usable_ram_gb"] = round(self.usable_ram_gb, 2)
        return d


def _meminfo() -> dict[str, float]:
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                out[k] = float(v.split()[0]) * 1024 / GB
    except OSError:
        pass
    return out


def _cgroup_paths() -> list[str]:
    """memory-limit files of this process's own cgroup (v2 and v1), then the root ones."""
    paths = []
    try:
        for line in open("/proc/self/cgroup"):
            _, ctrl, path = line.strip().split(":", 2)
            if ctrl == "":
                paths.append(f"/sys/fs/cgroup{path}/memory.max")
            elif "memory" in ctrl.split(","):
                paths.append(f"/sys/fs/cgroup/memory{path}/memory.limit_in_bytes")
    except (OSError, ValueError):
        pass
    return paths + ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"]


def _cgroup_limit() -> float | None:
    for p in _cgroup_paths():
        try:
            raw = open(p).read().strip()
        except OSError:
            continue
        if raw.isdigit() and int(raw) < 1 << 60:
            return int(raw) / GB
    return None


def _cpu() -> tuple[str, int, int, list[str]]:
    name, flags, cores = "", [], set()
    try:
        with open("/proc/cpuinfo") as f:
            text = f.read()
        m = re.search(r"model name\s*:\s*(.+)", text)
        name = m.group(1).strip() if m else ""
        m = re.search(r"^flags\s*:\s*(.+)$", text, re.M)
        all_flags = set(m.group(1).split()) if m else set()
        keep = ("avx2", "avx512f", "avx512_vnni", "avx512_bf16", "amx_tile", "amx_int8", "amx_bf16", "fma", "f16c")
        flags = [x for x in keep if x in all_flags]
        for blk in text.split("\n\n"):
            pid = re.search(r"physical id\s*:\s*(\d+)", blk)
            cid = re.search(r"core id\s*:\s*(\d+)", blk)
            if pid and cid:
                cores.add((pid.group(1), cid.group(1)))
    except OSError:
        pass
    threads = os.cpu_count() or 1
    return name, len(cores) or threads, threads, flags


def _gpus() -> list[GPU]:
    gpus: list[GPU] = []
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout
            for line in out.strip().splitlines():
                n, mib = line.rsplit(",", 1)
                gpus.append(GPU(n.strip(), float(mib) * 1048576 / GB, "nvidia"))
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    if not gpus and shutil.which("rocm-smi"):
        try:
            out = subprocess.run(["rocm-smi", "--showmeminfo", "vram", "--json"],
                                 capture_output=True, text=True, timeout=10).stdout
            for card, info in json.loads(out).items():
                total = next((v for k, v in info.items() if "Total Memory" in k), None)
                if total:
                    gpus.append(GPU(card, float(total) / GB, "amd"))
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    return gpus


def mem_bandwidth(seconds: float = 1.0) -> float | None:
    """Streaming copy bandwidth (read + write counted), GB/s. None without numpy."""
    try:
        import numpy as np
    except ImportError:
        return None
    a = np.ones(64 * 1024 * 1024 // 8)  # 512 MB of float64... keep it modest: 512 MB
    b = np.empty_like(a)
    np.copyto(b, a)
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        np.copyto(b, a)
        n += 1
    dt = time.perf_counter() - t0
    return round(2 * a.nbytes * n / dt / GB, 1)


def _drop_file_cache(fd: int, offset: int, length: int) -> None:
    try:
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


def disk_fault_bandwidth(path: str, chunk: int = 1 << 20, n: int = 256, seed: int = 0) -> float:
    """Read ``n`` random ``chunk``-sized pieces of ``path`` by touching an mmap, like an
    engine faulting in a missing expert. Evicts those ranges from the page cache
    first (posix_fadvise DONTNEED) so the number reflects the drive."""
    size = os.path.getsize(path)
    rnd = random.Random(seed)
    page = mmap.PAGESIZE
    offs = sorted(rnd.randrange(0, max(1, size - chunk)) // page * page for _ in range(n))
    fd = os.open(path, os.O_RDONLY)
    try:
        for o in offs:
            _drop_file_cache(fd, o, chunk)
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        try:
            rnd.shuffle(offs)
            t0 = time.perf_counter()
            s = 0
            for o in offs:
                for p in range(o, o + chunk, page):
                    s += mm[p]
            dt = time.perf_counter() - t0
        finally:
            mm.close()
    finally:
        os.close(fd)
    return round(n * chunk / dt / GB, 3)


def disk_direct_bandwidth(path: str, chunk: int = 8 << 20, n: int = 64, seed: int = 1) -> float | None:
    """O_DIRECT reads of 8 MB at random offsets: the drive's ceiling for big sequential reads."""
    if not hasattr(os, "O_DIRECT"):
        return None
    size = os.path.getsize(path)
    rnd = random.Random(seed)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    except OSError:
        return None
    try:
        buf = mmap.mmap(-1, chunk)  # page-aligned buffer
        t0 = time.perf_counter()
        total = 0
        for _ in range(n):
            o = rnd.randrange(0, max(1, size - chunk)) // 4096 * 4096
            total += os.preadv(fd, [buf], o)
        dt = time.perf_counter() - t0
        buf.close()
        return round(total / dt / GB, 3)
    except OSError:
        return None
    finally:
        os.close(fd)


def _read_ahead_kb(path: str) -> int | None:
    try:
        dev = os.stat(path).st_dev
        major, minor = os.major(dev), os.minor(dev)
        base = f"/sys/dev/block/{major}:{minor}"
        for p in (f"{base}/queue/read_ahead_kb", f"{base}/../queue/read_ahead_kb", f"{base}/bdi/read_ahead_kb"):
            if os.path.exists(p):
                return int(open(p).read())
    except (OSError, ValueError):
        pass
    return None


def probe(disk_path: str | None = None, bandwidth: bool = True) -> Machine:
    mi = _meminfo()
    name, cores, threads, flags = _cpu()
    m = Machine(cpu=name, cores=cores, threads=threads, flags=flags,
                ram_total_gb=round(mi.get("MemTotal", 0), 2),
                ram_available_gb=round(mi.get("MemAvailable", 0), 2),
                cgroup_limit_gb=_cgroup_limit(), gpus=_gpus())
    if bandwidth:
        m.mem_bw_gbs = mem_bandwidth()
    if disk_path:
        m.disk_fault_gbs = disk_fault_bandwidth(disk_path)
        m.disk_direct_gbs = disk_direct_bandwidth(disk_path)
        m.read_ahead_kb = _read_ahead_kb(disk_path)
        if m.read_ahead_kb is not None and m.read_ahead_kb > 32:
            m.notes.append(f"read_ahead_kb={m.read_ahead_kb} on the model's drive: each page fault also reads "
                           f"~{m.read_ahead_kb} KB around it, mostly neighbouring experts nobody asked for. "
                           "Measured: 32 KB cut disk reads per token by 41% (1024 KB: 5x more). "
                           "`sudo python -m localgiant tune MODEL --apply`")
    return m


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="localgiant.hw", description=__doc__.split("\n\n")[0])
    ap.add_argument("--disk", metavar="FILE", help="measure the drive by reading this (large) file")
    ap.add_argument("--no-bandwidth", action="store_true")
    a = ap.parse_args(argv)
    print(json.dumps(probe(a.disk, not a.no_bandwidth).to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
