"""Residency manager: keep the bytes that matter in RAM, for an unmodified engine.

When a model is bigger than RAM, llama.cpp memory-maps the GGUF file and the
kernel's page cache decides what stays in memory. The kernel knows nothing
about the model: under pressure it can evict the attention weights that every
token needs, or the expert that half of all tokens use, to make room for a
cold expert read once.

This module fixes that from the outside, losslessly:

  1. it reads the GGUF layout (``localgiant.gguf``): exact byte ranges of every
     dense tensor and of every single routed expert;
  2. it ranks them: dense tensors first (read by every token), then experts by
     how often they are routed to (``localgiant.hotness``, from an imatrix);
  3. it maps the same file and ``mlock``s the chosen ranges, up to a RAM budget.

The page cache is shared, so the engine's own mmap now hits RAM for exactly
those pages. Nothing in the computation changes: same weights, same routing,
same output, token for token. Only *where the bytes wait* changes.

    python -m localgiant.residency pin model.gguf --imatrix my.imatrix.gguf --ram-gb 9
    python -m localgiant.residency plan model.gguf --imatrix my.imatrix.gguf --ram-gb 9
    python -m localgiant.residency status model.gguf     # what is resident right now

Needs permission to lock memory (root, CAP_IPC_LOCK, or a large ``ulimit -l``).
Without it, ``--soft`` keeps the ranges warm by re-touching them instead.
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import mmap
import os
import resource
import signal
import sys
import threading
import time
from dataclasses import dataclass, field

from localgiant.gguf import GGUF, read_gguf
from localgiant.hotness import Hotness, load_imatrix, uniform

PAGE = mmap.PAGESIZE
GB = 1e9

_libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
PROT_READ, MAP_SHARED, MADV_WILLNEED = 1, 1, 3
MAP_FAILED = ctypes.c_void_p(-1).value


@dataclass
class Item:
    kind: str            # "dense" | "expert"
    label: str
    ranges: list[tuple[str, int, int]]   # (file, offset, length)
    nbytes: int
    score: float         # expected reads per token (dense = 1.0 per tensor)


@dataclass
class Selection:
    items: list[Item]
    budget: int
    chosen_bytes: int = 0
    dense_bytes: int = 0
    expert_bytes: int = 0
    experts_total: int = 0
    experts_chosen: int = 0
    expected_expert_hit: float = 0.0   # share of per-token expert reads served from pinned RAM
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "budget_gb": round(self.budget / GB, 2), "pinned_gb": round(self.chosen_bytes / GB, 2),
            "dense_gb": round(self.dense_bytes / GB, 2), "experts_gb": round(self.expert_bytes / GB, 2),
            "experts_pinned": f"{self.experts_chosen}/{self.experts_total}",
            "expected_expert_hit": round(self.expected_expert_hit, 3), "notes": self.notes,
        }


def candidate_items(g: GGUF, hot: Hotness | None) -> list[Item]:
    """Everything worth pinning, scored by expected reads per decode step."""
    items: list[Item] = []
    for t in g.tensors:
        if t.kind in ("expert", "embedding"):
            continue  # embedding: one row per token; the page cache handles it
        items.append(Item("dense", t.name, [(t.file, t.offset, t.nbytes)], t.nbytes, 1.0))
    layers = g.moe_layers()
    if not layers:
        return items
    k = max(1, g.n_expert_used)
    hot = hot or uniform(layers, g.n_expert)
    for layer in layers:
        if layer not in hot.counts:
            hot.counts[layer] = [1.0] * g.n_expert
        freq = hot.freq(layer)
        nbytes = g.expert_bytes(layer)
        for e in range(g.n_expert):
            # P(expert e is among the k chosen for a token) ~= k * routed share
            p = min(1.0, k * freq[e])
            items.append(Item("expert", f"blk.{layer}.expert.{e}", g.expert_slices(layer, e), nbytes, p))
    return items


def select(g: GGUF, hot: Hotness | None, budget_bytes: int) -> Selection:
    """Greedy knapsack by reads-per-token per byte. Dense tensors (score 1, read every
    token) always come first; experts follow in order of routing frequency."""
    items = candidate_items(g, hot)
    sel = Selection([], budget_bytes)
    sel.experts_total = sum(1 for i in items if i.kind == "expert")
    order = sorted(items, key=lambda i: (i.kind != "dense", -i.score / max(i.nbytes, 1)))
    used = 0
    exp_reads_total = sum(i.score for i in items if i.kind == "expert") or 1.0
    exp_reads_hit = 0.0
    for it in order:
        if used + it.nbytes > budget_bytes:
            if it.kind == "dense":
                sel.notes.append(f"dense tensor {it.label} does not fit the budget; skipped")
            continue
        sel.items.append(it)
        used += it.nbytes
        if it.kind == "dense":
            sel.dense_bytes += it.nbytes
        else:
            sel.expert_bytes += it.nbytes
            sel.experts_chosen += 1
            exp_reads_hit += it.score
    sel.chosen_bytes = used
    sel.expected_expert_hit = exp_reads_hit / exp_reads_total
    return sel


def _merge(ranges: list[tuple[str, int, int]]) -> dict[str, list[tuple[int, int]]]:
    """Page-align and merge byte ranges per file -> {file: [(start, end)]}."""
    per: dict[str, list[tuple[int, int]]] = {}
    for f, off, n in ranges:
        a = off // PAGE * PAGE
        b = (off + n + PAGE - 1) // PAGE * PAGE
        per.setdefault(f, []).append((a, b))
    out = {}
    for f, rs in per.items():
        rs.sort()
        merged = [list(rs[0])]
        for a, b in rs[1:]:
            if a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        out[f] = [tuple(x) for x in merged]
    return out


class Pinner:
    """Maps each model file read-only and locks (or keeps warm) the selected ranges."""

    def __init__(self, ranges: dict[str, list[tuple[int, int]]], soft: bool = False):
        self.ranges, self.soft = ranges, soft
        self.maps: dict[str, tuple[int, int, int]] = {}   # file -> (fd, addr, size)
        self.locked = 0
        self.failed = 0
        self._stop = threading.Event()

    def _map(self, f: str) -> tuple[int, int]:
        if f not in self.maps:
            fd = os.open(f, os.O_RDONLY)
            size = os.fstat(fd).st_size
            addr = _libc.mmap(None, size, PROT_READ, MAP_SHARED, fd, 0)
            if addr in (None, MAP_FAILED):
                raise OSError(ctypes.get_errno(), f"mmap {f}")
            self.maps[f] = (fd, addr, size)
        _, addr, size = self.maps[f]
        return addr, size

    def pin(self, progress=None) -> None:
        if not self.soft:
            try:
                resource.setrlimit(resource.RLIMIT_MEMLOCK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
            except (ValueError, OSError):
                pass
        for f, rs in self.ranges.items():
            addr, size = self._map(f)
            for a, b in rs:
                b = min(b, size)
                _libc.madvise(addr + a, b - a, MADV_WILLNEED)
                if self.soft:
                    self._touch(addr + a, b - a)
                    self.locked += b - a
                elif _libc.mlock(addr + a, b - a) == 0:
                    self.locked += b - a
                else:
                    self.failed += b - a
                if progress:
                    progress(self.locked + self.failed)

    @staticmethod
    def _touch(addr: int, n: int) -> None:
        buf = (ctypes.c_char * n).from_address(addr)
        for off in range(0, n, PAGE):
            _ = buf[off]

    def keep_warm(self, interval: float = 20.0) -> None:
        """Soft mode: re-touch every range periodically so the kernel's LRU keeps it."""
        while not self._stop.wait(interval):
            for f, rs in self.ranges.items():
                addr, size = self._map(f)
                for a, b in rs:
                    self._touch(addr + a, min(b, size) - a)

    def close(self) -> None:
        self._stop.set()
        for fd, addr, size in self.maps.values():
            _libc.munmap(addr, size)
            os.close(fd)
        self.maps.clear()


def resident_fraction(path: str, ranges: list[tuple[int, int]]) -> float:
    """Share of the given (start, end) page ranges of ``path`` currently in the page cache."""
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        addr = _libc.mmap(None, size, PROT_READ, MAP_SHARED, fd, 0)
        if addr in (None, MAP_FAILED):
            raise OSError(ctypes.get_errno(), "mmap")
        try:
            total = res = 0
            for a, b in ranges:
                a = a // PAGE * PAGE
                b = min(size, b)
                n = (b - a + PAGE - 1) // PAGE
                if n <= 0:
                    continue
                vec = (ctypes.c_ubyte * n)()
                if _libc.mincore(addr + a, b - a, vec) != 0:
                    raise OSError(ctypes.get_errno(), "mincore")
                res += sum(v & 1 for v in vec)
                total += n
            return res / total if total else 0.0
        finally:
            _libc.munmap(addr, size)
    finally:
        os.close(fd)


def residency_report(g: GGUF, hot: Hotness | None = None, top_share: float = 0.1) -> dict:
    """What the page cache holds now: dense part, all experts, and the hottest experts."""
    dense = _merge([r for it in candidate_items(g, None) if it.kind == "dense" for r in it.ranges])
    experts = _merge([(t.file, t.offset, t.nbytes) for t in g.expert_tensors()])
    out = {
        "dense_resident": round(sum(resident_fraction(f, rs) * sum(b - a for a, b in rs)
                                    for f, rs in dense.items()) / max(1, sum(b - a for rs in dense.values() for a, b in rs)), 3),
        "experts_resident": round(sum(resident_fraction(f, rs) * sum(b - a for a, b in rs)
                                      for f, rs in experts.items()) / max(1, sum(b - a for rs in experts.values() for a, b in rs)), 3),
    }
    if hot is not None and g.moe_layers():
        n = max(1, int(g.n_expert * top_share))
        top = [r for layer in g.moe_layers() if layer in hot.counts
               for e in hot.ranking(layer)[:n] for r in g.expert_slices(layer, e)]
        m = _merge(top)
        tot = sum(b - a for rs in m.values() for a, b in rs)
        out[f"top{int(top_share * 100)}pct_experts_resident"] = round(
            sum(resident_fraction(f, rs) * sum(b - a for a, b in rs) for f, rs in m.items()) / max(1, tot), 3)
    return out


def _load_hot(path: str | None) -> Hotness | None:
    return load_imatrix(path) if path else None


def main(argv: list[str] | None = None) -> int:
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    ap = argparse.ArgumentParser(prog="localgiant.residency", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "pin"):
        p = sub.add_parser(name)
        p.add_argument("model")
        p.add_argument("--imatrix", help="GGUF imatrix with per-expert counts (localgiant.hotness)")
        p.add_argument("--ram-gb", type=float, required=True, help="RAM to pin")
        if name == "pin":
            p.add_argument("--soft", action="store_true", help="re-touch instead of mlock")
            p.add_argument("--status-file", help="write the pin result as JSON here")
    s = sub.add_parser("status")
    s.add_argument("model")
    s.add_argument("--imatrix")
    a = ap.parse_args(argv)

    g = read_gguf(a.model)
    hot = _load_hot(getattr(a, "imatrix", None))
    if a.cmd == "status":
        print(json.dumps(residency_report(g, hot), indent=2))
        return 0
    sel = select(g, hot, int(a.ram_gb * GB))
    if a.cmd == "plan":
        print(json.dumps(sel.to_dict(), indent=2))
        return 0

    ranges = _merge([r for it in sel.items for r in it.ranges])
    pinner = Pinner(ranges, soft=a.soft)
    t0 = time.time()
    pinner.pin()
    result = sel.to_dict() | {
        "locked_gb": round(pinner.locked / GB, 2), "lock_failed_gb": round(pinner.failed / GB, 2),
        "mode": "soft" if a.soft else "mlock", "seconds": round(time.time() - t0, 1), "pid": os.getpid(),
    }
    if pinner.failed and not a.soft:
        result["notes"].append("mlock refused for some ranges: run as root / raise `ulimit -l`, or use --soft")
    print(json.dumps(result), flush=True)
    if a.status_file:
        with open(a.status_file, "w") as f:
            json.dump(result, f)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    if a.soft:
        threading.Thread(target=pinner.keep_warm, daemon=True).start()
    stop.wait()
    pinner.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
