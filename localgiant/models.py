"""Pick a model that suits THIS machine, then download it.

    python -m localgiant pick                 # rank the catalog for this machine
    python -m localgiant pick --ram-gb 16     # ... as if it had 16 GB
    python -m localgiant pull qwen3.6-35b     # download (resumes, verifies sizes)

``pick`` does not guess from parameter counts: it fetches only the GGUF *header* of every
candidate with HTTP range requests (a few MB out of tens or hundreds of GB), reads the real
tensor layout (dense bytes, expert bytes, KV per token) and runs the same planner as
``localgiant plan`` against this machine. Headers are cached in ~/.cache/localgiant/headers.

The catalog lists files that exist on Hugging Face (checked 2026-12-07). Any other GGUF works
too: ``pull REPO FILE...`` or ``pick --extra REPO:FILE``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from dataclasses import dataclass

from localgiant.gguf import GGUF, from_parts, parse_header

HF = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
UA = "localgiant/0.1"


@dataclass(frozen=True)
class Entry:
    id: str
    repo: str
    files: tuple[str, ...]       # all parts of a split model, in order
    note: str = ""


CATALOG: list[Entry] = [
    Entry("gpt-oss-20b", "ggml-org/gpt-oss-20b-GGUF", ("gpt-oss-20b-MXFP4.gguf",),
          "21B, 3.6B active. Fits most machines entirely in RAM."),
    Entry("qwen3.6-35b-iq2", "unsloth/Qwen3.6-35B-A3B-GGUF", ("Qwen3.6-35B-A3B-UD-IQ2_M.gguf",),
          "35B, 3B active, 2-bit: for 8 GB machines that want it all in RAM (lower quality)."),
    Entry("qwen3.6-35b", "ggml-org/Qwen3.6-35B-A3B-GGUF", ("Qwen3.6-35B-A3B-Q4_K_M.gguf",),
          "35B, 3B active, 4-bit: the file all LocalGiant measurements use (3.8-4.0 tok/s with 8 GB RAM)."),
    Entry("qwen3.6-35b-mtp-head", "ggml-org/Qwen3.6-35B-A3B-GGUF", ("mtp-Qwen3.6-35B-A3B-Q4_0.gguf",),
          "MTP head for `serve --mtp` (not a model by itself; skipped by pick)."),
    Entry("qwen3.6-35b-q2x", "hyperionaidev/Qwen3.6-35B-A3B-phone-GGUF", ("q36-q2-full.gguf",),
          "35B, 3B active: smolmaxxing's mix (non-expert Q4_K, experts Q2_K_S imatrix, 12.3 GB). Stock llama.cpp."),
    Entry("qwen3-next-80b-q2x", "hyperionaidev/Qwen3-Next-80B-A3B-phone-GGUF",
          tuple(f"q3n-q2-full-0000{i}-of-00002.gguf" for i in (1, 2)),
          "80B, 3B active: smolmaxxing's mix (non-expert Q4_K, experts Q2_K_S, 27.6 GB). Stock llama.cpp."),
    Entry("gpt-oss-120b", "ggml-org/gpt-oss-120b-GGUF", ("gpt-oss-120b-MXFP4.gguf",),
          "117B, 5.1B active."),
    Entry("qwen3.5-122b", "unsloth/Qwen3.5-122B-A10B-GGUF", ("Qwen3.5-122B-A10B-UD-IQ3_XXS.gguf",),
          "122B, 10B active, 3-bit."),
    Entry("qwen3.5-397b", "unsloth/Qwen3.5-397B-A17B-GGUF",
          tuple(f"UD-IQ2_M/Qwen3.5-397B-A17B-UD-IQ2_M-0000{i}-of-00004.gguf" for i in range(1, 5)),
          "397B, 17B active, 2-bit. Needs a fast NVMe and patience."),
    Entry("qwen3.8-flash-next", "ggml-org/Qwen3.8-Flash-Next-GGUF",
          tuple(f"Qwen3.8-Flash-Next-Q2_K-0000{i}-of-00002.gguf" for i in (1, 2)),
          "~160B, ~3B active (512 tiny experts, top-10), 2-bit experts. Few bytes per token for its size."),
    Entry("mimo-v2.6-flash", "ggml-org/MiMo-V2.6-Flash-RL-GGUF",
          tuple(f"MiMo-V2.6-Flash-RL-Q2_K-0000{i}-of-00002.gguf" for i in (1, 2)),
          "~310B, ~15B active (256 experts, top-8), 2-bit gate/up + MXFP4 down. 200B+ class for 16 GB."),
    Entry("deepseek-v4.1-flash", "unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
          tuple(f"UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-0000{i}-of-00005.gguf" for i in range(1, 6)),
          "763B MoE, 1-bit dynamic quant (250 GB). The giant tier."),
]


def url(repo: str, path: str) -> str:
    return f"{HF}/{repo}/resolve/main/{path}"


def _headers(extra: dict | None = None) -> dict:
    h = {"User-Agent": UA}
    tok = os.environ.get("HF_TOKEN")
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    h.update(extra or {})
    return h


def cache_dir(*sub: str) -> str:
    d = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "localgiant", *sub)
    os.makedirs(d, exist_ok=True)
    return d


class RemoteFile:
    """Read-only, sequential file over HTTP range requests, with an on-disk prefix cache.
    Only the bytes actually read (the header) are fetched."""

    def __init__(self, repo: str, path: str, chunk: int = 4 << 20):
        self.u = url(repo, path)
        self.chunk = chunk
        self.pos = 0
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", f"{repo}__{path}")
        self.cache = os.path.join(cache_dir("headers"), safe)
        self.buf = open(self.cache, "rb").read() if os.path.exists(self.cache) else b""
        meta = self.cache + ".size"
        self.size = int(open(meta).read()) if os.path.exists(meta) else None

    def _fetch(self, end: int) -> None:
        start = len(self.buf)
        end = max(end, start + self.chunk)
        req = urllib.request.Request(self.u, headers=_headers({"Range": f"bytes={start}-{end - 1}"}))
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
            cr = r.headers.get("Content-Range", "")
        if r.status != 206 or not cr:
            raise OSError(f"{self.u}: server ignored the range request")
        self.size = int(cr.rsplit("/", 1)[1])
        open(self.cache + ".size", "w").write(str(self.size))
        self.buf += data
        with open(self.cache, "ab") as f:
            f.write(data)

    def read(self, n: int) -> bytes:
        if self.pos + n > len(self.buf):
            self._fetch(self.pos + n)
        b = self.buf[self.pos:self.pos + n]
        self.pos += len(b)
        return b

    def tell(self) -> int:
        return self.pos


def remote_gguf(repo: str, files: tuple[str, ...]) -> GGUF:
    parsed, sizes = [], []
    for p in files:
        rf = RemoteFile(repo, p)
        if rf.size is None:
            rf._fetch(rf.chunk)
        parsed.append(parse_header(rf, rf.size, p))
        sizes.append(rf.size)
    return from_parts(files[0], parsed, list(files))


def total_size(repo: str, files: tuple[str, ...]) -> int:
    s = 0
    for p in files:
        rf = RemoteFile(repo, p)
        if rf.size is None:
            rf._fetch(rf.chunk)
        s += rf.size
    return s


# ---- pick ----------------------------------------------------------------------

def rank(machine, entries: list[Entry], ram_gb: float | None, vram_gb: float | None,
         disk_free_gb: float | None, ctx: int, experts: int | None = None,
         disk_gbs: float | None = None) -> list[dict]:
    from localgiant.plan import plan
    rows = []
    for e in entries:
        try:
            g = remote_gguf(e.repo, e.files)
        except Exception as ex:  # network, gated repo, renamed file
            rows.append({"id": e.id, "error": str(ex)[:200]})
            continue
        p = plan(g, machine, None, ctx, "f16", ram_gb, vram_gb, experts=experts, disk_gbs=disk_gbs).to_dict()
        size_gb = g.total_bytes / 1e9
        fits_disk = disk_free_gb is None or size_gb <= disk_free_gb
        rows.append({"id": e.id, "size_gb": round(size_gb, 1), "mode": p["mode"],
                     "est_tok_s": p["est_tok_s"], "disk_gb_per_token": p["gb_per_token"]["from_disk"],
                     "fits_disk": fits_disk, "params": g.metadata.get("general.size_label"),
                     "note": e.note})
    return rows


def verdict(r: dict) -> str:
    if "error" in r:
        return "unavailable"
    if not r["fits_disk"]:
        return "not enough disk"
    t = r["est_tok_s"]
    return "chat" if t >= 5 else "usable" if t >= 2 else "slow (batch jobs)" if t >= 0.5 else "too slow"


def pick_main(argv: list[str]) -> int:
    from localgiant.hw import probe
    ap = argparse.ArgumentParser(prog="localgiant pick", description="rank models for this machine")
    ap.add_argument("--ram-gb", type=float)
    ap.add_argument("--vram-gb", type=float)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--dir", default=os.path.expanduser("~/models"), help="where models go (disk check)")
    ap.add_argument("--extra", action="append", default=[], help="REPO:FILE[,FILE...] to compare too")
    ap.add_argument("--disk-gbs", type=float,
                    help="assume this SSD read speed in GB/s (default: measured, else 1). Use it to size "
                         "hardware: a PCIe 4 NVMe reads ~2-4 GB/s through page faults, SATA ~0.5")
    ap.add_argument("--experts", type=int, help="LOSSY: rank as if every model used N experts per token")
    ap.add_argument("--measure-disk", action="store_true", help="measure this machine's SSD first")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    m = probe(a.dir if a.measure_disk else None)
    entries = [e for e in CATALOG if not e.id.endswith("-head")]
    for x in a.extra:
        repo, files = x.split(":", 1)
        entries.append(Entry(files.split(",")[0], repo, tuple(files.split(","))))
    os.makedirs(a.dir, exist_ok=True)
    st = os.statvfs(a.dir)
    free = st.f_bavail * st.f_frsize / 1e9
    rows = rank(m, entries, a.ram_gb, a.vram_gb, free, a.ctx, a.experts, a.disk_gbs)
    for r in rows:
        r["verdict"] = verdict(r)
    if a.json:
        print(json.dumps(rows, indent=2))
        return 0
    ram = a.ram_gb or m.usable_ram_gb
    print(f"machine: {ram:.1f} GB usable RAM, {a.vram_gb if a.vram_gb is not None else m.vram_gb:.1f} GB VRAM, "
          f"{free:.0f} GB free in {a.dir}  (estimated speeds: measured runs landed within -20%..+65% of them)\n")
    print(f"{'model':22} {'size':>8} {'mode':>10} {'tok/s':>6} {'disk/token':>11}  verdict")
    for r in rows:
        if "error" in r:
            print(f"{r['id']:22} {'':>8} {'':>10} {'':>6} {'':>11}  unavailable: {r['error'][:60]}")
            continue
        print(f"{r['id']:22} {r['size_gb']:>6.1f}GB {r['mode']:>10} {r['est_tok_s']:>6.2f} "
              f"{r['disk_gb_per_token']:>9.3f}GB  {r['verdict']}")
    good = [r for r in rows if r.get("verdict") in ("chat", "usable")]
    if good:
        best = max(good, key=lambda r: r["size_gb"])
        print(f"\nlargest model that is still usable here: {best['id']}"
              f"\n  python -m localgiant pull {best['id']}")
    return 0


# ---- pull ----------------------------------------------------------------------

def download(repo: str, path: str, dest_dir: str, quiet: bool = False) -> str:
    """Resumable download; the result is verified against the server's size."""
    dest = os.path.join(dest_dir, os.path.basename(path))
    part = dest + ".part"
    rf = RemoteFile(repo, path)
    if rf.size is None:
        rf._fetch(rf.chunk)
    size = rf.size
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        return dest
    have = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(url(repo, path), headers=_headers({"Range": f"bytes={have}-"}))
    t0, last = time.time(), 0.0
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab") as f:
        if r.status != 206 and have:
            f.truncate(0)
            have = 0
        done = have
        while True:
            b = r.read(8 << 20)
            if not b:
                break
            f.write(b)
            done += len(b)
            now = time.time()
            if not quiet and now - last > 2:
                rate = (done - have) / max(now - t0, 1e-6) / 1e6
                print(f"\r  {os.path.basename(path)}: {done / 1e9:.1f}/{size / 1e9:.1f} GB  {rate:.0f} MB/s",
                      end="", flush=True)
                last = now
    if os.path.getsize(part) != size:
        raise OSError(f"{path}: got {os.path.getsize(part)} bytes, expected {size}; run pull again to resume")
    os.replace(part, dest)
    if not quiet:
        print(f"\r  {os.path.basename(path)}: done ({size / 1e9:.1f} GB)" + " " * 20)
    return dest


def pull_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="localgiant pull", description="download a catalog model (resumable)")
    ap.add_argument("model", help="catalog id (see `pick`) or a Hugging Face repo")
    ap.add_argument("files", nargs="*", help="files in the repo, when MODEL is a repo")
    ap.add_argument("--dir", default=os.path.expanduser("~/models"))
    a = ap.parse_args(argv)
    by_id = {e.id: e for e in CATALOG}
    if a.model in by_id:
        e = by_id[a.model]
    elif a.files:
        e = Entry(a.model, a.model, tuple(a.files))
    else:
        ap.error(f"unknown model {a.model!r}; catalog: {', '.join(by_id)} (or give REPO FILE...)")
    os.makedirs(a.dir, exist_ok=True)
    need = total_size(e.repo, e.files)
    st = os.statvfs(a.dir)
    if need > st.f_bavail * st.f_frsize:
        print(f"not enough disk in {a.dir}: need {need / 1e9:.1f} GB", file=sys.stderr)
        return 1
    paths = [download(e.repo, f, a.dir) for f in e.files]
    print(f"\nready: {paths[0]}\n  python -m localgiant serve {paths[0]}")
    return 0
