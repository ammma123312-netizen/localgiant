"""One command: probe this machine, plan the placement, pin the hot bytes, start llama-server.

    python -m localgiant serve model.gguf
    python -m localgiant serve model.gguf --imatrix my.imatrix.gguf --ctx 16384
    python -m localgiant serve model.gguf --dry-run        # print the plan and command only

Then point any OpenAI-compatible client (the bundled app, LiteLLM router, curl) at
http://127.0.0.1:8080/v1. Works the same on a laptop, a desktop or any rented server:
nothing here depends on a hosted service.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time

from localgiant.gguf import read_gguf
from localgiant.hotness import load_imatrix
from localgiant.hw import probe
from localgiant.plan import KV_TYPES, plan

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_server(explicit: str | None) -> str | None:
    for c in (explicit, os.environ.get("LLAMA_SERVER"), shutil.which("llama-server"),
              os.path.expanduser("~/llama.cpp/build/bin/llama-server")):
        if c and os.path.exists(c):
            return c
    return None


def want_shim(choice: str, mode: str, model: str) -> bool:
    """Measured (8 GB, Qwen3.6-35B-A3B): the shim alone cut disk reads per token by 31%.
    With the drive already at 32 KB (`localgiant tune`) the doubled window is the better one."""
    if choice == "off" or not sys.platform.startswith("linux"):
        return False
    if choice == "on":
        return True
    if mode != "streaming":
        return False
    from localgiant.tune import RECOMMENDED_KB, read_ahead_file
    try:
        ra = read_ahead_file(model)
        return ra is None or int(open(ra).read()) > RECOMMENDED_KB
    except OSError:
        return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="localgiant serve", description=__doc__.split("\n\n")[0])
    ap.add_argument("model", help="GGUF file (first part if split)")
    ap.add_argument("--imatrix", help="expert usage profile (llama-imatrix GGUF output)")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--kv", choices=sorted(KV_TYPES), default="f16")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--server", help="path to llama-server (default: $LLAMA_SERVER or PATH)")
    ap.add_argument("--ram-gb", type=float, help="override usable RAM")
    ap.add_argument("--vram-gb", type=float, help="override VRAM")
    ap.add_argument("--pin", choices=("none", "dense", "hot"), default="none",
                    help="residency manager: lock the dense weights (every token reads them), or dense + "
                         "hot experts (needs --imatrix). Default none: the page cache decides")
    ap.add_argument("--soft-pin", action="store_true", help="keep pages warm instead of mlock")
    ap.add_argument("--readahead-shim", choices=("auto", "on", "off"), default="auto",
                    help="LD_PRELOAD lg_readahead.so so llama.cpp does not double the model file's "
                         "read-ahead (no root needed; auto = when streaming and the drive's read-ahead "
                         "was not lowered with `localgiant tune`)")
    ap.add_argument("--mtp", metavar="HEAD.gguf",
                    help="speculative decoding with the model's MTP head (opt-in). Measured with the model in "
                         "RAM: +47%% on code, -4..-13%% on prose; streaming from disk: -19%%. Same quality, but "
                         "batched verification can change the exact text")
    ap.add_argument("--experts", type=int, metavar="N",
                    help="LOSSY, opt-in: route each token to N experts instead of the model's own count. "
                         "Fewer experts = fewer bytes per token = faster when streaming; quality drops "
                         "(measured numbers in docs/localgiant/REPORT.md)")
    ap.add_argument("--measure-disk", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("extra", nargs="*", help="extra llama-server flags (after --)")
    a = ap.parse_args(argv)

    g = read_gguf(a.model)
    m = probe(a.model if a.measure_disk else None)
    hot = load_imatrix(a.imatrix) if a.imatrix else None
    if a.pin == "hot" and hot is None:
        ap.error("--pin hot needs --imatrix")
    p = plan(g, m, hot, a.ctx, a.kv, a.ram_gb, a.vram_gb, pin=a.pin, experts=a.experts)
    if a.experts:
        print(f"warning: --experts {a.experts} is LOSSY (the model was trained with "
              f"{g.n_expert_used}); answers will differ and quality drops", file=sys.stderr)
    server = find_server(a.server)
    spec = []
    if a.mtp:
        spec = ["--spec-type", "draft-mtp", "-md", a.mtp]
        if p.mode == "streaming":
            print("warning: --mtp while streaming from disk was 19% slower in our measurement "
                  "(verification reads extra experts); it pays off when the model fits in RAM", file=sys.stderr)
    cmd = [server or "llama-server"] + p.flags + spec + ["--host", a.host, "--port", str(a.port)] + a.extra
    pin = p.mode == "streaming" and p.pin_gb > 0
    pin_cmd = [sys.executable, "-m", "localgiant.residency", "pin", a.model, "--ram-gb", f"{p.pin_gb + 0.005:.3f}"]
    if a.pin == "hot":
        pin_cmd += ["--imatrix", a.imatrix]
    if a.soft_pin:
        pin_cmd.append("--soft")

    env = None
    shim = want_shim(a.readahead_shim, p.mode, a.model)
    if shim:
        from localgiant.native import shim_path
        try:
            so = shim_path()
            pre = os.environ.get("LD_PRELOAD")
            env = dict(os.environ, LD_PRELOAD=f"{so}:{pre}" if pre else so, LG_FADVISE="normal")
            print(f"read-ahead shim: {so} (llama.cpp's SEQUENTIAL hint on the model -> NORMAL)")
        except Exception as ex:  # no compiler: run without it
            print(f"read-ahead shim unavailable ({ex}); continuing without it", file=sys.stderr)

    print(json.dumps({k: v for k, v in p.to_dict().items() if k != "flags"}, indent=2))
    if pin:
        print("pin:   " + " ".join(shlex.quote(x) for x in pin_cmd))
    prefix = f"LD_PRELOAD={shlex.quote(env['LD_PRELOAD'])} LG_FADVISE=normal " if env else ""
    print("serve: " + prefix + " ".join(shlex.quote(x) for x in cmd))
    if a.dry_run:
        return 0
    if server is None:
        print("llama-server not found: build llama.cpp (scripts/localgiant/install.sh) or pass --server",
              file=sys.stderr)
        return 2

    procs: list[subprocess.Popen] = []
    try:
        if pin:
            pinner = subprocess.Popen(pin_cmd, stdout=subprocess.PIPE, text=True, cwd=HERE)
            procs.append(pinner)
            line = pinner.stdout.readline()
            print("pinned: " + line.strip(), flush=True)
        srv = subprocess.Popen(cmd, env=env)
        procs.append(srv)
        stop = {"flag": False}

        def _stop(*_):
            stop["flag"] = True

        signal.signal(signal.SIGTERM, _stop)
        signal.signal(signal.SIGINT, _stop)
        while not stop["flag"] and srv.poll() is None:
            time.sleep(0.5)
        return srv.returncode or 0
    finally:
        for pr in reversed(procs):
            if pr.poll() is None:
                pr.send_signal(signal.SIGTERM)
                try:
                    pr.wait(20)
                except subprocess.TimeoutExpired:
                    pr.kill()


if __name__ == "__main__":
    sys.exit(main())
