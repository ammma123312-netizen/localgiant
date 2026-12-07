"""Reproducible speed experiments for a model that is bigger than RAM.

Emulates a smaller computer with a memory cgroup (the limit covers the engine,
its page cache and the pinner, exactly like physical RAM would), drops the
page cache, then runs llama-server on fixed prompts with greedy decoding and
records decode speed, prompt speed, bytes read from storage, and the generated
text (identical text across arms = the change was lossless).

Arms (``name[@option...]``):
  base      llama.cpp alone (mmap, --no-repack)
  pin       + residency manager pinning dense weights and hot experts (needs --imatrix)
  pin-dense + residency manager pinning dense weights only (isolates the profile's value)
  options:  @t8      llama.cpp threads (here 8)
            @ra1024  read_ahead_kb of the drive holding the model (restored afterwards)
            @im=PATH a different imatrix for this arm
            @fadv=normal|random  load native/lg_readahead.so (LD_PRELOAD) so llama.cpp's
                     POSIX_FADV_SEQUENTIAL on the model becomes NORMAL or RANDOM (no root)
            @spec=TYPE  llama.cpp speculative decoding (draft-mtp, ngram-mod, ...)
            @md=PATH    draft / MTP-head model for @spec   @dmax=N  most draft tokens per step
            @experts=N  LOSSY: route each token to N experts (--override-kv ...expert_used_count)

``--pressure-gb X`` runs another program inside the same memory limit before every prompt
(it touches X GB of memory and exits), like opening a browser between two questions: it
pushes the model's pages out, and the next answer has to fetch them again.

Each prompt is measured twice: a 1-token request (prompt processing alone), then the
same request with the full token budget (the prompt is reused from llama-server's cache,
so this one measures generation alone). Storage bytes are recorded for both.

Needs root (cgroup v1/v2 memory controller and /proc/sys/vm/drop_caches).

    sudo python -m localgiant.bench --server ./llama-server --model m.gguf \\
        --imatrix m.imatrix.gguf --ram-gb 8 --arms base,pin-dense,pin --out results.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

from localgiant.gguf import read_gguf
from localgiant.hotness import load_imatrix
from localgiant.residency import select

PROMPTS = [
    ("ar", "اشرح باختصار لماذا تعمل نماذج خليط الخبراء بسرعة على الحواسيب الشخصية."),
    ("en", "Explain in four sentences how a hash map handles collisions."),
    ("code", "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring."),
]
WARMUP = "Hello! Reply with one short sentence."


_PRESSURE = (
    "import sys, mmap\n"
    "n = int(sys.argv[1])\n"
    "m = mmap.mmap(-1, n)\n"
    "for i in range(0, n, mmap.PAGESIZE): m[i] = 1\n"
)


class Cgroup:
    """A memory-limited cgroup (v2 if mounted unified, else v1)."""

    def __init__(self, name: str, limit_bytes: int):
        self.v2 = os.path.exists("/sys/fs/cgroup/cgroup.controllers")
        base = "/sys/fs/cgroup" if self.v2 else "/sys/fs/cgroup/memory"
        self.path = os.path.join(base, name)
        os.makedirs(self.path, exist_ok=True)
        limit_file = "memory.max" if self.v2 else "memory.limit_in_bytes"
        with open(os.path.join(self.path, limit_file), "w") as f:
            f.write(str(limit_bytes))
        if not self.v2:
            try:
                with open(os.path.join(self.path, "memory.swappiness"), "w") as f:
                    f.write("0")
            except OSError:
                pass

    def wrap(self, argv: list[str]) -> list[str]:
        """argv that joins this cgroup, then execs the command."""
        return ["sh", "-c", f'echo $$ > {self.path}/cgroup.procs && exec "$@"', "cg"] + argv

    def peak(self) -> int | None:
        for f in ("memory.peak", "memory.max_usage_in_bytes"):
            p = os.path.join(self.path, f)
            if os.path.exists(p):
                return int(open(p).read().strip())
        return None

    def remove(self) -> None:
        for _ in range(50):
            try:
                os.rmdir(self.path)
                return
            except OSError:
                time.sleep(0.2)


def drop_caches() -> None:
    os.sync()
    with open("/proc/sys/vm/drop_caches", "w") as f:
        f.write("3")


def _post(url: str, body: dict, timeout: float = 3600) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _wait_ready(port: int, proc: subprocess.Popen, timeout: float = 1800) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1)
    raise TimeoutError("llama-server did not become ready")


def _read_bytes(pid: int) -> int:
    try:
        for line in open(f"/proc/{pid}/io"):
            if line.startswith("read_bytes:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def _ra_path(model: str) -> str | None:
    dev = os.stat(model).st_dev
    for p in (f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}/queue/read_ahead_kb",
              f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}/../queue/read_ahead_kb"):
        if os.path.exists(p):
            return p
    return None


def log_name(arm_spec: str) -> str:
    """A file name for an arm's log: options joined by _, paths reduced to their basename."""
    parts = [x.split("=", 1)[0] + "=" + os.path.basename(x.split("=", 1)[1]) if "=" in x else x
             for x in arm_spec.split("@")]
    return re.sub(r"[^A-Za-z0-9._=-]", "_", "_".join(parts))


def parse_arm(arm: str) -> tuple[str, dict]:
    name, *opts = arm.split("@")
    o: dict = {}
    for x in opts:
        if x.startswith("t") and x[1:].isdigit():
            o["threads"] = int(x[1:])
        elif x.startswith("ra") and x[2:].isdigit():
            o["read_ahead_kb"] = int(x[2:])
        elif x.startswith("im="):
            o["imatrix"] = x[3:]
        elif x.startswith("spec="):
            o["spec"] = x[5:]
        elif x.startswith("md="):
            o["draft_model"] = x[3:]
        elif x.startswith("dmax=") and x[5:].isdigit():
            o["draft_max"] = int(x[5:])
        elif x.startswith("experts=") and x[8:].isdigit():
            o["experts"] = int(x[8:])
        elif x.startswith("fadv=") and x[5:] in ("normal", "random", "keep"):
            o["fadvise"] = x[5:]
        else:
            raise ValueError(f"unknown arm option {x!r}")
    return name, o


def run_arm(arm_spec: str, a, cg_name: str) -> dict:
    arm, opt = parse_arm(arm_spec)
    ra_file = _ra_path(a.model) if "read_ahead_kb" in opt else None
    ra_old = open(ra_file).read().strip() if ra_file else None
    if ra_file:
        with open(ra_file, "w") as f:
            f.write(str(opt["read_ahead_kb"]))
    drop_caches()
    cg = Cgroup(cg_name, int(a.ram_gb * 1e9))
    pinner = server = None
    out: dict = {"arm": arm_spec, "ram_gb": a.ram_gb}
    threads = opt.get("threads", a.threads)
    imatrix = opt.get("imatrix", a.imatrix)
    try:
        if arm.startswith("pin"):
            budget = a.pin_gb
            cmd = [sys.executable, "-m", "localgiant.residency", "pin", a.model, "--ram-gb", str(budget)]
            if arm == "pin":
                cmd += ["--imatrix", imatrix]
            elif arm == "pin-dense":
                g = read_gguf(a.model)
                dense = select(g, None, 1 << 62).dense_bytes / 1e9
                cmd[-1] = str(min(budget, dense + 0.01))
            pinner = subprocess.Popen(cg.wrap(cmd), stdout=subprocess.PIPE, text=True,
                                      cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            out["pin"] = json.loads(pinner.stdout.readline())
        flags = ["-m", a.model, "--ctx-size", str(a.ctx), "-t", str(threads), "-fa", "on",
                 "--no-repack", "--port", str(a.port), "--host", "127.0.0.1", "-np", "1",
                 "--no-warmup"] + a.extra
        if "experts" in opt:
            from localgiant.plan import experts_flags
            flags += experts_flags(read_gguf(a.model), opt["experts"])
        if "spec" in opt:
            flags += ["--spec-type", opt["spec"]]
        if "draft_model" in opt:
            flags += ["-md", opt["draft_model"]]
        if "draft_max" in opt:
            flags += ["--spec-draft-n-max", str(opt["draft_max"])]
        env = None
        if "fadvise" in opt:
            from localgiant.native import shim_path
            env = dict(os.environ, LD_PRELOAD=shim_path(), LG_FADVISE=opt["fadvise"])
        t0 = time.time()
        server = subprocess.Popen(cg.wrap([a.server] + flags), stdout=subprocess.DEVNULL, env=env,
                                  stderr=open(f"{a.log_prefix}{log_name(arm_spec)}.log", "w"))
        _wait_ready(a.port, server)
        out["load_s"] = round(time.time() - t0, 1)
        base = f"http://127.0.0.1:{a.port}"
        _post(f"{base}/completion", {"prompt": WARMUP, "n_predict": 16, "temperature": 0})
        runs = []
        for tag, prompt in PROMPTS:
            if a.pressure_gb:
                subprocess.run(cg.wrap([sys.executable, "-c", _PRESSURE, str(int(a.pressure_gb * 1e9))]),
                               check=False)
            body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 1,
                    "temperature": 0, "top_k": 1, "seed": 1, "cache_prompt": True,
                    "chat_template_kwargs": {"enable_thinking": False}}
            rb0 = _read_bytes(server.pid)
            r = _post(f"{base}/v1/chat/completions", body)          # prompt processing
            rb1 = _read_bytes(server.pid)
            tp = r.get("timings", {})
            body["max_tokens"] = a.n_predict
            r = _post(f"{base}/v1/chat/completions", body)          # generation (prompt cached)
            rb2 = _read_bytes(server.pid)
            t = r.get("timings", {})
            text = r["choices"][0]["message"].get("content") or ""
            n = t.get("predicted_n") or 0
            runs.append({"prompt": tag, "decode_tok_s": round(t.get("predicted_per_second", 0), 2),
                         "prompt_tok_s": round(tp.get("prompt_per_second", 0), 2),
                         "prompt_tokens": tp.get("prompt_n"), "prompt_s": round(tp.get("prompt_ms", 0) / 1e3, 2),
                         "prefill_disk_gb": round((rb1 - rb0) / 1e9, 2),
                         "tokens": n, "decode_disk_gb": round((rb2 - rb1) / 1e9, 2),
                         "text": text})
        out["runs"] = runs
        dec = [x["decode_tok_s"] for x in runs]
        out["decode_tok_s_mean"] = round(sum(dec) / len(dec), 2)
        out["decode_disk_gb_per_token"] = round(sum(x["decode_disk_gb"] for x in runs) /
                                                max(1, sum(x["tokens"] or 0 for x in runs)), 4)
        out["prefill_disk_gb_mean"] = round(sum(x["prefill_disk_gb"] for x in runs) / len(runs), 2)
        out["prompt_s_mean"] = round(sum(x["prompt_s"] for x in runs) / len(runs), 2)
        out["cgroup_peak_gb"] = round((cg.peak() or 0) / 1e9, 2)
    finally:
        for p in (server, pinner):
            if p and p.poll() is None:
                p.send_signal(signal.SIGTERM)
                try:
                    p.wait(30)
                except subprocess.TimeoutExpired:
                    p.kill()
        cg.remove()
        if ra_file and ra_old is not None:
            with open(ra_file, "w") as f:
                f.write(ra_old)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="localgiant.bench", description=__doc__.split("\n\n")[0])
    ap.add_argument("--server", required=True, help="path to llama-server")
    ap.add_argument("--model", required=True)
    ap.add_argument("--imatrix")
    ap.add_argument("--ram-gb", type=float, required=True, help="emulated RAM (cgroup limit)")
    ap.add_argument("--pin-gb", type=float, help="pin budget (default: RAM - 3 GB)")
    ap.add_argument("--arms", default="base,pin")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--n-predict", type=int, default=96)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--pressure-gb", type=float, default=0.0,
                    help="before each prompt, another program uses this much memory (then exits)")
    ap.add_argument("--out")
    ap.add_argument("--log-prefix", default="/tmp/localgiant-bench-")
    ap.add_argument("extra", nargs="*", help="extra llama-server flags after --")
    a = ap.parse_args(argv)
    if a.pin_gb is None:
        a.pin_gb = max(0.5, a.ram_gb - 3.0)
    for arm in a.arms.split(","):
        name, opt = parse_arm(arm)
        if name == "pin" and not (a.imatrix or opt.get("imatrix")):
            ap.error("arm 'pin' needs --imatrix")
    if not shutil.which(a.server) and not os.path.exists(a.server):
        ap.error(f"llama-server not found: {a.server}")
    results = []
    for arm in a.arms.split(","):
        r = run_arm(arm, a, f"localgiant-bench-{os.getpid()}")
        results.append(r)
        brief = {k: v for k, v in r.items() if k != "runs"}
        print(json.dumps(brief, ensure_ascii=False), flush=True)
    texts = [[x["text"] for x in r["runs"]] for r in results]
    summary = {"identical_text_across_arms": all(t == texts[0] for t in texts), "results": results}
    if a.out:
        with open(a.out, "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps({"identical_text_across_arms": summary["identical_text_across_arms"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
