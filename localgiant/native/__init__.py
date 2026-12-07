"""Native helpers, compiled on first use with the system C compiler (cc/gcc/clang).

``shim_path()`` returns lg_readahead.so (see lg_readahead.c): an LD_PRELOAD library that
stops llama.cpp from doubling the read-ahead of the model file. No root needed.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "lg_readahead.c")


def cache_dir() -> str:
    d = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "localgiant")
    os.makedirs(d, exist_ok=True)
    return d


def shim_path() -> str:
    """Build (once per source version) and return the path of lg_readahead.so."""
    src = open(SOURCE, "rb").read()
    out = os.path.join(cache_dir(), f"lg_readahead-{hashlib.sha256(src).hexdigest()[:12]}.so")
    if os.path.exists(out):
        return out
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise RuntimeError("no C compiler found (install gcc or clang) to build lg_readahead.so")
    tmp = out + f".{os.getpid()}.tmp"
    subprocess.run([cc, "-O2", "-shared", "-fPIC", "-o", tmp, SOURCE, "-ldl"], check=True)
    os.replace(tmp, out)
    return out


def available() -> bool:
    try:
        shim_path()
        return True
    except (RuntimeError, OSError, subprocess.CalledProcessError):
        return False
