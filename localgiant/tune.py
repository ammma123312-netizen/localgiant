"""Tune the operating system for streaming a model that is bigger than RAM.

One setting matters more than any other we measured: the read-ahead of the drive
holding the model. A memory-mapped model is read by page faults, and Linux reads
``read_ahead_kb`` around every fault. For a MoE model that window is mostly
*neighbouring experts the router did not choose*. Measured on Qwen3.6-35B-A3B
(20.5 GB) in an 8 GB box, identical output in every case:

    read_ahead_kb   disk read per generated token   prompt processing reads
    1024            0.98 GB   (1.5 tok/s)           18.0 GB
    128 (default)   0.19 GB   (3.6-3.8 tok/s)        6.5-6.9 GB
    32              0.11 GB   (4.0 tok/s)            4.6 GB

    python -m localgiant tune model.gguf            # show the current value and the advice
    sudo python -m localgiant tune model.gguf --apply [--kb 32]

The setting is per block device and resets at reboot; it also slows large sequential
reads of OTHER files on the same drive a little, so a dedicated model drive or
partition is ideal. To make it permanent, add a udev rule (printed by --apply).
"""
from __future__ import annotations

import argparse
import os
import sys

RECOMMENDED_KB = 32


def read_ahead_file(path: str) -> str | None:
    dev = os.stat(path).st_dev
    base = f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}"
    for p in (f"{base}/queue/read_ahead_kb", f"{base}/../queue/read_ahead_kb"):
        if os.path.exists(p):
            return os.path.realpath(p)
    return None


def device_name(ra_file: str) -> str:
    # /sys/devices/.../block/nvme0n1/queue/read_ahead_kb -> nvme0n1
    return os.path.basename(os.path.dirname(os.path.dirname(ra_file)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="localgiant tune", description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("--kb", type=int, default=RECOMMENDED_KB)
    ap.add_argument("--apply", action="store_true", help="write the value (root)")
    a = ap.parse_args(argv)
    ra = read_ahead_file(a.model)
    if ra is None:
        print("read_ahead_kb not found for this file's device (not Linux, or a network/overlay filesystem)")
        return 1
    cur = int(open(ra).read())
    dev = device_name(ra)
    print(f"{a.model}: device {dev}, read_ahead_kb = {cur} (recommended for MoE streaming: {a.kb})")
    if not a.apply:
        if cur != a.kb:
            print(f"  apply now:   sudo python -m localgiant tune {a.model} --apply")
        return 0
    try:
        with open(ra, "w") as f:
            f.write(str(a.kb))
    except PermissionError:
        print("  permission denied: run with sudo", file=sys.stderr)
        return 1
    print(f"  set to {a.kb}. Permanent (udev): echo 'ACTION==\"add|change\", KERNEL==\"{dev}\", "
          f"ATTR{{queue/read_ahead_kb}}=\"{a.kb}\"' | sudo tee /etc/udev/rules.d/60-localgiant-readahead.rules")
    return 0


if __name__ == "__main__":
    sys.exit(main())
