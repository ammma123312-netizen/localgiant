"""LocalGiant command line.

    python -m localgiant pick    [--ram-gb 16]                      # which model suits this machine
    python -m localgiant pull    qwen3.6-35b                        # download it (resumable)
    python -m localgiant serve   model.gguf [--imatrix prof.gguf]   # plan + pin + llama-server
    python -m localgiant plan    model.gguf [--imatrix prof.gguf]   # placement and speed estimate
    python -m localgiant inspect model.gguf                         # tensor layout summary
    python -m localgiant hotness prof.imatrix.gguf                  # expert skew report
    python -m localgiant pin     model.gguf --ram-gb 8 [--imatrix]  # residency manager only
    python -m localgiant status  model.gguf                         # what is in RAM right now
    python -m localgiant hw      [--disk model.gguf]                # hardware probe
    python -m localgiant tune    model.gguf [--apply]               # OS read-ahead for streaming
    python -m localgiant estimate --list                            # models you have not downloaded
    python -m localgiant bench   --server ... --model ...           # reproducible experiments (root)
"""
from __future__ import annotations

import signal
import sys


def main(argv: list[str] | None = None) -> int:
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "pick":
        from localgiant.models import pick_main
        return pick_main(rest)
    if cmd == "pull":
        from localgiant.models import pull_main
        return pull_main(rest)
    if cmd == "serve":
        from localgiant.serve import main as run
    elif cmd == "plan":
        from localgiant.plan import main as run
    elif cmd == "inspect":
        from localgiant.gguf import main as run
    elif cmd == "hotness":
        from localgiant.hotness import main as run
    elif cmd in ("pin", "status"):
        from localgiant.residency import main as res
        return res([cmd] + rest)
    elif cmd == "hw":
        from localgiant.hw import main as run
    elif cmd == "tune":
        from localgiant.tune import main as run
    elif cmd == "estimate":
        from localgiant.estimate import main as run
    elif cmd == "bench":
        from localgiant.bench import main as run
    else:
        print(f"unknown command {cmd!r}\n{__doc__}", file=sys.stderr)
        return 2
    return run(rest)


if __name__ == "__main__":
    sys.exit(main())
