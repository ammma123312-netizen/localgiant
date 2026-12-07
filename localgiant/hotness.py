"""Expert hotness: how often each routed expert is used, per layer.

MoE routing is far from uniform. A handful of experts per layer serve most
tokens, and *which* ones depends on the workload (language, code, domain).
LocalGiant uses this to decide which experts deserve a place in RAM/VRAM.

Source of the numbers: an importance-matrix file (``imatrix``) in GGUF form,
as written by ``llama-imatrix`` (and shipped by several quantizers). For every
``blk.N.ffn_*_exps.weight`` it stores ``.counts``: the number of tokens routed
to each expert while the calibration text was processed. That is exactly an
expert-usage histogram, collected by the inference engine itself.

Make one for YOUR workload (recommended; your chats, your language):

    llama-imatrix -m model.gguf -f my_texts.txt -o my.imatrix.gguf --output-format gguf

    python -m localgiant.hotness my.imatrix.gguf            # skew report
    python -m localgiant.hotness my.imatrix.gguf --model model.gguf --ram-gb 8
"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
from dataclasses import dataclass

from localgiant.gguf import read_gguf

COUNTS_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down|gate_up)_exps\.weight\.counts$")


@dataclass
class Hotness:
    """counts[layer][expert] = tokens routed to that expert."""
    counts: dict[int, list[float]]
    source: str = ""

    @property
    def layers(self) -> list[int]:
        return sorted(self.counts)

    def freq(self, layer: int) -> list[float]:
        """Share of routed slots served by each expert (sums to 1 per layer)."""
        c = self.counts[layer]
        s = sum(c) or 1.0
        return [x / s for x in c]

    def ranking(self, layer: int) -> list[int]:
        c = self.counts[layer]
        return sorted(range(len(c)), key=lambda e: -c[e])

    def coverage(self, layer: int, n: int) -> float:
        """Share of this layer's expert reads served by its ``n`` hottest experts."""
        f = sorted(self.freq(layer), reverse=True)
        return sum(f[:n])

    def entropy_ratio(self, layer: int) -> float:
        """Routing entropy / log(n_expert): 1.0 = uniform, lower = more skewed."""
        f = [x for x in self.freq(layer) if x > 0]
        n = len(self.counts[layer])
        return -sum(x * math.log(x) for x in f) / math.log(n) if n > 1 else 1.0

    def report(self, shares=(0.05, 0.10, 0.25, 0.50)) -> dict:
        n_exp = len(next(iter(self.counts.values()))) if self.counts else 0
        out = {"source": self.source, "layers": len(self.counts), "experts": n_exp}
        for s in shares:
            n = max(1, int(round(n_exp * s)))
            cov = [self.coverage(l, n) for l in self.layers]
            out[f"top_{int(s * 100)}pct_experts_serve"] = round(sum(cov) / len(cov), 3)
        ent = [self.entropy_ratio(l) for l in self.layers]
        out["entropy_ratio_mean"] = round(sum(ent) / len(ent), 3)
        return out


def uniform(n_layers_or_layers, n_expert: int) -> Hotness:
    layers = n_layers_or_layers if isinstance(n_layers_or_layers, (list, tuple)) else range(n_layers_or_layers)
    return Hotness({l: [1.0] * n_expert for l in layers}, source="uniform (no profile)")


def _read_f32(path: str, offset: int, count: int) -> list[float]:
    with open(path, "rb") as f:
        f.seek(offset)
        return list(struct.unpack(f"<{count}f", f.read(4 * count)))


def load_imatrix(path: str) -> Hotness:
    """Per-expert routing counts from a GGUF imatrix. gate/up/down see the same
    tokens, so one of them per layer is enough (the first found wins)."""
    g = read_gguf(path)
    if g.metadata.get("general.type") not in (None, "imatrix"):
        raise ValueError(f"{path} is not an imatrix GGUF (general.type={g.metadata.get('general.type')})")
    counts: dict[int, list[float]] = {}
    for t in g.tensors:
        m = COUNTS_RE.match(t.name)
        if not m:
            continue
        layer = int(m.group(1))
        if layer in counts:
            continue
        n = 1
        for d in t.shape:
            n *= d
        if t.type_id != 0:  # F32
            raise ValueError(f"{t.name}: expected F32 counts")
        counts[layer] = _read_f32(t.file, t.offset, n)
    if not counts:
        raise ValueError(f"{path}: no per-expert counts (is this a MoE imatrix in GGUF format?)")
    return Hotness(counts, source=path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="localgiant.hotness", description=__doc__.split("\n\n")[0])
    ap.add_argument("imatrix")
    ap.add_argument("--layer", type=int, help="print the full ranking of one layer")
    a = ap.parse_args(argv)
    h = load_imatrix(a.imatrix)
    if a.layer is not None:
        f = h.freq(a.layer)
        for rank, e in enumerate(h.ranking(a.layer)):
            print(f"{rank:4} expert {e:4} {f[e]:.4f}")
        return 0
    print(json.dumps(h.report(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
