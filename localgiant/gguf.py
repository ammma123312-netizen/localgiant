"""Read a GGUF file's layout without loading the model.

Everything LocalGiant decides (what to keep in VRAM, what to pin in RAM, what
may stay on the SSD, how fast a token can be) starts from *where the bytes
are*. This module answers that exactly, from the file header only:

  * every tensor's byte range in the file;
  * which tensors are routed experts, and the byte range of each single expert
    inside them (GGUF stores ``ffn_*_exps`` as one 3-D tensor whose slowest
    dimension is the expert index, so expert ``e`` is one contiguous slice);
  * the bytes a decode step reads: all dense tensors + ``k`` experts per MoE layer.

Pure Python, no numpy, reads a few MB even for a 500 GB model. Works on
split files (``-00001-of-00004.gguf``): pass the first part.

    python -m localgiant.gguf model.gguf            # summary
    python -m localgiant.gguf model.gguf --tensors  # every tensor
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import struct
import sys
from dataclasses import dataclass, field

# ggml type id -> (block size in elements, bytes per block). Unknown ids fall back
# to the distance between consecutive tensor offsets, which is exact up to padding.
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
}

_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
            10: "<Q", 11: "<q", 12: "<d"}

EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down|gate_up)_exps\.weight$")
LAYER_RE = re.compile(r"^blk\.(\d+)\.")


class GGUFError(ValueError):
    pass


@dataclass
class Tensor:
    name: str
    shape: tuple[int, ...]          # ggml order: shape[0] is the fastest dimension
    type_id: int
    offset: int                     # absolute offset in its file
    nbytes: int
    file: str

    @property
    def type_name(self) -> str:
        return GGML_TYPES.get(self.type_id, (f"type{self.type_id}", 0, 0))[0]

    @property
    def layer(self) -> int | None:
        m = LAYER_RE.match(self.name)
        return int(m.group(1)) if m else None

    @property
    def is_routed_expert(self) -> bool:
        return EXPERT_RE.match(self.name) is not None

    @property
    def n_expert(self) -> int:
        return self.shape[-1] if self.is_routed_expert else 0

    def expert_range(self, e: int) -> tuple[int, int]:
        """(absolute offset, length) of expert ``e`` inside this fused tensor."""
        n = self.n_expert
        if not 0 <= e < n:
            raise IndexError(e)
        per = self.nbytes // n
        return self.offset + e * per, per

    @property
    def kind(self) -> str:
        n = self.name
        if self.is_routed_expert:
            return "expert"
        if n.startswith("token_embd") or "token_embd" in n.split(".")[0] or "engram" in n:
            # lookups: a few rows per token, not the whole tensor (token_embd, Gemma-3n/Qwen3.8
            # per_layer_token_embd, n-gram/engram memory tables)
            return "embedding"
        if "_shexp" in n:
            return "shared_expert"
        if n.startswith("output.") or n == "output.weight":
            return "output"
        if ".attn_" in n or ".ssm_" in n:
            return "attention"
        if "ffn_gate_inp" in n or "exp_probs" in n:
            return "router"
        if n.startswith("blk.") and ".ffn_" in n:
            return "dense_ffn"
        return "other"


@dataclass
class GGUF:
    path: str
    version: int
    metadata: dict
    tensors: list[Tensor]
    files: list[str] = field(default_factory=list)

    # ---- metadata helpers -------------------------------------------------
    @property
    def arch(self) -> str:
        return str(self.metadata.get("general.architecture", "unknown"))

    def meta(self, key: str, default=None):
        """Architecture-scoped metadata: meta('block_count') -> '<arch>.block_count'."""
        return self.metadata.get(f"{self.arch}.{key}", self.metadata.get(key, default))

    @property
    def n_layer(self) -> int:
        return int(self.meta("block_count", 0) or 0)

    @property
    def n_expert(self) -> int:
        return int(self.meta("expert_count", 0) or 0)

    @property
    def n_expert_used(self) -> int:
        return int(self.meta("expert_used_count", 0) or 0)

    @property
    def total_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)

    def by_kind(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.tensors:
            out[t.kind] = out.get(t.kind, 0) + t.nbytes
        return out

    def expert_tensors(self) -> list[Tensor]:
        return [t for t in self.tensors if t.is_routed_expert]

    def moe_layers(self) -> list[int]:
        return sorted({t.layer for t in self.expert_tensors() if t.layer is not None})

    def expert_bytes(self, layer: int) -> int:
        """Bytes of ONE expert of ``layer`` (gate + up + down slices)."""
        return sum(t.nbytes // t.n_expert for t in self.expert_tensors() if t.layer == layer)

    def expert_slices(self, layer: int, e: int) -> list[tuple[str, int, int]]:
        """[(file, offset, length)] of every slice that makes up expert ``e`` of ``layer``."""
        return [(t.file, *t.expert_range(e)) for t in self.expert_tensors() if t.layer == layer]

    def bytes_per_token(self) -> dict[str, float]:
        """Weight bytes one decode step reads (batch 1, no cache effects).

        dense: every non-expert tensor except lookup tables (embedding_row: one row of each);
        experts: ``expert_used_count`` experts in each MoE layer."""
        dense = sum(t.nbytes for t in self.tensors if t.kind not in ("expert", "embedding"))
        # one row per lookup table, at least one 4 KiB page each (what a page fault reads)
        emb_row = sum(max(t.nbytes / t.shape[-1], 4096.0) for t in self.tensors
                      if t.kind == "embedding" and t.shape)
        k = self.n_expert_used
        experts = sum(self.expert_bytes(layer) * k for layer in self.moe_layers())
        return {"dense": float(dense), "experts": float(experts), "embedding_row": emb_row,
                "total": dense + experts + emb_row}

    def kv_bytes_per_token(self, cache_type_bytes: float = 2.0) -> float:
        """KV cache bytes per context token across all attention layers.

        Hybrid models (Qwen3-Next/3.6: ``full_attention_interval``) keep a KV cache only
        in their full-attention layers; the recurrent layers hold a fixed-size state."""
        n_kv = self.meta("attention.head_count_kv", self.meta("attention.head_count", 0))
        if isinstance(n_kv, list):  # per-layer list
            heads = [int(h) for h in n_kv]
        else:
            heads = [int(n_kv or 0)] * self.n_layer
        n_embd = int(self.meta("embedding_length", 0) or 0)
        n_head = self.meta("attention.head_count", 1)
        n_head = int(max(n_head) if isinstance(n_head, list) else n_head or 1)
        k_len = int(self.meta("attention.key_length", n_embd // max(n_head, 1)) or 0)
        v_len = int(self.meta("attention.value_length", k_len) or 0)
        mla = self.meta("attention.kv_lora_rank")
        interval = int(self.meta("full_attention_interval", 1) or 1)
        total = 0.0
        for i, h in enumerate(heads):
            if interval > 1 and (i + 1) % interval != 0:
                continue
            if mla:  # DeepSeek-style MLA caches the compressed latent + rope part
                total += (int(mla) + int(self.meta("rope.dimension_count", 64) or 64)) * cache_type_bytes
            else:
                total += h * (k_len + v_len) * cache_type_bytes
        return total

    def summary(self) -> dict:
        bpt = self.bytes_per_token()
        kinds = self.by_kind()
        return {
            "path": self.path, "arch": self.arch, "name": self.metadata.get("general.name"),
            "files": len(self.files), "tensors": len(self.tensors),
            "total_gb": round(self.total_bytes / 1e9, 2),
            "layers": self.n_layer, "moe_layers": len(self.moe_layers()),
            "experts": self.n_expert, "experts_used": self.n_expert_used,
            "gb_by_kind": {k: round(v / 1e9, 3) for k, v in sorted(kinds.items())},
            "expert_mb": round(self.expert_bytes(self.moe_layers()[0]) / 1e6, 2) if self.moe_layers() else 0,
            "gb_per_token": {k: round(v / 1e9, 3) for k, v in bpt.items()},
            "kv_kb_per_ctx_token_f16": round(self.kv_bytes_per_token() / 1e3, 1),
        }


# ---- parsing -----------------------------------------------------------------

class _Reader:
    def __init__(self, f):
        self.f = f

    def read(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise GGUFError("truncated GGUF header")
        return b

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def string(self) -> str:
        n = self.u64()
        if n > 1 << 26:
            raise GGUFError("implausible string length")
        return self.read(n).decode("utf-8", errors="replace")

    def value(self, vtype: int, keep_arrays: bool):
        if vtype in _SCALARS:
            fmt = _SCALARS[vtype]
            return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]
        if vtype == 8:
            return self.string()
        if vtype == 9:
            etype, count = self.u32(), self.u64()
            if etype in _SCALARS:
                size = struct.calcsize(_SCALARS[etype])
                raw = self.read(size * count)
                if not keep_arrays and count > 64:
                    return {"array_of": etype, "len": count}
                return list(struct.unpack("<" + _SCALARS[etype][1] * count, raw))
            items = [self.value(etype, keep_arrays) for _ in range(count)]
            if not keep_arrays and count > 64:
                return {"array_of": etype, "len": count}
            return items
        raise GGUFError(f"unknown GGUF value type {vtype}")


def _tensor_nbytes(shape: tuple[int, ...], type_id: int) -> int | None:
    t = GGML_TYPES.get(type_id)
    if t is None:
        return None
    _, block, size = t
    n = 1
    for d in shape:
        n *= d
    return n // block * size


def _read_one(path: str, keep_arrays: bool) -> tuple[int, dict, list[Tensor]]:
    with open(path, "rb") as f:
        return parse_header(f, os.path.getsize(path), path, keep_arrays)


def parse_header(f, file_size: int, path: str, keep_arrays: bool = False) -> tuple[int, dict, list[Tensor]]:
    """Parse one GGUF file's header from any object with ``read(n)``; ``file_size`` is the
    whole file's size (the last tensor ends there). Only the header bytes are read, so ``f``
    can be a remote file fetched with HTTP range requests (see localgiant.models)."""
    r = _Reader(f)
    if r.read(4) != b"GGUF":
        raise GGUFError(f"{path}: not a GGUF file")
    version = r.u32()
    if version < 2:
        raise GGUFError(f"{path}: GGUF v{version} is not supported")
    n_tensors, n_kv = r.u64(), r.u64()
    meta = {}
    for _ in range(n_kv):
        key = r.string()
        meta[key] = r.value(r.u32(), keep_arrays)
    infos = []
    for _ in range(n_tensors):
        name = r.string()
        nd = r.u32()
        shape = tuple(r.u64() for _ in range(nd))
        ttype = r.u32()
        off = r.u64()
        infos.append((name, shape, ttype, off))
    align = int(meta.get("general.alignment", 32) or 32)
    pos = f.tell()
    data_start = (pos + align - 1) // align * align
    order = sorted(range(len(infos)), key=lambda i: infos[i][3])
    tensors: list[Tensor | None] = [None] * len(infos)
    for j, i in enumerate(order):
        name, shape, ttype, off = infos[i]
        nxt = infos[order[j + 1]][3] if j + 1 < len(order) else file_size - data_start
        size = _tensor_nbytes(shape, ttype)
        if size is None or size > nxt - off:
            size = nxt - off
        tensors[i] = Tensor(name, shape, ttype, data_start + off, size, path)
    return version, meta, [t for t in tensors if t is not None]


def split_parts(path: str) -> list[str]:
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    parts = sorted(glob.glob(f"{m.group(1)}-?????-of-{m.group(3)}.gguf"))
    if len(parts) != int(m.group(3)):
        raise GGUFError(f"expected {int(m.group(3))} split parts next to {path}, found {len(parts)}")
    return parts


def read_gguf(path: str, keep_arrays: bool = False) -> GGUF:
    """Parse the header(s) of a GGUF model. Large metadata arrays (vocabularies)
    are summarised unless ``keep_arrays``."""
    files = split_parts(path)
    return from_parts(path, [_read_one(p, keep_arrays) for p in files], files)


def from_parts(path: str, parsed: list[tuple[int, dict, list[Tensor]]], files: list[str]) -> GGUF:
    """Join the parsed headers of a split model (the first part carries the metadata)."""
    version, meta = parsed[0][0], parsed[0][1]
    tensors = [t for _, _, ts in parsed for t in ts]
    return GGUF(path=path, version=version, metadata=meta, tensors=tensors, files=files)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="localgiant.gguf", description=__doc__.split("\n\n")[0])
    ap.add_argument("path")
    ap.add_argument("--tensors", action="store_true", help="list every tensor")
    a = ap.parse_args(argv)
    g = read_gguf(a.path)
    if a.tensors:
        for t in g.tensors:
            print(f"{t.name:48} {t.type_name:8} {str(t.shape):28} {t.nbytes / 1e6:10.2f} MB  {t.kind}")
        return 0
    print(json.dumps(g.summary(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
