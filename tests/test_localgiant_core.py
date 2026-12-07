"""LocalGiant core: GGUF layout reader, expert hotness, residency selection, placement plan.

The tests build tiny but structurally real GGUF files (a 2-layer MoE and an imatrix),
so they run in milliseconds and need no model download."""
from __future__ import annotations

import os
import sys
import struct

import pytest

from localgiant import gguf as G
from localgiant.hotness import load_imatrix, uniform
from localgiant.hw import Machine
from localgiant.plan import plan
from localgiant.residency import Pinner, _merge, residency_report, resident_fraction, select

N_EMBD, N_FF, N_EXP, K, N_LAYER, VOCAB = 256, 128, 8, 2, 2, 512


def _s(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def _kv(key: str, value) -> bytes:
    if isinstance(value, str):
        return _s(key) + struct.pack("<I", 8) + _s(value)
    if isinstance(value, float):
        return _s(key) + struct.pack("<If", 6, value)
    return _s(key) + struct.pack("<II", 4, value)


def write_gguf(path, meta: dict, tensors: list[tuple[str, tuple, int, bytes]], align: int = 32):
    """tensors: (name, shape in ggml order, ggml type id, raw bytes)."""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    head += b"".join(_kv(k, v) for k, v in meta.items())
    off, infos, blobs = 0, b"", []
    for name, shape, ttype, raw in tensors:
        infos += _s(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in shape)
        infos += struct.pack("<IQ", ttype, off)
        pad = (-len(raw)) % align
        blobs.append(raw + b"\0" * pad)
        off += len(raw) + pad
    data = head + infos
    data += b"\0" * ((-len(data)) % align)
    with open(path, "wb") as f:
        f.write(data + b"".join(blobs))


def f32(n: int, fill: float = 0.0) -> bytes:
    return struct.pack(f"<{n}f", *([fill] * n))


@pytest.fixture()
def moe(tmp_path):
    """2-layer MoE in Q8_0 experts (34 bytes / 32 weights) and F32 dense tensors."""
    q8 = lambda n: bytes((i * 7) % 251 for i in range(n // 32 * 34))  # noqa: E731
    meta = {"general.architecture": "toymoe", "general.name": "toy", "toymoe.block_count": N_LAYER,
            "toymoe.expert_count": N_EXP, "toymoe.expert_used_count": K,
            "toymoe.embedding_length": N_EMBD, "toymoe.attention.head_count": 4,
            "toymoe.attention.head_count_kv": 2}
    ts = [("token_embd.weight", (N_EMBD, VOCAB), 0, f32(N_EMBD * VOCAB)),
          ("output.weight", (N_EMBD, VOCAB), 0, f32(N_EMBD * VOCAB))]
    for l in range(N_LAYER):
        ts += [(f"blk.{l}.attn_q.weight", (N_EMBD, N_EMBD), 0, f32(N_EMBD * N_EMBD)),
               (f"blk.{l}.ffn_gate_inp.weight", (N_EMBD, N_EXP), 0, f32(N_EMBD * N_EXP)),
               (f"blk.{l}.ffn_gate_exps.weight", (N_EMBD, N_FF, N_EXP), 8, q8(N_EMBD * N_FF * N_EXP)),
               (f"blk.{l}.ffn_up_exps.weight", (N_EMBD, N_FF, N_EXP), 8, q8(N_EMBD * N_FF * N_EXP)),
               (f"blk.{l}.ffn_down_exps.weight", (N_FF, N_EMBD, N_EXP), 8, q8(N_EMBD * N_FF * N_EXP))]
    p = tmp_path / "toy.gguf"
    write_gguf(p, meta, ts)
    return str(p)


@pytest.fixture()
def imatrix(tmp_path):
    """Layer 0: expert 3 gets 70% of tokens; layer 1: uniform."""
    c0 = [5.0] * N_EXP
    c0[3] = 70.0
    c0 = [x if i == 3 else 30.0 / (N_EXP - 1) for i, x in enumerate(c0)]
    ts = [("blk.0.ffn_up_exps.weight.counts", (1, N_EXP), 0, struct.pack(f"<{N_EXP}f", *c0)),
          ("blk.0.ffn_up_exps.weight.in_sum2", (N_EMBD, N_EXP), 0, f32(N_EMBD * N_EXP, 1.0)),
          ("blk.1.ffn_up_exps.weight.counts", (1, N_EXP), 0, struct.pack(f"<{N_EXP}f", *[10.0] * N_EXP))]
    p = tmp_path / "toy.imatrix.gguf"
    write_gguf(p, {"general.type": "imatrix"}, ts)
    return str(p)


# ---- GGUF -------------------------------------------------------------------

def test_reads_layout_and_classifies_tensors(moe):
    g = G.read_gguf(moe)
    assert g.arch == "toymoe" and g.n_layer == 2 and g.n_expert == N_EXP and g.n_expert_used == K
    exp = [t for t in g.tensors if t.is_routed_expert]
    assert len(exp) == 6 and all(t.kind == "expert" for t in exp)
    assert exp[0].nbytes == N_EMBD * N_FF * N_EXP // 32 * 34
    assert {t.kind for t in g.tensors} >= {"embedding", "output", "attention", "router", "expert"}
    assert g.moe_layers() == [0, 1]


def test_expert_slices_are_exact_bytes_of_the_file(moe):
    g = G.read_gguf(moe)
    t = next(t for t in g.tensors if t.name == "blk.1.ffn_up_exps.weight")
    per = t.nbytes // N_EXP
    with open(moe, "rb") as f:
        f.seek(t.offset)
        whole = f.read(t.nbytes)
    for e in range(N_EXP):
        off, n = t.expert_range(e)
        assert n == per
        with open(moe, "rb") as f:
            f.seek(off)
            assert f.read(n) == whole[e * per:(e + 1) * per]
    with pytest.raises(IndexError):
        t.expert_range(N_EXP)


def test_bytes_per_token_counts_k_experts_and_skips_embedding_table(moe):
    g = G.read_gguf(moe)
    bpt = g.bytes_per_token()
    one_expert = 3 * (N_EMBD * N_FF // 32 * 34)
    assert g.expert_bytes(0) == one_expert
    assert bpt["experts"] == N_LAYER * K * one_expert
    dense = sum(t.nbytes for t in g.tensors if t.kind not in ("expert", "embedding"))
    assert bpt["dense"] == dense
    assert bpt["embedding_row"] == pytest.approx(max(N_EMBD * 4, 4096))   # a row costs >= one page


def test_kv_bytes_for_plain_and_hybrid_attention(moe, tmp_path):
    g = G.read_gguf(moe)
    # 2 layers * 2 kv heads * (64 + 64) * 2 bytes
    assert g.kv_bytes_per_token() == 2 * 2 * 128 * 2
    g.metadata["toymoe.full_attention_interval"] = 2   # only layer 1 has a KV cache
    assert g.kv_bytes_per_token() == 2 * 128 * 2


def test_rejects_non_gguf(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"NOPE" + b"\0" * 64)
    with pytest.raises(G.GGUFError):
        G.read_gguf(str(p))


def test_split_parts_are_found(tmp_path, moe):
    for i in (1, 2):
        (tmp_path / f"m-0000{i}-of-00002.gguf").write_bytes(open(moe, "rb").read())
    g = G.read_gguf(str(tmp_path / "m-00001-of-00002.gguf"))
    assert len(g.files) == 2 and len(g.tensors) == 2 * 12
    with pytest.raises(G.GGUFError):
        G.split_parts(str(tmp_path / "m-00001-of-00003.gguf"))


# ---- hotness ------------------------------------------------------------------

def test_imatrix_counts_give_routing_frequencies(imatrix):
    h = load_imatrix(imatrix)
    assert h.layers == [0, 1]
    assert h.ranking(0)[0] == 3
    assert h.freq(0)[3] == pytest.approx(0.7)
    assert h.coverage(1, N_EXP // 2) == pytest.approx(0.5)
    assert h.entropy_ratio(1) == pytest.approx(1.0)
    assert h.entropy_ratio(0) < 0.9
    r = h.report()
    assert r["layers"] == 2 and r["experts"] == N_EXP


def test_model_file_is_not_an_imatrix(moe):
    with pytest.raises(ValueError):
        load_imatrix(moe)


# ---- residency selection ------------------------------------------------------------

def test_dense_first_then_hottest_experts(moe, imatrix):
    g = G.read_gguf(moe)
    dense = sum(t.nbytes for t in g.tensors if t.kind not in ("expert", "embedding"))
    one = g.expert_bytes(0)
    sel = select(g, load_imatrix(imatrix), dense + one)   # room for exactly one expert
    assert sel.dense_bytes == dense
    assert sel.experts_chosen == 1
    assert sel.items[-1].label == "blk.0.expert.3"       # the 70% expert, not a uniform one
    # An expert is read at most once per token: P(use) = min(1, K * share).
    # Layer 0: expert 3 -> 1.0, the 7 others -> 2*0.3/7 each; layer 1: 8 * 2/8.
    reads = 1.0 + 7 * (K * 0.3 / 7) + N_EXP * (K / N_EXP)
    assert sel.expected_expert_hit == pytest.approx(1.0 / reads, rel=1e-3)


def test_profile_beats_uniform_at_same_budget(moe, imatrix):
    g = G.read_gguf(moe)
    dense = sum(t.nbytes for t in g.tensors if t.kind not in ("expert", "embedding"))
    budget = dense + 4 * g.expert_bytes(0)
    hot = select(g, load_imatrix(imatrix), budget).expected_expert_hit
    flat = select(g, uniform([0, 1], N_EXP), budget).expected_expert_hit
    assert hot > flat
    assert flat == pytest.approx(4 / 16)


def test_budget_smaller_than_dense_is_reported(moe):
    g = G.read_gguf(moe)
    sel = select(g, None, 1000)
    assert sel.chosen_bytes <= 1000
    assert any("does not fit" in n for n in sel.notes)


def test_ranges_are_page_aligned_and_merged():
    page = os.sysconf("SC_PAGE_SIZE")
    m = _merge([("f", 10, 5), ("f", page - 1, 2), ("f", 5 * page, 1)])
    assert m["f"] == [(0, 2 * page), (5 * page, 6 * page)]


def test_soft_pin_makes_ranges_resident_and_status_reports_it(moe):
    g = G.read_gguf(moe)
    sel = select(g, None, 1 << 40)
    ranges = _merge([r for it in sel.items for r in it.ranges])
    p = Pinner(ranges, soft=True)
    try:
        p.pin()
        assert p.locked > 0
        for f, rs in ranges.items():
            assert resident_fraction(f, rs) == 1.0
        rep = residency_report(g)
        assert rep["dense_resident"] == 1.0
    finally:
        p.close()


# ---- placement plan -----------------------------------------------------------

def _machine(ram, vram=0.0):
    from localgiant.hw import GPU
    return Machine(cores=4, threads=4, ram_total_gb=ram, ram_available_gb=ram,
                   gpus=[GPU("g", vram, "nvidia")] if vram else [], mem_bw_gbs=30.0, disk_fault_gbs=1.5)


def test_plan_in_ram_when_it_fits(moe):
    p = plan(G.read_gguf(moe), _machine(16), ctx=512)
    assert p.mode == "in-ram" and p.expert_hit_total == 1.0
    assert "--no-repack" not in p.flags


def test_plan_streams_with_no_repack_when_model_exceeds_ram(moe, imatrix):
    g = G.read_gguf(moe)
    # usable RAM so small that the experts cannot all stay
    ram = 1.0 + 0.8 + (g.total_bytes * 0.6) / 1e9
    p = plan(g, _machine(ram), load_imatrix(imatrix), ctx=128)
    assert p.mode == "streaming"
    assert "--no-repack" in p.flags
    assert p.pin_gb == 0 and 0 < p.expert_hit_total < 1          # default: page cache decides
    assert p.gb_per_token["from_disk"] > 0
    hot = plan(g, _machine(ram), load_imatrix(imatrix), ctx=128, pin="hot")
    assert hot.pin_gb > 0 and 0 < hot.expert_hit_pinned < 1
    dense = plan(g, _machine(ram), None, ctx=128, pin="dense")
    assert dense.pin_gb == pytest.approx(g.bytes_per_token()["dense"] / 1e9, rel=0.05)


def test_lru_hit_curve_matches_measurement():
    from localgiant.plan import lru_hit
    # Qwen3.6-35B-A3B in an 8 GB box: ~4 GB of 18.1 GB experts cacheable -> measured 67% hit
    assert lru_hit(3.9, 18.1) == pytest.approx(0.67, abs=0.03)
    assert lru_hit(0, 10) == 0 and lru_hit(10, 10) == 1.0 and lru_hit(1, 0) == 1.0


def test_plan_puts_dense_on_gpu_and_counts_cpu_moe_layers(moe):
    g = G.read_gguf(moe)
    dense = g.bytes_per_token()["dense"] / 1e9
    one_layer = g.expert_bytes(0) * N_EXP / 1e9
    p = plan(g, _machine(16, vram=0.8 + dense + one_layer * 1.5 + 1e-6), ctx=128)
    assert p.gpu_dense and p.gpu_expert_layers == 1 and p.cpu_expert_layers == 1
    i = p.flags.index("--n-cpu-moe")
    assert p.flags[i + 1] == "1" and "-ngl" in p.flags


def test_cli_entry_points(moe, imatrix, capsys):
    from localgiant.__main__ import main
    assert main(["inspect", moe]) == 0
    assert main(["hotness", imatrix]) == 0
    assert main(["plan", moe, "--ram-gb", "16", "--vram-gb", "0", "--json"]) == 0
    assert main(["status", moe]) == 0
    assert '"mode": "in-ram"' in capsys.readouterr().out


def test_tune_finds_read_ahead_of_files_device(tmp_path):
    from localgiant import tune
    f = tmp_path / "m.gguf"
    f.write_bytes(b"x")
    ra = tune.read_ahead_file(str(f))
    if ra is None:  # overlay/tmpfs: no block device, nothing to tune
        assert tune.main([str(f)]) == 1
        return
    assert ra.endswith("queue/read_ahead_kb") and int(open(ra).read()) >= 0
    assert tune.main([str(f)]) == 0


# ---- remote headers (pick / pull) --------------------------------------------------

class _RangeHandler:
    """Tiny HTTP server with Range support, serving one directory (like Hugging Face's resolve URLs)."""

    def __init__(self, root):
        import http.server
        import threading
        root_ = str(root)

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                path = os.path.join(root_, self.path.split("/resolve/main/", 1)[-1])
                if not os.path.isfile(path):
                    self.send_error(404)
                    return
                size = os.path.getsize(path)
                rng = self.headers.get("Range", "bytes=0-")
                a, _, b = rng.split("=", 1)[1].partition("-")
                start, end = int(a), min(int(b) if b else size - 1, size - 1)
                with open(path, "rb") as f:
                    f.seek(start)
                    data = f.read(end - start + 1)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"


def test_remote_header_matches_local_and_pull_resumes(moe, tmp_path, monkeypatch):
    import importlib
    srv = _RangeHandler(os.path.dirname(moe))
    monkeypatch.setenv("HF_ENDPOINT", srv.url)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    from localgiant import models
    importlib.reload(models)  # picks up HF_ENDPOINT
    name = os.path.basename(moe)
    from localgiant.gguf import read_gguf
    local = read_gguf(moe)
    remote = models.remote_gguf("org/repo", (name,))
    assert [(t.name, t.offset, t.nbytes) for t in remote.tensors] == \
           [(t.name, t.offset, t.nbytes) for t in local.tensors]
    assert remote.bytes_per_token() == local.bytes_per_token()
    # a partial download resumes and ends byte-identical
    dest = tmp_path / "dl"
    dest.mkdir()
    blob = open(moe, "rb").read()
    (dest / (name + ".part")).write_bytes(blob[:100])
    out = models.download("org/repo", name, str(dest), quiet=True)
    assert open(out, "rb").read() == blob and not (dest / (name + ".part")).exists()
    srv.srv.shutdown()


def test_catalog_ids_unique_and_split_parts_named():
    from localgiant.models import CATALOG
    ids = [e.id for e in CATALOG]
    assert len(ids) == len(set(ids))
    for e in CATALOG:
        if len(e.files) > 1:
            n = len(e.files)
            assert all(f.endswith(f"-0000{i + 1}-of-0000{n}.gguf") for i, f in enumerate(e.files))


def test_want_shim_rules(tmp_path):
    from localgiant.serve import want_shim
    f = tmp_path / "m.gguf"
    f.write_bytes(b"x")
    assert want_shim("off", "streaming", str(f)) is False
    assert want_shim("auto", "in-ram", str(f)) is False
    assert want_shim("on", "in-ram", str(f)) is True


def test_shim_builds_and_rewrites_only_gguf(tmp_path):
    import shutil
    import subprocess
    if not (shutil.which("cc") or shutil.which("gcc")):
        pytest.skip("no C compiler")
    from localgiant.native import shim_path
    so = shim_path()
    prog = ("import os; fd=os.open(%r, os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_SEQUENTIAL); "
            "fd2=os.open(%r, os.O_RDONLY); os.posix_fadvise(fd2,0,0,os.POSIX_FADV_SEQUENTIAL)")
    g, o = tmp_path / "m.gguf", tmp_path / "other.bin"
    g.write_bytes(b"x")
    o.write_bytes(b"x")
    res = subprocess.run([sys.executable, "-c", prog % (str(g), str(o))], capture_output=True, text=True,
                         env=dict(os.environ, LD_PRELOAD=so))
    assert res.returncode == 0
    assert res.stderr.count("lg_readahead:") == 1 and "SEQUENTIAL -> NORMAL" in res.stderr


def test_bench_arm_options_and_log_names():
    from localgiant.bench import log_name, parse_arm
    name, o = parse_arm("base@ra32@fadv=normal@spec=draft-mtp@md=/m/mtp.gguf@dmax=3@t8")
    assert name == "base" and o == {"read_ahead_kb": 32, "fadvise": "normal", "spec": "draft-mtp",
                                     "draft_model": "/m/mtp.gguf", "draft_max": 3, "threads": 8}
    ln = log_name("base@ra32@spec=draft-mtp@md=/a/b/mtp.gguf")
    assert "/" not in ln and ln.endswith("md=mtp.gguf")
    with pytest.raises(ValueError):
        parse_arm("base@nonsense")


def test_serve_mtp_is_opt_in_and_adds_draft_flags(moe, capsys):
    from localgiant.serve import main as serve
    args = [moe, "--ram-gb", "16", "--vram-gb", "0", "--readahead-shim", "off", "--dry-run"]
    assert serve(args) == 0
    assert "draft-mtp" not in capsys.readouterr().out          # lossless default: no speculation
    assert serve(args + ["--mtp", "head.gguf"]) == 0
    line = [x for x in capsys.readouterr().out.splitlines() if x.startswith("serve:")][0]
    assert "--spec-type draft-mtp -md head.gguf" in line


def test_mtp_head_is_in_catalog_for_pull():
    from localgiant.models import CATALOG
    heads = [e for e in CATALOG if e.id.endswith("-head")]
    assert heads and all("mtp" in e.files[0] for e in heads)


def test_lookup_tables_are_not_dense():
    from localgiant.gguf import Tensor
    for name in ("token_embd.weight", "per_layer_token_embd.weight", "blk.3.engram_table.weight"):
        assert Tensor(name, (160, 1000), 0, 0, 1000, "f").kind == "embedding", name
    assert Tensor("blk.3.attn_qkv.weight", (16, 16), 0, 0, 10, "f").kind == "attention"


def test_experts_override_is_opt_in_lossy_and_cuts_expert_bytes(moe):
    from localgiant.bench import parse_arm
    from localgiant.plan import experts_flags
    g = G.read_gguf(moe)
    base = plan(g, _machine(0.5), ctx=128)
    fewer = plan(g, _machine(0.5), ctx=128, experts=1)
    assert "--override-kv" not in base.flags
    i = fewer.flags.index("--override-kv")
    arch = g.metadata["general.architecture"]
    assert fewer.flags[i + 1] == f"{arch}.expert_used_count=int:1" == experts_flags(g, 1)[1]
    assert fewer.gb_per_token["experts_cpu"] == pytest.approx(base.gb_per_token["experts_cpu"] / K)
    assert any("LOSSY" in n for n in fewer.notes)
    assert parse_arm("base@experts=6") == ("base", {"experts": 6})


def test_assumed_disk_speed_changes_estimate_only_when_streaming(moe):
    g = G.read_gguf(moe)
    slow = plan(g, _machine(0.5), ctx=128, disk_gbs=0.5)
    fast = plan(g, _machine(0.5), ctx=128, disk_gbs=5)
    assert slow.mode == "streaming" and fast.est_tok_s > slow.est_tok_s
    assert not any("not measured" in n for n in fast.notes)
