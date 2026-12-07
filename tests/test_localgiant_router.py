"""The standalone LiteLLM router (localgiant/router/serve.sh, litellm.yaml)."""

import os
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ROUTER = ROOT / "localgiant" / "router"
SERVE = ROUTER / "serve.sh"


def test_config_models_and_key():
    yaml = pytest.importorskip("yaml")
    cfg = yaml.safe_load((ROUTER / "litellm.yaml").read_text())
    by_name = {m["model_name"]: m["litellm_params"] for m in cfg["model_list"]}
    assert by_name["lg-big"]["api_base"] == "os.environ/LG_BIG_BASE"
    assert by_name["lg-fast"]["api_base"] == "os.environ/LG_FAST_BASE"
    assert cfg["general_settings"]["master_key"] == "os.environ/LITELLM_MASTER_KEY"


def _fake_litellm(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake = fake_bin / "litellm"
    fake.write_text('#!/bin/sh\necho "ARGS $*"\necho "KEY $LITELLM_MASTER_KEY"\n'
                    'echo "BIG $LG_BIG_BASE"\necho "FAST $LG_FAST_BASE"\n')
    fake.chmod(0o755)
    env = {k: v for k, v in os.environ.items()
           if k not in ("LITELLM_MASTER_KEY", "LG_BIG_BASE", "LG_FAST_BASE", "LG_ROUTER_AUTO")}
    env["PATH"] = f"{fake_bin}:{os.environ['PATH']}"
    return env


def _run(env):
    res = subprocess.run(["sh", str(SERVE)], env=env, capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr
    return dict(line.split(" ", 1) for line in res.stdout.splitlines() if " " in line)


def test_serve_creates_private_key_and_reuses_it(tmp_path):
    env = _fake_litellm(tmp_path)
    key_file = tmp_path / "cfg" / "router.key"
    env.update(LG_ROUTER_PORT="4555", LG_ROUTER_KEY_FILE=str(key_file))
    out = _run(env)
    assert "--host 127.0.0.1 --port 4555" in out["ARGS"]
    assert out["ARGS"].startswith(f"--config {ROUTER}/litellm.yaml")  # no auto routing by default
    key = key_file.read_text().strip()
    assert out["KEY"] == key and key.startswith("sk-lg-") and len(key) > 20
    assert stat.S_IMODE(key_file.stat().st_mode) == 0o600
    assert out["BIG"] == "http://127.0.0.1:8080/v1" and out["FAST"] == "http://127.0.0.1:8001/v1"
    assert _run(env)["KEY"] == key


def test_serve_env_key_wins_and_auto_builds_config(tmp_path):
    pytest.importorskip("yaml")
    env = _fake_litellm(tmp_path)
    env.update(LITELLM_MASTER_KEY="sk-from-env", LG_ROUTER_KEY_FILE=str(tmp_path / "k"),
               LG_ROUTER_AUTO="1", LG_ROUTER_RUN_DIR=str(tmp_path / "run"))
    out = _run(env)
    assert out["KEY"] == "sk-from-env" and not (tmp_path / "k").exists()
    assert out["ARGS"].startswith(f"--config {tmp_path}/run/litellm.yaml")
