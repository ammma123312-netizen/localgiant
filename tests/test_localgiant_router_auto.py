"""lg-auto routing heuristic and the generated LiteLLM config."""

import asyncio
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ROUTER = ROOT / "localgiant" / "router"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"lg_{name}", ROUTER / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ar = _load("auto_route")


def _req(text, **extra):
    return {"model": "lg-auto", "messages": [{"role": "user", "content": text}], **extra}


@pytest.mark.parametrize("text", ["hi, how are you?", "مرحبا، كيف حالك؟", "what's the capital of France?"])
def test_simple_goes_fast(text):
    assert ar.explain(_req(text)) == ("lg-fast", "short simple prompt")


@pytest.mark.parametrize("text,reason", [
    ("prove that sqrt 2 is irrational", "hard task"),
    ("حلل هذا النص", "hard task"),
    ("اكتب كود يرتب قائمة", "hard task"),
    ("fix this:\n```py\nx=1\n```", "code"),
    ("what is $\\frac{1}{2}$?", "math"),
    ("x" * 401, "long prompt"),
])
def test_hard_goes_strong(text, reason):
    assert ar.explain(_req(text)) == ("lg-big", reason)


def test_tools_images_long_chats_and_empty_go_strong():
    assert ar.choose(_req("hi", tools=[{"type": "function"}])) == "lg-big"
    img = {"model": "lg-auto", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": "x"}}]}]}
    assert ar.explain(img) == ("lg-big", "non-text content")
    chat = {"messages": [{"role": "user", "content": "hi"}] * 7}
    assert ar.explain(chat) == ("lg-big", "long conversation")
    assert ar.choose({"messages": []}) == "lg-big"


def test_thresholds_from_env(monkeypatch):
    monkeypatch.setenv("LG_AUTO_FAST_MAX_CHARS", "5")
    assert ar.explain(_req("hello there")) == ("lg-big", "long prompt")


def test_hook_only_rewrites_lg_auto():
    hook = ar.proxy_handler_instance
    data = asyncio.run(hook.async_pre_call_hook(None, None, _req("hi"), "acompletion"))
    assert data["model"] == "lg-fast"
    assert data["metadata"]["lg_auto"] == {"model": "lg-fast", "reason": "short simple prompt"}
    other = {"model": "lg-big", "messages": [{"role": "user", "content": "hi"}]}
    assert asyncio.run(hook.async_pre_call_hook(None, None, other, "acompletion"))["model"] == "lg-big"


def test_build_config(monkeypatch, tmp_path):
    yaml = pytest.importorskip("yaml")
    bc = _load("build_config")
    src = yaml.safe_load((ROUTER / "litellm.yaml").read_text())
    out = bc.build(src)
    auto = next(m for m in out["model_list"] if m["model_name"] == "lg-auto")
    strong = next(m for m in out["model_list"] if m["model_name"] == "lg-big")
    assert auto["litellm_params"] == strong["litellm_params"]
    assert out["litellm_settings"]["callbacks"] == ["auto_route.proxy_handler_instance"]
    assert out["litellm_settings"]["cache"] is True  # exact cache kept
    assert bc.build(out) == out  # idempotent
    assert "lg-auto" not in {m["model_name"] for m in src["model_list"]}  # source untouched


def test_build_config_cli(tmp_path):
    pytest.importorskip("yaml")
    run = lambda **env: subprocess.run(
        [sys.executable, str(ROUTER / "build_config.py"), str(tmp_path)],
        env={"PATH": "/usr/bin:/bin", **env}, capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert run() == str(ROUTER / "litellm.yaml")
    assert run(ODYSSEUS_LOCAL_LLM="1") == str(tmp_path / "litellm.yaml")
    assert (tmp_path / "auto_route.py").read_text() == (ROUTER / "auto_route.py").read_text()
    assert run(ODYSSEUS_LOCAL_LLM="1", LG_ROUTER_AUTO="0") == str(ROUTER / "litellm.yaml")
