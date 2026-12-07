#!/bin/sh
# LocalGiant router: one OpenAI-compatible endpoint in front of your local models (LiteLLM proxy).
#
#   lg-big   the big model (python -m localgiant serve model.gguf, port 8080)
#   lg-fast  optional small model for instant answers (a second llama-server, port 8001)
#   lg-auto  picks lg-fast or lg-big per request (auto_route.py), when LG_ROUTER_AUTO=1
#
#   localgiant/router/serve.sh             # then use http://127.0.0.1:4000/v1 with the printed key
#
# Environment:
#   LG_ROUTER_PORT       port on 127.0.0.1 (default 4000)
#   LG_BIG_BASE          OpenAI base URL of the big model (default http://127.0.0.1:8080/v1)
#   LG_FAST_BASE         OpenAI base URL of the small model (default http://127.0.0.1:8001/v1)
#   LG_ROUTER_AUTO       1 adds lg-auto (needs lg-fast running)
#   LITELLM_MASTER_KEY   the key clients send; otherwise read from / created in $LG_ROUTER_KEY_FILE
#   LG_ROUTER_KEY_FILE   default ~/.config/localgiant/router.key (mode 0600)
#   LG_ROUTER_INSTALL    1 (default) installs litellm[proxy] with pip --user if it is missing
#   LG_ROUTER_RUN_DIR    where the generated config goes (default ~/.cache/localgiant-router)
set -e

HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="${LG_ROUTER_PORT:-4000}"
export LG_BIG_BASE="${LG_BIG_BASE:-http://127.0.0.1:8080/v1}"
export LG_FAST_BASE="${LG_FAST_BASE:-http://127.0.0.1:8001/v1}"

if [ -z "${LITELLM_MASTER_KEY:-}" ]; then
    KEY_FILE="${LG_ROUTER_KEY_FILE:-$HOME/.config/localgiant/router.key}"
    if [ ! -s "$KEY_FILE" ]; then
        mkdir -p "$(dirname "$KEY_FILE")"
        (umask 077; printf 'sk-lg-%s\n' "$(python3 -c 'import secrets; print(secrets.token_hex(24))')" > "$KEY_FILE")
    fi
    LITELLM_MASTER_KEY="$(cat "$KEY_FILE")"
    echo "[localgiant-router] key: $KEY_FILE" >&2
fi
export LITELLM_MASTER_KEY

if ! command -v litellm >/dev/null 2>&1; then
    if [ "${LG_ROUTER_INSTALL:-1}" = "1" ]; then
        echo "[localgiant-router] installing litellm[proxy] (first start only)..." >&2
        python3 -m pip install --user --quiet "litellm[proxy]"
        PATH="$HOME/.local/bin:$PATH"
    else
        echo "[localgiant-router] litellm not installed (pip install 'litellm[proxy]')" >&2
        exit 1
    fi
fi

CONFIG="$(python3 "$HERE/build_config.py")"

echo "[localgiant-router] http://127.0.0.1:$PORT/v1 -> lg-big at $LG_BIG_BASE" >&2
# 127.0.0.1 only: expose it on your network deliberately (reverse proxy, VPN), not by default.
exec litellm --config "$CONFIG" --host 127.0.0.1 --port "$PORT"
