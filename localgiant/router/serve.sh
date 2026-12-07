#!/bin/sh
# Start the LocalGiant router (LiteLLM proxy with localgiant/router/litellm.yaml) inside the Odysseus container.
# Started in the background by docker/entrypoint.sh.
#
# Environment:
#   LG_ROUTER            1 to enable (default off)
#   LG_ROUTER_PORT       port on 127.0.0.1 (default 4000)
#   LG_BIG_BASE     OpenAI base URL of the big model (llama-server, Colibri, ...)
#                         (default http://127.0.0.1:8080/v1)
#   LITELLM_MASTER_KEY    optional; otherwise read from data/localgiant_router.key (see seed_endpoint.py)
#   LG_ROUTER_INSTALL    1 (default) installs litellm[proxy] with pip --user if it is missing
#   LG_ROUTER_AUTO       1 adds the lg-auto model (auto_route.py); defaults to
#                         ODYSSEUS_LOCAL_LLM because it needs lg-fast
#   LG_ROUTER_RUN_DIR    where the generated config goes (default ~/.cache/localgiant-router)
set -e

if [ "${LG_ROUTER:-0}" != "1" ]; then
    exit 0
fi

HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="${LG_ROUTER_PORT:-4000}"
export LG_BIG_BASE="${LG_BIG_BASE:-http://127.0.0.1:8080/v1}"

LITELLM_MASTER_KEY="$(python "$HERE/seed_endpoint.py" --print-key)"
export LITELLM_MASTER_KEY

if ! command -v litellm >/dev/null 2>&1; then
    if [ "${LG_ROUTER_INSTALL:-1}" = "1" ]; then
        echo "[localgiant-router] installing litellm[proxy] (first start only)..."
        python -m pip install --user --quiet "litellm[proxy]" || {
            echo "[localgiant-router] pip install failed; router not started" >&2
            exit 0
        }
        PATH="$HOME/.local/bin:$PATH"
    else
        echo "[localgiant-router] litellm not installed and LG_ROUTER_INSTALL=0; router not started" >&2
        exit 0
    fi
fi

CONFIG="$(python "$HERE/build_config.py")"

echo "[localgiant-router] LiteLLM on 127.0.0.1:$PORT -> lg-big at $LG_BIG_BASE"
# 127.0.0.1 only: the app is the sole client; public traffic goes through Odysseus.
exec litellm --config "$CONFIG" --host 127.0.0.1 --port "$PORT"
