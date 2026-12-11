# LocalGiant: instructions for developing this project

LocalGiant runs language models that are **bigger than the machine's RAM** on an ordinary PC,
on top of an **unmodified llama.cpp**, with **no hosted service** and **no quality loss**.
User-facing docs are in Arabic (with an English summary); code, comments and these notes are in English.

## Rules that do not bend
1. **Local only.** Nothing may depend on free CI runners, free hosting, or someone else's servers
   to run a model. (The project was once ASA, a swarm on free GitHub Actions runners; it was removed
   on purpose: see docs/localgiant/HISTORY-ASA.md.) CI runs unit tests only.
2. **Lossless by default.** A default may change *where* bytes live and *how* they are read, never
   *what* is computed. Anything that changes weights, routing or sampling (quantization choice,
   expert skipping, cache-aware routing) is opt-in, labeled lossy, and never on by default.
   Existing opt-in lossy switches: `serve --experts N` (fewer routed experts), `serve --mtp` (text may change).
   Measure quality with `llama-perplexity --kl-divergence` against the unmodified model (see REPORT 4-ز).
   Note: moving experts between CPU and GPU can flip near-tied routing decisions (IsoMoE,
   arXiv 2611.27604), so "identical text" claims hold for a fixed placement only.
3. **Measure before you claim.** No speed number goes into README/REPORT without a `localgiant bench`
   run behind it (JSON kept), with `identical_text_across_arms: true`. Negative results are reported
   too (pinning lost; it is documented, not hidden). Disk bytes per token are the primary metric;
   tok/s varies about 10% between identical runs.
4. **No engine fork.** Improvements go through llama.cpp's flags, the OS (page cache, read-ahead,
   mlock), or tiny shims (localgiant/native). If something truly needs engine changes, write it up
   in RESEARCH.md section 6 instead.

## Layout
| path | what |
|---|---|
| `localgiant/gguf.py` | GGUF header reader (works on local files and HTTP range streams) |
| `localgiant/plan.py` | placement planner + speed model (LRU hit = share^0.25, measured) |
| `localgiant/serve.py` | probe, plan, optional pin, read-ahead shim, launch llama-server |
| `localgiant/models.py` | `pick` (ranks a catalog from remote headers) and `pull` (resumable download) |
| `localgiant/native/` | `lg_readahead.c`: LD_PRELOAD shim, built on first use with `cc` |
| `localgiant/tune.py` | drive read-ahead (root) |
| `localgiant/residency.py` | mlock/mincore residency manager (opt-in, did not beat LRU) |
| `localgiant/bench.py` | cgroup experiments: drop caches, per-arm options, disk bytes from /proc |
| `localgiant/estimate.py` | coarse estimates for models not described by a GGUF header |
| `localgiant/router/` | optional LiteLLM endpoint (lg-big / lg-fast / lg-auto) |
| `docs/localgiant/` | RESEARCH.md (papers, projects), REPORT.md (every measurement), HISTORY-ASA.md |
| `docs/localgiant/results/` | the bench JSON behind every number in REPORT.md (rule 3) |

## Commands
```bash
python -m pytest -q                          # all tests, a few seconds, no model needed
python -m localgiant pick --ram-gb 8         # needs network (HF headers)
python -m localgiant serve MODEL.gguf --dry-run
sudo python -m localgiant bench --server LLAMA_SERVER --model MODEL.gguf --ram-gb 8 \
     --arms base,base@fadv=normal --n-predict 64 --out results.json
```

## Skills for this repository
- `.claude/skills/lg-experiment`: design, run and record a benchmark correctly.
- `.claude/skills/lg-research`: survey new papers, projects and llama.cpp changes, and file them.
- `.claude/skills/lg-ship`: the checklist before committing (tests, numbers, docs, branch).

## Subagents for this repository (`.claude/agents/`)
- `lg-reviewer`: read-only review of a change against the rules above; checks every number against docs/localgiant/results/. Run it before `lg-ship`.
- `lg-scout`: finds new papers, projects and llama.cpp PRs, and sorts them into "usable today" vs "needs engine changes".
