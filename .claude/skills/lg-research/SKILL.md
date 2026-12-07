---
name: lg-research
description: Survey new research papers, open-source projects and llama.cpp changes relevant to running big models on small machines, decide what applies to LocalGiant, and record it in docs/localgiant/RESEARCH.md. Use when asked to look for new techniques or to update the research notes.
---

# Research update for LocalGiant

## 1. Search broadly, newest first
- Papers: alphaXiv `discover_papers` with `prioritize: "recency"`, one broad call per axis:
  (a) MoE offloading / expert streaming from SSD / expert caching on consumer hardware,
  (b) speculative decoding or MTP with offloaded MoE, (c) lossless weight compression,
  (d) KV cache on small machines. Read the full text (`get_paper_content`) of the 2-4 closest ones;
  if the result is saved to a file, read it in chunks before summarizing.
- Projects: web search for new engines (e.g. FreeToken, KTransformers, Tideway code), and
  read their README rather than secondary coverage.
- llama.cpp: shallow-clone the latest master (`add_repo ggml-org/llama.cpp` gives read access,
  then `git clone --depth 1`), and grep `common/arg.cpp` for new flags and `src/llama-mmap.cpp`
  for how the model file is read. Feature PRs are often unmerged for months: check master, not PR titles.

## 2. Classify every item
For each: what it changes, whether it is **lossless** (same text) or **lossy**, whether it needs
**engine changes** or can be done from outside (flags, OS, LD_PRELOAD shim, file layout), and the
expected effect in the bandwidth law: time/token = sum(bytes from tier / tier bandwidth).

## 3. Turn the best one into an experiment
Pick the item with the largest expected effect that can be done without forking the engine, write
a hypothesis, and run it with the lg-experiment skill. A paper's speed-up on an H100 server is not
evidence for a 4-core laptop.

## 4. Record
docs/localgiant/RESEARCH.md (Arabic): add rows to the paper/project tables with arXiv IDs and links,
update section 5 (what we learned, with measured numbers) and section 6 (roadmap ordered by
expected effect). Cite only what you read; mark claims from secondary sources as such.
