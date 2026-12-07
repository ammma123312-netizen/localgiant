---
name: lg-experiment
description: Design, run and record a LocalGiant speed experiment (llama.cpp on a model bigger than RAM) so the result is trustworthy. Use before claiming any speed-up, when testing a new flag, OS setting, shim or llama.cpp version, or when the user asks "does X make it faster".
---

# Running a LocalGiant experiment

A claim is only as good as the run behind it. Follow every step.

## 1. Write the hypothesis first
One sentence with a mechanism and a predicted number, e.g. "llama.cpp's FADV_SEQUENTIAL doubles
read-ahead; undoing it should cut disk GB/token by ~30% (the ra64 arm read 0.136 vs 0.19)".
If you cannot predict a direction, read the code path first (llama.cpp src/llama-mmap.cpp,
the kernel's mm/filemap.c read-around) until you can.

## 2. Pick arms that isolate one variable
`python -m localgiant.bench ... --arms 'base,base@OPTION'`. Options: `@tN`, `@raKB`, `@im=PATH`,
`@fadv=normal|random`, `@spec=TYPE`, `@md=PATH`, `@dmax=N`; arm names `base`, `pin`, `pin-dense`.
Always include `base` in the same run (days differ by ~10%). Add a new option to `parse_arm`
rather than editing flags by hand, so the run is reproducible from its arm string.

## 3. Run it under a real memory limit
- Needs root: cgroup memory limit (`--ram-gb`, below the model size, e.g. 8 for a 20 GB model),
  caches dropped before each arm, `--pressure-gb` to simulate other programs.
- Long runs go in the background (`run_in_background`), output to the scratchpad, then a single
  `until ! pgrep -f localgiant.bench` wait. Never poll with sleep.
- One experiment at a time: two runs share the disk and the page cache and spoil each other.

## 4. Read the result correctly
- Primary metric: `decode_disk_gb_per_token` (stable). Then `prefill_disk_gb_mean`, then tok/s.
- `identical_text_across_arms` must be `true` for any change presented as lossless. If false,
  the change is lossy or nondeterministic: say so.
- Differences in tok/s under ~10% are noise unless disk bytes move with them.
- Check the logs (`--log-prefix`) that the option really applied (e.g. the shim prints
  `lg_readahead: fd N SEQUENTIAL -> NORMAL`).

## 5. Record it
- Add a table to docs/localgiant/REPORT.md (Arabic) with: memory, arm, tok/s, disk/token, prefill,
  and one paragraph "why" that explains the mechanism, including negative results.
- If it changes a default, change the code default in the same commit and update README's
  results table and the planner constants if needed (plan.py comments cite the measurement).
- Keep the JSON in the scratchpad and quote its numbers exactly; never round to flatter.

## Reference setup used so far
Qwen3.6-35B-A3B Q4_K_M (20.5 GB; dense 2.13 GB/token, experts 0.57 GB/token, expert 1.77 MB),
4 cores AVX-512, 8 GB cgroup, 3 prompts (ar, en, code), 64 tokens each, greedy.
