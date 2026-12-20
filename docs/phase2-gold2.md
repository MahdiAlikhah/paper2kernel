# Paper2Kernel Phase 2 — GOLD2 anti-memorisation bench

Built 2026-12-19, on top of Phase 0+1. GOLD papers are famous; v1 could
not distinguish reading from reciting. Phase 2 makes memorisation a
measurable gap.

## What changed

- **`gold2.py` (new)** — 10 mutated-constant fixtures: softmax T=2, leaky
  ReLU slope 0.3, dropout p=0.25, count-first RLE, EMA decay 0.8,
  LayerNorm eps 1e-3, sigmoid steepness 2, Swish beta 2, smoothed Jaccard,
  BM25 k1=2.0/b=0.5. Each excerpt states the changed definition, the
  public API, and a worked example computed from the changed definition.
  Each fixture carries a probe expression + mutated expected value, scored
  against the finished kernel as an external oracle (`probe_passes`).
  Reference/original implementations are in the module for validation
  only; the agent sees the excerpt source and nothing else.
- **`papers.py`** — `fetch_paper_ablation(ref, mode)`: `title` (title
  only — anything produced is memorisation by construction), `abstract`
  (title + abstract), `full` (normal fetch).
- **`bench.py`** — `--gold2` runs fixtures with probe scoring,
  `--ablation title|abstract` runs GOLD with ablated source,
  `--compare A B` prints the memorisation gap (green+covered,
  demo_verbatim, mutation_core, probe pass rate) with no model calls.
  Rows carry `suite`, `probe_pass`, `probe_mutation`. Results land in
  `bench_<tag>_gold2.json` / `bench_<tag>_ablation-<mode>.json`. GOLD
  itself is untouched and stays frozen.
- **Tests** — `test_gold2.py` (6: ten unique fixtures, every probe passes
  the mutated reference and fails the memorised original, no oracle
  leakage into source, probe rejects broken code, ablation sources,
  compare gap math).
- **`README.md`** — GOLD2 section with commands and interpretation.

## Verification

- All 10 fixtures discriminate: mutated reference passes probe, original
  algorithm fails it (checked directly and in tests).
- `--compare` exercised on the real recorded bench files.
- Full suite: 57 passed, 2 failed — the same two Gradio-version failures
  that reproduce on unmodified v1 in this environment.

## Not measured yet

No live GOLD2/ablation run: that needs a live endpoint and roughly a
normal bench's token spend per suite (~40-55k tokens/paper on GOLD;
GOLD2 excerpts are shorter). The memorisation gap is infrastructure-ready,
not yet a number. Phase 3 (UI panel + survivor feedback) remains unbuilt.
