# Paper2Kernel Phase 0 — bench-only mutation scoring

Built 2026-12-19 from the v2 verification design. Report-only: no gate,
`green+covered` stays the headline until a full bench cycle sets a bar.

## What changed

- **`mutate.py` (new)** — AST mutation scoring, stdlib only, no model calls.
  Operators AOR/ROR/CRP/UOI/BOR; core vs guard split (validation branches
  scored separately); epsilon constants, function defaults, decorators and
  raise/assert messages excluded; deterministic stratified sampling, cap 24;
  whole-suite pytest runner with deterministic Hypothesis profile; timeouts
  count as neither killed nor survived; rates ship with counts + Wilson 95%
  interval; survivors listed with operator, line and source segment.
  CLI: `python mutate.py runs/<run_dir> [--mutants N] [--json]`
- **`bench.py`** — `--mutate` scores green runs during a bench;
  `--rescore runs/bench_<label>.json` scores recorded runs with no model
  calls and writes `bench_<label>_mut.json` without touching the original;
  `--mutants N` sets the cap. MUT column + pooled/mean summary, reported
  not gated. Agent stack imports are now lazy, so scoring/`--rescore`/
  `--help` work without LangChain/Gradio installed. `api` metric now checks
  AST-defined names instead of substring mentions.
- **`agent.py`** — self-skipping tests no longer count as passing (pytest
  exits 0 on skip; recorded green suites hid checks this way), and test
  synthesis rejects `pytest.skip`/`skipif` suites up front.
- **Tests** — `test_mutate.py` (11 tests: operators, guard split, exclusions,
  sampling determinism, Wilson bounds, timeout accounting, red-baseline
  unscored, equivalent mutant listed, thin-vs-strong discrimination, skip
  counting), +2 in `test_bench.py`, +1 in `test_agent.py`.
- **`README.md`** — mutation section with commands, metrics, cost, and the
  report-not-gated rule.
- **Small safety fixes** — `.env` added to `.gitignore`; `numpy` added to
  `requirements.txt` (generated code imports it; it was only transitive).

## Verification

- `test_mutate.py + test_bench.py + test_papers.py`: 22 passed.
- Full suite with agent tests: 41 passed, 2 failed —
  `test_usage_line_and_zip_export` and `test_session_roundtrip_and_no_key_stored`
  fail identically on the unmodified v1 code in this environment
  (installed Gradio differs from the pinned `gradio==6.33.0`; httpx
  InvalidURL on import). Not a Phase 0 regression; re-check on your machine
  with pinned deps.
- All three recorded benches re-scored from saved runs (17 green runs,
  cap 24, no model calls), results in `runs/bench_*_mut.json`:
  Sol mean mutation_core 0.707 (pooled 117/166), Haiku 0.667 (81/132),
  Luna 0.494 (29/63). Ranking matches green+covered; per-paper range is
  wide (0.0–1.0). Notable: Haiku RNNsearch 19/19 green, cov 3.2,
  mutation_core 0.0 — invariant-only assertions, no literal values;
  Haiku VAE and LayerNorm suites killed everything sampled (1.0);
  Sol word2vec 18/18 green scored 0.458. If a provisional 0.60 bar were
  applied to green+covered runs today: Sol 4/10, Haiku 4/10, Luna 1/10.
  Still report-only; one cycle is not a bar.

## Not in Phase 0 (by design)

Example provenance (Phase 1), GOLD2 anti-memorisation bench (Phase 2),
UI panel + survivor feedback loop (Phase 3). No mutation gate/threshold yet.
