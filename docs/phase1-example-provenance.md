# Paper2Kernel Phase 1 — example provenance

Built 2026-12-19, on top of Phase 0. The v1 `demo` metric mixed
paper-stated, model-constructed and prose examples into one list of strings
and scored them as "the paper's own worked example". Phase 1 labels every
example and splits the score.

## What changed

- **`spec.py`** — new `SpecExample {expr, provenance, source_quote}` with
  provenance `verbatim` / `derived` / `prose`. A verbatim claim without a
  source quote is downgraded to derived by validator. Legacy v1 string
  examples migrate on load (saved specs, browser sessions): executable
  strings become derived, the rest prose — never upgraded to verbatim.
  Helpers: `normalize_example(s)`, `provenance_counts`.
- **`agent.py`** — extraction prompt teaches the three labels and demands a
  quote for verbatim. Test-synthesis contract split: `test_prop_1` asserts
  verbatim examples when they exist, otherwise derived; derived examples go
  in the next test when verbatim took the first; prose is never asserted;
  verbatim and derived never mix in one test.
- **`bench.py`** — `score()` returns `demo_verbatim` (headline, aliased as
  `demo`), `demo_derived`, applicability flags and `examples_provenance`
  counts; summary prints both. New `--provenance runs/bench_<label>.json`
  restates a recorded bench from saved run reports and writes
  `bench_<label>_prov.json` without touching the original. Also removed a
  duplicated `_print_rows`/`main` that shipped in the Phase 0 zip
  (functional, but sloppy — second copy was the one running).
- **Tests** — `test_spec.py` (6: legacy migration, quote downgrade, prose
  never executable, empty expr, counts, roundtrip), +3 in `test_bench.py`
  (split-check scoring, unquoted downgrade, legacy restatement with
  original untouched).
- **`README.md`** — metric table split, provenance explained, recorded
  results restated as `demo_derived` with `demo_verbatim` n/a.

## Recorded benches restated (no model calls)

All 30 recorded specs: **0 labelled verbatim examples**. Examples restate
as derived/prose (Sol 34/0, Haiku 38/2, Luna 25/1) and the old demo numbers
become demo_derived: Sol 9/10, Haiku 8/10, Luna 8/10, demo_verbatim n/a
everywhere. That is not a regression — it is the first honest statement of
what v1 measured. Verbatim measurement starts with the next live bench run.

## Verification

- `test_spec + test_bench + test_mutate + test_papers`: 31 passed.
- Full suite: 51 passed, 2 failed — the same two Gradio-version failures
  that reproduce on unmodified v1 in this environment.

## Not in Phase 1 (by design)

GOLD2 anti-memorisation bench (Phase 2), UI mutation panel + survivor
feedback loop (Phase 3). No live bench was run: verbatim labelling quality
depends on the extraction model actually quoting, which only a real run
with a live endpoint can measure.
