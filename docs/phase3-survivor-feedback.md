# Paper2Kernel Phase 3 — UI mutation panel + survivor feedback loop

Built 2026-12-19, on top of Phase 0+1+2. Mutation scoring stops being
bench-only: opt-in, a green run can now check itself and close the holes.

## What changed

- **`agent.py`** — new graph nodes `mutation_check` (no model calls;
  scores the green suite, records history) and `strengthen_tests`
  (surviving core mutants fed back to the model, which writes new tests
  with literal expected values from the spec; it sees the spec and mutant
  segments, not the full implementation). Routing: green + opt-in ->
  mutation check -> strengthen (bounded, max 3 rounds) -> re-verify ->
  re-score -> finalize. A proposed test is kept only if it passes the
  original implementation; wrong-value proposals are discarded and
  counted, never allowed to turn a green run red. Kept tests are
  renumbered after the existing suite so example-check positions hold.
  `finalize` stop_reason carries mutation_core and the round trajectory.
- **`app.py`** — UI checkbox "Mutation check + strengthen tests" +
  rounds slider (1-3), Mutation report accordion panel (JSON: score,
  survivors with lines), run log shows the formatted mutation report and
  kept/discarded counts, saved run report includes mutation +
  mutation_history + strengthen_rounds.
- **`mutate.py`** — `format_report()` markdown panel (core/guard rates,
  CI, baseline skips, survivors, trajectory).
- **`bench.py`** — `--strengthen [--strengthen-rounds N]`; rows carry
  mutation fields from the run itself plus mutation_history, so
  before/after strengthening is comparable across models. `--mutate`
  does not double-score a strengthened run.
- **Tests** — +2 in `test_agent.py`: full loop with fake LLM (weak suite
  mutation_core 0.0 -> 1.0 after one kept literal test; wrong-value
  proposal discarded) and opt-in routing off by default.
- **`README.md`** — survivor-feedback section.

## Verification

- Loop exercised end-to-end with a fake LLM, twice (manual + test):
  0.0 -> 1.0, kept=1, discarded wrong-value test, status passed with
  trajectory in stop_reason.
- Full suite: 59 passed, 2 failed — the same two Gradio-version failures
  that reproduce on unmodified v1 in this environment. The UI itself was
  compile-checked and wiring-reviewed, not launched (Gradio version in
  this environment differs from the pinned one); first launch on
  A local run is the real UI test.

## Cost / limits

Per strengthening round: one extra model call + one mutation pass
(~30-60s on a small machine). Equivalent mutants can survive forever;
rounds are capped and survivors are reported, not chased indefinitely.
Guard mutants are reported but not targeted. Live strengthening quality
depends on the model writing literal-value tests, unmeasured until a
real run with a live endpoint.
