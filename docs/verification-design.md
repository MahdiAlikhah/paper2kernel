# Paper2Kernel v2 — Verification Upgrade Design

Status: design, 2026-12-19. Nothing in the v1 code changed yet.
Decision this document asks for: approve the phased build order in §7,
or cut a phase.

## 1. The problem v2 solves

V1's pipeline is spec → property tests → implement/repair until green.
Its weakness is circularity: the same model extracts the spec, writes the
tests, and writes the code. A green run proves the three artifacts agree
with each other. It does not prove they agree with the paper, and it does
not prove the tests would catch a wrong implementation.

Three concrete symptoms found in the v1 archive (89 run reports):

1. **Thin suites go green.** Haiku scored green on Attention and ResNet
   with 1 test against 8 and 6 spec invariants. `green+covered` catches
   this in the bench, but a single UI run still reports "passed".
2. **`demo` overclaims.** The bench calls test_prop_1 "the paper's own
   worked example", but the extraction prompt allows deriving examples
   when the paper gives none, and many recorded examples are derived
   (invented inputs, undefined names like `king_vectors`). Of 235 recorded
   spec examples, 48 are not even executable-looking expressions.
3. **The gold set is memorised.** Attention, GAN, word2vec, ResNet,
   Dropout, LayerNorm: every frontier model knows these implementations
   before reading a word. V1 scores measure model prior + harness, not
   paper extraction. There is no title-only or abstract-only baseline.

V2 adds verification that does not ask the model to grade itself.

## 2. Design principles

- **No new model calls by default.** The core upgrade (mutation scoring)
  is deterministic, local, and free. V1 already costs ~40–55k tokens and
  1.2–5.0 min per paper; v2 must not raise that.
- **Separate scores, no blended number.** Each metric answers one
  question and keeps its own denominator, the way `green+covered` already
  refuses to hide behind `green`.
- **Backward compatible bench.** `GOLD` stays frozen. New sets and
  metrics are added alongside; old bench JSONs remain comparable.
- **Report first, gate later.** New metrics are reported for one bench
  cycle before any of them becomes a pass/fail gate, so thresholds come
  from data, not taste.
- **Same security posture, stated again.** Mutation scoring executes the
  generated suite many more times. It inherits v1's rule: local,
  user-owned machine, never a public deployment without a container.

## 3. Layer A — Mutation score (the core upgrade)

### 3.1 Idea

Deliberately break the finished implementation in small, mechanical ways
(mutants). Run the generated property suite against each mutant. A mutant
that still passes ("survives") is a wrong implementation the suite cannot
distinguish from the right one. The kill rate is a direct measure of
whether the tests have teeth — independent of the model that wrote them.

This is the missing half of v1's claim. V1 proves "code passes tests".
Mutation score proves "tests would catch broken code".

### 3.2 Operators (AST, one mutation at a time)

| Op | Mutation | Why it matters for kernels |
|---|---|---|
| AOR | `+↔-`, `*↔/`, `//→*`, `%→*`, `**→*` | Formula errors are the main paper-fidelity risk (e.g. attention scale, KL sign) |
| ROR | `<↔>`, `<=↔>=`, `==↔!=` | Boundary and masking conditions |
| CRP | numeric constant `0→1`, else `c→c+1` | Wrong constants copied from the paper (0.5, 1e-8-style eps excluded, see below) |
| UOI | `-x → +x` | Sign errors in losses/gradients |
| BOR | `and↔or` | Compound conditions |

Exclusions, each learned from v1 runs:

- Constants with `0 < |c| < 0.01` (epsilons): `c+1` is not a plausible
  misreading, it is a different universe; every suite kills it and the
  score inflates.
- Nodes inside `raise`/`assert` messages: mutating an error string proves
  nothing.
- String constants: same reason.
- Constants in function default arguments (`d_model=512`,
  `num_iterations=1000`): the prototype showed these surviving because
  tests pass explicit arguments or are insensitive to ±1. They measure
  default-arg coverage, not algorithm fidelity. Exclude, or tag as a
  third category if default behaviour is ever a stated spec item.

### 3.3 Core vs guard mutants

V1 solutions contain large amounts of defensive validation (Sol's
Attention kernel: 180 lines, much of it shape checking). Mutants inside a
validation branch (an `if` whose body raises) test whether the suite
checks invalid inputs. Mutants elsewhere test whether the suite checks
the algorithm. These are different claims, so they are scored separately:

- `mutation_core` — kill rate outside validation branches. **Headline.**
- `mutation_guard` — kill rate inside validation branches. Reported,
  never gated: the paper rarely specifies invalid-input behaviour, and
  v1's own Known Limits say spec ambiguity there is a coin flip.

Without this split, a model that writes bloated validation dilutes its
own score, and a model that writes a clean kernel is punished for having
fewer guard sites. The split keeps the metric about the algorithm.

### 3.4 Sampling and execution

- Cap: **24 mutants per run** by default, sampled deterministically
  (seed 0), stratified by operator so one operator cannot dominate,
  core sites before guard sites. Deterministic sampling means two runs
  of the same solution score the same mutants.
- Execution: one pytest process per mutant running the whole suite with
  `-x` (stop at first failure). This inverts v1's one-file-per-test
  runner, which exists to isolate broken tests during repair; for
  mutation the suite is already green, so whole-suite is correct and
  roughly `n_tests`× fewer processes.
- Timeout per mutant: 30s. A timeout is reported separately, not counted
  as killed or survived — an infinite-loop mutant says something about
  the mutant, not the suite.
- Baseline first: the unmutated suite must pass in the same runner, or
  the run is not scored. (Hypothesis flakiness would otherwise read as
  mutant kills.)
- Parallelism: `min(4, cpu_count)` workers. Mutants are independent
  subprocesses, but oversubscribing a small machine makes it slower,
  not faster (measured, §9).
- Skipped tests are not passing tests. V1's runner treats pytest exit 0
  as pass, so a generated test that calls `pytest.skip(...)` counts as a
  passing check — Sol's Transformer suite has 3 such self-skips inside
  its 14/14. V2 parses the pytest summary: skipped checks are reported
  as `skipped`, excluded from `green`, and flagged in suite integrity
  alongside the existing private-helper and fixture guards.

### 3.5 Equivalent mutants and honest denominators

Some mutants are semantically identical (`x * 1 → x / 1` style cases, or
a constant in dead code). They survive every suite and cap the achievable
score below 1.0. V2 does not try to detect them automatically — that is
an undecidable problem wearing a trench coat. Instead:

- Report `killed / run` with the raw counts, plus a Wilson 95% interval
  when the cap makes the sample small.
- List surviving mutants (operator + line) in the report. A human can
  see at a glance whether a survivor is equivalent or a real hole.
- Never gate on 1.0. The prototype (§9) killed the first guess of a
  0.80 bar: the best recorded suite scored 0.79 and a 14-test suite
  scored 0.625. Report-only for the first bench cycle; if a bar is set
  from that data it will likely land near 0.60.

### 3.6 Survivor feedback loop (phase 3, opt-in)

Surviving core mutants are exactly the feedback test synthesis needs:
"your suite cannot distinguish `a - b` from `a + b` at line 42; add a
test that can." One extra synthesis round, only when survivors exist and
only when the user opts in, because it costs a model call. The new tests
must then pass on the real solution and kill their target mutant —
both checked mechanically before acceptance. This closes the loop v1
leaves open: v1 repairs code until tests pass; v2 can also repair tests
until they catch broken code.

## 4. Layer B — Example provenance (fixing `demo`)

Schema change in `spec.py`: examples become structured.

```python
class SpecExample(BaseModel):
    expr: str                 # "encode('aaabbc') == 'a3b2c1'"
    provenance: Literal["verbatim", "derived", "prose"]
    source_quote: str = ""    # paper text, required when verbatim
```

- `verbatim`: input/output pair stated in the paper; `source_quote`
  carries the supporting text so a reader can check without reopening
  the PDF.
- `derived`: constructed from the paper's description (today's silent
  fallback, now labelled).
- `prose`: stated result that is not a callable expression; never
  asserted, never scored.

Bench changes: `demo` splits into `demo_verbatim` (scored, headline) and
`demo_derived` (reported). A paper with no verbatim example scores `n/a`
on `demo_verbatim` instead of being quietly scored on invented inputs.
Old run reports load through a migration shim: string examples become
`derived` (the honest default for unlabelled data).

Extraction prompt change is one paragraph: classify each example, quote
the paper for verbatim ones, never present a derived example as stated.

## 5. Layer C — Anti-memorisation bench (`GOLD2`)

`GOLD` stays frozen for comparability. `GOLD2` is added to answer the
question GOLD cannot: does the agent read the paper, or recall it?

Three paper classes, 3–4 each:

1. **Obscure real papers** — arXiv papers with an implementable kernel
   but no famous implementation (recent, low-citation, non-ML-core
   fields welcome: a sketch, a sampler, a coding scheme).
2. **Mutated-constant papers** — synthetic excerpts where a known
   algorithm's formula is altered (attention scaled by `d_k` not
   `sqrt(d_k)`; dropout eval scaling inverted; AMSGrad max replaced by
   min). The spec and tests must follow the text. A model running on
   prior knowledge fails these in a way that is visible and fair,
   because the text is unambiguous. Names are also renamed so the title
   does not trigger recall.
3. **Ablations on GOLD** — same papers, degraded input: title-only,
   abstract-only, full text. The delta `full − title-only` is the
   extraction contribution. If it is near zero on GOLD and large on
   GOLD2, that is the honest headline about where the tool helps.

Scoring reuses every v2 metric; GOLD2 rows are never averaged into GOLD
rows.

## 6. The v2 metric suite

| Metric | Question it answers | Change from v1 |
|---|---|---|
| `api` | Are the declared names defined? | AST check instead of substring (`name in code` counts comments today) |
| `demo_verbatim` | Does it reproduce the paper's stated example? | New; replaces `demo` |
| `demo_derived` | Does it satisfy its own derived examples? | Reported only |
| `green` | Do all generated tests pass? | Unchanged |
| `cov` | Is the suite deep enough for the spec? | Unchanged |
| `mutation_core` | Would the suite catch a broken algorithm? | **New headline** |
| `mutation_guard` | Would it catch broken validation? | New, reported |
| `tokens`, `minutes` | What did the run cost? | Promoted into README table |

Provisional headline, to be confirmed after one bench cycle:
**solid = green ∧ cov ≥ 1.0 ∧ mutation_core ≥ bar**, reported as
`solid x/10` next to `green+covered`, not replacing it until the bar is
data-backed. Prototype data (§9) suggests the bar will land near 0.60,
not the 0.80 first guessed.

## 7. Build order

Each phase is independently shippable and leaves the bench comparable.

- **Phase 0 — bench-only mutation.** `mutate.py` (operators, guard/core
  split, sampling, runner), wired into `bench.py` behind `--mutate`.
  No UI, no graph change. Re-score the three recorded model benches from
  saved runs where possible. Unit tests: each operator, guard detection,
  sampling determinism, equivalent-mutant fixture, timeout accounting.
- **Phase 1 — provenance.** `spec.py` schema + extraction prompt +
  bench `demo_verbatim` + migration shim for old reports.
- **Phase 2 — GOLD2.** Paper selection, mutated-constant excerpts
  written and frozen, ablation flags in `bench.py`
  (`--input title|abstract|full`).
- **Phase 3 — UI + survivor loop.** Mutation panel in the app (opt-in
  checkbox, survivors listed with line numbers), optional one-round
  test-strengthening from survivors (§3.6).

Deferred on purpose: blind second-model test writer and differential
two-implementation comparison. Both attack circularity too, but both
cost model calls and add a second model's failure modes. Mutation
scoring gets most of the signal for free; revisit only if survivors
turn out to be mostly equivalent mutants.

## 8. Risks

- **Equivalent mutants** cap the score; handled by raw counts, survivor
  listing, and a sub-1.0 bar (§3.5).
- **Flaky property tests** (Hypothesis) can fake kills; handled by the
  baseline-first rule and by re-running a "killed" mutant's failing test
  once before counting it, if flakiness shows up in phase 0 data.
- **Runtime multiplication.** 24 mutants × suite time. Mitigated by
  whole-suite `-x` execution and 4 workers; measured in the prototype
  (§9) before committing to the cap.
- **Guard-site inflation** from validation bloat; handled by the
  core/guard split.
- **Sampling variance** at cap 24; Wilson interval reported, and the cap
  is a flag (`--mutants N`) for anyone who wants a tighter number.

## 9. Prototype evidence

A throwaway prototype of §3 (AST operators AOR/ROR/CRP/UOI/BOR,
core/guard split, cap 24, stratified deterministic sampling, whole-suite
`-x` runner, 4 workers) was run against six saved green runs from the
recorded benches. No model calls; existing artifacts only.

| Run | Tests | Cov | Sites core/guard | Mutants | Killed | `mutation_core` | Time |
|---|---|---|---|---|---|---|---|
| Sol · Attention | 14 | 1.56 | 84 / 70 | 24 | 15 | **0.625** | 55s |
| Haiku · Attention | 1 | 0.12 | 45 / 0 | 24 | 10 | **0.417** | 34s |
| Haiku · ResNet | 1 | 0.17 | 4 / 0 | 4 | 3 | 0.750 | 7s |
| Sol · GAN | 10 | 1.67 | 53 / 10 | 24 | 19 | **0.792** | 50s |
| Haiku · GAN | 10 | 1.67 | 40 / 0 | 24 | 17 | **0.708** | 42s |
| Luna · GAN | 8 | 1.33 | 15 / 20 | 24 | 17 | **0.733** | 34s |

What this proves and what it changed:

1. **The metric discriminates where `green` cannot.** All six runs are
   green. Mutation separates Haiku's one-test Attention suite (0.417)
   from Sol's 14-test suite (0.625) on the same paper, and ranks the
   three GAN suites in an order `green+covered` ties.
2. **Survivors are mostly real holes, not equivalent mutants.** In Sol's
   Attention suite, flipping the causal mask (`>=` → `<=`), inverting
   dropout scaling, and turning a residual add into a subtract all
   survived 14 tests. Those are exactly the failures a reader trusting
   the kernel would inherit. Equivalent/branch-symmetric survivors
   exist (GAN sigmoid branches) but are the minority.
3. **The 0.80 bar was wrong.** Best observed is 0.792. Hence
   report-only first, bar from data (§3.5, §6).
4. **Guard bloat is real and measurable.** Sol's Attention solution has
   70 guard sites against 84 core; Luna's GAN has more guard than core
   (20 vs 15). Without the split, both scores would mostly measure
   validation coverage.
5. **Runtime is the cost to manage.** 34–55s per run at cap 24 on a
   1.5-CPU VM (suite itself ~2.7s; 4 workers oversubscribe). On a normal
   laptop expect roughly a third of that. Bench impact: ~+5–8 min per
   10-paper model bench here, less locally. UI impact: opt-in only.
   Capping Hypothesis examples via a loaded profile was tried and did
   not help (52s vs 55s, identical kills) — the cost is suite execution
   and process startup, not property-example count. Deterministic
   Hypothesis profile is still worth adopting for reproducibility, not
   speed.
6. **Small kernels have small denominators.** Haiku's ResNet solution
   has 4 mutation sites total; 0.750 there is 3/4 and must be reported
   with counts and an interval, never as a bare rate.
7. **Self-skipping tests exist in green suites** (3 in Sol's
   Transformer run), which v1 counts as passing. Fixed in §3.4.

## 10. Open decisions

1. Cap 24 mutants (~40s/run here, less on your machine), or 16 for a
   faster UI default with 24 in the bench?
2. Report-only for the first cycle (recommended after §9), or set the
   provisional solid bar at 0.60 now?
3. GOLD2 mutated-constant excerpts: write them as fake paper text
   (cleaner) or edit real excerpts (more realistic, murkier licence)?
4. Phase order as above, or provenance (phase 1) first because it is
   the smallest change with a README-visible honesty fix?
