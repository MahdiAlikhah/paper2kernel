# Paper2Kernel

I read a lot of papers, and I kept wishing I could just run the idea instead
of re-deriving it from the equations. So I built this: paste an arXiv paper,
an excerpt, or even a plain idea, and it gives you a small working Python
implementation of the core algorithm.

It works in three steps. First the model reads the paper and writes down a
spec — the public functions, the invariants, the examples. Then it writes
property tests from that spec, before any implementation exists. Only then
does it write the code, and it keeps repairing until the tests pass.

The part I care about most: the same model writes the spec, the tests, and
the code, so "all tests pass" can just mean three artifacts agreeing with
each other. A lot of this repo is about not fooling yourself there. More on
that below.

## Does the model matter? Yes, a lot

I ran the same 10 papers through the same harness and only changed the model:

| model | api | demo_derived* | green | **green+covered** | tests written |
|---|---|---|---|---|---|
| gpt-6.2-sol | 10/10 | 9/10 | 7/10 | **7/10** | 131 |
| claude-haiku-5-5 | 10/10 | 8/10 | 7/10 | **5/10** | 88 |
| gpt-6-luna | 10/10 | 8/10 | 3/10 | **3/10** | 80 |

Look at `green+covered` — the suite passes *and* actually covers what the
spec asked for. The gap between the top and bottom row is the gap between
"7 of 10 papers turn into usable code" and "3 of 10". If you try this with a
weak model and it fails, try a stronger one before deciding the tool doesn't
work.

`green` on its own lies a bit. Haiku and Sol both show 7/10 green, but two
of Haiku's greens came from writing one test where the spec called for eight.
Passing is easy when you barely test anything, which is why I report
coverage next to it.

\* These runs were recorded before I added example provenance, so the demo
column is restated honestly as derived-example scores. `demo_verbatim` is
n/a for them. See Benchmarking below.

Every model got the API names right on all 10 papers and passed its derived
examples on 8–9 of them. That's about the realistic ceiling for this
approach, and honestly it's high enough to be useful when you're trying to
understand a paper.

## Run it locally

```bash
pip install -r requirements.txt
python app.py
```

That opens http://127.0.0.1:7860.

In the input box you can paste:

- an arXiv id — `1706.03762`
- an arXiv URL — `https://arxiv.org/abs/1706.03762`
- paper text
- a plain idea — "a streaming quantile sketch"

Ids and URLs get downloaded automatically (metadata plus the first 12 PDF
pages). If the PDF has no text layer, it falls back to the abstract.
Anything else is treated as text and sent straight through.

Set your endpoint in the left panel, or put it in a `.env` next to `app.py`:

```
BASE_URL=https://api.openai.com/v1
API_KEY=sk-...
MODEL_ID=gpt-4o-mini
```

Any OpenAI-compatible endpoint works — OpenRouter, Groq, vLLM, llama.cpp
server, LM Studio, Ollama's `/v1`. If your model doesn't like tool calls,
switch the structured output mode to `json_schema` or `json_mode`.

## Repo layout

```
app.py       Gradio UI (python app.py)
agent.py     LangGraph pipeline: spec -> tests -> implement/repair -> verify
spec.py      Structured spec schema, incl. example provenance
papers.py    arXiv fetch + title/abstract ablations
mutate.py    Mutation scoring (no model calls)
gold2.py     Anti-memorisation fixtures
bench.py     Benchmarks: GOLD, GOLD2, ablations, rescoring
tests/       Unit tests (no model or network needed)
results/     Recorded bench runs
docs/        Verification design + phase notes
```

Run the tests with `python -m pytest tests/ -q`. The core verification
tests only need pytest, hypothesis, pydantic and numpy; the agent tests also
import the app stack from `requirements.txt`.

## Benchmarking a model

`bench.py` runs a frozen set of 10 arXiv papers, one per field, and scores
the things that matter if your goal is "read this paper, get the idea":

```bash
python bench.py                                  # uses .env
python bench.py --model claude-sonnet-4.5 --label claude
python bench.py --only 1706.03762                # one paper
```

| metric | meaning |
|---|---|
| `api` | did it define every name the spec declared? |
| `demo_verbatim` | does an example the paper itself states pass? |
| `demo_derived` | do examples the model constructed pass? (weaker, reported separately) |
| `tests` | how many property checks pass |
| `cov` | tests written ÷ invariants in the spec (>1.0 means real depth) |
| `green` | every check passed |
| `green+covered` | green **and** cov ≥ 1.0 — the only cross-model number worth comparing |

`green` alone misleads: a model that writes one test goes green much more
easily than one that writes sixteen. `cov` exposes that, and
`green+covered` is the honest headline.

`demo_verbatim` is the one I actually care about, so every spec example now
carries provenance. `verbatim` means the paper itself states the example,
and the stating text has to be quoted in `source_quote` — claim verbatim
without a quote and it gets downgraded automatically. `derived` means the
model built the example from the paper's description. `prose` means the
paper states a result that isn't a callable expression, so it's never
asserted. By contract, `test_prop_1` asserts the verbatim examples when
they exist and the derived ones otherwise; when verbatim examples take the
first test, derived ones go in the next, so the two scores never mix. If a
paper has no example of a given kind, that score is `n/a` rather than a
failure.

### Recorded results (10 papers, max_attempts=5)

The recorded runs predate provenance, so their examples are unlabelled.
Restating them (`python bench.py --provenance runs/bench_sol.json`, which
writes `bench_*_prov.json`) puts every example in derived/prose and
`demo_verbatim` at n/a across all 30 specs. The old `demo` column was a
derived-example measurement wearing a verbatim label, and the table now
says so.

| model | api | demo_derived (v1 demo) | green | **green+covered** | tests |
|---|---|---|---|---|---|
| gpt-6.2-sol | 10/10 | 9/10 | 7/10 | **7/10** | 131/149 |
| claude-haiku-5-5 | 10/10 | 8/10 | 7/10 | **5/10** | 88/92 |
| gpt-6-luna | 10/10 | 8/10 | 3/10 | **3/10** | 80/93 |

Haiku goes green on 7 papers but only writes enough tests to cover the spec
on 5 — the other 2 greens are thin suites. Sol goes green *and* covers the
spec on all 7, writing 131 checks to Luna's 80.

Results land in `runs/bench_<label>.json`, so you can compare models
directly. `GOLD` in `bench.py` is frozen — if you want different papers,
add a new list instead of editing it, or old scores stop being comparable.

One warning: run-to-run variance is real. Temperature is 0, but sampling
still isn't fully deterministic, so run a model twice before trusting a
small difference.

### Mutation score: would the tests catch a broken kernel?

Green only proves the code passes the generated tests. Since the same model
wrote the spec, the tests and the code, green can mean three artifacts
agreeing with each other and all being wrong together.

So `mutate.py` breaks the finished implementation in small mechanical ways —
flip `+` to `-`, `<` to `>`, nudge a constant, drop a sign — and runs the
suite against each broken version. If a mutant still passes, your suite
can't tell that wrong implementation from the right one. That's a hole,
and now you can see it.

```bash
python bench.py --mutate                       # bench + mutation on green runs
python bench.py --rescore runs/bench_sol.json  # score saved runs, no model calls
python mutate.py runs/<run_dir>                # one saved run, survivors listed
```

| metric | meaning |
|---|---|
| `mutation_core` | kill rate for mutants in the algorithm itself — the headline |
| `mutation_guard` | kill rate inside validation branches (reported, never gated: papers rarely say what invalid input should do) |

Mutants are sampled deterministically (cap 24, spread across operators, core
before guard). Timeouts count as neither killed nor survived. Rates come
with raw counts and a Wilson 95% interval, because 3/4 on a tiny kernel
isn't a precise 0.75. Surviving mutants are listed with line numbers in the
bench JSON — some of them are equivalent mutants no suite could kill, and
you should be able to see which.

Mutation is **reported, not gated**. `green+covered` stays the headline
until a full bench cycle gives me a mutation bar from actual data instead
of a guess. Re-scoring the recorded benches from their saved runs (green
runs only):

| model | green+covered | mutation_core mean | pooled killed |
|---|---|---|---|
| gpt-6.2-sol | 7/10 | 0.707 | 117/166 |
| claude-haiku-5-5 | 5/10 | 0.667 | 81/132 |
| gpt-6-luna | 3/10 | 0.494 | 29/63 |

The ranking agrees with `green+covered`; the per-paper detail doesn't. A
14-test Attention suite scored 0.583 while a 1-test suite for the same
paper scored 0.417 — both green, very different evidence, and a flipped
causal mask survived all 14 tests. At the other extreme, one RNNsearch
suite went 19/19 green with cov 3.2 and scored **0.0**: it only asserts
invariants like "softmax sums to 1" and "shapes are right", which hold for
almost any broken variant, and never checks a single literal value. That
hole is exactly what this metric exists to expose, and neither `green` nor
`cov` can see it.

Cost: no model calls, roughly 30–60 seconds per green run at cap 24 on a
small machine, less on a laptop. Self-skipping tests don't count as passing
anywhere in the pipeline anymore — pytest exits 0 on skip, and some
recorded green suites were quietly hiding checks that way.

### GOLD2: reading the paper, or reciting it?

The GOLD papers are famous. A model might reproduce them from memory
without reading anything, and the bench can't tell the difference. GOLD2
(`gold2.py`) is my attempt to catch that: ten short excerpts that define
familiar algorithms with one constant or convention deliberately changed —
softmax at temperature 2, leaky ReLU slope 0.3, count-first run-length
encoding, BM25 with k1=2.0/b=0.5. Each excerpt includes a worked example
computed from the changed definition. A model that actually reads the
excerpt implements the changed version. A model reciting from memory
implements the original.

Each fixture also carries a probe: an expression evaluated against the
finished kernel that has to match the mutated value, which the original
algorithm doesn't produce. The probe is scored outside the generated suite,
so self-grading can't inflate it. The fixture tests check that every probe
passes the mutated reference and fails the memorised original.

```bash
python bench.py --gold2 --mutate        # GOLD2 fixtures, probe + mutation
python bench.py --ablation title        # GOLD papers, title only
python bench.py --ablation abstract     # GOLD papers, title + abstract
python bench.py --compare runs/bench_sol.json runs/bench_sol_gold2.json
```

Ablations attack the same problem from the other side: give the agent only
a title, and anything it produces is memorisation by construction.
`--compare` prints the gap between two bench files (green+covered,
demo_verbatim, mutation_core, probe pass rate). A big GOLD-over-GOLD2 or
full-over-title gap is your memorisation estimate; a small one is evidence
the pipeline actually reads. GOLD stays frozen either way — GOLD2 and the
ablations report alongside it, never replace it.

### Survivor feedback: closing the holes mutation finds

This one is opt-in and off by default, in both the UI (checkbox + rounds)
and the bench (`--strengthen --strengthen-rounds 1`). After the suite goes
green, the kernel gets mutation-checked, and the surviving core mutants are
fed back to the model, which writes new tests with literal expected values
aimed at exactly those behaviours. It sees the spec and the mutant
segments, not the full implementation, so the new tests assert what the
paper says rather than mirroring the code. A proposed test is only kept if
it passes the original implementation — if it fails the original, it's a
test defect, so it's discarded and counted, and it can never turn a green
run red. Then the suite is re-verified and re-scored, for at most 3 rounds.
The run report and the UI mutation panel show the trajectory (something
like `mutation_core 0.0 -> 1.0`), the surviving mutants with line numbers,
and how many proposed tests were kept. Cost: one extra model call plus one
mutation scoring pass per round.

## Known limits

These are from running the benchmark, not from guessing:

**Training-loop papers are the weak spot.** Papers whose core is an
iterative optimiser or a learned process (VAE, LayerNorm, LIME, RNNsearch)
are where models fail. Papers with a pure deterministic kernel (GAN loss,
dropout mask, AdamW update, attention) tend to pass outright. Expect
roughly that split on new papers.

**Worth reading, not production code.** What you get is a faithful sketch
of the paper's idea with its stated examples reproduced. Don't drop it into
a service — there's no input validation beyond what the paper implies, no
performance work, and no tests for anything the paper didn't state.

**Spec ambiguity is a real failure mode.** When a paper doesn't pin down a
detail — does an invalid depth raise, or clamp? — the test generator may
pick one reading and the implementer another. The paper then gets marked
failed over a disagreement it never resolved. If a failure looks like a
coin flip, it probably is.

**Examples that aren't self-contained can't be tested.** If a paper shows
results from a trained checkpoint or a dataset, those examples can't be
asserted. The extraction prompt forbids them now and falls back to deriving
examples from the paper's description instead.

## Deploying for others

**Read this before hosting it publicly.** The verification step executes
LLM-generated Python via `pytest` on whatever machine runs the app. Anyone
who can reach the app can make it run code on your server. Treat a public
deployment as running untrusted code, because that's what it is.

That's also why there's no free place to put this. Any host that runs the
process runs the generated code too, which rules out most static/PaaS free
tiers on principle and in practice.

### Recommended: no hosting, no cost, no user data

Ship it as a repo people clone and run themselves. That sidesteps the
execution risk, the hosting bill and the data question all at once. People
bring their own API key, the key never leaves their machine, and nothing is
stored anywhere except on their disk.

### If you do host it anyway

Set `P2K_EPHEMERAL=1`. Runs are then kept in the browser only and nothing
is written to the server's disk:

```bash
P2K_EPHEMERAL=1 python app.py
```

Put it behind `gr.Blocks.launch(auth=("user", "pass"))` so only people you
know can trigger runs, and run it in a container with no network egress
beyond your API endpoint, a read-only root filesystem and a hard timeout,
so a bad generated test can't reach anything interesting.

### Where sessions live

Sessions are stored with Gradio's `BrowserState`: encrypted in the user's
own `localStorage`, under `p2k_sessions`. The server keeps no copy and
there's no database. Clearing site data clears the history. The API key is
deliberately not part of the stored payload, so it isn't in `localStorage`
either.

Local runs also write a directory per run under `runs/` — code, tests, and
a `report.json` with the inferred spec. That's on your disk and only your
disk.

## Licence

Apache-2.0. See `LICENSE`.
