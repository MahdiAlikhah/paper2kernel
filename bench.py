"""Run the frozen gold set and score what actually matters.

The goal of this project is "a person reads the output and gets the paper's
idea", not production code. So the headline numbers are:

  api            - does the module define every name the spec declared?
  demo_verbatim  - does the paper's own stated example pass? (correct idea)
  demo_derived   - do model-constructed examples pass? (reported, weaker)
  tests          - x/y property checks passing (depth of the attempt)

All-green is reported too, but it is not the headline: it is a production bar
and a frontier model is expected to move it far more than any prompt tweak.

Usage:
    python bench.py                  # uses .env
    python bench.py --model gpt-6-luna --label luna
    python bench.py --only 1706.03762
    python bench.py --mutate         # + mutation score on green runs
    python bench.py --rescore runs/bench_sol.json
                                     # mutation-score saved runs, no model calls
    python bench.py --provenance runs/bench_sol.json
                                     # restate recorded demo by provenance
    python bench.py --gold2          # mutated-constant fixtures (GOLD2)
    python bench.py --ablation title # GOLD papers, title only
    python bench.py --compare runs/bench_sol.json runs/bench_sol_gold2.json

Mutation scoring (mutate.py) asks whether the generated suite would catch a
broken kernel. It is reported, never gated: green+covered stays the headline
until a full bench cycle sets a mutation bar from data.
"""
import argparse
import ast
import json
import os
import sys
import time
from pathlib import Path

PROJ = Path(__file__).parent
sys.path.insert(0, str(PROJ))

for line in (PROJ / ".env").read_text(encoding="utf-8").splitlines() if (PROJ / ".env").exists() else []:
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

# app/agent/papers (and their LangChain/Gradio deps) are imported lazily in
# run_one, so scoring, --rescore and --help work without them installed.
from mutate import DEFAULT_CAP as MUTATION_CAP
from mutate import score_mutations, score_run_dir

# Frozen gold set: one paper per field, each with an implementable core.
# Never edit to make scores look better; add a new list instead.
GOLD = [
    ("1706.03762", "deep learning"),
    ("1406.2661", "adversarial ML"),
    ("1301.3781", "NLP"),
    ("1409.0473", "sequence models"),
    ("1512.03385", "computer vision"),
    ("1312.6114", "probabilistic ML"),
    ("1207.0580", "regularisation"),
    ("1607.06450", "optimisation"),
    ("1904.09237", "optimisation"),
    ("1602.04938", "interpretability"),
]

MAX_ATTEMPTS = 5


def _example_groups(examples) -> dict:
    """Group spec examples by provenance: verbatim / derived / prose.

    Accepts SpecExample objects, dicts, and legacy v1 strings. Legacy strings
    are never upgraded to verbatim (mirrors spec.normalize_example, kept
    local so bench scoring needs no pydantic): executable-looking strings
    are derived, the rest prose. A verbatim example without a source quote
    is downgraded to derived, same as the schema validator.
    """
    groups = {"verbatim": [], "derived": [], "prose": []}
    for raw in examples or []:
        if isinstance(raw, dict):
            expr = str(raw.get("expr", ""))
            provenance = raw.get("provenance", "derived")
            quote = str(raw.get("source_quote", "") or "")
        elif isinstance(raw, str):
            expr, provenance, quote = raw, None, ""
        else:
            expr = str(getattr(raw, "expr", ""))
            provenance = getattr(raw, "provenance", "derived")
            quote = str(getattr(raw, "source_quote", "") or "")
        executable = ("(" in expr and ")" in expr) or "==" in expr
        if provenance is None:
            provenance = "derived" if executable else "prose"
        if provenance == "verbatim" and not quote.strip():
            provenance = "derived"
        if provenance not in groups:
            provenance = "derived" if executable else "prose"
        groups[provenance].append(
            {"expr": expr, "executable": provenance != "prose" and executable})
    return groups


def _provenance_counts(groups: dict) -> dict:
    return {name: len(items) for name, items in groups.items()}


def _defined_names(code: str) -> set:
    """Module-level names the code actually defines.

    The old substring check counted a name mentioned in a comment or string
    as defined. AST or nothing: unparseable code defines no API.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets
                         if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def score(final: dict, code: str) -> dict:
    spec = final.get("algorithm_spec")
    wanted = [a.name for a in (spec.public_api if spec else [])]
    defined = {n for n in wanted if n in _defined_names(code)}
    passing = [c["name"] for c in (final.get("passing_checks") or [])]
    failing = [c["name"] for c in (final.get("failing_checks") or [])]
    total = len(passing) + len(failing)
    groups = _example_groups(getattr(spec, "examples", None))
    verbatim = [e for e in groups["verbatim"] if e["executable"]]
    derived = [e for e in groups["derived"] if e["executable"]]
    # Test-synthesis contract: test_prop_1 asserts verbatim examples when
    # they exist, otherwise derived ones; derived examples sit in the next
    # test when verbatim ones took the first. Prose is never asserted, so a
    # prose-only paper scores n/a instead of being punished for its wording.
    demo_verbatim = (total > 0 and "check_1" in passing) if verbatim else None
    derived_check = "check_2" if verbatim else "check_1"
    demo_derived = (total > 0 and derived_check in passing) if derived else None

    # Coverage honesty check: a model that writes one test scores green more
    # easily than one that writes sixteen. Without this, a thin suite looks
    # like better work.
    want = max(len(getattr(spec, "invariants", None) or []),
               len(getattr(spec, "edge_cases", None) or []))
    coverage = round(total / want, 2) if want else None

    return {
        "api": f"{len(defined)}/{len(wanted)}" if wanted else "0/0",
        "api_ok": len(wanted) > 0 and len(defined) == len(wanted),
        # demo is the verbatim headline; derived is reported alongside.
        # None means no example of that provenance, so it is not scored.
        # V1's demo mixed both, which overstated paper fidelity.
        "demo": demo_verbatim,
        "demo_applicable": bool(verbatim),
        "demo_verbatim": demo_verbatim,
        "demo_verbatim_applicable": bool(verbatim),
        "demo_derived": demo_derived,
        "demo_derived_applicable": bool(derived),
        "examples_provenance": _provenance_counts(groups),
        "tests": f"{len(passing)}/{total}",
        "n_passing": len(passing),
        "n_total": total,
        "want": want,
        "coverage": coverage,
        "coverage_ok": coverage is not None and coverage >= 1.0,
        "all_green": final.get("status") == "passed",
    }


def _mutation_fields(scored: dict) -> dict:
    """Flatten a mutate.score_* result into bench-row fields."""
    core = scored.get("mutation_core") or {}
    return {
        "mutation": scored,
        "mutation_core": core.get("rate"),
        "mutation_core_killed": core.get("killed"),
        "mutation_core_scored": (core.get("killed", 0)
                                 + core.get("survived", 0)) if core else None,
        "baseline_skipped": scored.get("baseline_skipped"),
    }


def run_one(ref: str, label: str, model: str, mutate: bool = False,
            mutants: int = MUTATION_CAP, source_override: str = None,
            title_override: str = None, probe_fixture: dict = None,
            suite: str = "gold", strengthen: bool = False,
            strengthen_rounds: int = 1) -> dict:
    # Lazy: only a live bench run needs the agent stack.
    from langchain_core.callbacks import UsageMetadataCallbackHandler

    import app
    from agent import build_paper2kernel_graph
    from papers import fetch_paper

    t0 = time.time()
    if source_override is not None:
        fetched = {"title": title_override or ref, "source": source_override}
    else:
        try:
            fetched = fetch_paper(ref)
        except Exception as exc:
            return {"ref": ref, "field": label, "error": f"fetch: {exc}"}

    graph = build_paper2kernel_graph(
        app._make_llm(os.environ["BASE_URL"], os.environ["API_KEY"], model),
        "function_calling",
    )
    cb = UsageMetadataCallbackHandler()
    final: dict = {}
    try:
        for chunk in graph.stream(
            {"paper_source": fetched["source"], "max_attempts": MAX_ATTEMPTS,
             "strengthen": strengthen,
             "strengthen_max_rounds": strengthen_rounds,
             "mutation_cap": mutants},
            config={"recursion_limit": MAX_ATTEMPTS * 2 + strengthen_rounds * 4 + 10,
                    "callbacks": [cb]},
            stream_mode="updates",
        ):
            for _, upd in chunk.items():
                if isinstance(upd, dict):
                    final.update(upd)
    except Exception as exc:
        return {"ref": ref, "field": label, "error": f"{type(exc).__name__}: {exc}"[:300],
                "elapsed": round(time.time() - t0, 1)}

    code = final.get("candidate_code") or ""
    elapsed = time.time() - t0
    usage = app._usage(cb)
    run_dir = app._save_run(final, code, [], elapsed, usage, model=model) if code else None

    row = {
        "ref": ref,
        "field": label,
        "suite": suite,
        "title": fetched["title"],
        **score(final, code),
        "attempts": final.get("attempt"),
        "elapsed": round(elapsed, 1),
        "tokens": usage.get("total_tokens"),
        "run_dir": run_dir.name if run_dir else None,
    }
    if final.get("mutation") is not None:
        row.update(_mutation_fields(final["mutation"]))
        row["mutation_history"] = final.get("mutation_history")
        row["strengthen_rounds"] = final.get("strengthen_rounds")
    if probe_fixture is not None:
        from gold2 import probe_passes
        # External oracle: did it implement the excerpt's changed
        # definition, or recite the memorised original?
        row["probe_pass"] = probe_passes(code, probe_fixture) if code else False
        row["probe_mutation"] = probe_fixture["mutation"]
    if mutate:
        # Mutation is only meaningful on a green suite; a red baseline is
        # reported as unscored by mutate itself, so don't spend the time.
        if row["all_green"] and code and row.get("mutation") is None:
            scored = score_mutations(
                code, final.get("property_tests") or [], cap=mutants)
            row.update(_mutation_fields(scored))
        else:
            row.update({"mutation": None, "mutation_core": None,
                        "mutation_core_killed": None,
                        "mutation_core_scored": None,
                        "baseline_skipped": None})
    return row


def rescore(path, mutants: int = MUTATION_CAP) -> list:
    """Mutation-score the green rows of a recorded bench file.

    No model calls: reads each row's saved run directory. The original file
    is never overwritten; results land in `<stem>_mut.json` beside it.
    """
    path = Path(path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    for row in rows:
        if "error" in row or not row.get("all_green") \
                or not row.get("run_dir"):
            continue
        run_dir = PROJ / "runs" / row["run_dir"]
        if not (run_dir / "report.json").exists():
            print(f"{row['ref']} run dir missing, skipped", flush=True)
            continue
        print(f"{row['ref']} {row.get('field', '')} mutating ...",
              flush=True)
        scored = score_run_dir(run_dir, cap=mutants)
        row.update(_mutation_fields(scored))
        core = scored.get("mutation_core") or {}
        print(f"  mutation_core={core.get('rate')} "
              f"({core.get('killed')}/"
              f"{core.get('killed', 0) + core.get('survived', 0)} killed, "
              f"{scored['elapsed_s']}s)", flush=True)
    out = path.with_name(path.stem + "_mut.json")
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"\nwrote {out}")
    return rows


def provenance(path) -> list:
    """Restate a recorded bench file with example provenance. No model calls.

    Reads each row's saved run report, groups its spec examples, and attaches
    counts plus demo_verbatim/demo_derived. Legacy v1 examples are unlabelled,
    so they restate as derived/prose and demo_verbatim is n/a: the recorded
    v1 "demo" number was never a verbatim measurement, and this says so
    instead of quietly redefining it. Writes <stem>_prov.json; the original
    bench file is never touched.
    """
    src = Path(path)
    rows = json.loads(src.read_text(encoding="utf-8"))
    for row in rows:
        if "error" in row or not row.get("run_dir"):
            continue
        report_path = PROJ / "runs" / row["run_dir"] / "report.json"
        if not report_path.exists():
            print(f"{row['ref']} run dir missing, skipped")
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        examples = (report.get("spec") or {}).get("examples") or []
        groups = _example_groups(examples)
        verbatim = [e for e in groups["verbatim"] if e["executable"]]
        derived = [e for e in groups["derived"] if e["executable"]]
        row["examples_provenance"] = _provenance_counts(groups)
        row["demo_verbatim"] = row["demo"] if verbatim else None
        row["demo_verbatim_applicable"] = bool(verbatim)
        # V1 test_prop_1 asserted every example together; with no verbatim
        # examples labelled, that check was a derived-example check.
        row["demo_derived"] = row["demo"] if derived and not verbatim else (
            row.get("demo_derived") if derived else None)
        row["demo_derived_applicable"] = bool(derived)
        row["demo"] = row["demo_verbatim"]
        row["demo_applicable"] = bool(verbatim)
        counts = row["examples_provenance"]
        print(f"{row['ref']} {row['field']}: verbatim={counts['verbatim']} "
              f"derived={counts['derived']} prose={counts['prose']} "
              f"demo_verbatim={row['demo_verbatim']} "
              f"demo_derived={row['demo_derived']}")
    out = src.with_name(src.stem + "_prov.json")
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"\nwrote {out}")
    return rows


def _suite_summary(rows) -> dict:
    ok = [r for r in rows if "error" not in r]
    n = len(ok) or 1
    verbatim = [r for r in ok if r.get("demo_verbatim") is not None]
    mutation = [r["mutation_core"] for r in ok
                if r.get("mutation_core") is not None]
    probes = [r for r in ok if r.get("probe_pass") is not None]
    return {
        "n": len(ok),
        "green_covered": sum(1 for r in ok
                             if r["all_green"] and r["coverage_ok"]) / n,
        "demo_verbatim": (sum(1 for r in verbatim if r["demo_verbatim"])
                          / len(verbatim)) if verbatim else None,
        "mutation_core": (sum(mutation) / len(mutation)) if mutation else None,
        "probe_pass": (sum(1 for r in probes if r["probe_pass"])
                       / len(probes)) if probes else None,
    }


def compare(path_a, path_b) -> dict:
    """Memorisation gap between two bench files (e.g. GOLD vs GOLD2,
    full vs title-only). Positive gap = the first suite scored higher,
    which is what memorisation of famous papers predicts."""
    a = _suite_summary(json.loads(Path(path_a).read_text(encoding="utf-8")))
    b = _suite_summary(json.loads(Path(path_b).read_text(encoding="utf-8")))
    gap = {}
    for key in ("green_covered", "demo_verbatim", "mutation_core", "probe_pass"):
        gap[key] = (round(a[key] - b[key], 3)
                    if a[key] is not None and b[key] is not None else None)
    print(f"{'metric':<16}{Path(path_a).stem:>18}{Path(path_b).stem:>18}{'gap':>8}")
    for key in gap:
        fa = f"{a[key]:.3f}" if a[key] is not None else "n/a"
        fb = f"{b[key]:.3f}" if b[key] is not None else "n/a"
        fg = f"{gap[key]:+.3f}" if gap[key] is not None else "n/a"
        print(f"{key:<16}{fa:>18}{fb:>18}{fg:>8}")
    return {"a": a, "b": b, "gap": gap}


def _print_rows(rows, model_label: str) -> None:
    ok = [r for r in rows if "error" not in r]
    has_mutation = any(r.get("mutation_core") is not None for r in ok)
    print("\n" + "=" * 94)
    print(f"{'REF':<12}{'FIELD':<18}{'API':>7}{'DEMO':>7}{'TESTS':>9}"
          f"{'COV':>6}{'GREEN':>7}{'MUT':>8}")
    print("-" * 94)
    for r in rows:
        if "error" in r:
            print(f"{r['ref']:<12}{r['field']:<18}  ERROR {r['error'][:30]}")
            continue
        demo = "n/a" if r["demo"] is None else ("yes" if r["demo"] else "no")
        cov = f"{r['coverage']:.1f}" if r.get("coverage") is not None else "-"
        mut = (f"{r['mutation_core']:.2f}"
               if r.get("mutation_core") is not None else "-")
        print(f"{r['ref']:<12}{r['field']:<18}{r['api']:>7}{demo:>7}"
              f"{r['tests']:>9}{cov:>6}{'yes' if r['all_green'] else '-':>7}"
              f"{mut:>8}")
    print("-" * 94)
    if not ok:
        return
    scored = [r for r in ok if r.get("demo_verbatim", r["demo"]) is not None]
    d = sum(1 for r in scored if r.get("demo_verbatim", r["demo"]))
    derived_scored = [r for r in ok if r.get("demo_derived") is not None]
    dd = sum(1 for r in derived_scored if r["demo_derived"])
    g = sum(1 for r in ok if r["all_green"])
    # The honest headline: green AND the suite actually covers the spec.
    solid = sum(1 for r in ok if r["all_green"] and r["coverage_ok"])
    a = sum(1 for r in ok if r["api_ok"])
    p = sum(r["n_passing"] for r in ok)
    t = sum(r["n_total"] for r in ok)
    print(f"model {model_label}")
    print(f"  api complete : {a}/{len(ok)}")
    print(f"  demo_verbatim (paper's own example) : {d}/{len(scored)}"
          f"{'' if len(scored) == len(ok) else f'  ({len(ok) - len(scored)} n/a)'}")
    if derived_scored:
        print(f"  demo_derived (model-constructed)    : {dd}/{len(derived_scored)}")
    print(f"  all green    : {g}/{len(ok)}")
    print(f"  green+covered: {solid}/{len(ok)}   <- comparable across models")
    print(f"  tests        : {p}/{t} ({100 * p // max(t, 1)}%)")
    print(f"  tokens       : {sum(r.get('tokens') or 0 for r in ok):,}")
    probes = [r for r in ok if r.get("probe_pass") is not None]
    if probes:
        passed = sum(1 for r in probes if r["probe_pass"])
        print(f"  probe (read the excerpt, not memory) : {passed}/{len(probes)}")
    if has_mutation:
        rates = [r["mutation_core"] for r in ok
                 if r.get("mutation_core") is not None]
        killed = sum(r.get("mutation_core_killed") or 0 for r in ok)
        total = sum(r.get("mutation_core_scored") or 0 for r in ok)
        # Reported, not gated, until a full cycle sets a bar from data.
        print(f"  mutation_core: mean {sum(rates) / len(rates):.3f} over "
              f"{len(rates)} green run(s), pooled {killed}/{total} killed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_ID", ""))
    ap.add_argument("--label", default=None, help="tag for the results file")
    ap.add_argument("--only", default=None, help="single arXiv id")
    ap.add_argument("--mutate", action="store_true",
                    help="mutation-score green runs (no extra model calls)")
    ap.add_argument("--mutants", type=int, default=MUTATION_CAP,
                    help=f"mutant cap per run (default {MUTATION_CAP})")
    ap.add_argument("--rescore", default=None, metavar="BENCH_JSON",
                    help="mutation-score a recorded bench file's saved "
                         "runs and exit; no model calls")
    ap.add_argument("--provenance", default=None, metavar="BENCH_JSON",
                    help="restate a recorded bench file with example "
                         "provenance and exit; no model calls")
    ap.add_argument("--strengthen", action="store_true",
                    help="after green, mutation-check and strengthen tests "
                         "against surviving mutants (extra model calls)")
    ap.add_argument("--strengthen-rounds", type=int, default=1,
                    help="strengthening rounds, 1-3 (default 1)")
    ap.add_argument("--gold2", action="store_true",
                    help="run GOLD2 mutated-constant fixtures instead of "
                         "the GOLD papers (anti-memorisation)")
    ap.add_argument("--ablation", choices=("title", "abstract"), default=None,
                    help="run GOLD papers with title-only or abstract-only "
                         "source; what remains is memorisation")
    ap.add_argument("--compare", nargs=2, default=None,
                    metavar=("BENCH_A", "BENCH_B"),
                    help="print the memorisation gap between two bench "
                         "files and exit; no model calls")
    args = ap.parse_args()

    if args.compare:
        compare(args.compare[0], args.compare[1])
        return
    if args.provenance:
        rows = provenance(args.provenance)
        _print_rows(rows, Path(args.provenance).stem)
        return
    if args.rescore:
        rows = rescore(args.rescore, mutants=args.mutants)
        _print_rows(rows, Path(args.rescore).stem)
        return

    tag = args.label or args.model.replace("/", "_")
    if args.gold2:
        tag += "_gold2"
    elif args.ablation:
        tag += f"_ablation-{args.ablation}"
    out = PROJ / "runs" / f"bench_{tag}.json"
    if args.gold2:
        from gold2 import FIXTURES
        items = [(f["id"], f["field"],
                  {"source_override": f["source"],
                   "title_override": f["id"], "probe_fixture": f,
                   "suite": "gold2"}) for f in FIXTURES]
    elif args.ablation:
        from papers import fetch_paper_ablation
        items = []
        for ref, field in GOLD:
            fetched = fetch_paper_ablation(ref, args.ablation)
            items.append((ref, field,
                          {"source_override": fetched["source"],
                           "title_override": fetched["title"],
                           "suite": f"ablation-{args.ablation}"}))
    else:
        items = [(ref, field, {}) for ref, field in GOLD]
    rows = []
    for ref, field, extra in items:
        if args.only and ref != args.only:
            continue
        print(f"{ref} {field} ...", flush=True)
        try:
            row = run_one(ref, field, args.model, mutate=args.mutate,
                          mutants=args.mutants,
                          strengthen=args.strengthen,
                          strengthen_rounds=args.strengthen_rounds, **extra)
        except Exception as exc:
            row = {"ref": ref, "field": field,
                   "error": f"{type(exc).__name__}: {exc}"[:300]}
        if "error" not in row:
            print(f"  api={row['api']} demo={row['demo']} tests={row['tests']} "
                  f"cov={row['coverage']} green={row['all_green']} "
                  f"{row['elapsed']}s", flush=True)
        else:
            print(f"  ERROR {row['error']}", flush=True)
        rows.append(row)
        # Write after every paper: a crash mid-benchmark must not lose the rest.
        out.write_text(json.dumps(rows, indent=2, ensure_ascii=False),
                       encoding="utf-8")

    _print_rows(rows, args.model)
    print(f"\nwrote {out}")
    return rows



if __name__ == "__main__":
    main()
