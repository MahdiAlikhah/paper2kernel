"""Mutation scoring: would the generated tests catch a broken kernel?

V1 proves the implementation passes the generated property tests. That is
necessary and not sufficient: the same model wrote spec, tests and code, so
green can mean three artifacts agreeing with each other. This module breaks
the finished implementation in small mechanical ways (mutants) and runs the
suite against each one. A mutant that still passes is a wrong implementation
the suite cannot distinguish from the right one.

No model calls. Deterministic sampling. Bench-only for now (Phase 0 of the
v2 verification design); the UI does not call this yet.

Scores are reported, never gated: the first bench cycle sets any bar from
data. `mutation_core` (mutants outside validation branches) is the headline;
`mutation_guard` (inside an `if` whose body raises) is reported alongside,
because papers rarely specify invalid-input behaviour.
"""
import argparse
import ast
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

DEFAULT_CAP = 24
DEFAULT_TIMEOUT = 30
DEFAULT_SEED = 0

_BINOP_SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div,
               ast.Div: ast.Mult, ast.FloorDiv: ast.Mult, ast.Mod: ast.Mult,
               ast.Pow: ast.Mult}
_CMP_SWAP = {ast.Lt: ast.Gt, ast.Gt: ast.Lt, ast.LtE: ast.GtE,
             ast.GtE: ast.LtE, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}

# Deterministic Hypothesis profile for the mutation phase: baseline and
# mutants must see the same generated examples, or flakiness reads as kills.
_SUITE_HEADER = (
    "try:\n"
    "    from hypothesis import settings as _p2k_hs\n"
    "    _p2k_hs.register_profile('p2k_mut', max_examples=25,"
    " deadline=None, derandomize=True)\n"
    "    _p2k_hs.load_profile('p2k_mut')\n"
    "except Exception:\n"
    "    pass\n\n"
)


@dataclass(frozen=True)
class MutationSite:
    walk_index: int          # index into ast.walk(tree); stable per source
    operator: str            # AOR | ROR | CRP | UOI | BOR
    lineno: int
    guard: bool              # inside a validation branch
    segment: str             # source text of the mutated node, truncated


@dataclass
class SuiteResult:
    status: str              # passed | failed | timeout
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    output_tail: str = ""


def _parents(tree):
    parent = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node
    return parent


def _excluded_ids(tree):
    """Nodes whose mutation proves nothing: raise/assert messages, function
    default arguments (tests pass explicit values or are insensitive to +-1),
    and decorators."""
    excluded = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Raise, ast.Assert)):
            excluded.update(id(n) for n in ast.walk(node))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for default in list(node.args.defaults) + \
                    [d for d in node.args.kw_defaults if d is not None]:
                excluded.update(id(n) for n in ast.walk(default))
            for decorator in node.decorator_list:
                excluded.update(id(n) for n in ast.walk(decorator))
    return excluded


def _is_guard(node, parent):
    """Inside a validation branch: an If whose body raises."""
    cur = node
    while cur in parent:
        cur = parent[cur]
        if isinstance(cur, ast.If) and any(
                isinstance(n, ast.Raise) for stmt in cur.body
                for n in ast.walk(stmt)):
            return True
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return False
    return False


def _operator_for(node):
    if isinstance(node, (ast.BinOp, ast.AugAssign)) \
            and type(node.op) in _BINOP_SWAP:
        return "AOR"
    if isinstance(node, ast.Compare) and len(node.ops) == 1 \
            and type(node.ops[0]) in _CMP_SWAP:
        return "ROR"
    if isinstance(node, ast.BoolOp):
        return "BOR"
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return "UOI"
    if isinstance(node, ast.Constant) \
            and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool) \
            and not (0 < abs(node.value) < 0.01):
        # Epsilon constants excluded: c+1 is not a plausible misreading of
        # 1e-8, every suite kills it, and the score inflates.
        return "CRP"
    return None


def collect_sites(source: str) -> list[MutationSite]:
    tree = ast.parse(source)
    parent = _parents(tree)
    excluded = _excluded_ids(tree)
    sites = []
    for idx, node in enumerate(ast.walk(tree)):
        if id(node) in excluded:
            continue
        op = _operator_for(node)
        if op is None:
            continue
        segment = ast.get_source_segment(source, node) or ""
        sites.append(MutationSite(
            walk_index=idx, operator=op,
            lineno=getattr(node, "lineno", 0),
            guard=_is_guard(node, parent),
            segment=" ".join(segment.split())[:100],
        ))
    return sites


def apply_mutation(source: str, site: MutationSite) -> str:
    tree = ast.parse(source)
    node = list(ast.walk(tree))[site.walk_index]
    if isinstance(node, (ast.BinOp, ast.AugAssign)):
        node.op = _BINOP_SWAP[type(node.op)]()
    elif isinstance(node, ast.Compare):
        node.ops[0] = _CMP_SWAP[type(node.ops[0])]()
    elif isinstance(node, ast.BoolOp):
        node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
    elif isinstance(node, ast.UnaryOp):
        node.op = ast.UAdd()
    elif isinstance(node, ast.Constant):
        node.value = 1 if node.value == 0 else node.value + 1
    else:  # pragma: no cover - collect_sites only emits mutable nodes
        raise ValueError(f"node at {site.walk_index} is not mutable")
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def sample_sites(sites: list[MutationSite], cap: int = DEFAULT_CAP,
                 seed: int = DEFAULT_SEED) -> list[MutationSite]:
    """Deterministic, stratified by operator, core sites before guard sites.

    Stratification stops one operator (usually CRP, constants are everywhere)
    from crowding out formula and boundary mutations. Core-first keeps the
    headline denominator as large as the cap allows; guard mutants fill any
    remaining slots.
    """
    if cap <= 0:
        return []
    rng = random.Random(seed)
    picked: list[MutationSite] = []
    for pool in ([s for s in sites if not s.guard],
                 [s for s in sites if s.guard]):
        by_op: dict[str, list[MutationSite]] = {}
        for site in pool:
            by_op.setdefault(site.operator, []).append(site)
        for group in by_op.values():
            rng.shuffle(group)
        while len(picked) < cap and any(by_op.values()):
            for op in sorted(by_op):
                if by_op[op] and len(picked) < cap:
                    picked.append(by_op[op].pop())
        if len(picked) >= cap:
            break
    return picked


def wilson_interval(killed: int, total: int, z: float = 1.96):
    """95% Wilson interval for a kill rate; None when nothing was scored.

    Small kernels have small denominators (a 4-site solution scoring 3/4 is
    not 0.75 in any meaningful sense), so rates ship with counts + interval.
    """
    if total <= 0:
        return None
    p = killed / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) \
        / denom
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def _parse_pytest_counts(output: str) -> dict:
    counts = {}
    for key in ("passed", "failed", "skipped", "error", "errors"):
        m = re.search(rf"(\d+) {key}\b", output)
        if m:
            counts[key] = int(m.group(1))
    return counts


def run_suite(code: str, tests: list[str],
              timeout: int = DEFAULT_TIMEOUT) -> SuiteResult:
    """Run the whole suite in one pytest process, stopping at first failure.

    V1's repair runner isolates each test in its own file because generated
    tests may be broken. Here the suite is already green, so whole-suite is
    correct and far fewer processes. Skipped tests are counted separately:
    pytest exits 0 for a self-skipping test, and v1 counted that as passing.
    """
    with tempfile.TemporaryDirectory() as tmp:
        test_file = Path(tmp) / "test_mutant.py"
        test_file.write_text(
            _SUITE_HEADER + code + "\n\n" + "\n\n".join(tests) + "\n",
            encoding="utf-8")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
                   HYPOTHESIS_STORAGE_DIRECTORY=tmp)
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", str(test_file),
                 "-x", "-q", "-p", "no:cacheprovider"],
                capture_output=True, text=True, timeout=timeout, cwd=tmp,
                env=env)
        except subprocess.TimeoutExpired:
            return SuiteResult(status="timeout")
    output = proc.stdout + "\n" + proc.stderr
    counts = _parse_pytest_counts(output)
    return SuiteResult(
        status="passed" if proc.returncode == 0 else "failed",
        passed=counts.get("passed", 0),
        failed=counts.get("failed", 0) + counts.get("error", 0)
        + counts.get("errors", 0),
        skipped=counts.get("skipped", 0),
        output_tail=output.strip()[-500:],
    )


def _summarise(results: list[dict]) -> dict:
    killed = sum(1 for r in results if r["result"] == "killed")
    survived = sum(1 for r in results if r["result"] == "survived")
    timeouts = sum(1 for r in results if r["result"] == "timeout")
    scored = killed + survived
    return {
        "run": len(results), "killed": killed, "survived": survived,
        "timeouts": timeouts,
        # Timeouts excluded from the denominator: an infinite-loop mutant
        # says something about the mutant, not about the suite.
        "rate": round(killed / scored, 3) if scored else None,
        "ci95": wilson_interval(killed, scored),
    }


def score_mutations(code: str, tests: list[str], cap: int = DEFAULT_CAP,
                    timeout: int = DEFAULT_TIMEOUT,
                    workers: Optional[int] = None,
                    seed: int = DEFAULT_SEED,
                    runner: Callable = run_suite) -> dict:
    """Score one solution + suite. Returns a JSON-serialisable dict.

    The unmutated suite must pass in this runner first; a red or timing-out
    baseline is reported as unscored rather than letting flakiness read as
    mutant kills.
    """
    started = time.time()
    baseline = runner(code, tests, timeout)
    sites = collect_sites(code)
    result = {
        "scored": False,
        "baseline": baseline.status,
        "baseline_passed": baseline.passed,
        "baseline_skipped": baseline.skipped,
        "n_tests": len(tests),
        "sites_total": len(sites),
        "sites_core": sum(1 for s in sites if not s.guard),
        "sites_guard": sum(1 for s in sites if s.guard),
        "cap": cap,
        "mutation_core": None,
        "mutation_guard": None,
        "mutation_all": None,
        "survivors": [],
        "elapsed_s": None,
    }
    if baseline.status != "passed":
        result["reason"] = f"baseline suite {baseline.status}; not scored"
        result["elapsed_s"] = round(time.time() - started, 1)
        return result
    if not sites:
        result["reason"] = "no mutation sites in solution; not scored"
        result["elapsed_s"] = round(time.time() - started, 1)
        return result

    picked = sample_sites(sites, cap=cap, seed=seed)
    mutants = []
    for site in picked:
        try:
            mutants.append((site, apply_mutation(code, site)))
        except (SyntaxError, ValueError):
            continue

    def check(item):
        site, mutant_code = item
        outcome = runner(mutant_code, tests, timeout)
        verdict = {"failed": "killed", "passed": "survived"}.get(
            outcome.status, "timeout")
        return {"operator": site.operator, "line": site.lineno,
                "guard": site.guard, "segment": site.segment,
                "result": verdict}

    if workers is None:
        workers = min(4, os.cpu_count() or 1)
    if workers > 1 and len(mutants) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(check, mutants))
    else:
        results = [check(m) for m in mutants]

    result.update({
        "scored": True,
        "mutation_core": _summarise([r for r in results if not r["guard"]]),
        "mutation_guard": _summarise([r for r in results if r["guard"]]),
        "mutation_all": _summarise(results),
        "survivors": [r for r in results if r["result"] == "survived"],
        "elapsed_s": round(time.time() - started, 1),
    })
    return result


def score_run_dir(run_dir, cap: int = DEFAULT_CAP,
                  timeout: int = DEFAULT_TIMEOUT,
                  workers: Optional[int] = None) -> dict:
    """Score a saved run directory (solution.py + report.json)."""
    run_dir = Path(run_dir)
    code = (run_dir / "solution.py").read_text(encoding="utf-8")
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    tests = report.get("property_tests") or []
    scored = score_mutations(code, tests, cap=cap, timeout=timeout,
                             workers=workers)
    scored["run_dir"] = run_dir.name
    return scored


def _format(scored: dict) -> str:
    if not scored["scored"]:
        return f"not scored: {scored.get('reason', 'unknown')}"
    core = scored["mutation_core"]
    guard = scored["mutation_guard"]
    line = (f"mutation_core {core['rate']} "
            f"({core['killed']}/{core['killed'] + core['survived']} killed"
            f"{', ' + str(core['timeouts']) + ' timeout' if core['timeouts'] else ''}"
            f", ci95 {core['ci95']})")
    if guard["run"]:
        line += f"  mutation_guard {guard['rate']} ({guard['killed']}/{guard['killed'] + guard['survived']})"
    if scored["baseline_skipped"]:
        line += f"  baseline_skipped {scored['baseline_skipped']}"
    line += f"  [{scored['elapsed_s']}s]"
    return line


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Mutation-score a saved Paper2Kernel run directory.")
    parser.add_argument("run_dir")
    parser.add_argument("--mutants", type=int, default=DEFAULT_CAP)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--json", action="store_true",
                        help="print the full result as JSON")
    args = parser.parse_args()
    scored = score_run_dir(args.run_dir, cap=args.mutants,
                           timeout=args.timeout, workers=args.workers)
    print(json.dumps(scored, indent=2) if args.json else _format(scored))
    if not args.json and scored["survivors"]:
        print("surviving mutants:")
        for s in scored["survivors"]:
            print(f"  {s['operator']} line {s['line']}"
                  f"{' (guard)' if s['guard'] else ''}: {s['segment']}")


def format_report(scored: dict, history: list = None) -> str:
    """Markdown mutation panel for the UI / run log."""
    if not scored:
        return "Mutation check not run."
    if not scored.get("scored"):
        return f"Mutation check unscored: {scored.get('reason', 'unknown')}"
    core = scored.get("mutation_core") or {}
    guard = scored.get("mutation_guard") or {}
    lines = [
        f"**Mutation score (core): {core.get('rate')}** "
        f"({core.get('killed')}/{core.get('killed', 0) + core.get('survived', 0)} "
        f"killed, 95% CI {core.get('ci95')})",
    ]
    if guard.get("run"):
        lines.append(
            f"Guard mutants: {guard.get('rate')} "
            f"({guard.get('killed')}/{guard.get('killed', 0) + guard.get('survived', 0)} "
            "killed, reported not gated)")
    if scored.get("baseline_skipped"):
        lines.append(f"Baseline skipped tests: {scored['baseline_skipped']}")
    survivors = [x for x in scored.get("survivors", []) if not x.get("guard")]
    if survivors:
        lines.append(f"\nSurviving core mutants ({len(survivors)}):")
        for x in survivors:
            lines.append(f"- `{x['operator']}` line {x['line']}: `{x['segment']}`")
    else:
        lines.append("\nNo surviving core mutants in the sampled set.")
    if history and len(history) > 1:
        rates = " -> ".join(str(h.get("mutation_core")) for h in history)
        lines.append(f"\nStrengthening rounds: mutation_core {rates}")
    return "\n".join(lines)
