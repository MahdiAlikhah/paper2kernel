from spec import Paper2KernelState, AlgorithmSpecification, RegressionContext, CheckRecord
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph
from pydantic import BaseModel, Field
from langgraph.graph import END
from typing import Optional
from pathlib import Path
import subprocess
import tempfile
import json
import re
import sys

PYTEST_TIMEOUT = 60

# Dunders a test may legitimately call; not implementation internals.
_BUILTIN_DUNDERS = {
    "__import__", "__name__", "__class__", "__init__", "__len__",
    "__repr__", "__str__", "__eq__", "__hash__", "__iter__", "__next__",
    "__enter__", "__exit__", "__call__", "__getitem__", "__setitem__",
}


def available_packages() -> str:
    """Top-level packages importable in the pytest subprocess.

    Generated tests and implementations must stay inside this set; a test that
    imports torch on a box without torch fails 10 attempts in a row.
    """
    from importlib.metadata import distributions

    names = set()
    for dist in distributions():
        name = (dist.metadata["Name"] or "").strip()
        if name and name[0].isalnum():
            names.add(name.lower().replace("-", "_"))
    stdlib = {
        "math", "itertools", "functools", "collections", "heapq", "bisect",
        "random", "re", "json", "string", "statistics", "fractions", "decimal",
        "typing", "dataclasses", "operator", "copy", "abc",
    }
    return ", ".join(sorted(names | stdlib))

# langchain-openai defaults to "json_schema" response_format, which most
# self-hosted / third-party OpenAI-compatible endpoints reject. Tool calling
# is the widest common denominator; the UI can override for endpoints that
# only speak json_mode.
STRUCTURED_OUTPUT_METHOD = "function_calling"


def _strip_fences(code: str) -> str:
    """Models wrap code in ```python fences; those are a syntax error in the module."""
    code = code.strip()
    if code.startswith("```"):
        newline = code.find("\n")
        code = code[newline + 1:] if newline != -1 else ""
        code = code.rstrip()
        if code.endswith("```"):
            code = code[:-3]
    return code.strip() + "\n"


def _structured_invoke(chain, payload: dict, schema_name: str, tries: int = 3):
    """Structured output can come back None (truncated or malformed response).

    Surface that as a clear failure instead of an AttributeError deep in a node.
    One extra try costs a single call and saves the whole run.
    """
    for _ in range(tries):
        result = chain.invoke(payload)
        if result is not None:
            return result
    raise RuntimeError(
        f"The model returned no {schema_name} after {tries} tries; the response "
        "was empty. Try a different model or a smaller paper."
    )


def build_ingest_and_extract(llm: ChatOpenAI, method: str = STRUCTURED_OUTPUT_METHOD):
    structured_llm = llm.with_structured_output(AlgorithmSpecification, method=method)
    prompt = ChatPromptTemplate.from_messages([(
        "system",
        "Extract the algorithm specification from the technical paper text. "
        "Focus on invariants, edge cases, and complexity notes. "
        "You MUST also pin down two things, because tests are written against them:\n"
        "- public_api: the exact function/class names and signatures the paper defines. "
        "Use the names the paper uses. If the paper shows none, invent the simplest "
        "sensible public names.\n"
        "- examples: concrete input/output pairs as Python expressions, e.g. "
        "\"encode('aaabbc') == 'a3b2c1'\", each with honest provenance:\n"
        "  * 'verbatim': the paper itself states this input/output pair. Copy the "
        "literal values and put the stating paper text in source_quote. Only "
        "claim verbatim when you can quote it; an unquoted verbatim claim is "
        "downgraded automatically.\n"
        "  * 'derived': you constructed the pair from the paper's description. "
        "Never present a derived example as stated in the paper.\n"
        "  * 'prose': the paper states a result that is not a callable "
        "expression (e.g. 'the optimum is x=-1'). Record it; tests will not "
        "assert it.\n"
        "Each verbatim/derived example MUST be self-contained: every name it "
        "uses must be defined inside the expression, or be a public_api "
        "function. Never write an example that needs a trained model, a "
        "checkpoint, a dataset, or a free variable - tests cannot reproduce "
        "those and will fail for the wrong reason.\n"
        "If the paper gives no usable examples, derive at least two from its "
        "own description and label them derived.\n"
        "If the text is only an abstract or a rough idea, infer a reasonable, "
        "self-contained specification from what is present.",
    ),
        ("human", "{paper_source}"),
    ])
    chain = prompt | structured_llm

    def ingest_and_extract(state: Paper2KernelState) -> dict:
        spec = _structured_invoke(
            chain, {"paper_source": state["paper_source"]}, "AlgorithmSpecification"
        )
        max_attempts = state.get("max_attempts") or 5
        return {
            "algorithm_spec": spec,
            "max_attempts": max_attempts,
            "attempt": 0,
            "passing_checks": [],
            "failing_checks": [],
            "historically_passed": [],
            "regression_context": None,
        }

    return ingest_and_extract


class PropertyTestSuite(BaseModel):
    tests: list[str] = Field(
        description="Property-based test functions derived from the specification"
    )


def build_synthesize_properties(llm: ChatOpenAI, method: str = STRUCTURED_OUTPUT_METHOD):
    structured_llm = llm.with_structured_output(PropertyTestSuite, method=method)
    prompt = ChatPromptTemplate.from_messages([(
            "system",
            "Turn the algorithm specification into concrete property-based tests "
            "using pytest and hypothesis.\n"
            "Rules:\n"
            "1. Emit one test function per list item. List item i contains exactly "
            "one function, test_prop_i, and nothing else - never pack several tests "
            "into one string.\n"
            "2. The list length equals the number of tests you want to run. Emit at "
            "least one test per invariant and at least one per edge case - a suite "
            "shorter than max(len(invariants), len(edge_cases)) is incomplete.\n"
            "3. You may ONLY call the names in spec.public_api. Do not invent helper "
            "functions, and do not call any name starting with '_'. The implementation "
            "does not exist yet, so there is nothing else to call.\n"
            "4. Example tests come first, split by provenance, because the "
            "bench scores them separately:\n"
            "   - If spec.examples has 'verbatim' entries, test_prop_1 must "
            "assert exactly those, literally, e.g. assert "
            "encode('aaabbc') == 'a3b2c1'. They are ground truth from the "
            "paper and override anything the implementation does.\n"
            "   - 'derived' entries go in the NEXT test (test_prop_2 when "
            "verbatim examples exist, otherwise test_prop_1), asserted "
            "literally the same way. Never mix verbatim and derived "
            "assertions in one test.\n"
            "   - 'prose' entries are never asserted; they are not callable.\n"
            "5. The remaining tests each target one invariant or edge case. Include "
            "literal expected values wherever the spec gives them; never compute the "
            "expected value using the function under test.\n"
            "5b. Where the spec states an optimisation problem (maximise / minimise a "
            "quantity), at least one test MUST compare against an independent brute-force "
            "oracle written in the test itself - enumerate all small candidates and take "
            "the true optimum. Never assert the implementation's own answer as expected.\n"
            "5c. Never write a test that inspects implementation internals, branch "
            "structure, or source text. Tests observe behaviour only.\n"
            "5d. Every test must be self-contained. Do NOT use pytest fixtures, "
            "conftest, or a test function with parameters - each test is run in its "
            "own file and anything it needs must be defined inside it.\n"
            "6. The tests are appended to the implementation in the SAME module: "
            "call the public functions directly, never import them.\n"
            "7. Import hypothesis, pytest, math, etc. inside each test function.\n"
            "8. Each test string contains raw Python source only, no markdown fences.\n"
            "9. ONLY import libraries from this installed list: {packages}. "
            "Anything else fails at import and wastes every attempt. If the paper "
            "needs an unavailable library, test the maths using plain lists or "
            "numpy instead.",
        ),
        ("human", "Specification:\n{spec_json}\n\nInstalled packages:\n{packages}"),
    ])
    chain = prompt | structured_llm

    def synthesize_properties(state: Paper2KernelState) -> dict:
        spec = state["algorithm_spec"]
        public = {api.name for api in spec.public_api}

        problem = None
        for attempt in range(2):
            spec_json = spec.model_dump_json(indent=2)
            if problem:
                spec_json += (
                    "\n\nYour previous attempt was rejected for this reason: "
                    f"{problem}\nFix it and return the full suite again."
                )
            suite = _structured_invoke(
                chain,
                {"spec_json": spec_json, "packages": available_packages()},
                "PropertyTestSuite",
            )
            if not suite.tests:
                problem = "The model returned zero property tests."
                continue
            # Normalize first: the guards (and the runner) then see exactly what
            # will execute.
            suite.tests = _normalize_test_names(suite.tests)
            problem = _suite_problem(public, suite.tests)
            if problem is not None:
                continue

            # Weak-but-usable: worth one retry, never worth failing the run.
            if attempt == 0:
                hint = _suite_weakness(public, suite.tests)
                if hint is None:
                    want = max(len(spec.invariants), len(spec.edge_cases))
                    if len(suite.tests) < want:
                        hint = (
                            f"Only {len(suite.tests)} test(s) for {want} "
                            "invariants/edge cases. Emit one test per invariant and "
                            "per edge case."
                        )
                if hint:
                    problem = hint
                    continue
            problem = None
            break

        if problem is not None:
            # Structural problems that survived a retry would produce a green run
            # that proves nothing, so refuse rather than lie.
            raise ValueError(f"Generated tests are unusable: {problem}")

        initial_failures = [
            {
                "name": f"check_{idx + 1}",
                "passed": False,
                "details": "Awaiting initial implementation and verification."
            }
            for idx in range(len(suite.tests))
        ]
        return {
            "property_tests": suite.tests,
            "passing_checks": [],
            "failing_checks": initial_failures,
        }

    return synthesize_properties


class CandidateImplementation(BaseModel):
    code: str = Field(
        description="Python implementation of the algorithm. If no change is "
        "needed, return the current code unchanged - never leave this empty."
    )
    change_summary: str = Field(description="Concise summary of what changed in this attempt")


def build_implement_or_repair(llm: ChatOpenAI, method: str = STRUCTURED_OUTPUT_METHOD):
    structured_llm = llm.with_structured_output(CandidateImplementation, method=method)
    prompt = ChatPromptTemplate.from_messages([(
            "system",
            "Implement or repair the Python algorithm to satisfy all property tests. "
            "Pay special attention to failing checks and any regression context.\n"
            "Rules:\n"
            "1. Implement exactly the names in spec.public_api with the given "
            "signatures. They are the API the tests call.\n"
            "2. Include every import you need at the top of the module.\n"
            "3. Return raw Python source only, no markdown fences.\n"
            "4. Do not define any test_prop_* functions; the tests are appended to your module.\n"
            "5. Private helpers are fine only if the tests do not need to know them.\n"
            "6. Implement the general algorithm. Never special-case a particular input "
            "shape to satisfy a test - that is a bug, not a fix.\n"
            "7. ONLY import libraries from this installed list: {packages}. A test "
            "that imports an unavailable library fails at collection and burns the "
            "whole attempt budget.\n"
            "8. If a failing check starts with 'TEST DEFECT', the test is wrong, not "
            "your code. Do NOT contort the implementation to satisfy it; keep the "
            "behaviour correct.\n"
            "9. Always return the complete module in `code`, even when you change "
            "nothing. Returning an empty code block breaks the run. If the current "
            "code already satisfies every test, return it verbatim.",
        ),
        (
            "human",
            "Specification:\n{spec_json}\n\n"
            "Property Tests:\n{tests_json}\n\n"
            "Current Code:\n{current_code}\n\n"
            "Failing Checks:\n{failing_json}\n\n"
            "Regression Context:\n{regression_json}\n\n"
            "Installed packages:\n{packages}",
        ),
    ])
    chain = prompt | structured_llm

    def implement_or_repair(state: Paper2KernelState) -> dict:
        spec = state["algorithm_spec"]
        next_attempt = state.get("attempt", 0) + 1
        result = _structured_invoke(chain, {
            "spec_json": spec.model_dump_json(indent=2),
            "tests_json": json.dumps(state.get("property_tests", []), indent=2),
            "current_code": state.get("candidate_code") or "# No implementation yet",
            "failing_json": json.dumps(state.get("failing_checks", []), indent=2),
            "regression_json": json.dumps(state.get("regression_context"), indent=2),
            "packages": available_packages(),
        }, "CandidateImplementation")
        updated_regression = state.get("regression_context")
        if updated_regression is not None:
            updated_regression = {
                "broken_check": updated_regression["broken_check"],
                "counterexample": updated_regression["counterexample"],
                "recent_change_summary": result.change_summary,
            }

        # Some models answer "no change needed" with an empty code field instead
        # of echoing the module. Keep the existing implementation rather than
        # wiping it and failing the whole run.
        new_code = _strip_fences(result.code) if result.code.strip() else ""
        if not new_code:
            new_code = state.get("candidate_code") or ""
            summary = " (model returned no code; kept current implementation)"
        else:
            summary = result.change_summary

        return {
            "candidate_code": new_code,
            "change_summary": summary,
            "attempt": next_attempt,
            "regression_context": updated_regression,
        }

    return implement_or_repair


def _split_packed_tests(test: str) -> list[str]:
    """A single list item sometimes holds several test defs. Split it."""
    parts = re.split(r"(?m)^(?=def\s+\w+\s*\()", test.strip())
    return [p for p in parts if p.strip()]


def _normalize_test_names(property_tests: list[str]) -> list[str]:
    """Force list item i to define test_prop_{i+1}.

    Models number from 0, drift, duplicate names, or pack several tests into one
    string. The runner selects tests by position (`file::test_prop_N`), so a
    wrong name means a test is silently never run - and reported as failing
    forever. Splitting and renaming here makes the runner's assumption true.
    """
    flat: list[str] = []
    for test in property_tests:
        flat.extend(_split_packed_tests(test))

    out = []
    for idx, test in enumerate(flat, start=1):
        want = f"test_prop_{idx}"
        fixed, count = re.subn(
            r"(?m)^def\s+[A-Za-z_]\w*\s*\(",
            f"def {want}(",
            test,
            count=1,
        )
        if count == 0:
            fixed = f"def {want}():\n" + "\n".join(
                "    " + line for line in test.splitlines()
            )
        out.append(fixed.strip())
    return out


def _suite_problem(public: set[str], property_tests: list[str]) -> Optional[str]:
    """Only structural defects that make a green run meaningless.

    A test calling a private helper is comparing the implementation to itself,
    so its pass is worthless. Weak coverage is NOT fatal - it is a retry hint
    handled in synthesize_properties.
    """
    if not public:
        return "No public API declared; tests cannot be checked against anything."

    for idx, test in enumerate(property_tests, start=1):
        body = "\n".join(
            line for line in test.splitlines()
            if not line.strip().startswith(("def ", "import ", "from "))
        )
        private = re.search(r"(?<![\w.])(_\w+)\s*\(", body)
        if private and private.group(1) not in _BUILTIN_DUNDERS:
            return (
                f"test_prop_{idx} calls private helper '{private.group(1)}'. Tests "
                "must assert against the spec's literals, not implementation internals."
            )
        if re.search(r"\bpytest\.skip\b|\bskipif\b|\braise\s+SkipTest\b", test):
            return (
                f"test_prop_{idx} skips itself. A skipped test asserts "
                "nothing and must not count toward a green run; assert the "
                "property directly or drop the test."
            )
        if "torch" in test and "torch" not in available_packages():
            return (
                f"test_prop_{idx} imports torch, which is not installed here. "
                "Rewrite it with numpy or plain lists."
            )
        # Each test runs in its own file, so a fixture has nothing to provide it.
        sig = re.search(r"(?m)^def\s+\w+\s*\(([^)]*)\)", test)
        if sig and sig.group(1).strip():
            return (
                f"test_prop_{idx} takes parameters ({sig.group(1).strip()}), which "
                "only pytest fixtures can supply. Each test runs alone in its own "
                "file: define everything inside the test body and take no arguments."
            )
    return None


def _suite_weakness(public: set[str], property_tests: list[str]) -> Optional[str]:
    """Quality problems worth one retry, never worth failing the run.

    A vague input may not support many tests, and a constant-pinning test is
    legal even if it calls nothing. Raising here would kill an otherwise fine
    run, so these are only fed back into the next attempt.
    """
    for idx, test in enumerate(property_tests, start=1):
        body = "\n".join(
            line for line in test.splitlines()
            if not line.strip().startswith(("def ", "import ", "from "))
        )
        called = set(re.findall(r"(?<![\w.])([a-zA-Z]\w*)\s*\(", body))
        if not called & public:
            return (
                f"test_prop_{idx} calls none of the public API {sorted(public)}. "
                "Prefer a test that exercises the API and asserts a literal."
            )
    return None


def _test_defect(details: str, test_src: str) -> Optional[str]:
    """Is this failure the test's fault rather than the code's?

    Repairing the implementation cannot fix a test that references an undefined
    name or compares against a rounded literal. Telling the repair prompt that
    stops it from chasing an impossible failure for five attempts.
    """
    low = details.lower()
    if "nameerror: name" in low:
        return "the test references an undefined variable"
    if "indentationerror" in low or "syntaxerror" in low:
        return "the generated test is not valid Python"
    if "modulenotfounderror" in low or "importerror" in low:
        return "the test imports a package that is not installed"
    if "error collecting" in low or "found no collectors" in low:
        return "the test could not be collected"

    # A literal with few decimals compared against a full-precision float:
    # e.g. assert [-1.224744871...] == [-1.2247, 0.0, 1.2247]
    for line in details.splitlines():
        if not line.strip().startswith("E "):
            continue
        if "==" not in line:
            continue
        left, _, right = line.partition("==")
        for literal in re.findall(r"-?\d+\.\d{1,4}(?!\d)", right):
            if re.search(r"-?\d+\.\d{6,}", left):
                return (
                    f"the test compares against the rounded literal {literal} "
                    "instead of the exact value; use pytest.approx or np.allclose"
                )
    return None


def _syntax_ok(source: str) -> Optional[str]:
    """None if it parses, else the compiler's message."""
    try:
        compile(source, "<test>", "exec")
        return None
    except SyntaxError as exc:
        return f"{exc.msg} (line {exc.lineno})"


def _run_property_suite(candidate_code: str, property_tests: list[str]) -> list[CheckRecord]:
    """Run each test in its own file.

    Co-locating all tests in one module means a single SyntaxError makes pytest
    fail collection and every other test scores zero. Writing one file per test
    contains the damage to the test that is actually broken.
    """
    records: list[CheckRecord] = []

    code_problem = _syntax_ok(candidate_code)
    if code_problem:
        return [{
            "name": f"check_{i + 1}",
            "passed": False,
            "details": f"The implementation does not parse: {code_problem}",
        } for i in range(len(property_tests))]

    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, test in enumerate(property_tests):
            test_file = Path(tmp_dir) / f"test_gen_{idx + 1}.py"
            test_file.write_text(f"{candidate_code}\n\n{test}\n", encoding="utf-8")

            problem = _syntax_ok(test)
            if problem:
                records.append({
                    "name": f"check_{idx + 1}",
                    "passed": False,
                    "details": f"TEST DEFECT, not an implementation bug: the test "
                               f"does not parse: {problem}",
                })
                continue

            try:
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m", "pytest", str(test_file),
                        "--maxfail=1", "-q", "-p", "no:cacheprovider",
                    ],
                    capture_output=True, text=True,
                    timeout=PYTEST_TIMEOUT, cwd=tmp_dir,
                )
                passed = proc.returncode == 0
                details = (proc.stdout + "\n" + proc.stderr).strip()
                if passed and re.search(r"\b\d+ skipped\b", details) \
                        and not re.search(r"\b\d+ passed\b", details):
                    # pytest exits 0 for a self-skipping test. Counting that
                    # as a pass let green suites hide untested checks (found
                    # in recorded runs); a skip is a test defect, not a pass.
                    passed = False
                    details = (
                        "TEST DEFECT, not an implementation bug: the test "
                        "skipped itself instead of asserting anything\n\n"
                        + details[-1200:]
                    )
                elif passed:
                    details = "Passed"
                else:
                    details = details[-2000:]
            except subprocess.TimeoutExpired:
                passed = False
                details = f"Timed out after {PYTEST_TIMEOUT}s"

            if not passed and not details.startswith("TEST DEFECT"):
                defect = _test_defect(details, test)
                if defect:
                    details = (
                        "TEST DEFECT, not an implementation bug: " + defect
                        + "\n\n" + details[-1200:]
                    )
            records.append({
                "name": f"check_{idx + 1}",
                "passed": passed,
                "details": details,
            })

    return records


def verify_and_check_regressions(state: Paper2KernelState) -> dict:
    # Union across rounds: a check that broke is no longer in last round's passing list.
    previous_passing = set(state.get("historically_passed", []))
    results = _run_property_suite(
        state.get("candidate_code", ""),
        state.get("property_tests", []),
    )

    passing_checks: list[CheckRecord] = []
    failing_checks: list[CheckRecord] = []
    regression_context: Optional[RegressionContext] = None

    for rec in results:
        if rec["passed"]:
            passing_checks.append(rec)
        else:
            failing_checks.append(rec)
            if rec["name"] in previous_passing and regression_context is None:
                regression_context = {
                    "broken_check": rec["name"],
                    "counterexample": rec["details"],
                    "recent_change_summary": "",
                }

    return {
        "passing_checks": passing_checks,
        "failing_checks": failing_checks,
        "regression_context": regression_context,
        "historically_passed": sorted(
            previous_passing | {rec["name"] for rec in passing_checks}
        ),
    }


def mutation_check(state: Paper2KernelState) -> dict:
    """Score the green suite against mechanically broken kernels.

    No model calls. Runs only when the strengthen loop is enabled; the
    survivors it finds are what strengthen_tests targets.
    """
    from mutate import DEFAULT_CAP, score_mutations

    scored = score_mutations(
        state.get("candidate_code", ""),
        state.get("property_tests", []),
        cap=int(state.get("mutation_cap") or DEFAULT_CAP),
    )
    core = scored.get("mutation_core") or {}
    history = list(state.get("mutation_history") or [])
    history.append({
        "round": int(state.get("strengthen_rounds") or 0),
        "mutation_core": core.get("rate"),
        "killed": core.get("killed"),
        "survived": core.get("survived"),
        "n_tests": len(state.get("property_tests", [])),
    })
    return {"mutation": scored, "mutation_history": history}


def _core_survivors(state: Paper2KernelState) -> list:
    scored = state.get("mutation") or {}
    return [s for s in scored.get("survivors", []) if not s.get("guard")]


def build_strengthen_tests(llm: ChatOpenAI, method: str = STRUCTURED_OUTPUT_METHOD):
    """Ask the model for tests that kill surviving mutants.

    The model sees the spec and the surviving mutant segments, not the
    full implementation: new tests must assert spec behaviour with literal
    expected values, not mirror the code. A proposed test is kept only if
    it passes the original implementation — a test that fails the original
    is a test defect, not evidence.
    """
    structured_llm = llm.with_structured_output(PropertyTestSuite, method=method)
    prompt = ChatPromptTemplate.from_messages([(
            "system",
            "The existing property tests pass, but mechanically broken "
            "variants of the implementation also pass them. Each surviving "
            "mutant below is a small change (flipped operator, perturbed "
            "constant, negated sign) the suite cannot detect.\n"
            "Write NEW tests that would fail if the behaviour at each "
            "surviving mutant changed, using literal expected values "
            "derived from the specification. Rules:\n"
            "1. One test function per list item, named test_prop_i.\n"
            "2. Only call names in spec.public_api; never inspect "
            "implementation internals or source text.\n"
            "3. Never compute the expected value using the function under "
            "test. Literal values only.\n"
            "4. Self-contained tests: no fixtures, no parameters, no "
            "pytest.skip. Import inside each test.\n"
            "5. At most one test per surviving mutant; fewer is fine if "
            "one test kills several.\n"
            "6. Only import from this installed list: {packages}.",
        ),
        ("human",
         "Specification:\n{spec_json}\n\nSurviving mutants:\n{survivors}\n\n"
         "Installed packages:\n{packages}"),
    ])
    chain = prompt | structured_llm

    def strengthen_tests(state: Paper2KernelState) -> dict:
        spec = state["algorithm_spec"]
        public = {api.name for api in spec.public_api}
        existing = list(state.get("property_tests", []))
        survivors = _core_survivors(state)[:12]
        survivor_text = "\n".join(
            f"- {s['operator']} at line {s['line']}: {s['segment']}"
            for s in survivors)
        suite = _structured_invoke(
            chain,
            {"spec_json": spec.model_dump_json(indent=2),
             "survivors": survivor_text,
             "packages": available_packages()},
            "PropertyTestSuite",
        )
        proposed = _normalize_test_names(suite.tests or [])
        # Renumber after the existing suite so check names stay unique and
        # the verbatim/derived example checks keep their positions.
        offset = len(existing)
        proposed = [
            re.sub(r"def test_prop_\d+\s*\(",
                   f"def test_prop_{offset + i + 1}(", test, count=1)
            for i, test in enumerate(proposed)
        ]
        kept = []
        for test in proposed:
            if _suite_problem(public, [test]) is not None:
                continue
            records = _run_property_suite(state.get("candidate_code", ""), [test])
            if records and all(r["passed"] for r in records):
                kept.append(test)
        return {
            "property_tests": existing + kept,
            "strengthen_rounds": int(state.get("strengthen_rounds") or 0) + 1,
            "strengthen_kept": len(kept),
        }

    return strengthen_tests


def route_after_mutation(state: Paper2KernelState) -> str:
    rounds = int(state.get("strengthen_rounds") or 0)
    max_rounds = max(0, min(3, int(state.get("strengthen_max_rounds") or 1)))
    if _core_survivors(state) and rounds < max_rounds:
        return "strengthen_tests"
    return "finalize"


def route_after_strengthen(state: Paper2KernelState) -> str:
    # Nothing usable was added: re-verifying would only loop.
    return "verify_and_check_regressions" if state.get("strengthen_kept") else "finalize"


def route_after_verification(state: Paper2KernelState) -> str:
    failing = state.get("failing_checks", [])
    regression = state.get("regression_context")
    attempt = state.get("attempt", 0)
    max_attempts = state.get("max_attempts", 5)

    if not failing:
        # Green. Optionally mutation-check and strengthen before finalizing;
        # bounded by strengthen_max_rounds inside route_after_mutation.
        if state.get("strengthen"):
            return "mutation_check"
        return "finalize"
    if regression is not None and attempt >= max_attempts:
        return "finalize"
    if attempt >= max_attempts:
        return "finalize"
    return "implement_or_repair"


def finalize(state: Paper2KernelState) -> dict:
    failing = state.get("failing_checks", [])
    regression = state.get("regression_context")
    attempt = state.get("attempt", 0)
    max_attempts = state.get("max_attempts", 5)

    if not failing:
        reason = f"All property checks passed in {attempt} attempt(s)"
        scored = state.get("mutation") or {}
        core = scored.get("mutation_core") or {}
        if core.get("rate") is not None:
            reason += (f"; mutation_core {core['rate']} "
                       f"({core.get('killed')}/"
                       f"{core.get('killed', 0) + core.get('survived', 0)} killed)")
            history = state.get("mutation_history") or []
            if len(history) > 1:
                rates = " -> ".join(str(h.get("mutation_core")) for h in history)
                reason += f"; strengthening rounds: {rates}"
        return {"status": "passed", "stop_reason": reason}

    if regression is not None and attempt >= max_attempts:
        reason = (
            f"Stopped at max_attempts ({max_attempts}) with active regression "
            f"on '{regression['broken_check']}'"
        )
    elif attempt >= max_attempts:
        reason = (
            f"Stopped at max_attempts ({max_attempts}) with "
            f"{len(failing)} failing check(s) remaining"
        )
    else:
        reason = f"Stopped early with {len(failing)} failing check(s) remaining"

    return {
        # Never "done". A head agent that only reads `status` must not be able to
        # mistake this for success.
        "status": "failed",
        "stop_reason": reason
    }


def build_paper2kernel_graph(llm: ChatOpenAI, method: str = STRUCTURED_OUTPUT_METHOD):
    ingest_and_extract = build_ingest_and_extract(llm, method)
    synthesize_properties = build_synthesize_properties(llm, method)
    implement_or_repair = build_implement_or_repair(llm, method)
    strengthen_tests = build_strengthen_tests(llm, method)

    def resume_or_start(state: Paper2KernelState) -> str:
        # Continuing an exhausted run: keep spec/tests/code, spend a fresh budget.
        return "implement_or_repair" if state.get("candidate_code") else "ingest_and_extract"

    graph = StateGraph(Paper2KernelState)

    graph.add_node("ingest_and_extract", ingest_and_extract)
    graph.add_node("synthesize_properties", synthesize_properties)
    graph.add_node("implement_or_repair", implement_or_repair)
    graph.add_node("verify_and_check_regressions", verify_and_check_regressions)
    graph.add_node("mutation_check", mutation_check)
    graph.add_node("strengthen_tests", strengthen_tests)
    graph.add_node("finalize", finalize)

    # Resuming an exhausted run skips straight to another repair round; it keeps
    # the existing spec, tests and code instead of paying for ingest again.
    graph.set_conditional_entry_point(
        resume_or_start,
        {
            "implement_or_repair": "implement_or_repair",
            "ingest_and_extract": "ingest_and_extract",
        },
    )
    graph.add_edge("ingest_and_extract", "synthesize_properties")
    graph.add_edge("synthesize_properties", "implement_or_repair")
    graph.add_edge("implement_or_repair", "verify_and_check_regressions")

    graph.add_conditional_edges(
        "verify_and_check_regressions",
        route_after_verification,
        {
            "implement_or_repair": "implement_or_repair",
            "mutation_check": "mutation_check",
            "finalize": "finalize",
        },
    )
    graph.add_conditional_edges(
        "mutation_check",
        route_after_mutation,
        {"strengthen_tests": "strengthen_tests", "finalize": "finalize"},
    )
    graph.add_conditional_edges(
        "strengthen_tests",
        route_after_strengthen,
        {
            "verify_and_check_regressions": "verify_and_check_regressions",
            "finalize": "finalize",
        },
    )
    graph.add_edge("finalize", END)

    return graph.compile()
