"""Checks the parts that break silently: the pytest runner and the routing."""
import re

import agent


def test_strip_fences():
    assert agent._strip_fences("```python\ndef f():\n    return 1\n```") == "def f():\n    return 1\n"
    assert agent._strip_fences("def f():\n    return 1\n") == "def f():\n    return 1\n"


CODE = "def add(a, b):\n    return a + b\n"
TESTS = [
    "def test_prop_1():\n    assert add(2, 3) == 5\n",
    "def test_prop_2():\n    assert add(0, 0) == 0\n",
]


def test_runner_reports_pass_and_fail():
    records = agent._run_property_suite(CODE, TESTS)
    assert [r["name"] for r in records] == ["check_1", "check_2"]
    assert all(r["passed"] for r in records), records

    broken = agent._run_property_suite("def add(a, b):\n    return a - b\n", TESTS[:1])
    assert broken[0]["passed"] is False
    assert "assert" in broken[0]["details"].lower()


def test_self_skipping_test_is_not_a_pass():
    """pytest exits 0 on skip; recorded green suites hid checks this way."""
    skipping = ["def test_prop_1():\n    import pytest\n"
                "    pytest.skip('supply params yourself')\n"]
    records = agent._run_property_suite(CODE, skipping)
    assert records[0]["passed"] is False
    assert "TEST DEFECT" in records[0]["details"]
    assert "skipped itself" in records[0]["details"]
    # and synthesis rejects it before it ever reaches the runner
    msg = agent._suite_problem({"add"}, skipping)
    assert msg and "skips itself" in msg, msg


def test_regression_detected_across_rounds():
    state = {
        "candidate_code": "def add(a, b):\n    return a - b\n",
        "property_tests": TESTS,
        "historically_passed": ["check_1", "check_2"],
        "attempt": 3,
        "max_attempts": 5,
    }
    out = agent.verify_and_check_regressions(state)
    assert out["regression_context"]["broken_check"] in {"check_1", "check_2"}
    assert out["historically_passed"] == ["check_1", "check_2"]


def test_suite_problem_flags_self_testing():
    # The RLE failure: comparing encode() to the implementation's own helper.
    tautology = [
        "def test_prop_1():\n"
        "    assert _encode_run('a', 3) == _encode_run('a', 3)\n"
    ]
    msg = agent._suite_problem({"encode"}, tautology)
    assert msg and "_encode_run" in msg, msg

    # A test that never touches the public API is weak, not fatal.
    unrelated = ["def test_prop_1():\n    assert 1 + 1 == 2\n"]
    assert agent._suite_problem({"encode"}, unrelated) is None
    assert agent._suite_weakness({"encode"}, unrelated)

    # A test that calls the public API and compares to a literal is fine.
    honest = ["def test_prop_1():\n    assert encode('aaabbc') == 'a3b2c1'\n"]
    assert agent._suite_problem({"encode"}, honest) is None


def test_routes():
    assert agent.route_after_verification({"failing_checks": []}) == "finalize"
    assert agent.route_after_verification(
        {"failing_checks": [{"name": "check_1"}], "attempt": 5, "max_attempts": 5}
    ) == "finalize"
    assert agent.route_after_verification(
        {"failing_checks": [{"name": "check_1"}], "attempt": 1, "max_attempts": 5}
    ) == "implement_or_repair"


def test_resume_split_survives_blank_lines():
    """Resuming must not shred a suite on blank lines inside a test body."""
    import re
    suite = (
        "def test_prop_1():\n    import torch\n\n    Q = torch.tensor([[1.0]])\n"
        "    assert Q is not None\n\n"
        "def test_prop_2():\n    assert 1 == 1"
    )
    fragments = re.split(r"(?m)^(?=def test_prop_\d+\s*\()", suite.strip())
    parts = [f.strip() for f in fragments if f.strip()]
    assert len(parts) == 2, parts
    assert parts[0].startswith("def test_prop_1")
    assert parts[1].startswith("def test_prop_2")


def test_packed_tests_are_split_not_rejected():
    """Several tests in one list item must be split, not treated as an error."""
    packed = [
        "def test_prop_0():\n    assert encode('a') == 'a1'\n\n"
        "def test_prop_1():\n    assert encode('') == ''\n"
    ]
    fixed = agent._normalize_test_names(packed)
    assert len(fixed) == 2, fixed
    assert [re.search(r"^def (\w+)", t, re.M).group(1) for t in fixed] == [
        "test_prop_1", "test_prop_2"
    ]
    assert agent._suite_problem({"encode"}, fixed) is None


def test_thin_suite_is_not_fatal():
    """Too-few tests is a retry hint, not a structural defect."""
    one = ["def test_prop_1():\n    assert encode('a') == 'a1'"]
    # Structurally fine -> no hard problem, even though it is thin.
    assert agent._suite_problem({"encode"}, one) is None


def test_weak_coverage_is_a_hint_not_a_failure():
    """A test pinning a constant is legal; it must not kill the run."""
    weak = ["def test_prop_1():\n    assert SPEED_OF_LIGHT == 299792458\n"]
    assert agent._suite_problem({"encode"}, weak) is None
    assert agent._suite_weakness({"encode"}, weak) is not None

    # builtins are not "private helpers"
    dunder = ["def test_prop_1():\n    m = __import__('math')\n"
              "    assert encode('a') == 'a1'\n"]
    assert agent._suite_problem({"encode"}, dunder) is None


def test_fixture_style_tests_are_rejected():
    """A test taking params needs a fixture, which cannot exist in a per-test file."""
    with_fixture = [
        "def test_prop_1(model, beam_size):\n    assert model.run() == 1\n"
    ]
    msg = agent._suite_problem({"model"}, with_fixture)
    assert msg and "takes parameters" in msg, msg

    # a no-arg test is fine
    ok = ["def test_prop_1():\n    assert encode('a') == 'a1'\n"]
    assert agent._suite_problem({"encode"}, ok) is None


def test_one_broken_test_does_not_zero_the_rest():
    """A SyntaxError in one test must not stop the others from running."""
    code = "def add(a, b):\n    return a + b\n"
    tests = [
        "def test_prop_1():\n    assert add(1, 2) == 3\n",
        "def test_prop_2():\n    assert add(1, 2) == \n",   # real SyntaxError
        "def test_prop_3():\n    assert add(2, 2) == 4\n",
    ]
    recs = agent._run_property_suite(code, tests)
    by = {r["name"]: r for r in recs}
    assert by["check_1"]["passed"] is True
    assert by["check_3"]["passed"] is True
    assert by["check_2"]["passed"] is False
    assert "TEST DEFECT" in by["check_2"]["details"]


def test_broken_implementation_fails_every_test():
    recs = agent._run_property_suite(
        "def add(a, b)\n    return a + b\n",  # missing colon
        ["def test_prop_1():\n    assert add(1, 2) == 3\n"],
    )
    assert recs[0]["passed"] is False
    assert "does not parse" in recs[0]["details"]


def test_test_defects_are_identified():
    """Failures no implementation change can fix must be labelled as such."""
    assert "undefined variable" in (agent._test_defect(
        "E   NameError: name 'Q' is not defined", "") or "")
    assert "not installed" in (agent._test_defect(
        "E   ModuleNotFoundError: No module named 'torch'", "") or "")
    assert "not valid Python" in (agent._test_defect(
        "E   IndentationError: unexpected indent", "") or "")
    # rounded literal vs full precision
    d = ("E       assert [-1.224744871391589, 0.0] == [-1.2247, 0.0, 1.2247]\n"
         "E         At index 0 diff: -1.224744871391589 != -1.2247")
    assert "rounded literal" in (agent._test_defect(d, "") or "")
    # a genuine assertion failure is NOT a test defect
    assert agent._test_defect(
        "E       assert add(2, 3) == 5\nE        +  where 5 = add(2, 3)", "") is None


def test_test_names_are_normalized_by_position():
    """0-based or drifting names must be renamed so the runner finds them."""
    zero_based = [
        "def test_prop_0():\n    assert encode('a') == 'a1'",
        "def test_prop_1():\n    assert encode('') == ''",
        "def test_prop_2():\n    assert encode('aa') == 'a2'",
    ]
    fixed = agent._normalize_test_names(zero_based)
    assert [re.search(r"^def (\w+)", t, re.M).group(1) for t in fixed] == [
        "test_prop_1", "test_prop_2", "test_prop_3"
    ]
    # every test still calls the API and keeps its body
    assert "encode('aa') == 'a2'" in fixed[2]

    # a nameless fragment still becomes a valid test
    frag = agent._normalize_test_names(["assert 1 == 1"])
    assert frag[0].startswith("def test_prop_1():")


def test_normalized_suite_is_collectable(tmp_path):
    """The runner must actually collect every test after normalization."""
    code = "def f(x):\n    return x * 2\n"
    zero_based = [
        f"def test_prop_0():\n    assert f({i}) == {i * 2}" for i in range(3)
    ]
    fixed = agent._normalize_test_names(zero_based)
    records = agent._run_property_suite(code, fixed)
    assert [r["name"] for r in records] == ["check_1", "check_2", "check_3"]
    assert all(r["passed"] for r in records), records


def test_available_packages_lists_stdlib_and_installed():
    pkgs = agent.available_packages()
    assert "math" in pkgs and "numpy" in pkgs
    assert "torch" not in pkgs.split(", "), "torch is not installed here"


def test_empty_code_keeps_existing_implementation():
    """A model answering "no change needed" with empty code must not wipe it."""
    from langchain_core.runnables import RunnableLambda

    class FakeLLM:
        def with_structured_output(self, schema, method=None):
            def run(_payload):
                return schema(code="", change_summary="no changes needed")
            return RunnableLambda(run)

    graph = agent.build_paper2kernel_graph(FakeLLM())
    spec = agent.AlgorithmSpecification(
        name="x", public_api=[], examples=[], invariants=[],
        edge_cases=[], complexity_notes="",
    )
    out = graph.invoke(
        {
            "algorithm_spec": spec,
            "candidate_code": "def f():\n    return 1\n",
            "property_tests": ["def test_prop_1():\n    assert f() == 1"],
            "attempt": 0,
            "max_attempts": 1,
        },
        config={"recursion_limit": 10},
    )
    # The existing implementation survives rather than becoming "".
    assert out["candidate_code"].strip() == "def f():\n    return 1"
    assert "kept current" in out["change_summary"]


def test_failure_is_not_reported_as_success():
    # A head agent reading only `status` must never see success on failure.
    out = agent.finalize({
        "failing_checks": [{"name": "check_1"}],
        "attempt": 5,
        "max_attempts": 5,
    })
    assert out["status"] != "passed"
    assert out["status"] == "failed"

    ok = agent.finalize({"failing_checks": [], "attempt": 2, "max_attempts": 5})
    assert ok["status"] == "passed"
    assert "2 attempt" in ok["stop_reason"]


def test_resume_skips_ingest_and_keeps_code():
    """A resumed run must go straight to repair, not re-ingest the paper."""
    calls = []

    class FakeLLM:
        def with_structured_output(self, schema, method=None):
            def run(_payload):
                calls.append(schema.__name__)
                if schema.__name__ == "CandidateImplementation":
                    return schema(code="def f(): return 1", change_summary="resumed")
                raise AssertionError("resume must not call " + schema.__name__)

            from langchain_core.runnables import RunnableLambda
            return RunnableLambda(run)

    graph = agent.build_paper2kernel_graph(FakeLLM())
    spec = agent.AlgorithmSpecification(
        name="x", public_api=[], examples=[], invariants=[],
        edge_cases=[], complexity_notes="",
    )
    out = graph.invoke(
        {
            "algorithm_spec": spec,
            "candidate_code": "def f(): return 0",
            "property_tests": ["def test_prop_1():\n    assert f() == 1"],
            "attempt": 0,
            "max_attempts": 1,
        },
        config={"recursion_limit": 10},
    )
    assert "AlgorithmSpecification" not in calls, calls
    assert "PropertyTestSuite" not in calls, calls
    assert out["attempt"] == 1


def test_usage_line_and_zip_export():
    import app

    class FakeCb:
        usage_metadata = {
            "m1": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
            "m2": {"input_tokens": 900, "output_tokens": 80, "total_tokens": 980},
        }

    u = app._usage(FakeCb())
    assert u["input_tokens"] == 1000 and u["output_tokens"] == 100
    assert u["total_tokens"] == 1100 and u["calls"] == 2
    line = app._usage_line(u)
    assert "1,000 in" in line and "100 out" in line

    zip_path = app.export_bundle(
        "def f(): return 1",
        [{"role": "user", "content": "hi"}],
        [{"title": "run one", "code": "def g(): pass"}],
    )
    import zipfile
    names = zipfile.ZipFile(zip_path).namelist()
    assert "solution.py" in names and "chat.json" in names
    assert any(n.startswith("runs/") for n in names)


def test_session_roundtrip_and_no_key_stored():
    import app

    history = [{"role": "user", "content": "sort a list\nwith details"}]
    sessions, _ = app.save_session(history, "def f(): pass", [], "m")
    assert len(sessions) == 1
    assert sessions[0]["title"] == "sort a list"

    # The API key is passed nothing but is not part of the stored payload.
    assert "api_key" not in str(sessions[0])

    got_hist, got_code = app.load_session(sessions[0]["id"], sessions)
    assert got_hist == history and got_code == "def f(): pass"

    # Unbounded growth is capped.
    for _ in range(40):
        sessions, _ = app.save_session(history, "x", sessions, "m")
    assert len(sessions) == 25


def test_strengthen_loop_kills_survivors():
    """Weak green suite -> survivors -> new literal test -> score rises."""
    from langchain_core.runnables import RunnableLambda

    code = "def f(x):\n    return x * 2 + 1\n"

    class FakeLLM:
        def with_structured_output(self, schema, method=None):
            def run(_payload):
                if schema.__name__ == "CandidateImplementation":
                    return schema(code=code, change_summary="same")
                if schema.__name__ == "PropertyTestSuite":
                    return schema(tests=[
                        "def test_prop_1():\n    assert f(3) == 7\n",
                        # Wrong expected value: must be discarded, not kept.
                        "def test_prop_2():\n    assert f(3) == 8\n",
                    ])
                raise AssertionError(schema.__name__)
            return RunnableLambda(run)

    graph = agent.build_paper2kernel_graph(FakeLLM())
    spec = agent.AlgorithmSpecification(
        name="f",
        public_api=[{"name": "f", "signature": "f(x)", "description": "linear"}],
        examples=[], invariants=["linear"], edge_cases=[], complexity_notes="",
    )
    out = graph.invoke(
        {
            "algorithm_spec": spec,
            "candidate_code": code,
            "property_tests": ["def test_prop_1():\n    assert f(1) > 0\n"],
            "attempt": 0,
            "max_attempts": 2,
            "strengthen": True,
            "strengthen_max_rounds": 1,
            "mutation_cap": 12,
        },
        config={"recursion_limit": 40},
    )
    assert out["status"] == "passed"
    assert out["strengthen_rounds"] == 1
    assert out["strengthen_kept"] == 1  # the wrong-value test was discarded
    assert len(out["property_tests"]) == 2
    history = out["mutation_history"]
    assert history[0]["mutation_core"] == 0.0
    assert history[-1]["mutation_core"] == 1.0
    assert "mutation_core 1.0" in out["stop_reason"]


def test_strengthen_off_by_default():
    # Without the opt-in, a green suite finalizes with no mutation work.
    assert agent.route_after_verification(
        {"failing_checks": [], "attempt": 1, "max_attempts": 5}) == "finalize"
    assert agent.route_after_verification(
        {"failing_checks": [], "attempt": 1, "max_attempts": 5,
         "strengthen": True}) == "mutation_check"


def test_export_bundle_returns_string_path():
    # Gradio FileData rejects Path objects (seen live on Windows).
    import app
    exported = app.export_bundle("def f(): pass", [], [])
    assert isinstance(exported, str)
    assert exported.endswith(".zip")
