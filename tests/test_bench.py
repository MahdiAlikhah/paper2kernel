"""Bench scoring. Headline demo is verbatim-only; derived is reported."""
import bench


def _state(api=("f",), passing=("check_1",), failing=(), status="passed",
           examples=({"expr": "f(1) == 2", "provenance": "verbatim",
                      "source_quote": "paper: f(1)=2"},), invariants=("x",), edge_cases=("y",)):
    spec = type("S", (), {
        "public_api": [type("A", (), {"name": n})() for n in api],
        "examples": list(examples),
        "invariants": list(invariants),
        "edge_cases": list(edge_cases),
    })()
    return {
        "algorithm_spec": spec,
        "passing_checks": [{"name": n} for n in passing],
        "failing_checks": [{"name": n} for n in failing],
        "status": status,
    }


def test_demo_passes_when_first_check_does():
    s = bench.score(_state(), "def f(x):\n    return x\n")
    assert s["demo"] is True
    assert s["api"] == "1/1"
    assert s["tests"] == "1/1"
    assert s["all_green"] is True


def test_demo_fails_when_first_check_fails():
    # The RLE-style case: lots of green, but the paper's example is broken.
    s = bench.score(
        _state(passing=("check_2", "check_3"), failing=("check_1",), status="failed"),
        "def f(x):\n    return x\n",
    )
    assert s["demo"] is False
    assert s["tests"] == "2/3"
    assert s["all_green"] is False


def test_api_score_counts_missing_names():
    s = bench.score(_state(api=("f", "g")), "def f(x):\n    return x\n")
    assert s["api"] == "1/2"
    assert s["api_ok"] is False


def test_api_name_in_comment_does_not_count_as_defined():
    # The old substring check counted mentions; only real definitions count.
    s = bench.score(_state(api=("f", "g")),
                    "# g is defined elsewhere, trust me\n"
                    "def f(x):\n    return x\n")
    assert s["api"] == "1/2"
    s2 = bench.score(_state(api=("f", "g")),
                     "def f(x):\n    return x\n\ng = f\n")
    assert s2["api"] == "2/2"


def test_mutation_fields_flatten_for_the_row():
    fields = bench._mutation_fields({
        "mutation_core": {"rate": 0.625, "killed": 15, "survived": 9},
        "baseline_skipped": 3,
    })
    assert fields["mutation_core"] == 0.625
    assert fields["mutation_core_killed"] == 15
    assert fields["mutation_core_scored"] == 24
    assert fields["baseline_skipped"] == 3


def test_empty_suite_is_not_a_demo_pass():
    s = bench.score(_state(passing=(), failing=()), "")
    assert s["demo"] is False
    assert s["tests"] == "0/0"


def test_prose_only_examples_are_not_scored():
    """A paper stating results in prose must not be counted as a demo failure."""
    prose = _state(examples=("the optimal solution is x=-1",))
    s = bench.score(prose, "def f(x):\n    return x\n")
    assert s["demo"] is None
    assert s["demo_applicable"] is False

    # a callable example is scored normally
    s2 = bench.score(_state(examples=({"expr": "f(1) == 2", "provenance": "verbatim",
                      "source_quote": "paper: f(1)=2"},)), "def f(x):\n    return x\n")
    assert s2["demo"] is True
    assert s2["demo_applicable"] is True


def test_verbatim_and_derived_scored_from_separate_checks():
    examples = (
        {"expr": "f(1) == 2", "provenance": "verbatim",
         "source_quote": "paper: f(1)=2"},
        {"expr": "f(2) == 3", "provenance": "derived"},
        {"expr": "f is optimal", "provenance": "prose"},
    )
    # verbatim check passes, derived check fails: scored independently
    s = bench.score(_state(examples=examples, passing=("check_1",),
                           failing=("check_2",), status="failed"),
                    "def f(x):\n    return x\n")
    assert s["demo_verbatim"] is True
    assert s["demo_derived"] is False
    assert s["examples_provenance"] == {"verbatim": 1, "derived": 1, "prose": 1}


def test_unquoted_verbatim_downgrades_to_derived():
    examples = ({"expr": "f(1) == 2", "provenance": "verbatim"},)
    s = bench.score(_state(examples=examples), "def f(x):\n    return x\n")
    assert s["demo_verbatim"] is None
    assert s["demo_derived"] is True


def test_provenance_restates_legacy_bench(tmp_path, monkeypatch):
    import json
    run = tmp_path / "runs" / "run1"
    run.mkdir(parents=True)
    (run / "report.json").write_text(json.dumps(
        {"spec": {"examples": ["f(1) == 2", "the optimum is x=-1"]}}))
    bench_file = tmp_path / "bench_x.json"
    bench_file.write_text(json.dumps(
        [{"ref": "1", "field": "x", "run_dir": "run1", "demo": True,
          "demo_applicable": True}]))
    monkeypatch.setattr(bench, "PROJ", tmp_path)
    rows = bench.provenance(bench_file)
    assert rows[0]["demo_verbatim"] is None
    assert rows[0]["demo_derived"] is True
    assert rows[0]["examples_provenance"] == {
        "verbatim": 0, "derived": 1, "prose": 1}
    assert (tmp_path / "bench_x_prov.json").exists()
    # original untouched
    assert json.loads(bench_file.read_text())[0]["demo"] is True


def test_thin_suite_is_flagged_as_low_coverage():
    """One test against 8 invariants is not the same work as 8 tests."""
    thin = bench.score(
        _state(passing=("check_1",), invariants=tuple("abcdefgh"), edge_cases=()),
        "def f(x):\n    return x\n",
    )
    assert thin["all_green"] is True          # it passed...
    assert thin["coverage"] < 1.0
    assert thin["coverage_ok"] is False       # ...but barely tested anything

    full = bench.score(
        _state(passing=tuple(f"check_{i}" for i in range(1, 9)),
               invariants=tuple("abcdefgh"), edge_cases=()),
        "def f(x):\n    return x\n",
    )
    assert full["coverage_ok"] is True


if __name__ == "__main__":
    for fn in (test_demo_passes_when_first_check_does,
               test_demo_fails_when_first_check_fails,
               test_api_score_counts_missing_names,
               test_api_name_in_comment_does_not_count_as_defined,
               test_mutation_fields_flatten_for_the_row,
               test_empty_suite_is_not_a_demo_pass,
               test_prose_only_examples_are_not_scored,
               test_verbatim_and_derived_scored_from_separate_checks,
               test_unquoted_verbatim_downgrades_to_derived,
               test_thin_suite_is_flagged_as_low_coverage):
        fn()
    print("bench scoring OK")
