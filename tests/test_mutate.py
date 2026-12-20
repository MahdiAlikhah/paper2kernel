"""Mutation scoring. The claim under test: green is not enough."""
import mutate
from mutate import SuiteResult


def _sites(code):
    return mutate.collect_sites(code)


def _ops(code):
    return [s.operator for s in _sites(code)]


def test_operators_are_collected_and_applied():
    code = (
        "def f(a, b):\n"
        "    if a < b and a != 0:\n"
        "        return -a + b * 2\n"
        "    return a - b\n"
    )
    ops = _ops(code)
    for expected in ("AOR", "ROR", "BOR", "UOI", "CRP"):
        assert expected in ops, ops
    for site in _sites(code):
        mutated = mutate.apply_mutation(code, site)
        compile(mutated, "<mutant>", "exec")  # every mutant must parse
        assert mutated != code


def test_guard_sites_are_tagged_not_mixed():
    code = (
        "def f(x):\n"
        "    if x < 0:\n"
        "        raise ValueError('negative')\n"
        "    return x + 1\n"
    )
    sites = _sites(code)
    guard = [s for s in sites if s.guard]
    core = [s for s in sites if not s.guard]
    assert any(s.operator == "ROR" for s in guard)   # x < 0 validation
    assert any(s.operator == "AOR" for s in core)    # x + 1 algorithm


def test_exclusions_epsilon_defaults_and_messages():
    code = (
        "def f(x, scale=512):\n"
        "    eps = 1e-8\n"
        "    if x < 0:\n"
        "        raise ValueError(f'bad {x + 100}')\n"
        "    return x * scale + eps\n"
    )
    segments = [s.segment for s in _sites(code)]
    assert not any("512" in s for s in segments)     # default argument
    assert not any("1e-08" in s or "1e-8" in s for s in segments)  # epsilon
    assert not any("100" in s for s in segments)     # raise message


def test_sampling_is_deterministic_stratified_and_core_first():
    code = "\n".join(
        [f"def f{i}(x):\n    return x + {i} * 2 - 1" for i in range(20)]
        + ["def g(x):\n    if x < 0:\n        raise ValueError('n')\n"
           "    return x"])
    sites = _sites(code)
    first = mutate.sample_sites(sites, cap=12)
    second = mutate.sample_sites(sites, cap=12)
    assert first == second
    assert len(first) == 12
    assert not any(s.guard for s in first)           # core fills the cap
    assert len({s.operator for s in first}) > 1      # stratified, not CRP-only
    assert mutate.sample_sites(sites, cap=0) == []


def test_wilson_interval_bounds():
    assert mutate.wilson_interval(0, 0) is None
    lo, hi = mutate.wilson_interval(3, 4)
    assert 0.0 <= lo < 0.75 < hi <= 1.0              # 3/4 is not a precise 0.75
    lo, hi = mutate.wilson_interval(24, 24)
    assert lo > 0.8 and hi == 1.0


def _fake_runner(statuses):
    """Runner returning queued statuses; first call is the baseline."""
    queue = list(statuses)

    def runner(code, tests, timeout):
        return SuiteResult(status=queue.pop(0) if queue else "failed")
    return runner


def test_timeout_is_neither_killed_nor_survived():
    code = "def f(x):\n    return x + 1\n"
    tests = ["def test_prop_1():\n    assert f(1) == 2"]
    # baseline passes, then every mutant times out
    scored = mutate.score_mutations(
        code, tests, cap=4, workers=1,
        runner=_fake_runner(["passed"] + ["timeout"] * 10))
    core = scored["mutation_core"]
    assert scored["scored"] is True
    assert core["timeouts"] == core["run"] > 0
    assert core["rate"] is None                      # nothing scored, no fake 0/1


def test_red_baseline_is_unscored():
    code = "def f(x):\n    return x + 1\n"
    tests = ["def test_prop_1():\n    assert f(1) == 99"]
    scored = mutate.score_mutations(
        code, tests, workers=1, runner=_fake_runner(["failed"]))
    assert scored["scored"] is False
    assert "baseline" in scored["reason"]
    assert scored["mutation_core"] is None


def test_equivalent_mutant_survives_and_is_listed():
    # x * 1 -> x / 1 is semantically identical; an honest score caps below 1
    # and names the survivor instead of hiding it.
    code = "def f(x):\n    return x * 1\n"
    tests = ["def test_prop_1():\n    assert f(3) == 3\n"
             "    assert f(-2) == -2"]
    scored = mutate.score_mutations(code, tests, cap=24, workers=1)
    assert scored["scored"] is True
    assert scored["mutation_core"]["rate"] < 1.0
    assert scored["survivors"], "equivalent mutant must be listed"
    assert all("segment" in s and "line" in s for s in scored["survivors"])


def test_strong_suite_kills_formula_mutants():
    code = "def f(x):\n    return x * 2 + 1\n"
    tests = ["def test_prop_1():\n    assert f(0) == 1\n"
             "    assert f(3) == 7\n    assert f(-1) == -1"]
    scored = mutate.score_mutations(code, tests, cap=24, workers=1)
    assert scored["mutation_core"]["rate"] == 1.0
    assert scored["survivors"] == []


def test_thin_suite_scores_below_strong_suite():
    code = ("def attention(q, k):\n"
            "    return q * k / 2\n"
            "def scale(x):\n"
            "    return x + 10\n")
    thin = ["def test_prop_1():\n    assert attention(2, 2) == 2"]
    strong = ["def test_prop_1():\n    assert attention(2, 2) == 2\n"
              "    assert attention(4, 1) == 2\n"
              "    assert attention(0, 5) == 0\n"
              "    assert scale(0) == 10\n    assert scale(5) == 15"]
    thin_score = mutate.score_mutations(code, thin, cap=24, workers=1)
    strong_score = mutate.score_mutations(code, strong, cap=24, workers=1)
    assert thin_score["mutation_core"]["rate"] < \
        strong_score["mutation_core"]["rate"]


def test_run_suite_counts_skips_separately():
    code = "def f(x):\n    return x\n"
    tests = ["def test_prop_1():\n    import pytest\n"
             "    pytest.skip('not today')",
             "def test_prop_2():\n    assert f(1) == 1"]
    result = mutate.run_suite(code, tests)
    assert result.status == "passed"     # pytest exits 0; that is the trap
    assert result.skipped == 1
    assert result.passed == 1


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
    print("mutation scoring OK")
