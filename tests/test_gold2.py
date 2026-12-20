"""GOLD2 fixtures must discriminate reading from reciting."""
import json

import bench
import papers
from gold2 import FIXTURES, probe_passes


def test_ten_unique_fixtures():
    assert len(FIXTURES) == 10
    assert len({f["id"] for f in FIXTURES}) == 10


def test_every_fixture_discriminates():
    # The mutated reference passes its probe; the memorised original fails.
    for fixture in FIXTURES:
        assert probe_passes(fixture["reference"], fixture), fixture["id"]
        assert not probe_passes(fixture["original"], fixture), fixture["id"]


def test_source_states_mutation_and_example():
    for fixture in FIXTURES:
        assert "Worked example" in fixture["source"], fixture["id"]
        assert "Public API" in fixture["source"], fixture["id"]
        # Reference/oracle material must not leak into the agent's source.
        assert "reference" not in fixture["source"].lower()
        assert "probe" not in fixture["source"].lower()


def test_probe_rejects_broken_and_missing_code():
    fixture = FIXTURES[0]
    assert not probe_passes("", fixture)
    assert not probe_passes("def softmax_t(xs):\n    return [1.0]\n", fixture)
    assert not probe_passes("this is not python", fixture)


def test_ablation_sources(monkeypatch):
    monkeypatch.setattr(papers, "_metadata", lambda ref: {
        "id": ref, "title": "Attention Is All You Need",
        "summary": "The dominant sequence transduction models...",
        "published": "2017-06-12", "authors": ["Vaswani"]})
    title = papers.fetch_paper_ablation("1706.03762", "title")
    assert title["source"] == "TITLE: Attention Is All You Need"
    abstract = papers.fetch_paper_ablation("1706.03762", "abstract")
    assert "ABSTRACT" in abstract["source"]
    assert "FULL TEXT" not in abstract["source"]


def test_compare_gap_math(tmp_path):
    def row(green, probe=None):
        r = {"all_green": green, "coverage_ok": green,
             "demo_verbatim": green, "mutation_core": 0.8 if green else 0.4}
        if probe is not None:
            r["probe_pass"] = probe
        return r

    a = tmp_path / "bench_a.json"
    b = tmp_path / "bench_b.json"
    a.write_text(json.dumps([row(True), row(True)]))
    b.write_text(json.dumps([row(True, probe=True), row(False, probe=False)]))
    result = bench.compare(a, b)
    assert result["a"]["green_covered"] == 1.0
    assert result["b"]["green_covered"] == 0.5
    assert result["gap"]["green_covered"] == 0.5
    assert result["b"]["probe_pass"] == 0.5
    assert result["gap"]["probe_pass"] is None  # A has no probes


if __name__ == "__main__":
    test_ten_unique_fixtures()
    test_every_fixture_discriminates()
    test_source_states_mutation_and_example()
    test_probe_rejects_broken_and_missing_code()
    print("test_gold2: ok (ablation/compare need pytest fixtures)")
