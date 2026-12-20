"""Example provenance: the label must be honest or downgraded."""
import pytest
from pydantic import ValidationError

from spec import (AlgorithmSpecification, SpecExample, normalize_examples,
                  provenance_counts)


def _spec(examples):
    return AlgorithmSpecification(
        name="RLE",
        public_api=[{"name": "encode", "signature": "encode(text: str) -> str",
                     "description": "run-length encode"}],
        examples=examples, invariants=[], edge_cases=[],
        complexity_notes="")


def test_legacy_strings_migrate_never_to_verbatim():
    spec = _spec(["encode('aaabbc') == 'a3b2c1'", "the optimum is x=-1"])
    assert [e.provenance for e in spec.examples] == ["derived", "prose"]
    assert [e.executable for e in spec.examples] == [True, False]


def test_verbatim_requires_source_quote():
    quoted = SpecExample(expr="encode('a') == 'a1'", provenance="verbatim",
                         source_quote="the paper states a -> a1")
    assert quoted.provenance == "verbatim"
    unquoted = SpecExample(expr="encode('a') == 'a1'", provenance="verbatim")
    assert unquoted.provenance == "derived"


def test_prose_is_never_executable():
    prose = SpecExample(expr="encode('a') == 'a1'", provenance="prose")
    assert prose.executable is False


def test_empty_expr_rejected():
    with pytest.raises(ValidationError):
        SpecExample(expr="  ", provenance="derived")


def test_normalize_and_counts():
    examples = normalize_examples([
        {"expr": "encode('a') == 'a1'", "provenance": "verbatim",
         "source_quote": "a -> a1"},
        "encode('bb') == 'b2'",
        "accuracy improves by 2 points",
    ])
    assert provenance_counts(examples) == {
        "verbatim": 1, "derived": 1, "prose": 1}


def test_roundtrip_preserves_provenance():
    spec = _spec([{"expr": "encode('a') == 'a1'", "provenance": "verbatim",
                   "source_quote": "a -> a1"}])
    again = AlgorithmSpecification(**spec.model_dump())
    assert again.examples[0].provenance == "verbatim"
    assert again.examples[0].source_quote == "a -> a1"


if __name__ == "__main__":
    test_legacy_strings_migrate_never_to_verbatim()
    test_verbatim_requires_source_quote()
    test_prose_is_never_executable()
    test_empty_expr_rejected()
    test_normalize_and_counts()
    test_roundtrip_preserves_provenance()
    print("test_spec: ok")
