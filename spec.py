from typing import Literal, Optional, TypedDict

from pydantic import BaseModel, Field, field_validator, model_validator


class PublicApi(BaseModel):
    name: str = Field(description="Exact public function or class name, e.g. 'encode'")
    signature: str = Field(description="Exact call signature, e.g. 'encode(text: str) -> str'")
    description: str = Field(description="One sentence: what it returns")


def _looks_executable(expr: str) -> bool:
    return ("(" in expr and ")" in expr) or "==" in expr


class SpecExample(BaseModel):
    """One example from the spec, with where it came from.

    Provenance is the whole point: a verbatim example is evidence about the
    paper, a derived example is evidence about the model's own reading, and
    a prose example cannot be asserted at all. V1 mixed all three into one
    list of strings and scored them as "the paper's own worked example".
    """

    expr: str = Field(
        description="Input/output pair as a Python expression, "
        "e.g. \"encode('aaabbc') == 'a3b2c1'\""
    )
    provenance: Literal["verbatim", "derived", "prose"] = Field(
        description="'verbatim' only when the paper itself states this "
        "input/output pair; 'derived' when you constructed it from the "
        "paper's description; 'prose' when the paper states a result that "
        "is not a callable expression"
    )
    source_quote: str = Field(
        default="",
        description="The paper text stating this example. Required for "
        "'verbatim'; leave empty otherwise",
    )

    @field_validator("expr")
    @classmethod
    def _expr_not_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("example expr must not be empty")
        return value.strip()

    @model_validator(mode="after")
    def _verbatim_needs_a_quote(self):
        # A verbatim claim without the paper text to check it against is
        # exactly the overclaim provenance exists to stop. Downgrade rather
        # than reject: the example is still useful, just honestly labelled.
        if self.provenance == "verbatim" and not self.source_quote.strip():
            self.provenance = "derived"
        return self

    @property
    def executable(self) -> bool:
        return self.provenance != "prose" and _looks_executable(self.expr)


def normalize_example(raw) -> SpecExample:
    """Coerce a stored example (v1 string, dict, or SpecExample) to SpecExample.

    Legacy v1 strings carry no provenance, so they are never upgraded to
    verbatim: executable-looking strings become 'derived', the rest 'prose'.
    That is the honest default for unlabelled data.
    """
    if isinstance(raw, SpecExample):
        return raw
    if isinstance(raw, dict):
        return SpecExample(**raw)
    expr = str(raw)
    return SpecExample(
        expr=expr,
        provenance="derived" if _looks_executable(expr) else "prose",
    )


def normalize_examples(raw_list) -> list[SpecExample]:
    return [normalize_example(raw) for raw in (raw_list or [])]


def provenance_counts(examples) -> dict:
    counts = {"verbatim": 0, "derived": 0, "prose": 0}
    for example in normalize_examples(examples):
        counts[example.provenance] += 1
    return counts


class AlgorithmSpecification(BaseModel):
    name: str = Field(description="Algorithm name extracted from the paper")
    public_api: list[PublicApi] = Field(
        description="Every public function/class the paper defines. Tests may ONLY call these."
    )
    examples: list[SpecExample] = Field(
        description="Concrete input/output pairs, each labelled verbatim "
        "(stated in the paper, with source_quote), derived (constructed from "
        "the paper's description), or prose (stated result, not callable)"
    )
    invariants: list[str] = Field(description="Properties that must hold across valid inputs")
    edge_cases: list[str] = Field(description="Boundary inputs and tricky conditions")
    complexity_notes: str = Field(description="Time and space expectations from the paper")

    @field_validator("examples", mode="before")
    @classmethod
    def _migrate_legacy_examples(cls, value):
        # Saved v1 specs and browser sessions store plain strings; loading
        # them must keep working, labelled as derived/prose, never verbatim.
        if isinstance(value, list):
            return [normalize_example(item) for item in value]
        return value


class CheckRecord(TypedDict):
    name: str
    passed: bool
    details: str


class RegressionContext(TypedDict):
    broken_check: str
    counterexample: str
    recent_change_summary: str


class Paper2KernelState(TypedDict, total=False):
    paper_source: str
    algorithm_spec: Optional[AlgorithmSpecification]
    property_tests: list[str]
    candidate_code: str
    change_summary: str
    passing_checks: list[CheckRecord]
    failing_checks: list[CheckRecord]
    historically_passed: list[str]
    regression_context: Optional[RegressionContext]
    attempt: int
    max_attempts: int
    status: str
    stop_reason: str
    # Phase 3 survivor-feedback loop (opt-in)
    strengthen: bool
    strengthen_max_rounds: int
    strengthen_rounds: int
    strengthen_kept: int
    mutation_cap: int
    mutation: dict
    mutation_history: list
