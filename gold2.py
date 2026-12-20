"""GOLD2: anti-memorisation fixtures.

GOLD papers are famous; a model may reproduce them from memory without
reading anything. Each GOLD2 fixture is a short excerpt defining a familiar
algorithm with one constant or convention deliberately changed, plus a
worked example computed from the changed definition. A model that reads
the excerpt implements the changed version; a model that recites memory
implements the original and fails the probe.

The probe is an external oracle: `probe_expr` evaluated against the
candidate code must match `probe_expected` (the mutated value), which the
original algorithm does not produce. Reference implementations live here
for fixture validation only and are never shown to the agent; the agent
sees `source` and nothing else.
"""

FIXTURES = [
    {
        "id": "gold2-softmax-t2",
        "field": "deep learning",
        "base": "softmax",
        "mutation": "temperature 2.0 instead of 1.0",
        "source": (
            "TITLE: Temperature-Scaled Softmax\n\n"
            "We define softmax_t(x) with temperature T = 2.0:\n"
            "softmax_t(x)_i = exp(x_i / 2.0) / sum_j exp(x_j / 2.0).\n"
            "The temperature is fixed at 2.0, not a parameter. "
            "Public API: softmax_t(xs: list[float]) -> list[float].\n"
            "Worked example: round(softmax_t([1.0, 2.0, 3.0])[2], 6) == 0.50648. "
            "Outputs are positive and sum to 1."
        ),
        "probe_expr": "softmax_t([1.0, 2.0, 3.0])",
        "probe_expected": [0.186324, 0.307196, 0.50648],
        "reference": (
            "import math\n"
            "def softmax_t(xs):\n"
            "    e = [math.exp(x / 2.0) for x in xs]\n"
            "    s = sum(e)\n"
            "    return [v / s for v in e]\n"
        ),
        "original": (
            "import math\n"
            "def softmax_t(xs):\n"
            "    e = [math.exp(x) for x in xs]\n"
            "    s = sum(e)\n"
            "    return [v / s for v in e]\n"
        ),
    },
    {
        "id": "gold2-leaky-relu-03",
        "field": "deep learning",
        "base": "leaky ReLU",
        "mutation": "negative slope 0.3 instead of 0.01",
        "source": (
            "TITLE: Leaky Rectified Linear Unit, Slope 0.3\n\n"
            "leaky_relu(x) = x if x >= 0 else 0.3 * x. The negative slope "
            "is 0.3 throughout this paper. "
            "Public API: leaky_relu(x: float) -> float.\n"
            "Worked example: leaky_relu(-2.0) == -0.6."
        ),
        "probe_expr": "leaky_relu(-2.0)",
        "probe_expected": -0.6,
        "reference": "def leaky_relu(x):\n    return x if x >= 0 else 0.3 * x\n",
        "original": "def leaky_relu(x):\n    return x if x >= 0 else 0.01 * x\n",
    },
    {
        "id": "gold2-dropout-p25",
        "field": "regularisation",
        "base": "inverted dropout scaling",
        "mutation": "default drop probability 0.25 instead of 0.5",
        "source": (
            "TITLE: Inverted Dropout Rescaling\n\n"
            "During training, kept activations are rescaled by 1 / (1 - p) "
            "so inference needs no change. This paper uses p = 0.25 by "
            "default. Public API: scale_dropout(x: float, p: float = 0.25) "
            "-> float, returning x / (1 - p).\n"
            "Worked example: round(scale_dropout(8.0), 6) == 10.666667."
        ),
        "probe_expr": "scale_dropout(8.0)",
        "probe_expected": 10.666667,
        "reference": "def scale_dropout(x, p=0.25):\n    return x / (1 - p)\n",
        "original": "def scale_dropout(x, p=0.5):\n    return x / (1 - p)\n",
    },
    {
        "id": "gold2-rle-count-first",
        "field": "compression",
        "base": "run-length encoding",
        "mutation": "count-first format instead of character-first",
        "source": (
            "TITLE: Count-First Run-Length Encoding\n\n"
            "encode(text) replaces each maximal run of one repeated "
            "character with the run length followed by the character. "
            "Public API: encode(text: str) -> str.\n"
            "Worked example: encode('aaabbc') == '3a2b1c'. "
            "The empty string encodes to the empty string."
        ),
        "probe_expr": "encode('aaabbc')",
        "probe_expected": "3a2b1c",
        "reference": (
            "def encode(text):\n"
            "    if not text:\n        return ''\n"
            "    out, run = [], 1\n"
            "    for i in range(1, len(text)):\n"
            "        if text[i] == text[i-1]:\n            run += 1\n"
            "        else:\n            out.append(f'{run}{text[i-1]}'); run = 1\n"
            "    out.append(f'{run}{text[-1]}')\n"
            "    return ''.join(out)\n"
        ),
        "original": (
            "def encode(text):\n"
            "    if not text:\n        return ''\n"
            "    out, run = [], 1\n"
            "    for i in range(1, len(text)):\n"
            "        if text[i] == text[i-1]:\n            run += 1\n"
            "        else:\n            out.append(f'{text[i-1]}{run}'); run = 1\n"
            "    out.append(f'{text[-1]}{run}')\n"
            "    return ''.join(out)\n"
        ),
    },
    {
        "id": "gold2-ema-08",
        "field": "optimisation",
        "base": "exponential moving average",
        "mutation": "decay 0.8 instead of 0.9",
        "source": (
            "TITLE: Exponential Moving Average with Decay 0.8\n\n"
            "ema(prev, x) = 0.8 * prev + 0.2 * x. The decay is fixed at "
            "0.8. Public API: ema(prev: float, x: float) -> float.\n"
            "Worked example: ema(10.0, 20.0) == 12.0."
        ),
        "probe_expr": "ema(10.0, 20.0)",
        "probe_expected": 12.0,
        "reference": "def ema(prev, x):\n    return 0.8 * prev + 0.2 * x\n",
        "original": "def ema(prev, x):\n    return 0.9 * prev + 0.1 * x\n",
    },
    {
        "id": "gold2-layernorm-eps1e3",
        "field": "deep learning",
        "base": "layer normalisation",
        "mutation": "epsilon 1e-3 instead of 1e-5",
        "source": (
            "TITLE: Layer Normalisation with Epsilon 1e-3\n\n"
            "layernorm(x) subtracts the mean and divides by "
            "sqrt(variance + 1e-3), using population variance. No learned "
            "gain or bias. Public API: layernorm(xs: list[float]) -> "
            "list[float].\n"
            "Worked example: round(layernorm([1.0, 1.001, 0.999])[1], 6) "
            "== 0.031612."
        ),
        "probe_expr": "layernorm([1.0, 1.001, 0.999])",
        "probe_expected": [0.0, 0.031612, -0.031612],
        "reference": (
            "import math\n"
            "def layernorm(xs):\n"
            "    m = sum(xs) / len(xs)\n"
            "    v = sum((x - m) ** 2 for x in xs) / len(xs)\n"
            "    return [(x - m) / math.sqrt(v + 1e-3) for x in xs]\n"
        ),
        "original": (
            "import math\n"
            "def layernorm(xs):\n"
            "    m = sum(xs) / len(xs)\n"
            "    v = sum((x - m) ** 2 for x in xs) / len(xs)\n"
            "    return [(x - m) / math.sqrt(v + 1e-5) for x in xs]\n"
        ),
    },
    {
        "id": "gold2-sigmoid-steep2",
        "field": "deep learning",
        "base": "sigmoid",
        "mutation": "steepness 2 instead of 1",
        "source": (
            "TITLE: Steep Sigmoid\n\n"
            "sigmoid2(x) = 1 / (1 + exp(-2 * x)). The steepness factor 2 "
            "is part of the definition. "
            "Public API: sigmoid2(x: float) -> float.\n"
            "Worked example: round(sigmoid2(1.0), 6) == 0.880797."
        ),
        "probe_expr": "sigmoid2(1.0)",
        "probe_expected": 0.880797,
        "reference": (
            "import math\n"
            "def sigmoid2(x):\n    return 1 / (1 + math.exp(-2 * x))\n"
        ),
        "original": (
            "import math\n"
            "def sigmoid2(x):\n    return 1 / (1 + math.exp(-x))\n"
        ),
    },
    {
        "id": "gold2-swish-beta2",
        "field": "deep learning",
        "base": "Swish activation",
        "mutation": "beta 2 instead of 1",
        "source": (
            "TITLE: Swish with Beta 2\n\n"
            "swish(x) = x * sigmoid(2 * x), where sigmoid(z) = "
            "1 / (1 + exp(-z)). Beta is fixed at 2 in this paper. "
            "Public API: swish(x: float) -> float.\n"
            "Worked example: round(swish(1.0), 6) == 0.880797."
        ),
        "probe_expr": "swish(1.0)",
        "probe_expected": 0.880797,
        "reference": (
            "import math\n"
            "def swish(x):\n    return x / (1 + math.exp(-2 * x))\n"
        ),
        "original": (
            "import math\n"
            "def swish(x):\n    return x / (1 + math.exp(-x))\n"
        ),
    },
    {
        "id": "gold2-jaccard-smoothed",
        "field": "similarity",
        "base": "Jaccard similarity",
        "mutation": "smoothed denominator |union| + 1",
        "source": (
            "TITLE: Smoothed Jaccard Similarity\n\n"
            "jaccard(a, b) = |a intersect b| / (|a union b| + 1). The +1 "
            "smoothing in the denominator is deliberate and always applied. "
            "Public API: jaccard(a: set, b: set) -> float.\n"
            "Worked example: jaccard({1, 2, 3}, {2, 3, 4}) == 0.4."
        ),
        "probe_expr": "jaccard({1, 2, 3}, {2, 3, 4})",
        "probe_expected": 0.4,
        "reference": (
            "def jaccard(a, b):\n"
            "    return len(a & b) / (len(a | b) + 1)\n"
        ),
        "original": (
            "def jaccard(a, b):\n"
            "    return len(a & b) / len(a | b)\n"
        ),
    },
    {
        "id": "gold2-bm25-k2-b05",
        "field": "retrieval",
        "base": "BM25",
        "mutation": "k1=2.0, b=0.5 instead of k1=1.5, b=0.75",
        "source": (
            "TITLE: BM25 with k1=2.0 and b=0.5\n\n"
            "bm25(tf, dl, avgdl, df, n_docs) scores one term in one "
            "document: idf = ln(1 + (n_docs - df + 0.5) / (df + 0.5)); "
            "score = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / "
            "avgdl)), with k1 = 2.0 and b = 0.5 fixed. "
            "Public API: bm25(tf, dl, avgdl, df, n_docs) -> float.\n"
            "Worked example: round(bm25(3, 100, 100, 10, 1000), 6) "
            "== 8.203283."
        ),
        "probe_expr": "bm25(3, 100, 100, 10, 1000)",
        "probe_expected": 8.203283,
        "reference": (
            "import math\n"
            "def bm25(tf, dl, avgdl, df, n_docs):\n"
            "    k1, b = 2.0, 0.5\n"
            "    idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))\n"
            "    return idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))\n"
        ),
        "original": (
            "import math\n"
            "def bm25(tf, dl, avgdl, df, n_docs):\n"
            "    k1, b = 1.5, 0.75\n"
            "    idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))\n"
            "    return idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))\n"
        ),
    },
]


def _close(actual, expected, tol=1e-5) -> bool:
    if isinstance(expected, (list, tuple)):
        return (isinstance(actual, (list, tuple))
                and len(actual) == len(expected)
                and all(_close(a, e, tol) for a, e in zip(actual, expected)))
    if isinstance(expected, float) or isinstance(actual, float):
        try:
            return abs(float(actual) - float(expected)) <= tol
        except (TypeError, ValueError):
            return False
    return actual == expected


def probe_passes(code: str, fixture: dict) -> bool:
    """Evaluate the fixture probe against candidate code.

    Executes generated code, like the rest of the pipeline: local bench
    use only, never on untrusted submissions.
    """
    namespace = {}
    try:
        exec(code, namespace)
        actual = eval(fixture["probe_expr"], namespace)
    except Exception:
        return False
    return _close(actual, fixture["probe_expected"])
