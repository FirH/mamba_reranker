# pair_builder.py

This module is responsible for constructing structured `Pair` objects from raw query/document
data before any model inference occurs. It separates the concern of data preparation from
scoring, providing a consistent interface for building positive/negative pairs (binary
relevance) and graded pairs (multi-level relevance from TREC-style qrel labels). The module is
used by dataset loaders in the pipeline to produce the inputs that `DocumentScorer` later
processes. An isolated `random.Random` instance ensures reproducible sampling without
interfering with the global random state of other parts of the pipeline.

---

## `Pair`

```python
@dataclass
class Pair:
    query_id, query, doc_id, document, label, pair_type
```

A plain data container (dataclass) holding all information needed for one query-document
scoring example.

**Fields**

| Field | Type | Description |
|-------|------|-------------|
| `query_id` | `str` | Dataset query identifier (e.g., MS MARCO `qid`). |
| `query` | `str` | Raw query text. |
| `doc_id` | `str` | Dataset document/passage identifier. |
| `document` | `str` | Raw document/passage text. |
| `label` | `int` | Original relevance label from qrels (0, 1, 2, 3 …). |
| `pair_type` | `str` | Categorical tag: `"positive"`, `"negative"`, or `"graded"`. |

Being a dataclass means `Pair` objects are equality-comparable by field values, printable, and
can be trivially serialised to dicts via `dataclasses.asdict()` for JSON export.

---

## `PairBuilder`

The main class. Stateless except for the separator string and the isolated RNG. All public
methods return `Pair` instances or lists of `Pair` instances.

### `__init__()`

```python
def __init__(self, separator="<|endoftext|>", seed=42):
    self._rng = random.Random(seed)
```

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `separator` | `str` | Token string inserted between query and document in the formatted input. Must match the tokenizer's special token (default: GPT-NeoX EOS token, which Mamba uses as its separator). |
| `seed` | `int` | Seed for the isolated `random.Random` instance used in `build_graded`. |

**Line-by-line notes**

| Line | Explanation |
|------|-------------|
| `self._rng = random.Random(seed)` | `random.Random(seed)` creates a *separate* RNG object that does not share state with Python's module-level `random` functions (`random.choice`, `random.shuffle`, etc.). This is critical: other parts of the pipeline (e.g., dataset shuffle, negative sampling) that rely on the global RNG will not be affected by calls to `build_graded`, making experiments reproducible regardless of call order. |

---

### `format_input()`

```python
def format_input(self, query, document):
    return f"{query} {self.separator} {document}"
```

Produces the exact string format required by the extractor: `"{query} <|endoftext|> {document}"`.
The single spaces around the separator ensure the tokenizer does not merge the separator with
adjacent words.

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `query` | `str` | Raw query text. |
| `document` | `str` | Raw document text. |

**Returns** — formatted `str`.

---

### `classify_label()`

```python
def classify_label(label):
    return POSITIVE if label >= 1 else NEGATIVE
```

Converts a numeric qrel label to a binary `pair_type` string. Any label ≥ 1 is treated as
positive, matching the MS MARCO annotation convention where label 1 means "relevant" and label
0 means "not relevant."

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `label` | `int` | Numeric qrel relevance label. |

**Returns** — `"positive"` or `"negative"` (module-level constants).

**Line-by-line notes**

| Line | Explanation |
|------|-------------|
| `label >= 1` | The threshold is inclusive of 1 so that both binary (0/1) and graded (0/1/2/3) datasets produce a consistent positive set. For graded datasets, labels 1, 2, and 3 all map to `"positive"`. |

---

### `build_pair()`

Constructs a single `Pair` from explicit arguments. Calls `classify_label` internally to set
`pair_type`.

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `query_id` | `str` | Query identifier. |
| `query` | `str` | Query text. |
| `doc_id` | `str` | Document identifier. |
| `document` | `str` | Document text. |
| `label` | `int` | Numeric relevance label from qrels. |

**Returns** — `Pair` instance with `pair_type` set by `classify_label(label)`.

---

### `build_graded()`

```python
def build_graded(self, query_id, query, graded_docs):
    by_grade = {}
    for grade, doc_id, document in graded_docs:
        by_grade.setdefault(grade, []).append((doc_id, document))
    for grade in sorted(by_grade):
        doc_id, document = self._rng.choice(by_grade[grade])
```

Builds one representative `Pair` per distinct relevance grade present in `graded_docs`,
sampling a single document per grade. This is used for TREC DL19/DL20 evaluation where qrel
labels take values in `{0, 1, 2, 3}`.

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `query_id` | `str` | Query identifier. |
| `query` | `str` | Query text. |
| `graded_docs` | `list[tuple[int, str, str]]` | List of `(grade, doc_id, document_text)` tuples for all candidate documents for this query. |

**Returns** — `list[Pair]`, one per unique grade level present in `graded_docs`.

**Line-by-line notes**

| Line | Explanation |
|------|-------------|
| `by_grade.setdefault(grade, []).append((doc_id, document))` | `setdefault` avoids a separate `if key not in dict` check and initialises the list on first encounter. This groups all documents of the same relevance grade together before sampling. |
| `for grade in sorted(by_grade)` | Iterating over grades in ascending numerical order (0 → 1 → 2 → 3) produces a deterministic output list regardless of insertion order (Python dicts are insertion-ordered since 3.7, but `graded_docs` may arrive in arbitrary order). |
| `self._rng.choice(by_grade[grade])` | `self._rng` is the isolated `random.Random` instance seeded in `__init__`. Using it here means repeated calls with the same seed always pick the same representative document per grade, enabling reproducible ablation comparisons. If multiple documents share the same grade, one is chosen uniformly at random rather than always taking the first (which would bias toward alphabetically or numerically first document IDs). |
