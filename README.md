# Reliable Debugging Assistant

## Project Overview

This project builds a **reliable AI-assisted debugging system** that identifies and ranks common fix patterns from Stack Overflow discussions. Given a Python error message (e.g. `AttributeError: 'NoneType' object has no attribute 'get'`), the system searches a corpus of real Stack Overflow posts, predicts which **category of fix** is most likely to resolve the error, and returns a calibrated confidence score.

Unlike typical AI coding assistants that generate full code solutions, this system:

- Retrieves relevant discussions from a curated corpus
- Aggregates recurring solution patterns across multiple posts
- Ranks them using a learning-to-rank framework
- Provides **calibrated confidence scores** so users know how much to trust the recommendation
- **Abstains** (says "I don't know") when confidence is too low, rather than guessing

## Pipeline Architecture

The system is a 6-stage pipeline, each stage feeding into the next:

```
Raw Data (95K posts)
  |
  v
[1. Preprocess] --> 1,274 Python debugging posts
  |
  v
[2. Label] --> Posts tagged with fix-pattern categories
  |
  v
[3. BM25 Index] --> Searchable text index over labeled corpus
  |
  v
[4. Synthetic Training Data] --> 500 query/label pairs for model training
  |
  v
[5. Pointwise Ranker] --> Logistic regression model that scores candidates
  |
  v
[6. Calibration + Abstention] --> Platt-scaled confidence with abstention threshold
```

### Stage 1 - Preprocessing (`src/preprocess.py`)

Takes ~95,636 raw Stack Overflow posts and applies a filtering pipeline to isolate relevant Python debugging questions:

1. **Language filter**: Keep only posts tagged as Python or containing "python" in tags
2. **Year filter**: Keep only posts from 2020 onward
3. **Debug keyword filter**: Keep only posts whose title or body contains error-related keywords (`TypeError`, `traceback`, `ImportError`, etc.)
4. **Title exclusion filter**: Remove generic "how to" / "what is" questions that are not about debugging specific errors
5. **Answer filter**: Keep only posts with at least one answer (ensures there is a fix to learn from)
6. **Deduplication**: Remove duplicate `question_id` entries

Result: **95,636 raw posts -> 1,274 curated Python debugging posts**

### Stage 2 - Fix-Pattern Labeling (`src/label_patterns.py`)

Assigns each post one of **11 heuristic fix-pattern categories** by applying regex rules to the combined title + body text. The first matching rule wins (rules are checked in order).

| Fix Pattern | Description | Example Error |
|---|---|---|
| `import_module_issue` | Missing modules, circular imports | `ModuleNotFoundError: No module named 'torch'` |
| `none_undefined_access` | Accessing attributes on `None` | `AttributeError: 'NoneType' object has no attribute 'get'` |
| `type_mismatch` | Wrong types, shape mismatches, unsupported operations | `TypeError: unsupported operand type(s)` |
| `index_key_error` | Out-of-bounds access, missing dictionary keys | `KeyError: 'user_id'` |
| `async_misuse` | Coroutine/event loop/multiprocessing errors | `RuntimeError: This event loop is already running` |
| `env_config_issue` | File not found, permissions, config, network | `PermissionError: [Errno 13] Permission denied` |
| `dependency_version_conflict` | pip/conda version conflicts, installation issues | `ImportError: cannot import name 'X' from 'Y'` |
| `serialization_parsing_error` | JSON/encoding/date parsing failures | `json.decoder.JSONDecodeError` |
| `test_fixture_mismatch` | pytest/unittest fixture and mock issues | `fixture 'X' not found` |
| `build_module_mismatch` | Build system, compiler, Cython issues | `error: command 'gcc' failed` |
| `other` | Does not match any pattern above | Everything else |

### Stage 3 - BM25 Retrieval Index (`src/retrieval.py`)

Builds a [BM25 (Okapi BM25)](https://en.wikipedia.org/wiki/Okapi_BM25) text-search index over all 1,274 labeled posts. BM25 is a classic information retrieval algorithm that scores documents by term-frequency relevance, accounting for document length normalization and inverse document frequency.

When a user queries with an error message:
1. The query is tokenized (lowercased, punctuation stripped)
2. BM25 scores every document in the corpus against the query
3. The top-K (default K=5) most relevant posts are returned
4. Results are aggregated by fix pattern: how many of the top-K posts share each pattern, and what are their average/max BM25 scores

### Stage 4 - Synthetic Training Data Generation (`src/ranking.py`)

Since there is no ground-truth "query -> correct fix pattern" dataset, the system generates training data synthetically:

1. Take each labeled post where `fix_pattern != 'other'` (up to 500 samples)
2. Use the post's **title** as a pseudo-query
3. Run BM25 retrieval to get candidate fix patterns
4. The post's own label serves as the ground-truth correct pattern

This produces 500 (query, candidates, true_label) training examples.

### Stage 5 - Pointwise Learning-to-Rank (`src/ranking.py`)

Trains a **logistic regression** classifier to predict which candidate fix pattern is correct for a given query. This is a pointwise ranking approach: each candidate is scored independently, then candidates are sorted by score.

**Features per candidate** (3 features):
| Feature | Description |
|---|---|
| `count` | Number of top-K retrieved posts with this fix pattern |
| `avg_bm25_score` | Mean BM25 similarity score across those posts |
| `max_bm25_score` | Maximum BM25 similarity score among those posts |

Features are standardized with `StandardScaler` before training. The model outputs a probability (relevance score) for each candidate being the correct fix pattern.

### Stage 6 - Calibration and Abstention (`src/calibration.py`)

The ranker's raw output probabilities are not well-calibrated (i.e., a score of 0.7 does not mean the model is correct 70% of the time). This stage fixes that using **Platt scaling** -- a logistic regression trained on the ranker's output scores mapped to actual correctness labels.

Two calibration methods are available:
- **Platt scaling** (default): Learns `P(correct) = sigmoid(A * score + B)` -- both shifts and scales the scores
- **Temperature scaling**: Divides logits by a learned temperature `T` -- only adjusts spread

After calibration, an **abstention mechanism** is applied: if the highest-confidence candidate is below the threshold (default `tau = 0.3`), the system abstains rather than returning a low-confidence prediction. This prevents misleading advice.

## Output Columns

When the system returns results for a query, each candidate row contains:

| Column | Description |
|---|---|
| `rank` | Position after ranking (1 = best) |
| `fix_pattern` | The predicted fix category |
| `count` | How many of the top-K retrieved posts had this pattern |
| `avg_bm25_score` | Average text-similarity from BM25 retrieval |
| `relevance_score` | Ranker's predicted probability (pre-calibration) |
| `calibrated_confidence` | Final calibrated probability (this is what you should trust) |

## Dataset

**Stack Overflow Programming Questions (2020-2025)**
https://www.kaggle.com/datasets/kutayahin/stackoverflow-programming-questions-2020-2025

- 95,636 total posts across multiple programming languages
- 34 columns including title, body, tags, scores, answer metadata
- Licensed under CC0-1.0

The dataset is **not stored in the repository** due to its size (~113 MB).

### Setup

1. Download the dataset from the Kaggle link above
2. Extract the CSV file
3. Place it at: `data/raw/stackoverflow_combined.csv`

## How to Run

### Install Dependencies

```bash
pip install pandas rank_bm25 scikit-learn numpy scipy
```

### Run the Full Pipeline + Demo

```bash
cd src
python3 main.py
```

This runs all 6 stages (preprocess, label, index, train ranker, train calibrator) and then runs inference on 5 sample error queries.

### Run Individual Stages

```bash
# Preprocessing only
python3 src/preprocess.py

# Labeling only (requires preprocessing first)
python3 src/label_patterns.py

# Retrieval demo (requires labeling first)
python3 src/retrieval.py

# Ranker training + demo (requires labeling first)
python3 src/ranking.py

# Calibration training + demo (requires ranker first)
python3 src/calibration.py
```

### Use Programmatically

```python
from main import run_pipeline, query_pipeline

# Train everything
df, bm25, ranker, calibrator = run_pipeline()

# Query with your own error message
results, should_abstain = query_pipeline(
    "TypeError: unsupported operand type(s) for +: 'int' and 'str'",
    df, bm25, ranker, calibrator
)

if should_abstain:
    print("System is not confident enough to recommend a fix pattern.")
else:
    top = results.iloc[0]
    print(f"Recommended fix: {top['fix_pattern']} (confidence: {top['calibrated_confidence']:.3f})")
```

## Project Structure

```
.
├── README.md
├── RESULTS.md                          # Detailed evaluation results and analysis
├── data/
│   ├── raw/                            # Raw Kaggle dataset (not in repo)
│   │   └── stackoverflow_combined.csv
│   ├── interim/                        # Filtered Python debug posts
│   │   └── python_debug_posts.csv
│   └── processed/                      # Labeled data + trained models
│       ├── labeled_fix_patterns.csv
│       ├── ranking_model.pkl
│       └── calibration_model.pkl
└── src/
    ├── config.py                       # Paths, constants, hyperparameters
    ├── load_data.py                    # Raw CSV loader
    ├── preprocess.py                   # Stage 1: filtering pipeline
    ├── label_patterns.py               # Stage 2: regex-based labeling
    ├── retrieval.py                    # Stage 3: BM25 index + retrieval
    ├── ranking.py                      # Stages 4-5: training data + ranker
    ├── calibration.py                  # Stage 6: calibration + abstention
    ├── main.py                         # End-to-end pipeline orchestrator
    └── analyze_labels.py               # Label distribution analysis
```

## Contributors

Kenneth Prado & Mahd Mohsin