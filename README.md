# Reliable Debugging Assistant

A retrieval-and-ranking system that takes a Python error message and predicts which **category of fix** is most likely to resolve it, using real Stack Overflow discussions. It returns a calibrated confidence score and **abstains** when it is not confident enough to help.

Built with Python, BM25, scikit-learn, and Platt-scaled calibration by Kenneth Prado and Mahd Mohsin.

**At a glance**

- **Corpus:** 95,636 raw Stack Overflow posts, filtered to 1,274 curated Python debugging posts
- **Labels:** 11 fix-pattern categories
- **Retrieval:** BM25 over the labeled corpus
- **Ranking:** pointwise learning-to-rank (logistic regression) trained on 500 synthetic query/label pairs
- **Reliability:** Platt-scaled confidence with an abstention threshold (default `tau = 0.3`)
- **Evaluation details:** see [RESULTS.md](RESULTS.md)

## Why this project

Most AI coding assistants generate full code and sound equally confident whether they are right or wrong. This project takes a different approach:

- It **retrieves** relevant discussions from a curated corpus instead of generating code.
- It **aggregates** recurring solution patterns across several posts.
- It **ranks** candidate fix patterns with a learning-to-rank model.
- It reports a **calibrated** confidence, so users know how much to trust a recommendation.
- It **abstains** ("I don't know") when confidence is too low, rather than guessing.

## What it does

Given an error message such as:

```text
AttributeError: 'NoneType' object has no attribute 'get'
```

the system searches the corpus, ranks the likely fix patterns (here, `none_undefined_access`), and returns each candidate with a calibrated confidence. If the best candidate falls below the confidence threshold, it abstains instead of returning a weak guess.

Each result row contains:

| Column | Description |
|---|---|
| `rank` | Position after ranking (1 = best) |
| `fix_pattern` | The predicted fix category |
| `count` | How many of the top-K retrieved posts had this pattern |
| `avg_bm25_score` | Average text similarity from BM25 retrieval |
| `relevance_score` | Ranker's predicted probability (pre-calibration) |
| `calibrated_confidence` | Final calibrated probability, the value to trust |

## Pipeline architecture

Six stages, each feeding the next:

```text
Raw Data (95,636 posts)
  |
  v
[1. Preprocess]               --> 1,274 Python debugging posts
  |
  v
[2. Label]                    --> Posts tagged with fix-pattern categories
  |
  v
[3. BM25 Index]               --> Searchable text index over the labeled corpus
  |
  v
[4. Synthetic Training Data]  --> 500 query/label pairs for model training
  |
  v
[5. Pointwise Ranker]         --> Logistic regression scores candidates
  |
  v
[6. Calibration + Abstention] --> Platt-scaled confidence, abstain below threshold
```

### Stage 1: Preprocessing (`src/preprocess.py`)

Filters about 95,636 raw posts down to relevant Python debugging questions:

1. **Language filter:** keep posts tagged Python or containing "python" in tags
2. **Year filter:** keep posts from 2020 onward
3. **Debug keyword filter:** keep posts whose title or body contains error keywords (`TypeError`, `traceback`, `ImportError`, and similar)
4. **Title exclusion filter:** remove generic "how to" / "what is" questions
5. **Answer filter:** keep only posts with at least one answer, so there is a fix to learn from
6. **Deduplication:** remove duplicate `question_id` entries

Result: **95,636 raw posts -> 1,274 curated Python debugging posts**

### Stage 2: Fix-pattern labeling (`src/label_patterns.py`)

Assigns each post one of **11 heuristic fix-pattern categories** by applying regex rules to the combined title and body text. The first matching rule wins.

| Fix pattern | Description | Example error |
|---|---|---|
| `import_module_issue` | Missing modules, circular imports | `ModuleNotFoundError: No module named 'torch'` |
| `none_undefined_access` | Accessing attributes on `None` | `AttributeError: 'NoneType' object has no attribute 'get'` |
| `type_mismatch` | Wrong types, shape mismatches, unsupported operations | `TypeError: unsupported operand type(s)` |
| `index_key_error` | Out-of-bounds access, missing dictionary keys | `KeyError: 'user_id'` |
| `async_misuse` | Coroutine, event loop, multiprocessing errors | `RuntimeError: This event loop is already running` |
| `env_config_issue` | File not found, permissions, config, network | `PermissionError: [Errno 13] Permission denied` |
| `dependency_version_conflict` | pip/conda version conflicts, installation issues | `ImportError: cannot import name 'X' from 'Y'` |
| `serialization_parsing_error` | JSON, encoding, date parsing failures | `json.decoder.JSONDecodeError` |
| `test_fixture_mismatch` | pytest/unittest fixture and mock issues | `fixture 'X' not found` |
| `build_module_mismatch` | Build system, compiler, Cython issues | `error: command 'gcc' failed` |
| `other` | Does not match any pattern above | Everything else |

### Stage 3: BM25 retrieval (`src/retrieval.py`)

Builds an [Okapi BM25](https://en.wikipedia.org/wiki/Okapi_BM25) index over all 1,274 labeled posts. BM25 is a classic information retrieval algorithm that scores documents by term-frequency relevance, with document length normalization and inverse document frequency.

For each query:

1. The query is tokenized (lowercased, punctuation stripped)
2. BM25 scores every document in the corpus
3. The top-K (default K=5) most relevant posts are returned
4. Results are aggregated by fix pattern: how many of the top-K posts share each pattern, and their average and max BM25 scores

### Stage 4: Synthetic training data (`src/ranking.py`)

There is no ground-truth "query -> correct fix pattern" dataset, so training data is generated:

1. Take each labeled post where `fix_pattern != 'other'` (up to 500 samples)
2. Use the post's **title** as a pseudo-query
3. Run BM25 retrieval to get candidate fix patterns
4. The post's own label serves as the ground-truth pattern

This produces 500 (query, candidates, true_label) training examples.

### Stage 5: Pointwise learning-to-rank (`src/ranking.py`)

Trains a **logistic regression** classifier to predict which candidate fix pattern is correct for a given query. Each candidate is scored independently, then candidates are sorted by score.

| Feature | Description |
|---|---|
| `count` | Number of top-K retrieved posts with this fix pattern |
| `avg_bm25_score` | Mean BM25 similarity across those posts |
| `max_bm25_score` | Maximum BM25 similarity among those posts |

Features are standardized with `StandardScaler`. The model outputs a probability for each candidate being the correct fix pattern.

### Stage 6: Calibration and abstention (`src/calibration.py`)

The ranker's raw probabilities are not well calibrated: a score of 0.7 does not mean the model is right 70% of the time. This stage fixes that with **Platt scaling**, a logistic regression that maps ranker scores to actual correctness.

- **Platt scaling** (default): learns `P(correct) = sigmoid(A * score + B)`, shifting and scaling the scores
- **Temperature scaling:** divides logits by a learned temperature `T`, adjusting only the spread

After calibration, an **abstention mechanism** applies: if the highest-confidence candidate is below the threshold (default `tau = 0.3`), the system abstains instead of returning a low-confidence prediction.

## Scope and limitations

- **Heuristic labels.** Fix patterns come from ordered regex rules, not human annotation. The first matching rule wins, so some posts are likely misfiled, and `other` captures everything that does not match.
- **Synthetic training data.** Training queries are post titles used as pseudo-queries, which are cleaner and shorter than raw error output pasted by a real user.
- **Small corpus.** 1,274 curated posts supports a proof of concept, not broad coverage of Python errors.
- **Predicts a category, not a fix.** The output is a fix-pattern category with a confidence score. It does not generate code or verify a solution.
- **Evaluation.** See [RESULTS.md](RESULTS.md) for evaluation results and analysis.

## Dataset

**[Stack Overflow Programming Questions (2020-2025)](https://www.kaggle.com/datasets/kutayahin/stackoverflow-programming-questions-2020-2025)** on Kaggle

- 95,636 total posts across multiple programming languages
- 34 columns, including title, body, tags, scores, and answer metadata
- Licensed under CC0-1.0

The dataset is **not stored in the repository** because of its size (about 113 MB).

### Setup

1. Download the dataset from the Kaggle link above
2. Extract the CSV file
3. Place it at `data/raw/stackoverflow_combined.csv`

## How to run

### Install dependencies

```bash
pip install pandas rank_bm25 scikit-learn numpy scipy
```

### Run the full pipeline and demo

```bash
cd src
python3 main.py
```

This runs all six stages (preprocess, label, index, generate synthetic training data, train the ranker, train the calibrator) and then runs inference on five sample error queries.

### Run individual stages

```bash
# Stage 1: preprocessing
python3 src/preprocess.py

# Stage 2: labeling (requires preprocessing first)
python3 src/label_patterns.py

# Stage 3: retrieval demo (requires labeling first)
python3 src/retrieval.py

# Stages 4-5: ranker training and demo (requires labeling first)
python3 src/ranking.py

# Stage 6: calibration training and demo (requires the ranker first)
python3 src/calibration.py
```

### Use programmatically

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

## Project structure

```text
.
├── README.md
├── RESULTS.md                          # Detailed evaluation results and analysis
├── data/
│   ├── raw/                            # Raw Kaggle dataset (not in repo)
│   │   └── stackoverflow_combined.csv
│   ├── interim/                        # Filtered Python debug posts
│   │   └── python_debug_posts.csv
│   └── processed/                      # Labeled data and trained models
│       ├── labeled_fix_patterns.csv
│       ├── ranking_model.pkl
│       └── calibration_model.pkl
└── src/
    ├── config.py                       # Paths, constants, hyperparameters
    ├── load_data.py                    # Raw CSV loader
    ├── preprocess.py                   # Stage 1: filtering pipeline
    ├── label_patterns.py               # Stage 2: regex-based labeling
    ├── retrieval.py                    # Stage 3: BM25 index and retrieval
    ├── ranking.py                      # Stages 4-5: training data and ranker
    ├── calibration.py                  # Stage 6: calibration and abstention
    ├── main.py                         # End-to-end pipeline orchestrator
    └── analyze_labels.py               # Label distribution analysis
```

## Contributors

Kenneth Prado and Mahd Mohsin
