# Reliable Debugging Assistant

A retrieval-and-ranking system that takes a Python error message and predicts which **category of fix** is most likely to resolve it, using real Stack Overflow discussions. It returns a calibrated confidence score and **abstains** when it is not confident enough to help.

Built with Python, BM25, scikit-learn, and Platt-scaled calibration by Kenneth Prado and Mahd Mohsin.

**At a glance**

- **Corpus:** 95,636 raw Stack Overflow posts, filtered to 1,274 curated Python debugging posts
- **Labels:** 11 fix-pattern categories from regex rules
- **Retrieval:** BM25 over the labeled corpus (top-5)
- **Ranking:** pointwise learning-to-rank (logistic regression) trained on 500 synthetic query/label pairs
- **Reliability:** Platt-scaled confidence with an abstention threshold (`tau = 0.3`)
- **Headline result:** 99.0% top-1 and 100% top-3 on 200 labeled posts, **measured in-corpus, so treat it as an upper bound** (see [Results](#results))

## Why this project

Most AI coding assistants generate full code and sound equally confident whether they are right or wrong. This project takes a different approach:

- It **retrieves** relevant discussions from a curated corpus instead of generating code.
- It **aggregates** recurring solution patterns across several posts.
- It **ranks** candidate fix patterns with a learning-to-rank model.
- It reports a **calibrated** confidence, so users know how much to trust a recommendation.
- It **abstains** ("I don't know") when confidence is too low, rather than guessing.

## Example

Query: `AttributeError: 'NoneType' object has no attribute 'get'`

**Decision: PREDICT** -> `none_undefined_access` (confidence 0.636)

| Rank | Fix Pattern | Count | Avg BM25 | Relevance | Confidence |
|---|---|---|---|---|---|
| 1 | `none_undefined_access` | 5 | 21.243 | 0.567 | 0.636 |

All 5 retrieved posts share the same pattern and the BM25 scores are high, so the system answers.

Query: `KeyError: user_id`

**Decision: ABSTAIN** (max confidence 0.041 < 0.3 threshold)

| Rank | Fix Pattern | Count | Avg BM25 | Relevance | Confidence |
|---|---|---|---|---|---|
| 1 | `index_key_error` | 3 | 7.358 | 0.012 | 0.041 |
| 2 | `type_mismatch` | 1 | 7.825 | 0.006 | 0.039 |
| 3 | `none_undefined_access` | 1 | 7.170 | 0.005 | 0.039 |

The right pattern is ranked first, but the short query gives weak BM25 signal and the candidates are spread across patterns, so the system declines to answer. Of the five demo queries, one produced a prediction and four abstained; the full set is in [RESULTS.md](RESULTS.md).

## Results

Evaluation used a random sample of 200 labeled posts (seed 99). Each post's title was the query and its assigned label was the ground truth.

| Metric | Value |
|---|---|
| Top-1 accuracy | 198/200 = 99.0% |
| Top-3 accuracy | 200/200 = 100.0% |
| Abstention rate | 30/200 = 15.0% |
| Accuracy on confident (non-abstained) predictions | 169/170 = 99.4% |

**How to read these numbers.** The queries are titles of posts that are also in the retrieval index, so the system can retrieve the query's own post. That inflates accuracy. These figures show the pipeline works end to end on in-corpus data; they are not an estimate of performance on new errors. A stricter evaluation would use posts held out of the index (see [Limitations](#limitations)).

**Abstention is conservative.** At `tau = 0.3`, the system abstained on 30 of 200 queries, and in 29 of those the top prediction was actually correct. The calibrator is underconfident on some queries, especially short or generic ones. Lowering the threshold would reduce unnecessary abstentions at the cost of occasionally returning a wrong answer with apparent confidence.

**Per-pattern top-1 accuracy:** 8 of 10 evaluated patterns scored 100%. The two misses were `import_module_issue` (14/15) and `none_undefined_access` (21/22).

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

```text
95,636  Raw Stack Overflow posts
 6,691  After Python language filter
 6,691  After year filter (2020+)
 2,304  After debug keyword filter
 1,970  After title exclusion filter ("how to" / "what is" removed)
 1,274  After answer_count > 0 filter
 1,274  After deduplication
```

1. **Language filter:** keep posts tagged Python or containing "python" in tags
2. **Year filter:** keep posts from 2020 onward (the surviving posts span 2021-2025)
3. **Debug keyword filter:** keep posts whose title or body contains error keywords (`TypeError`, `traceback`, `ImportError`, and similar)
4. **Title exclusion filter:** remove generic "how to" / "what is" questions
5. **Answer filter:** keep only posts with at least one answer, so there is a fix to learn from
6. **Deduplication:** remove duplicate `question_id` entries

### Stage 2: Fix-pattern labeling (`src/label_patterns.py`)

Assigns each post one of **11 heuristic fix-pattern categories** by applying regex rules to the combined title and body text. The first matching rule wins.

| Fix pattern | Posts | Share | Description | Example error |
|---|---|---|---|---|
| `other` | 482 | 37.8% | Does not match any pattern below | Everything else |
| `env_config_issue` | 234 | 18.4% | File not found, permissions, config, network | `PermissionError: [Errno 13] Permission denied` |
| `type_mismatch` | 128 | 10.0% | Wrong types, shape mismatches, unsupported operations | `TypeError: unsupported operand type(s)` |
| `none_undefined_access` | 112 | 8.8% | Accessing attributes on `None` | `AttributeError: 'NoneType' object has no attribute 'get'` |
| `dependency_version_conflict` | 101 | 7.9% | pip/conda version conflicts, installation issues | `ImportError: cannot import name 'X' from 'Y'` |
| `serialization_parsing_error` | 68 | 5.3% | JSON, encoding, date parsing failures | `json.decoder.JSONDecodeError` |
| `import_module_issue` | 60 | 4.7% | Missing modules, circular imports | `ModuleNotFoundError: No module named 'torch'` |
| `async_misuse` | 32 | 2.5% | Coroutine, event loop, multiprocessing errors | `RuntimeError: This event loop is already running` |
| `build_module_mismatch` | 29 | 2.3% | Build system, compiler, Cython issues | `error: command 'gcc' failed` |
| `index_key_error` | 19 | 1.5% | Out-of-bounds access, missing dictionary keys | `KeyError: 'user_id'` |
| `test_fixture_mismatch` | 9 | 0.7% | pytest/unittest fixture and mock issues | `fixture 'X' not found` |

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

Trains a **logistic regression** classifier (`max_iter=1000`) to predict which candidate fix pattern is correct for a given query. Each candidate is scored independently, then candidates are sorted by score.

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

## Output columns

| Column | Description |
|---|---|
| `rank` | Position after ranking (1 = best) |
| `fix_pattern` | The predicted fix category |
| `count` | How many of the top-K retrieved posts had this pattern |
| `avg_bm25_score` | Average text similarity from BM25 retrieval |
| `relevance_score` | Ranker's predicted probability (pre-calibration) |
| `calibrated_confidence` | Final calibrated probability, the value to trust |

## Limitations

- **In-corpus evaluation.** Queries are titles of posts that are in the index, which inflates accuracy. A stricter test would hold posts out of the retrieval corpus.
- **Conservative abstention.** 29 of 30 abstentions in the evaluation were cases where the top prediction was correct. The threshold could be lowered or the calibrator retrained on more data.
- **Short or generic queries.** Inputs like `KeyError: user_id` give BM25 little to match. Richer context such as stack traces or code snippets would help.
- **Small corpus.** 1,274 posts is enough for a proof of concept, but rare patterns have only 9 to 60 posts each.
- **Heuristic labels.** Fix patterns come from ordered regex rules, so some posts are likely mislabeled, and the `other` category holds 37.8% of the corpus.
- **Predicts a category, not a fix.** The output is a fix-pattern category with a confidence score. It does not generate code or verify a solution.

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
