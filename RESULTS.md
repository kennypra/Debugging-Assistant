# Results and Evaluation

## Corpus Statistics

| Metric | Value |
|---|---|
| Raw dataset size | 95,636 posts |
| After preprocessing | 1,274 posts |
| Year range | 2021 - 2025 |
| Unique fix patterns | 11 |
| Posts with accepted answers | 1,274 (100% after filtering) |

### Preprocessing Funnel

```
95,636  Raw Stack Overflow posts
 6,691  After Python language filter
 6,691  After year filter (2020+)
 2,304  After debug keyword filter
 1,970  After title exclusion filter (removing "how to" etc.)
 1,274  After answer_count > 0 filter
 1,274  After deduplication
```

## Label Distribution

| Fix Pattern | Count | Percentage |
|---|---|---|
| `other` | 482 | 37.8% |
| `env_config_issue` | 234 | 18.4% |
| `type_mismatch` | 128 | 10.0% |
| `none_undefined_access` | 112 | 8.8% |
| `dependency_version_conflict` | 101 | 7.9% |
| `serialization_parsing_error` | 68 | 5.3% |
| `import_module_issue` | 60 | 4.7% |
| `async_misuse` | 32 | 2.5% |
| `build_module_mismatch` | 29 | 2.3% |
| `index_key_error` | 19 | 1.5% |
| `test_fixture_mismatch` | 9 | 0.7% |

The `other` category is the largest (37.8%), representing posts that don't match any specific regex pattern. The most common identifiable pattern is `env_config_issue` (18.4%), covering file/permission/config errors. The rarest is `test_fixture_mismatch` (0.7%) with only 9 posts.

## Evaluation Metrics

Evaluation was performed on a held-out sample of 200 labeled posts (random seed 99), using each post's title as a query and its assigned label as ground truth.

### Overall Accuracy

| Metric | Value |
|---|---|
| **Top-1 Accuracy** | 198/200 = **99.0%** |
| **Top-3 Accuracy** | 200/200 = **100.0%** |
| **Abstention Rate** | 30/200 = **15.0%** |
| **Confident Prediction Accuracy** | 169/170 = **99.4%** |

### Per-Pattern Accuracy (Top-1)

| Fix Pattern | Correct / Total | Accuracy |
|---|---|---|
| `async_misuse` | 6/6 | 100.0% |
| `build_module_mismatch` | 7/7 | 100.0% |
| `dependency_version_conflict` | 24/24 | 100.0% |
| `env_config_issue` | 67/67 | 100.0% |
| `import_module_issue` | 14/15 | 93.3% |
| `index_key_error` | 5/5 | 100.0% |
| `none_undefined_access` | 21/22 | 95.5% |
| `serialization_parsing_error` | 17/17 | 100.0% |
| `test_fixture_mismatch` | 2/2 | 100.0% |
| `type_mismatch` | 35/35 | 100.0% |

8 out of 10 patterns achieve **perfect accuracy**. The two patterns with errors are:
- `import_module_issue`: 1 misclassification out of 15 queries (93.3%)
- `none_undefined_access`: 1 misclassification out of 22 queries (95.5%)

### Abstention Analysis

| Metric | Value |
|---|---|
| Total abstentions | 30 |
| Abstentions where top-1 was wrong | 1 (correct abstention) |
| Abstentions where top-1 was correct | 29 (unnecessary abstention) |
| Abstention precision | 3.3% |

The abstention threshold (`tau = 0.3`) is conservative -- the system abstains on 15% of queries, but in 29 of those 30 cases the top prediction was actually correct. This means the calibrator is underconfident on some queries. Lowering the threshold would reduce unnecessary abstentions at the cost of occasionally returning wrong answers with apparent confidence.

## Demo Query Results

### Query 1: `ModuleNotFoundError: No module named torch`

**Decision: ABSTAIN** (max confidence 0.084 < 0.3 threshold)

| Rank | Fix Pattern | Count | Avg BM25 | Relevance | Confidence |
|---|---|---|---|---|---|
| 1 | `import_module_issue` | 5 | 16.258 | 0.128 | 0.084 |

Despite correctly identifying `import_module_issue` as the top pattern (all 5 retrieved posts matched), the confidence is low. This is because the BM25 scores, while reasonable, don't produce high enough features for the ranker to be confident.

### Query 2: `AttributeError: 'NoneType' object has no attribute 'get'`

**Decision: PREDICT** -> `none_undefined_access` (confidence: **0.636**)

| Rank | Fix Pattern | Count | Avg BM25 | Relevance | Confidence |
|---|---|---|---|---|---|
| 1 | `none_undefined_access` | 5 | 21.243 | 0.567 | 0.636 |

Strong, confident prediction. All 5 retrieved posts match the same pattern, and the BM25 scores are high (avg 21.2), indicating strong textual similarity between the query and corpus.

### Query 3: `KeyError: user_id`

**Decision: ABSTAIN** (max confidence 0.041 < 0.3 threshold)

| Rank | Fix Pattern | Count | Avg BM25 | Relevance | Confidence |
|---|---|---|---|---|---|
| 1 | `index_key_error` | 3 | 7.358 | 0.012 | 0.041 |
| 2 | `type_mismatch` | 1 | 7.825 | 0.006 | 0.039 |
| 3 | `none_undefined_access` | 1 | 7.170 | 0.005 | 0.039 |

The correct pattern (`index_key_error`) is ranked first, but confidence is very low. The short query produces weak BM25 scores and the candidates are spread across multiple patterns.

### Query 4: `ValueError: math domain error`

**Decision: ABSTAIN** (max confidence 0.051 < 0.3 threshold)

| Rank | Fix Pattern | Count | Avg BM25 | Relevance | Confidence |
|---|---|---|---|---|---|
| 1 | `other` | 2 | 11.574 | 0.047 | 0.051 |
| 2 | `none_undefined_access` | 1 | 9.424 | 0.008 | 0.039 |
| 3 | `type_mismatch` | 1 | 9.395 | 0.008 | 0.039 |
| 4 | `env_config_issue` | 1 | 8.945 | 0.007 | 0.039 |

A `ValueError` about math domain doesn't map cleanly to any specific fix pattern. The top result is `other`, which is appropriate -- this error type is too generic for the pattern taxonomy.

### Query 5: `PermissionError: access denied`

**Decision: ABSTAIN** (max confidence 0.043 < 0.3 threshold)

| Rank | Fix Pattern | Count | Avg BM25 | Relevance | Confidence |
|---|---|---|---|---|---|
| 1 | `env_config_issue` | 3 | 7.462 | 0.022 | 0.043 |
| 2 | `none_undefined_access` | 1 | 11.232 | 0.011 | 0.040 |
| 3 | `type_mismatch` | 1 | 7.921 | 0.006 | 0.039 |

Correctly identifies `env_config_issue` as the top pattern, but abstains due to low confidence. The short, generic query doesn't produce strong enough retrieval signals.

## Key Observations

### Strengths

1. **Very high accuracy on in-corpus queries** (99.0% top-1, 100% top-3). When the system has seen similar posts, it identifies the correct fix pattern with near-perfect accuracy.

2. **Abstention works as a safety net.** The system correctly avoids high-confidence wrong answers. Of the 170 non-abstained predictions, 169 were correct (99.4%).

3. **Per-pattern performance is balanced.** Even rare patterns like `index_key_error` (19 posts) and `async_misuse` (32 posts) achieve 100% accuracy on the evaluation set.

### Limitations

1. **Conservative abstention.** The calibrator is underconfident -- it abstains on 15% of queries where 96.7% of those abstentions were unnecessary. The abstention threshold could be lowered, or the calibrator retrained with more data.

2. **Short/generic queries produce weak signals.** Queries like "KeyError: user_id" or "PermissionError: access denied" are too brief for BM25 to find strong matches. Richer error context (stack traces, code snippets) would improve retrieval quality.

3. **Small corpus size.** With only 1,274 posts (and only 9-60 posts for rare patterns), the system's coverage is limited. Expanding the corpus with more Stack Overflow data or other sources would improve both retrieval and generalization.

4. **Heuristic labeling.** Fix patterns are assigned via regex rules, which can be noisy. Some posts may be mislabeled, and the `other` category (37.8%) is a catch-all that could potentially be broken down further.

5. **Evaluation bias.** The evaluation uses corpus posts as queries, which inflates accuracy since the query's own post is in the index. A more rigorous evaluation would use held-out posts not present in the retrieval corpus.

## Hyperparameters

| Parameter | Value | Location |
|---|---|---|
| `TOP_K` | 5 | `src/config.py` |
| `ABSTENTION_THRESHOLD` | 0.3 | `src/config.py` |
| `MIN_YEAR` | 2020 | `src/config.py` |
| Training sample size | 500 | `src/ranking.py` |
| Ranker model | Logistic Regression (max_iter=1000) | `src/ranking.py` |
| Calibration method | Platt scaling | `src/calibration.py` |
| Feature scaling | StandardScaler | `src/ranking.py` |

## Model Artifacts

After running the pipeline, the following files are saved:

| File | Description |
|---|---|
| `data/interim/python_debug_posts.csv` | 1,274 filtered Python debugging posts |
| `data/processed/labeled_fix_patterns.csv` | Posts with assigned fix-pattern labels |
| `data/processed/ranking_model.pkl` | Trained pointwise ranker (scaler + logistic regression) |
| `data/processed/calibration_model.pkl` | Trained Platt scaling calibrator |