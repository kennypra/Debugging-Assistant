import re
import pandas as pd
from rank_bm25 import BM25Okapi

from config import LABELED_DATA_PATH, TOP_K


def simple_tokenize(text: str) -> list[str]:
    """
    Basic tokenizer for BM25 retrieval.
    Lowercases text, removes punctuation, and splits on whitespace.
    """
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9_ ]", " ", text)
    return text.split()


def load_labeled_corpus() -> tuple[pd.DataFrame, list[list[str]]]:
    """
    Load the labeled dataset and create tokenized text for retrieval.
    Returns:
        df: labeled dataframe
        tokenized_corpus: list of token lists for BM25
    """
    df = pd.read_csv(LABELED_DATA_PATH)

    # Combine title + body for retrieval
    df["combined_text"] = (
        df["title"].fillna("") + " " + df["body"].fillna("")
    )

    tokenized_corpus = df["combined_text"].apply(simple_tokenize).tolist()
    return df, tokenized_corpus


def build_bm25_index(tokenized_corpus: list[list[str]]) -> BM25Okapi:
    """
    Build the BM25 index from the tokenized corpus.
    """
    return BM25Okapi(tokenized_corpus)


def retrieve(query: str, bm25: BM25Okapi, df: pd.DataFrame, top_k: int = TOP_K) -> pd.DataFrame:
    """
    Retrieve the top-k most relevant posts for a given query.
    """
    tokenized_query = simple_tokenize(query)
    scores = bm25.get_scores(tokenized_query)

    results = df.copy()
    results["bm25_score"] = scores

    results = results.sort_values("bm25_score", ascending=False).head(top_k)

    return results[
        [
            "question_id",
            "title",
            "fix_pattern",
            "tags",
            "bm25_score",
        ]
    ]


def aggregate_fix_patterns(results: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate retrieved posts into fix-pattern candidates.
    """
    grouped = (
        results.groupby("fix_pattern")
        .agg(
            count=("fix_pattern", "size"),
            avg_bm25_score=("bm25_score", "mean"),
            max_bm25_score=("bm25_score", "max"),
        )
        .reset_index()
        .sort_values(["count", "avg_bm25_score"], ascending=[False, False])
    )
    return grouped


def build_candidate_table(query: str, aggregated: pd.DataFrame) -> pd.DataFrame:
    candidate_df = aggregated.copy()
    candidate_df["query"] = query
    return candidate_df[
        ["query", "fix_pattern", "count", "avg_bm25_score", "max_bm25_score"]
    ]


def demo_queries():
    """
    Run a few sample retrieval queries for debugging.
    """
    df, tokenized_corpus = load_labeled_corpus()
    bm25 = build_bm25_index(tokenized_corpus)

    sample_queries = [
        "ModuleNotFoundError: No module named torch",
        "AttributeError: 'NoneType' object has no attribute 'get'",
        "KeyError: user_id",
        "ValueError: math domain error",
        "PermissionError: access denied",
    ]

    for query in sample_queries:
        print("\n" + "=" * 80)
        print(f"QUERY: {query}")
        print("=" * 80)

        results = retrieve(query, bm25, df, top_k=TOP_K)
        print("\nTop retrieved posts:\n")
        print(results.to_string(index=False))

        aggregated = aggregate_fix_patterns(results)
        print("\nAggregated fix-pattern candidates:\n")
        print(aggregated.to_string(index=False))

        candidate_table = build_candidate_table(query, aggregated)
        print("\nCandidate ranking table:\n")
        print(candidate_table.to_string(index=False))


if __name__ == "__main__":
    demo_queries()