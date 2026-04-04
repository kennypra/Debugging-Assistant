import re
import pandas as pd

from config import (
    RAW_DATA_PATH,
    PYTHON_DEBUG_POSTS_PATH,
    DEBUG_KEYWORDS,
    EXCLUDE_TITLE_PREFIXES,
    MIN_YEAR,
)

KEEP_COLUMNS = [
    "question_id",
    "title",
    "body",
    "tags",
    "programming_language",
    "creation_date",
    "creation_year",
    "score",
    "answer_count",
    "has_accepted_answer",
    "accepted_answer_score",
    "top_answer_score",
    "quality_score",
    "difficulty_score",
    "has_code",
    "error_signature",
    "debug_score",
]

STRONG_DEBUG_TERMS = [
    "attributeerror",
    "typeerror",
    "valueerror",
    "keyerror",
    "importerror",
    "modulenotfounderror",
    "indexerror",
    "runtimeerror",
    "permissionerror",
    "filenotfounderror",
    "nameerror",
    "syntaxerror",
    "memoryerror",
    "oserror",
    "traceback",
    "has no attribute",
    "no module named",
    "out of bounds",
    "index out of range",
    "permission denied",
    "file not found",
]

WEAK_DEBUG_TERMS = [
    "error",
    "exception",
    "failed",
    "crash",
    "warning",
    "not working",
]

ERROR_SIGNATURES = [
    "AttributeError",
    "TypeError",
    "ValueError",
    "KeyError",
    "ImportError",
    "ModuleNotFoundError",
    "IndexError",
    "RuntimeError",
    "PermissionError",
    "FileNotFoundError",
    "NameError",
    "SyntaxError",
    "OSError",
    "MemoryError",
]


def normalize_text(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def build_keyword_pattern(keywords: list[str]) -> str:
    escaped = [re.escape(keyword) for keyword in keywords]
    return "|".join(escaped)


def contains_debug_keywords(series: pd.Series, pattern: str) -> pd.Series:
    return normalize_text(series).str.contains(pattern, case=False, regex=True)


def exclude_non_debug_titles(series: pd.Series, prefixes: list[str]) -> pd.Series:
    series = normalize_text(series)
    mask = pd.Series(False, index=series.index)
    for prefix in prefixes:
        mask = mask | series.str.startswith(prefix)
    return ~mask


def extract_error_signature(title: pd.Series, body: pd.Series) -> pd.Series:
    combined = normalize_text(title) + " " + normalize_text(body)

    def find_first_error(text: str) -> str:
        for err in ERROR_SIGNATURES:
            if err.lower() in text:
                return err
        return "none"

    return combined.apply(find_first_error)


def compute_debug_score(df: pd.DataFrame) -> pd.Series:
    combined = normalize_text(df["title"]) + " " + normalize_text(df["body"])
    score = pd.Series(0, index=df.index, dtype=int)

    for term in STRONG_DEBUG_TERMS:
        score += combined.str.contains(re.escape(term), regex=True).astype(int) * 2

    for term in WEAK_DEBUG_TERMS:
        score += combined.str.contains(re.escape(term), regex=True).astype(int)

    score += df["has_code"].fillna(False).astype(int)
    score += df["has_accepted_answer"].fillna(False).astype(int)
    score += (df["answer_count"].fillna(0) > 0).astype(int)

    title_series = normalize_text(df["title"])
    starts_with_non_debug = pd.Series(False, index=df.index)
    for prefix in EXCLUDE_TITLE_PREFIXES:
        starts_with_non_debug = starts_with_non_debug | title_series.str.startswith(prefix)
    score -= starts_with_non_debug.astype(int)

    return score


def preprocess_data() -> pd.DataFrame:
    print(f"Loading raw data from: {RAW_DATA_PATH}")
    df = pd.read_csv(RAW_DATA_PATH)
    print(f"Initial shape: {df.shape}")

    # Filter to Python posts
    python_mask = (
        df["programming_language"].fillna("").str.lower().eq("python")
        | df["tags"].fillna("").str.contains("python", case=False)
    )
    df = df[python_mask]
    print(f"After Python filter: {df.shape}")

    # Filter by year
    df = df[df["creation_year"] >= MIN_YEAR]
    print(f"After year filter ({MIN_YEAR}+): {df.shape}")

    # FIRST-PASS STRICT FILTER: keep explicit debugging/error-related posts
    debug_pattern = build_keyword_pattern(DEBUG_KEYWORDS)
    debug_mask = (
        contains_debug_keywords(df["title"], debug_pattern)
        | contains_debug_keywords(df["body"], debug_pattern)
    )
    df = df[debug_mask]
    print(f"After strict debug keyword filter: {df.shape}")

    # Exclude broad how-to / conceptual titles
    title_mask = exclude_non_debug_titles(df["title"], EXCLUDE_TITLE_PREFIXES)
    df = df[title_mask]
    print(f"After title exclusion filter: {df.shape}")

    # Keep only posts with at least one answer
    df = df[df["answer_count"] > 0]
    print(f"After answer_count > 0 filter: {df.shape}")

    # Add useful diagnostic features (but do not use them to broaden the corpus)
    df["error_signature"] = extract_error_signature(df["title"], df["body"])
    df["debug_score"] = compute_debug_score(df)

    # Keep only selected columns that exist
    available_columns = [col for col in KEEP_COLUMNS if col in df.columns]
    df = df[available_columns]

    # Drop duplicates
    df = df.drop_duplicates(subset=["question_id"])
    print(f"After duplicate removal: {df.shape}")

    # Save output
    df.to_csv(PYTHON_DEBUG_POSTS_PATH, index=False)
    print(f"Saved filtered dataset to: {PYTHON_DEBUG_POSTS_PATH}")

    # Diagnostics
    print("\nTop error signatures:")
    print(df["error_signature"].value_counts().head(10).to_string())

    print("\nTop tags (rough):")
    top_tags = (
        df["tags"]
        .fillna("")
        .str.split(",")
        .explode()
        .str.strip()
        .value_counts()
        .head(10)
    )
    print(top_tags.to_string())

    print(f"\nHas code rate: {df['has_code'].mean():.3f}")
    print(f"Accepted answer rate: {df['has_accepted_answer'].mean():.3f}")
    print(f"Average debug score: {df['debug_score'].mean():.2f}")

    return df


if __name__ == "__main__":
    filtered_df = preprocess_data()

    print("\nSample rows:")
    preview_cols = ["question_id", "title", "tags", "error_signature", "debug_score"]
    available_preview_cols = [c for c in preview_cols if c in filtered_df.columns]
    print(filtered_df[available_preview_cols].head(10).to_string(index=False))