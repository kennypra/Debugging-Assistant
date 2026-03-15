RAW_DATA_PATH = "data/raw/stackoverflow.csv"
PROCESSED_DATA_PATH = "data/processed/clean_posts.csv"
TOP_K = 10
CONF_THRESHOLD = 0.65

FIX_PATTERNS = [
    "import_module_issue",
    "none_undefined_access",
    "type_mismatch",
    "index_key_error",
    "async_misuse",
    "env_config_issue",
    "dependency_version_conflict",
    "serialization_parsing_error",
]