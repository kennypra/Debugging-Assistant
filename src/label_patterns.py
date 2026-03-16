import re
import pandas as pd

from config import PYTHON_DEBUG_POSTS_PATH, LABELED_DATA_PATH


PATTERN_RULES = {
    "import_module_issue": [
        r"\bmodulenotfounderror\b",
        r"\bimporterror\b",
        r"\bno module named\b",
        r"\bcannot import\b",
        r"\bcircular import\b",
        r"\bmodule not found\b",
        r"\bpackage not found\b",
    ],

    "none_undefined_access": [
        r"\bnonetype\b",
        r"\bnone\b",
        r"\bundefined\b",
        r"\bhas no attribute\b",
        r"\bobject has no attribute\b",
        r"\b'nonetype'\b",
        r"\bnull\b",
    ],

    "type_mismatch": [
        r"\btypeerror\b",
        r"\battributeerror\b",
        r"\bvalueerror\b",
        r"\bwrong type\b",
        r"\bunsupported operand\b",
        r"\bshape mismatch\b",
        r"\bdtype\b",
        r"\btype hint\b",
        r"\bmypy\b",
        r"\bpyright\b",
        r"\bsignature\b",
        r"\bvalidator\b",
        r"\bschema\b",
        r"\bcannot convert\b",
        r"\bnot a valid instance\b",
        r"\bexpected type\b",
        r"\bfloat\b",
        r"\bellipsis\b",
        r"\bunpacking\b",
    ],

    "index_key_error": [
        r"\bindexerror\b",
        r"\bkeyerror\b",
        r"\bout of bounds\b",
        r"\bindex out of range\b",
        r"\bcolumn not found\b",
        r"\bmissing key\b",
        r"\bkey not found\b",
        r"\blist index\b",
    ],

    "async_misuse": [
        r"\basync\b",
        r"\bawait\b",
        r"\bcoroutine\b",
        r"\bevent loop\b",
        r"\btask was destroyed\b",
        r"\bnever awaited\b",
        r"\basyncio\b",
        r"\bnum_workers\b",
        r"\bmultiprocessing\b",
    ],

    "env_config_issue": [
        r"\bpermission denied\b",
        r"\bpermissionerror\b",
        r"\bpath\b",
        r"\bdirectory\b",
        r"\bworking directory\b",
        r"\benvironment variable\b",
        r"\bconfig\b",
        r"\bfile not found\b",
        r"\bfilenotfounderror\b",
        r"\bno such file\b",
        r"\baccess denied\b",
        r"\btimeout\b",
        r"\bproxy\b",
        r"\bsmtp\b",
        r"\bsocket\b",
        r"\bserver\b",
        r"\bapi key\b",
        r"\bsecret pair\b",
        r"\bcredential\b",
        r"\b404\b",
        r"\bnot loaded\b",
        r"\bflask-login\b",
        r"\btwilio\b",
        r"\bchromedriver\b",
        r"\bjupyter\b",
        r"\bxlsx\b",
    ],

    "dependency_version_conflict": [
        r"\bversion conflict\b",
        r"\bdependency\b",
        r"\brequirement\b",
        r"\bpip\b",
        r"\bconda\b",
        r"\bincompatible\b",
        r"\binstall\b",
        r"\binstallation\b",
        r"\bshared library\b",
        r"\bwas not built\b",
        r"\bnpm\b",
        r"\bdocker\b",
        r"\bkafka\b",
        r"\breticulate\b",
        r"\bmason\b",
        r"\bpycaret\b",
        r"\bdask\b",
        r"\bpyright lsp\b",
    ],

    "serialization_parsing_error": [
        r"\bjson\b",
        r"\bserialization\b",
        r"\bdeserialize\b",
        r"\bdecode\b",
        r"\bencoding\b",
        r"\bparse\b",
        r"\bto_datetime\b",
        r"\bdate failed\b",
        r"\bparsing\b",
        r"\bformat\b",
        r"\bregex\b",
    ],

    "test_fixture_mismatch": [
        r"\bpytest\b",
        r"\bfixture\b",
        r"\bmock\b",
        r"\bunittest\b",
        r"\btest failed\b",
        r"\bunit test\b",
    ],

    "build_module_mismatch": [
        r"\besm\b",
        r"\bcjs\b",
        r"\bmodule system\b",
        r"\bbuild\b",
        r"\bcompiler\b",
        r"\btsconfig\b",
        r"\bpybind11\b",
        r"\bmultiple definition\b",
        r"\bpyinit\b",
        r"\bcython\b",
        r"\bcfunc\b",
    ],
}


def assign_fix_pattern(text: str) -> str:
    text = str(text).lower()

    for label, patterns in PATTERN_RULES.items():
        for pattern in patterns:
            if re.search(pattern, text):
                return label

    return "other"


def label_patterns() -> pd.DataFrame:
    print(f"Loading filtered posts from: {PYTHON_DEBUG_POSTS_PATH}")
    df = pd.read_csv(PYTHON_DEBUG_POSTS_PATH)

    # Combine title and body into one field for labeling
    df["combined_text"] = (
        df["title"].fillna("") + " " + df["body"].fillna("")
    )

    # Assign labels
    df["fix_pattern"] = df["combined_text"].apply(assign_fix_pattern)

    # Save
    df.to_csv(LABELED_DATA_PATH, index=False)

    print(f"Saved labeled data to: {LABELED_DATA_PATH}")
    print("\nLabel distribution:")
    print(df["fix_pattern"].value_counts())

    return df


if __name__ == "__main__":
    labeled_df = label_patterns()

    print("\nSample labeled rows:")
    print(labeled_df[["question_id", "title", "fix_pattern"]].head(15))