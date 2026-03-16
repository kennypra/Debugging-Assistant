import pandas as pd
from config import LABELED_DATA_PATH


def inspect_labels():
    df = pd.read_csv(LABELED_DATA_PATH)

    print("Label counts:\n")
    print(df["fix_pattern"].value_counts())

    print("\n--- Sample OTHER examples ---\n")
    other_df = df[df["fix_pattern"] == "other"][["question_id", "title", "tags"]]

    if len(other_df) > 0:
        sample = other_df.sample(min(25, len(other_df)), random_state=42)
        print(sample.to_string(index=False))
    else:
        print("No 'other' examples found.")


if __name__ == "__main__":
    inspect_labels()