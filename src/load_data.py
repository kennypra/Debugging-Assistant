import pandas as pd
from config import RAW_DATA_PATH

def load_raw_data():
    df = pd.read_csv(RAW_DATA_PATH)
    return df

if __name__ == "__main__":
    df = load_raw_data()
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print(df.head())

print(df.loc[0, "title"])
print(df.loc[0, "body"])
print(df.loc[0, "top_answer_body_length"])