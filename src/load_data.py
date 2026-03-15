import kagglehub
from kagglehub import KaggleDatasetAdapter

file_path = "stackoverflow_combined.csv"

df = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "kutayahin/stackoverflow-programming-questions-2020-2025",
    file_path
)

print(df.head())