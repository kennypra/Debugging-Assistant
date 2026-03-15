# Reliable Debugging Assistant

## Project Overview

This project explores improving reliability in AI-assisted debugging by identifying and ranking common **fix patterns** from Stack Overflow discussions. Instead of generating full code solutions like typical AI coding assistants, the system retrieves relevant discussions, aggregates recurring solution patterns, and ranks them using a learning-to-rank framework.

The goal is to provide **reliable debugging guidance** with:
- ranked fix patterns
- calibrated confidence scores
- an abstention mechanism when confidence is low

The system will be evaluated against several baselines including:
- BM25 retrieval
- dense retrieval
- RAG pipelines
- direct LLM approaches

## Planned Pipeline

1. Load and filter Stack Overflow posts to Python-related debugging questions  
2. Construct a weakly labeled dataset of recurring fix patterns  
3. Build retrieval baselines (BM25 / dense retrieval)  
4. Aggregate retrieved evidence into candidate fix patterns  
5. Train a learning-to-rank model over fix patterns  
6. Calibrate model confidence and apply abstention thresholds  
7. Evaluate against retrieval, RAG, and direct LLM baselines


## Dataset Setup

The dataset used in this project is:

**StackOverflow Programming Questions (2020–2025)**  
https://www.kaggle.com/datasets/kutayahin/stackoverflow-programming-questions-2020-2025

### Steps

1. Download the dataset from Kaggle.
2. Extract the files.
3. Place the CSV file in the following directory: data/raw/stackoverflow_combined.csv


The dataset is intentionally **not stored in the GitHub repository** due to its size.


## Contributors

Kenneth Prado & Mahd Mohsin


 ## Notes

The dataset is large and ignored by git via .gitignore. Please download it locally using the instructions above before running the project.