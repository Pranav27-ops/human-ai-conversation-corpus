# Corpus of Human-AI Conversations with Synthetic Annotation

## Project status
Starter implementation for a B.Tech Computational Linguistics & NLP project.

## What is included
- A template-generated synthetic corpus in `data/`
- Heuristic annotation labels for intent, sentiment, dialogue act and topic
- A Streamlit dashboard to filter, inspect, visualize and export records

## Important data note
The corpus contains synthetic examples, not collected human conversations. The labels are
heuristic weak labels and have not been validated by human annotators. Do not report them as
ground truth or claim model accuracy from these labels.

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Run `pip install -r requirements.txt`
4. Run `streamlit run app.py`

## Suggested project extensions
- Add manually reviewed labels for a subset of examples.
- Add tokenization and text statistics with NLTK or spaCy.
- Compare heuristic labels with a separately trained baseline classifier only if a
  defensible labelled training set is created.
- Add dataset documentation and a data dictionary.
