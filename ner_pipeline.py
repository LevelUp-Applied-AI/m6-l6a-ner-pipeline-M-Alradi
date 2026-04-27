"""
Module 6 Week A — Lab: NER Pipeline

Build and compare Named Entity Recognition pipelines using spaCy
and Hugging Face on climate-related text data.

Run: python ner_pipeline.py
"""

import unicodedata

import pandas as pd
import numpy as np
import spacy
from transformers import pipeline as hf_pipeline


def load_data(filepath="data/climate_articles.csv"):
    """Load the climate articles dataset.

    Args:
        filepath: Path to the CSV file.

    Returns:
        DataFrame with columns: id, text, source, language, category.
    """
    # Load the CSV and return the DataFrame
    return pd.read_csv(filepath)


def explore_data(df):
    """Summarize basic corpus statistics.

    Args:
        df: DataFrame returned by load_data.

    Returns:
        Dictionary with keys:
          'shape': tuple (n_rows, n_cols)
          'lang_counts': dict mapping language code -> row count
          'category_counts': dict mapping category -> row count
          'text_length_stats': dict with 'mean', 'min', 'max' word counts
    """
    # Compute shape, language/category value_counts, and word-count
    #       statistics on df['text']
    shape = df.shape

    # Language distribution
    lang_counts = df["language"].value_counts().to_dict()

    # Category distribution
    category_counts = df["category"].value_counts().to_dict()

    # Word counts per text
    word_counts = df["text"].fillna("").apply(lambda x: len(str(x).split()))

    text_length_stats = {
        "mean": float(word_counts.mean()),
        "min": int(word_counts.min()),
        "max": int(word_counts.max())
    }

    return {
        "shape": shape,
        "lang_counts": lang_counts,
        "category_counts": category_counts,
        "text_length_stats": text_length_stats
    }


def preprocess_text(text, nlp):
    """Preprocess a single text string for NLP analysis.

    Normalize Unicode, lowercase, remove punctuation, tokenize,
    and lemmatize using the injected spaCy pipeline.

    Args:
        text: Raw text string.
        nlp: A loaded spaCy Language object (e.g., en_core_web_sm).

    Returns:
        List of cleaned, lemmatized token strings.
    """
    # NFC-normalize the text, run it through nlp(), drop
    #       punctuation/whitespace tokens, return lowercased lemmas
    if text is None:
        return []
    
    # 1. Unicode normalization (NFC)
    normalized_text = unicodedata.normalize("NFC", str(text))

    # 2. Run spaCy pipeline
    doc = nlp(normalized_text)

    # 3. Filter tokens + lemmatize
    tokens = [
        token.lemma_.lower()
        for token in doc
        if not token.is_punct and not token.is_space
    ]

    return tokens

def extract_spacy_entities(df, nlp):
    """Extract named entities from English texts using spaCy NER.

    Args:
        df: DataFrame with columns id, text, language, ...
        nlp: A loaded spaCy Language object.

    Returns:
        DataFrame with columns: text_id, entity_text, entity_label,
        start_char, end_char.
    """
    # Filter df to English rows, process each text with nlp,
    #       collect entities into rows, return as a DataFrame
    rows = []

    # 1. Filter to English only
    df_en = df[df["language"] == "en"]

    # 2. Process each text
    for _, row in df_en.iterrows():
        text_id = row["id"]
        text = str(row["text"])

        doc = nlp(text)

        # 3. Extract entities
        for ent in doc.ents:
            rows.append({
                "text_id": text_id,
                "entity_text": ent.text,
                "entity_label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char
            })

    # 4. Build DataFrame
    return pd.DataFrame(rows)


def extract_hf_entities(df, ner_pipeline):
    """Extract named entities from English texts using Hugging Face NER.

    Uses the injected HF pipeline (expected: dslim/bert-base-NER).

    Args:
        df: DataFrame with columns id, text, language, ...
        ner_pipeline: A loaded Hugging Face `pipeline('ner', ...)` object.

    Returns:
        DataFrame with columns: text_id, entity_text, entity_label,
        start_char, end_char.
    """
    # Filter df to English rows, run each text through
    #       ner_pipeline, merge ## subword tokens, strip B-/I- prefix
    #       from labels (IOB format), return as a DataFrame
    rows = []

    # 1. Filter English only
    df_en = df[df["language"] == "en"]

    for _, row in df_en.iterrows():
        text_id = row["id"]
        text = str(row["text"])

        # 2. Run HF NER pipeline
        raw_entities = ner_pipeline(text)

        current_entity = None

        for ent in raw_entities:
            word = ent["word"]
            label = ent["entity"]

            # 3. Strip IOB prefix (B-ORG -> ORG)
            clean_label = label.replace("B-", "").replace("I-", "")

            # 4. Handle WordPiece continuation tokens
            if word.startswith("##") and current_entity is not None:
                # merge subword into previous token
                current_entity["entity_text"] += word[2:]
                current_entity["end_char"] = ent["end"]
            else:
                # flush previous entity
                if current_entity is not None:
                    rows.append(current_entity)

                # start new entity
                current_entity = {
                    "text_id": text_id,
                    "entity_text": word,
                    "entity_label": clean_label,
                    "start_char": ent["start"],
                    "end_char": ent["end"]
                }

        # flush last entity
        if current_entity is not None:
            rows.append(current_entity)

    return pd.DataFrame(rows)


def compare_ner_outputs(spacy_df, hf_df):
    """Compare entity extraction results from spaCy and Hugging Face.

    Args:
        spacy_df: DataFrame of spaCy entities (from extract_spacy_entities).
        hf_df: DataFrame of HF entities (from extract_hf_entities).

    Returns:
        Dictionary with keys:
          'spacy_counts': dict of entity_label -> count for spaCy
          'hf_counts': dict of entity_label -> count for HF
          'total_spacy': int total entities from spaCy
          'total_hf': int total entities from HF
          'both': set of (text_id, entity_text) tuples found by both systems
          'spacy_only': set of (text_id, entity_text) tuples found only by spaCy
          'hf_only': set of (text_id, entity_text) tuples found only by HF
    """
    # Count entities per label for each system, compute totals,
    #       and derive the three overlap sets by matching on
    #       (text_id, entity_text)
    
    # 1. Total counts
    total_spacy = len(spacy_df)
    total_hf = len(hf_df)

    # 2. Counts per label
    spacy_counts = spacy_df["entity_label"].value_counts().to_dict()
    hf_counts = hf_df["entity_label"].value_counts().to_dict()

    # 3. Build comparable sets (text_id, entity_text)
    spacy_set = set(zip(spacy_df["text_id"], spacy_df["entity_text"]))
    hf_set = set(zip(hf_df["text_id"], hf_df["entity_text"]))

    both = spacy_set & hf_set
    spacy_only = spacy_set - hf_set
    hf_only = hf_set - spacy_set

    # 4. Print summary
    print("=== NER Comparison Summary ===")
    print(f"spaCy total entities: {total_spacy}")
    print(f"HF total entities: {total_hf}")
    print(f"Shared entities: {len(both)}")
    print(f"spaCy only: {len(spacy_only)}")
    print(f"HF only: {len(hf_only)}")

    return {
        "spacy_counts": spacy_counts,
        "hf_counts": hf_counts,
        "total_spacy": total_spacy,
        "total_hf": total_hf,
        "both": both,
        "spacy_only": spacy_only,
        "hf_only": hf_only
    }


def evaluate_ner(predicted_df, gold_df):
    """Evaluate NER predictions against gold-standard annotations.

    Computes entity-level precision, recall, and F1. An entity is a
    true positive if both the entity text and label match a gold entry
    for the same text_id.

    Args:
        predicted_df: DataFrame with columns text_id, entity_text,
                      entity_label.
        gold_df: DataFrame with columns text_id, entity_text,
                 entity_label.

    Returns:
        Dictionary with keys: 'precision', 'recall', 'f1' (floats 0-1).
    """
    # Match predicted entities to gold entities by text_id +
    #       entity_text + entity_label, compute precision/recall/F1
    # 1. Convert to comparable sets: (text_id, entity_text, entity_label)
    pred_set = set(zip(
        predicted_df["text_id"],
        predicted_df["entity_text"],
        predicted_df["entity_label"]
    ))

    gold_set = set(zip(
        gold_df["text_id"],
        gold_df["entity_text"],
        gold_df["entity_label"]
    ))

    # 2. True positives, precision, recall
    true_positives = len(pred_set & gold_set)

    precision = true_positives / len(pred_set) if pred_set else 0.0
    recall = true_positives / len(gold_set) if gold_set else 0.0

    # 3. F1 score
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

def normalize(text):
    return text.lower().strip()


if __name__ == "__main__":
    # Load spaCy and HF models once, reuse across functions
    nlp = spacy.load("en_core_web_sm")
    hf_ner = hf_pipeline("ner", model="dslim/bert-base-NER")

    # --- helpers ---
    def normalize(text):
        return str(text).lower().strip()

    label_map = {
        "PERSON": "PER",
        "PER": "PER",
        "ORG": "ORG",
        "GPE": "LOC",
        "LOC": "LOC",
        "NORP": "MISC",
        "EVENT": "MISC",
        "WORK_OF_ART": "MISC",
        "LAW": "MISC",
        "LANGUAGE": "MISC",
        "PRODUCT": "MISC",
        # drop noisy ones
        "DATE": None,
        "TIME": None,
        "MONEY": None,
        "QUANTITY": None,
        "ORDINAL": None,
        "CARDINAL": None
    }

    def map_label(label):
        return label_map.get(label, label)

    # Load and explore
    df = load_data()
    if df is not None:
        summary = explore_data(df)
        if summary is not None:
            print(f"Shape: {summary['shape']}")
            print(f"Languages: {summary['lang_counts']}")
            print(f"Categories: {summary['category_counts']}")
            print(f"Text length (words): {summary['text_length_stats']}")

        # Preprocess a sample to verify your function
        sample_row = df[df["language"] == "en"].iloc[0]
        sample_tokens = preprocess_text(sample_row["text"], nlp)
        if sample_tokens is not None:
            print(f"\nSample preprocessed tokens: {sample_tokens[:10]}")

        # spaCy NER across the English corpus
        spacy_entities = extract_spacy_entities(df, nlp)
        if spacy_entities is not None:
            print(f"\nspaCy entities: {len(spacy_entities)} total")

        # HF NER across the English corpus
        hf_entities = extract_hf_entities(df, hf_ner)
        if hf_entities is not None:
            print(f"HF entities: {len(hf_entities)} total")

        # --- normalize text ---
        spacy_entities["entity_text"] = spacy_entities["entity_text"].apply(normalize)
        hf_entities["entity_text"] = hf_entities["entity_text"].apply(normalize)

        # --- inspect labels BEFORE mapping ---
        print("\nspaCy labels (before):", sorted(spacy_entities["entity_label"].unique()))
        print("HF labels (before):", sorted(hf_entities["entity_label"].unique()))

        # --- map labels ---
        spacy_entities["entity_label"] = spacy_entities["entity_label"].apply(map_label)
        hf_entities["entity_label"] = hf_entities["entity_label"].apply(map_label)

        # --- drop unwanted labels ---
        spacy_entities = spacy_entities[spacy_entities["entity_label"].notna()]
        hf_entities = hf_entities[hf_entities["entity_label"].notna()]

        # --- inspect labels AFTER mapping ---
        print("\nspaCy labels (after):", sorted(spacy_entities["entity_label"].unique()))
        print("HF labels (after):", sorted(hf_entities["entity_label"].unique()))

        # Compare the two systems
        if spacy_entities is not None and hf_entities is not None:
            comparison = compare_ner_outputs(spacy_entities, hf_entities)
            if comparison is not None:
                print(f"\nBoth systems agreed on {len(comparison['both'])} entities")
                print(f"spaCy-only: {len(comparison['spacy_only'])}")
                print(f"HF-only: {len(comparison['hf_only'])}")

        # Evaluate against gold standard
        gold = pd.read_csv("data/gold_entities.csv")

        # --- normalize + map gold ---
        gold["entity_text"] = gold["entity_text"].apply(normalize)
        gold["entity_label"] = gold["entity_label"].apply(map_label)
        gold = gold[gold["entity_label"].notna()]

        if spacy_entities is not None:
            metrics = evaluate_ner(spacy_entities, gold)
            if metrics is not None:
                print(f"\nspaCy evaluation: {metrics}")