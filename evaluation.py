"""
Standalone evaluator. Loads gold entities, runs spaCy baseline and
the EntityRuler pipeline, and reports Precision / Recall / F1.

Run: python evaluation.py
"""

import sys
import pandas as pd
import spacy

sys.path.insert(0, ".")
from ner_pipeline import load_data, extract_spacy_entities, evaluate_ner
from stretch_custom_ner import build_pipeline


def main():
    print("Loading data...")
    df = load_data("data/climate_articles.csv")
    gold_df = pd.read_csv("data/gold_entities.csv")

    gold_labels = set(gold_df["entity_label"].unique())

    def filter_standard(pred_df):
        return pred_df[pred_df["entity_label"].isin(gold_labels)].copy()

    print(f"Gold entities : {len(gold_df)} across labels {sorted(gold_labels)}\n")

    configs = [
        ("Baseline (no ruler)", spacy.load("en_core_web_sm")),
        ("Ruler BEFORE NER  ", build_pipeline("before_ner")),
        ("Ruler AFTER NER   ", build_pipeline("after_ner")),
    ]

    results = []
    for label, nlp in configs:
        pred = filter_standard(extract_spacy_entities(df, nlp))
        m = evaluate_ner(pred, gold_df)
        results.append((label, m))
        print(
            f"  {label}  "
            f"P={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f}"
        )

    # Write CSV summary
    rows = [{"config": name, **metrics} for name, metrics in results]
    pd.DataFrame(rows).to_csv("evaluation_results.csv", index=False)
    print("\nSaved evaluation_results.csv")


if __name__ == "__main__":
    main()
